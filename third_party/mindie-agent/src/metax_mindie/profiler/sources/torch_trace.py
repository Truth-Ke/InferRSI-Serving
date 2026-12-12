"""Chrome-compatible torch profiler trace parser (SGLang / vLLM on MACA).

Accepted inputs: ``rank*.pt.trace.json``, ``*.pt.trace.json.gz``,
``*.trace.json`` / ``*.trace.json.gz`` and any JSON whose top level contains
``traceEvents``. Events are classified by MACA-semantic kernel-name patterns
(mcblas / mctlass / mccl / mcoplib / flash / ...), not by framework identity
or device SKU.

The default category table is the bundled trace-category fact table. It is a
*default*: ``category_patterns`` may replace it with a list of
``(category, regex)`` pairs, a mapping, or a JSON file path. The annotation
pattern is likewise overridable. No threshold decides pass/fail here: idle
gaps are reported for a configurable ``gap_ms`` and shares are descriptive.

Traces are streamed with ``ijson`` (a hard dependency), never loaded whole;
the event count is bounded by ``max_events`` and a truncation warning records
when the bound was reached.
"""
from __future__ import annotations

import gzip
import json
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from ijson.common import JSONError as IjsonJSONError

from metax_mindie.contracts import ReasonCode

from . import (
    DEFAULT_MAX_TEXT_BYTES,
    DEFAULT_MAX_TRACE_EVENTS,
    SOURCE_TORCH_TRACE,
    Detection,
    ParseResult,
    file_size,
    local_provenance,
    ms_to_unit,
    parse_number,
    read_head,
    read_text_capped,
    walk_files,
)

NAME = SOURCE_TORCH_TRACE

# Format facts (event vocabulary), not hardware constants.
GPU_CAT_HINTS = ("kernel", "gpu_memcpy", "gpu_memset", "gpu_op")
# Host/GPU annotation scopes (``user_annotation``, ``gpu_user_annotation`` and
# variants) are region markers around other work, not device kernels.  Their
# duration overlaps the kernels they wrap, so counting them as activity would
# inflate busy time and create a synthetic ``compute_other`` category.
ANNOTATION_CAT_HINT = "annotation"
DEFAULT_ANNOTATION_PATTERN = r"^\s*(step\[|profilerstep|cudaprofiler|execute_context)"
_STEP_RE = re.compile(r"(?:profilerstep\s*#?|step\[|step#)\s*(\d+)", re.IGNORECASE)
_RANK_RE = re.compile(r"(?:^|[^a-z])rank[_-]?(\d+)", re.IGNORECASE)
_TRACE_NAME_RE = re.compile(r".*\.(?:pt\.trace|trace)\.json(?:\.gz)?$", re.IGNORECASE)

# CPU-op argument names that carry the tensor contract for a correlated GPU
# kernel occurrence. These are trace vocabulary keys, not chip constants.
_CPU_TENSOR_ARG_KEYS = (
    "Input Dims",
    "Input type",
    "Input Strides",
    "Input Shapes",
    "Output Dims",
    "Output type",
    "Output Shapes",
)

# The MACA-semantic category table is data, not code. It ships as
# ``data/category_patterns.json`` next to this module; the same document shape
# (a ``patterns`` list) is used by the profiler skill table so a caller can
# point ``--category-patterns`` at either file. Order is priority; patterns are
# lowercase regexes matched against the kernel name.
DEFAULT_CATEGORY_PATTERN_FILE = (
    Path(__file__).resolve().parent / "data" / "category_patterns.json"
)
CATEGORY_PATTERN_SCHEMA = "metax-trace-category-patterns/1"


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def detect(path: Path) -> Optional[Detection]:
    path = Path(path)
    if not path.is_file():
        return None
    name = path.name
    if _TRACE_NAME_RE.match(name):
        return Detection(NAME, path, "chrome_trace", "torch profiler Chrome trace")
    suffix = path.suffix.lower()
    if suffix in {".json", ".gz"}:
        head = read_head(path, 65536)
        if '"traceEvents"' in head:
            return Detection(NAME, path, "chrome_trace", "Chrome traceEvents JSON")
    return None


# ---------------------------------------------------------------------------
# Event model and loading
# ---------------------------------------------------------------------------


@dataclass
class KernelEvent:
    ts_us: float
    dur_us: float
    name: str
    stream: Any = None
    device: Any = None
    external_id: Any = None
    correlation: Any = None
    wait_provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class RuntimeWaitEvent:
    ts_us: float
    dur_us: float
    name: str
    stream: Any = None
    device: Any = None
    category: str = ""


_WAIT_NAME_RE = re.compile(r"wait|sync", re.IGNORECASE)


def _explicit_wait_provenance(args: Mapping[str, Any]) -> dict[str, Any]:
    wait_ns = args.get("wait_ns")
    if wait_ns is None and args.get("wait_us") is not None:
        wait_ns = float(args["wait_us"]) * 1000.0
    if wait_ns is None:
        return {}
    try:
        wait_value = int(round(float(wait_ns)))
    except (TypeError, ValueError):
        return {}
    if wait_value < 0:
        return {}
    provenance: dict[str, Any] = {
        "status": "explicit",
        "source": "trace_args",
        "wait_ns": wait_value,
    }
    for key in ("wait_start_us", "wait_end_us"):
        if args.get(key) is not None:
            provenance[key] = args[key]
    return provenance


def _wait_index(
    waits: Sequence[RuntimeWaitEvent],
) -> dict[str, tuple[list[float], list[RuntimeWaitEvent]]]:
    """Index runtime wait APIs by stream, sorted by wait end time."""
    by_stream: dict[str, list[RuntimeWaitEvent]] = {}
    for wait_event in waits:
        if wait_event.stream is None:
            continue
        by_stream.setdefault(str(wait_event.stream), []).append(wait_event)
    index: dict[str, tuple[list[float], list[RuntimeWaitEvent]]] = {}
    for stream, items in by_stream.items():
        items.sort(key=lambda item: item.ts_us + item.dur_us)
        index[stream] = (
            [item.ts_us + item.dur_us for item in items],
            items,
        )
    return index


def _preceding_wait_provenance(
    index: Mapping[str, tuple[list[float], list[RuntimeWaitEvent]]],
    stream: Any,
    ts_us: float,
) -> dict[str, Any] | None:
    """Latest runtime wait on the same stream ending at/before the kernel."""
    if stream is None:
        return None
    entry = index.get(str(stream))
    if entry is None:
        return None
    ends, items = entry
    position = bisect_right(ends, ts_us) - 1
    if position < 0:
        return None
    wait_event = items[position]
    return {
        "status": "trace_wait_preceding",
        "source": "torch_trace.runtime_wait",
        "api": wait_event.name,
        "category": wait_event.category,
        "stream_id": wait_event.stream,
        "device": wait_event.device,
        "wait_ns": int(round(wait_event.dur_us * 1000.0)),
        "wait_start_ns": int(round(wait_event.ts_us * 1000.0)),
        "wait_end_ns": int(round((wait_event.ts_us + wait_event.dur_us) * 1000.0)),
        "evidence": "latest same-stream runtime wait API ending before the kernel",
    }


def _resolve_kernel_wait(
    kernel: KernelEvent,
    index: Mapping[str, tuple[list[float], list[RuntimeWaitEvent]]],
) -> dict[str, Any]:
    if kernel.wait_provenance:
        return kernel.wait_provenance
    provenance = _preceding_wait_provenance(index, kernel.stream, kernel.ts_us)
    if provenance is not None:
        return provenance
    return {
        "status": "not_available",
        "source": "torch_trace",
        "reason": "no_explicit_trace_wait",
    }


def _rank_from_name(path: Path) -> Optional[int]:
    match = _RANK_RE.search(path.name)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def rank_from_name(path: Path) -> Optional[int]:
    """Public rank inference from ``rank<N>`` in a trace filename."""
    return _rank_from_name(Path(path))


def iter_events(
    path: Path,
    *,
    warnings: list[str],
    max_events: Optional[int] = DEFAULT_MAX_TRACE_EVENTS,
) -> Iterable[Any]:
    """Public streaming iterator over one Chrome trace's events."""
    return _iter_events(Path(path), warnings=warnings, max_events=max_events)


def _iter_events(
    path: Path,
    *,
    warnings: list[str],
    max_events: Optional[int] = None,
) -> Iterable[Any]:
    """Stream Chrome trace events with ``ijson``.

    ``ijson`` is a declared hard dependency; there is no whole-file fallback.
    Compressed traces are always streamed (the cap is on event count, not on
    the compressed size), and a bare top-level list uses the ``item`` prefix.
    """
    import ijson  # hard dependency; ImportError is a data/tool error

    path = Path(path)
    head = read_head(path, 65536)
    prefix = "item" if head.lstrip().startswith("[") else "traceEvents.item"
    opener = gzip.open if path.suffix == ".gz" else open
    emitted = 0
    with opener(path, "rb") as handle:
        for event in ijson.items(handle, prefix):
            if max_events is not None and emitted >= int(max_events):
                warnings.append(
                    f"{path.name}: trace truncated at max_events={max_events}"
                )
                return
            emitted += 1
            yield event


def _is_annotation_event(event: Mapping[str, Any]) -> bool:
    """True for host/GPU annotation scopes, which are never kernel activity."""
    return ANNOTATION_CAT_HINT in str(event.get("cat", "")).lower()


def _is_gpu_event(event: Mapping[str, Any]) -> bool:
    if event.get("ph") != "X" or "dur" not in event:
        return False
    category = str(event.get("cat", "")).lower()
    if ANNOTATION_CAT_HINT in category:
        return False
    # Host-side API rows may carry stream/device attributes; their category is
    # authoritative, so a runtime/cpu_op row is never device kernel activity.
    if any(token in category for token in ("runtime", "cpu_op", "ac2g")):
        return False
    if any(hint in category for hint in GPU_CAT_HINTS):
        return True
    args = event.get("args")
    if isinstance(args, dict) and ("stream" in args or "device" in args):
        return True
    return False


# ---------------------------------------------------------------------------
# Category patterns
# ---------------------------------------------------------------------------


def _load_pattern_source(source: Any) -> Any:
    if isinstance(source, (str, Path)):
        text, truncated = read_text_capped(Path(source))
        if truncated:
            raise ValueError(
                f"category pattern document exceeds {DEFAULT_MAX_TEXT_BYTES} bytes"
            )
        return json.loads(text)
    return source


def _default_pattern_document() -> Optional[Any]:
    """Load the packaged default category pattern table."""
    candidate = DEFAULT_CATEGORY_PATTERN_FILE
    if candidate.is_file():
        try:
            return _load_pattern_source(candidate)
        except (OSError, ValueError):
            return None
    return None


def _pattern_entries(raw: Any, warnings: list[str]) -> list[Any]:
    """Extract the ordered pattern list from a supported document shape.

    The shipped document carries top-level metadata (``schema_name``,
    ``provenance``, ``display_defaults``, ...) plus a ``patterns`` list. Only
    that list is consumed; metadata keys are never treated as category/regex
    pairs. A plain mapping of category -> regex remains accepted for backward
    compatibility.
    """
    if isinstance(raw, Mapping):
        patterns = raw.get("patterns")
        if isinstance(patterns, (list, tuple)):
            return list(patterns)
        if raw and all(isinstance(value, str) for value in raw.values()):
            return list(raw.items())
        warnings.append(
            "category pattern document has no 'patterns' list; "
            "top-level metadata was ignored"
        )
        return []
    if isinstance(raw, (list, tuple)):
        return list(raw)
    warnings.append("category_patterns must be a document with a 'patterns' list, "
                    "a mapping, or a list")
    return []


def _compile_entries(
    entries: Sequence[Any], warnings: list[str]
) -> list[tuple[str, re.Pattern[str]]]:
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for entry in entries:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            name, pattern = str(entry[0]), str(entry[1])
        elif isinstance(entry, Mapping):
            name = entry.get("category") or entry.get("name")
            pattern = entry.get("regex") or entry.get("pattern")
        else:
            warnings.append(f"ignored malformed category pattern: {entry!r}")
            continue
        if not name or not pattern:
            warnings.append(f"ignored category pattern without name/regex: {entry!r}")
            continue
        try:
            compiled.append((str(name), re.compile(str(pattern))))
        except re.error as exc:
            warnings.append(f"category {name}: invalid regex {pattern!r}: {exc}")
    return compiled


def compile_category_patterns(
    source: Any = None,
    *,
    warnings: Optional[list[str]] = None,
) -> list[tuple[str, re.Pattern[str]]]:
    """Compile category patterns from the default table or an override.

    ``source`` may be a path, a document with a ``patterns`` list, a
    category->regex mapping, or a list of ``(category, regex)`` pairs.

    An explicit override is authoritative: when it cannot be read or yields no
    valid pattern, this raises ``ValueError`` instead of silently classifying
    with the packaged default. The packaged default is used only when
    ``source`` is ``None``.
    """
    warnings = warnings if warnings is not None else []
    if source is None:
        raw = _default_pattern_document()
        if raw is None:
            warnings.append(
                f"default category pattern table not found at "
                f"{DEFAULT_CATEGORY_PATTERN_FILE}"
            )
            return []
        return _compile_entries(_pattern_entries(raw, warnings), warnings)
    try:
        raw = _load_pattern_source(source)
    except (OSError, ValueError, UnicodeError) as exc:
        raise ValueError(
            f"explicit category patterns {source!r} are unreadable: {exc}"
        ) from exc
    compiled = _compile_entries(_pattern_entries(raw, warnings), warnings)
    if not compiled:
        raise ValueError(
            f"explicit category patterns {source!r} contain no valid "
            "category/regex pairs"
        )
    return compiled


def category_blocks(
    source: Any = None,
    *,
    warnings: Optional[list[str]] = None,
) -> dict[str, str]:
    """Return the declared ``category -> accounting block`` map.

    The block vocabulary is data in the same document as the category regexes.
    A category without a declared block is left to the caller's explicit
    fallback (``Unclassified``). An explicit override that yields no valid
    patterns raises exactly like :func:`compile_category_patterns`.
    """
    warnings = warnings if warnings is not None else []
    if source is None:
        raw = _default_pattern_document()
        if raw is None:
            return {}
    else:
        try:
            raw = _load_pattern_source(source)
        except (OSError, ValueError, UnicodeError) as exc:
            raise ValueError(
                f"explicit category patterns {source!r} are unreadable: {exc}"
            ) from exc
    entries = _pattern_entries(raw, warnings)
    if source is not None and not _compile_entries(entries, warnings):
        raise ValueError(
            f"explicit category patterns {source!r} contain no valid "
            "category/regex pairs"
        )
    blocks: dict[str, str] = {}
    for entry in entries:
        name = None
        block = None
        if isinstance(entry, Mapping):
            name = entry.get("category") or entry.get("name")
            block = entry.get("block")
        elif isinstance(entry, (list, tuple)) and len(entry) >= 3:
            name, block = entry[0], entry[2]
        if name and block:
            blocks[str(name)] = str(block)
    return blocks


def _categorize(name: str, patterns: Sequence[tuple[str, re.Pattern[str]]]) -> str:
    low = name.lower()
    for category, pattern in patterns:
        if pattern.search(low):
            return category
    return "compute_other"


# ---------------------------------------------------------------------------
# Trace analysis
# ---------------------------------------------------------------------------


def _merge_intervals(intervals: list[tuple[float, float]]) -> tuple[float, list[list[float]]]:
    if not intervals:
        return 0.0, []
    ordered = sorted(intervals)
    merged: list[list[float]] = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    busy = sum(end - start for start, end in merged)
    return busy, merged


def _step_spans(step_events: list[tuple[int, float, float]]) -> list[tuple[int, float, float]]:
    return sorted(step_events, key=lambda item: item[1])


def _select_span(
    steps: list[tuple[int, float, float]],
    *,
    step_window: Optional[int],
    auto_step: bool,
    full_range: bool,
) -> Optional[tuple[float, float]]:
    if full_range or not steps:
        return None
    if auto_step:
        selected = steps[-1:]
    elif step_window is not None:
        selected = steps[-max(1, int(step_window)) :]
    else:
        return None
    start = min(span[1] for span in selected)
    end = max(span[1] + span[2] for span in selected)
    return start, end


def _slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    return slug or "trace"


def _effective_window_us(
    kernels: Sequence[KernelEvent],
    selected_span: Optional[tuple[float, float]],
    window_ms: Optional[float],
    full_range: bool,
) -> tuple[float, float]:
    """Return the effective measurement window in microseconds.

    Step selection and ``--window`` define a requested window; the effective
    window is intersected with actual event bounds. Events are clipped to this
    interval before activity/busy accounting, so a requested 0.1 us window
    cannot report a 17 us busy value.
    """
    if not kernels:
        return 0.0, 0.0
    event_start = min(event.ts_us for event in kernels)
    event_end = max(event.ts_us + event.dur_us for event in kernels)
    if selected_span is not None:
        base_start = max(selected_span[0], event_start)
        base_end = min(selected_span[1], event_end)
    else:
        base_start, base_end = event_start, event_end
    if window_ms is not None and not full_range:
        requested_end = event_end
        if selected_span is not None:
            requested_end = min(requested_end, selected_span[1])
        base_end = max(base_start, requested_end)
        base_start = max(base_start, base_end - float(window_ms) * 1000.0)
    return base_start, base_end


def _analyze_trace(
    path: Path,
    *,
    rank: Optional[int],
    unit: str,
    step_window: Optional[int],
    window_ms: Optional[float],
    full_range: bool,
    auto_step: bool,
    gap_ms: Optional[float],
    patterns: Sequence[tuple[str, re.Pattern[str]]],
    annotation_pattern: str,
    max_events: Optional[int] = None,
) -> dict[str, Any]:
    warnings: list[str] = []
    annotation_re = re.compile(annotation_pattern, re.IGNORECASE)
    raw_kernels: list[KernelEvent] = []
    runtime_waits: list[RuntimeWaitEvent] = []
    step_events: list[tuple[int, float, float]] = []
    annotation_event_count = 0
    for event in _iter_events(path, warnings=warnings, max_events=max_events):
        if not isinstance(event, dict):
            continue
        name = str(event.get("name") or "")
        ts = parse_number(event.get("ts"))
        dur = parse_number(event.get("dur"))
        if name and annotation_re.match(name):
            match = _STEP_RE.search(name)
            if match and ts is not None and dur is not None:
                step_events.append((int(match.group(1)), ts, dur))
            continue
        if _is_annotation_event(event):
            annotation_event_count += 1
            continue
        if ts is None or dur is None or dur < 0:
            continue
        if not _is_gpu_event(event):
            if name and _WAIT_NAME_RE.search(name):
                args = event.get("args") if isinstance(event.get("args"), dict) else {}
                runtime_waits.append(
                    RuntimeWaitEvent(
                        ts_us=ts,
                        dur_us=dur,
                        name=name,
                        stream=args.get("stream"),
                        device=args.get("device"),
                        category=str(event.get("cat") or ""),
                    )
                )
            continue
        args = event.get("args") if isinstance(event.get("args"), dict) else {}
        raw_kernels.append(
            KernelEvent(
                ts_us=ts,
                dur_us=dur,
                name=name or "?",
                stream=args.get("stream"),
                device=args.get("device"),
                external_id=args.get("External id", args.get("external_id")),
                correlation=args.get("correlation"),
                wait_provenance=_explicit_wait_provenance(args),
            )
        )

    steps = _step_spans(step_events)
    kernels = raw_kernels
    selected_span = _select_span(
        steps, step_window=step_window, auto_step=auto_step, full_range=full_range
    )
    selection_qualified = True
    if selected_span is not None:
        span_start, span_end = selected_span
        kernels = [
            event
            for event in kernels
            if event.ts_us < span_end and event.ts_us + event.dur_us > span_start
        ]
    elif (auto_step or step_window is not None) and not full_range and not steps:
        selection_qualified = False
        warnings.append(f"{path.name}: no ProfilerStep annotations; using full trace")

    requested_window_ms = (
        float(window_ms) if window_ms is not None and not full_range else None
    )
    effective_start_us, effective_end_us = _effective_window_us(
        kernels, selected_span, window_ms, full_range
    )
    clipped_kernels: list[tuple[KernelEvent, float, float]] = []
    for event in kernels:
        event_end = event.ts_us + event.dur_us
        left = max(event.ts_us, effective_start_us)
        right = min(event_end, effective_end_us)
        if right > left:
            clipped_kernels.append((event, left, right))
    clipped_event_count = sum(
        1
        for event, left, right in clipped_kernels
        if left > event.ts_us or right < event.ts_us + event.dur_us
    )
    kernels = [event for event, _left, _right in clipped_kernels]
    wait_index = _wait_index(runtime_waits)
    for event in kernels:
        event.wait_provenance = _resolve_kernel_wait(event, wait_index)

    trace_label = path.name
    if annotation_event_count:
        warnings.append(
            f"{path.name}: {annotation_event_count} annotation scope event(s) "
            "excluded from GPU kernel activity"
        )
    result: dict[str, Any] = {
        "trace": trace_label,
        "rank": rank,
        "warnings": warnings,
        "steps": [{"index": index, "ts_ms": ts / 1000.0, "dur_ms": dur / 1000.0} for index, ts, dur in steps],
        "gpu_event_count": len(clipped_kernels),
        "selection_qualified": selection_qualified,
        "annotation_event_count": annotation_event_count,
    }
    if not clipped_kernels:
        result["empty"] = True
        result["window"] = {
            "requested_ms": requested_window_ms,
            "effective_span_ms": max(0.0, (effective_end_us - effective_start_us)) / 1000.0,
            "start_ms": effective_start_us / 1000.0,
            "end_ms": effective_end_us / 1000.0,
            "clipped_event_count": 0,
        }
        return result

    cat_us: dict[str, float] = {}
    cat_calls: dict[str, int] = {}
    kernel_us: dict[str, float] = {}
    kernel_calls: dict[str, int] = {}
    kernel_cat: dict[str, str] = {}
    cat_kernel_us: dict[str, dict[str, float]] = {}
    cat_kernel_calls: dict[str, dict[str, int]] = {}
    intervals: list[tuple[float, float]] = []
    relative_intervals: list[tuple[float, float]] = []
    streams: set[str] = set()
    devices: set[str] = set()
    occurrences: list[dict[str, Any]] = []

    for event, left, right in clipped_kernels:
        event_end = event.ts_us + event.dur_us
        if event.ts_us >= effective_start_us and event_end <= effective_end_us:
            # Avoid catastrophic cancellation when trace timestamps are large:
            # an unclipped event's measured duration is its declared dur.
            clipped_us = event.dur_us
        else:
            clipped_us = right - left
        category = _categorize(event.name, patterns)
        cat_us[category] = cat_us.get(category, 0.0) + clipped_us
        cat_calls[category] = cat_calls.get(category, 0) + 1
        kernel_us[event.name] = kernel_us.get(event.name, 0.0) + clipped_us
        kernel_calls[event.name] = kernel_calls.get(event.name, 0) + 1
        kernel_cat[event.name] = category
        cat_bucket_us = cat_kernel_us.setdefault(category, {})
        cat_bucket_calls = cat_kernel_calls.setdefault(category, {})
        cat_bucket_us[event.name] = cat_bucket_us.get(event.name, 0.0) + clipped_us
        cat_bucket_calls[event.name] = cat_bucket_calls.get(event.name, 0) + 1
        start_ns = int(round(left * 1000.0))
        end_ns = int(round(right * 1000.0))
        if end_ns > start_ns:
            occurrences.append(
                {
                    "kind": "trace_occurrence",
                    "trace": trace_label,
                    "rank": rank,
                    "kernel": event.name,
                    "category": category,
                    "start_ns": start_ns,
                    "end_ns": end_ns,
                    "complete": bool(
                        event.ts_us >= effective_start_us
                        and event_end <= effective_end_us
                    ),
                    "stream": event.stream,
                    "device": event.device,
                    "wait_provenance": event.wait_provenance,
                }
            )
        intervals.append((left, right))
        relative_intervals.append(
            (left - effective_start_us, right - effective_start_us)
        )
        if event.stream is not None:
            streams.add(str(event.stream))
        if event.device is not None:
            devices.add(str(event.device))

    total_us = sum(cat_us.values())
    busy_us, _relative_merged = _merge_intervals(relative_intervals)
    _absolute_busy, merged = _merge_intervals(intervals)
    span_us = max(0.0, effective_end_us - effective_start_us)
    idle_us = max(0.0, span_us - busy_us)
    effective_span_ms = span_us / 1000.0
    window_gap_ms = (
        None
        if requested_window_ms is None
        else requested_window_ms - effective_span_ms
    )

    category_rows = []
    for category, us in sorted(cat_us.items(), key=lambda item: -item[1]):
        top = sorted(cat_kernel_us.get(category, {}).items(), key=lambda item: -item[1])
        category_rows.append(
            {
                "kind": "trace_category",
                "trace": trace_label,
                "rank": rank,
                "category": category,
                "gpu_time_ms": us / 1000.0,
                "share_pct": 100.0 * us / total_us if total_us else None,
                "calls": cat_calls[category],
                "top_kernels": [
                    {
                        "kernel": kernel_name,
                        "gpu_time_ms": kernel_time / 1000.0,
                        "calls": cat_kernel_calls[category][kernel_name],
                    }
                    for kernel_name, kernel_time in top
                ],
            }
        )
    kernel_rows = [
        {
            "kind": "trace_kernel",
            "trace": trace_label,
            "rank": rank,
            "kernel": name,
            "category": kernel_cat[name],
            "gpu_time_ms": us / 1000.0,
            "calls": kernel_calls[name],
        }
        for name, us in sorted(kernel_us.items(), key=lambda item: -item[1])
    ]
    gap_rows = []
    if gap_ms is not None:
        for (start0, end0), (start1, _end1) in zip(merged, merged[1:]):
            gap_us = start1 - end0
            if gap_us >= float(gap_ms) * 1000.0:
                gap_rows.append(
                    {
                        "kind": "trace_idle_gap",
                        "trace": trace_label,
                        "rank": rank,
                        "gap_ms": gap_us / 1000.0,
                        "at_ms": end0 / 1000.0,
                    }
                )
        gap_rows.sort(key=lambda row: -row["gap_ms"])

    summary = {
        "kind": "trace_summary",
        "trace": trace_label,
        "rank": rank,
        "gpu_event_count": len(clipped_kernels),
        "kernel_total_ms": total_us / 1000.0,
        "gpu_busy_ms": busy_us / 1000.0,
        "gpu_idle_ms": idle_us / 1000.0,
        "span_ms": effective_span_ms,
        "effective_span_ms": effective_span_ms,
        "window_start_ms": effective_start_us / 1000.0,
        "window_end_ms": effective_end_us / 1000.0,
        "window_start_ns": int(round(effective_start_us * 1000.0)),
        "window_end_ns": int(round(effective_end_us * 1000.0)),
        "requested_window_ms": requested_window_ms,
        "window_gap_ms": window_gap_ms,
        "clipped_event_count": clipped_event_count,
        "annotation_event_count": annotation_event_count,
        "runtime_wait_event_count": len(runtime_waits),
        "runtime_wait_total_us": sum(wait.dur_us for wait in runtime_waits),
        "runtime_wait_names": sorted({wait.name for wait in runtime_waits}),
        "selection_qualified": selection_qualified,
        "gpu_busy_pct": 100.0 * busy_us / span_us if span_us else None,
        "gpu_idle_pct": 100.0 * idle_us / span_us if span_us else None,
        "streams": sorted(streams),
        "devices": sorted(devices),
    }
    result.update(
        {
            "empty": False,
            "summary": summary,
            "window": {
                "requested_ms": requested_window_ms,
                "effective_span_ms": effective_span_ms,
                "start_ms": effective_start_us / 1000.0,
                "end_ms": effective_end_us / 1000.0,
                "clipped_event_count": clipped_event_count,
                "gap_ms": window_gap_ms,
            },
            "categories": category_rows,
            "kernels": kernel_rows,
            "idle_gaps": gap_rows,
            "occurrences": occurrences,
        }
    )
    return result


def _emit_trace_observations(
    result: ParseResult,
    trace_result: dict[str, Any],
    *,
    prefix: str,
    unit: str,
    qualified: bool,
    provenance: Sequence[Any],
) -> None:
    if trace_result.get("empty"):
        reason = ReasonCode.EMPTY_WINDOW
        result.observe(
            f"{prefix}.annotation_event_count",
            "count",
            trace_result.get("annotation_event_count"),
            qualified=False,
            provenance=provenance,
        )
        for key, metric_unit in (
            ("gpu_event_count", "count"),
            ("kernel_total", unit),
            ("gpu_busy", unit),
            ("gpu_idle", unit),
            ("gpu_busy_pct", "percent"),
            ("gpu_idle_pct", "percent"),
        ):
            result.observe(
                f"{prefix}.{key}",
                metric_unit,
                None,
                reason=reason,
                qualified=False,
                provenance=provenance,
            )
        return
    summary = trace_result["summary"]
    total = summary["kernel_total_ms"]
    busy = summary["gpu_busy_ms"]
    idle = summary["gpu_idle_ms"]
    result.observe(
        f"{prefix}.gpu_event_count",
        "count",
        summary["gpu_event_count"],
        qualified=qualified,
        provenance=provenance,
    )
    result.observe(
        f"{prefix}.kernel_total",
        unit,
        ms_to_unit(total, unit),
        qualified=qualified,
        provenance=provenance,
    )
    result.observe(
        f"{prefix}.gpu_busy",
        unit,
        ms_to_unit(busy, unit),
        qualified=qualified,
        provenance=provenance,
    )
    result.observe(
        f"{prefix}.gpu_idle",
        unit,
        ms_to_unit(idle, unit),
        qualified=qualified,
        provenance=provenance,
    )
    result.observe(
        f"{prefix}.gpu_busy_pct",
        "percent",
        summary["gpu_busy_pct"],
        qualified=qualified,
        provenance=provenance,
    )
    result.observe(
        f"{prefix}.gpu_idle_pct",
        "percent",
        summary["gpu_idle_pct"],
        qualified=qualified,
        provenance=provenance,
    )
    result.observe(
        f"{prefix}.window_effective",
        unit,
        ms_to_unit(summary.get("effective_span_ms"), unit),
        qualified=qualified,
        provenance=provenance,
    )
    if summary.get("requested_window_ms") is not None:
        result.observe(
            f"{prefix}.window_requested",
            unit,
            ms_to_unit(summary.get("requested_window_ms"), unit),
            qualified=qualified,
            provenance=provenance,
        )
        result.observe(
            f"{prefix}.window_gap",
            unit,
            ms_to_unit(summary.get("window_gap_ms"), unit),
            qualified=qualified,
            provenance=provenance,
        )
    result.observe(
        f"{prefix}.clipped_event_count",
        "count",
        summary.get("clipped_event_count"),
        qualified=qualified,
        provenance=provenance,
    )
    result.observe(
        f"{prefix}.annotation_event_count",
        "count",
        summary.get("annotation_event_count"),
        qualified=qualified,
        provenance=provenance,
    )
    for row in trace_result["categories"]:
        category = row["category"]
        result.observe(
            f"{prefix}.category.{category}.gpu_time",
            unit,
            ms_to_unit(row["gpu_time_ms"], unit),
            qualified=qualified,
            provenance=provenance,
        )
        result.observe(
            f"{prefix}.category.{category}.share_pct",
            "percent",
            row["share_pct"],
            qualified=qualified,
            provenance=provenance,
        )


# ---------------------------------------------------------------------------
# Structure-mapping bridge
# ---------------------------------------------------------------------------


def trace_files(
    path: Path, *, rank: Optional[int] = None, max_files: int = 20000
) -> tuple[list[Path], list[str]]:
    """Public trace-file discovery used by the structure-mapping bridge."""
    candidates, warnings, _any_trace = _candidate_files(
        Path(path), max_files=max_files, rank=rank
    )
    return candidates, warnings


def load_structure_events(
    path: Path,
    *,
    step_window: Optional[int] = None,
    window_ms: Optional[float] = None,
    full_range: bool = False,
    auto_step: bool = False,
    annotation_pattern: Optional[str] = None,
    max_events: Optional[int] = DEFAULT_MAX_TRACE_EVENTS,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Return raw GPU kernel events for structure mapping.

    Unlike :func:`parse`, this keeps every selected occurrence (timestamps,
    names, args) so the core mapper can attach each one to a declared node.
    Timing is carried only as the measured interval; it is never used to pick a
    node.
    """
    path = Path(path)
    warnings: list[str] = []
    annotation_re = re.compile(
        annotation_pattern or DEFAULT_ANNOTATION_PATTERN, re.IGNORECASE
    )
    kernels: list[dict[str, Any]] = []
    runtime_waits: list[RuntimeWaitEvent] = []
    step_events: list[tuple[int, float, float]] = []
    # Torch GPU kernel rows carry no tensor contract; the corresponding CPU op
    # rows do, and ``External id`` links the two. Collect those contracts so a
    # real trace can be attributed without inventing shapes.
    cpu_contracts: dict[str, list[tuple[float, dict[str, Any]]]] = {}
    try:
        for event in _iter_events(path, warnings=warnings, max_events=max_events):
            if not isinstance(event, dict):
                continue
            name = str(event.get("name") or "")
            ts = parse_number(event.get("ts"))
            dur = parse_number(event.get("dur"))
            if name and annotation_re.match(name):
                match = _STEP_RE.search(name)
                if match and ts is not None and dur is not None:
                    step_events.append((int(match.group(1)), ts, dur))
                continue
            if ts is None or dur is None or dur <= 0:
                continue
            args = event.get("args") if isinstance(event.get("args"), dict) else {}
            if not _is_gpu_event(event):
                if name and _WAIT_NAME_RE.search(name):
                    runtime_waits.append(
                        RuntimeWaitEvent(
                            ts_us=float(ts),
                            dur_us=float(dur),
                            name=name,
                            stream=args.get("stream"),
                            device=args.get("device"),
                            category=str(event.get("cat") or ""),
                        )
                    )
                external = args.get("External id", args.get("external_id"))
                if external is not None and any(
                    key in args for key in _CPU_TENSOR_ARG_KEYS
                ):
                    cpu_contracts.setdefault(str(external), []).append(
                        (float(ts), args)
                    )
                continue
            kernels.append(
                {
                    "index": len(kernels),
                    "name": name or "?",
                    "ts_us": ts,
                    "dur_us": dur,
                    "args": args,
                    "stream": args.get("stream"),
                    "device": args.get("device"),
                    "wait_provenance": _explicit_wait_provenance(args),
                }
            )
    except (OSError, ValueError, UnicodeError, EOFError, IjsonJSONError) as exc:
        warnings.append(
            f"{path.name}: malformed trace; structure events were not loaded: "
            f"{type(exc).__name__}: {exc}"
        )
        return [], warnings

    correlated = 0
    for event in kernels:
        args = event["args"]
        if any(key in args for key in _CPU_TENSOR_ARG_KEYS):
            continue
        external = args.get("External id", args.get("external_id"))
        records = cpu_contracts.get(str(external)) if external is not None else None
        if not records:
            continue
        nearest = min(records, key=lambda item: abs(item[0] - event["ts_us"]))
        merged = dict(args)
        for key in _CPU_TENSOR_ARG_KEYS:
            if key not in merged and key in nearest[1]:
                merged[key] = nearest[1][key]
        event["args"] = merged
        correlated += 1
    if correlated:
        warnings.append(
            f"{path.name}: correlated tensor contract from CPU ops for "
            f"{correlated} GPU event(s)"
        )

    steps = _step_spans(step_events)
    selected_span = _select_span(
        steps, step_window=step_window, auto_step=auto_step, full_range=full_range
    )
    if selected_span is not None:
        span_start, span_end = selected_span
        kernels = [
            event
            for event in kernels
            if event["ts_us"] < span_end
            and event["ts_us"] + event["dur_us"] > span_start
        ]
    elif (auto_step or step_window is not None) and not full_range and not steps:
        warnings.append(f"{path.name}: no ProfilerStep annotations; using full trace")

    event_objs = [
        KernelEvent(
            ts_us=float(event["ts_us"]),
            dur_us=float(event["dur_us"]),
            name=str(event["name"]),
            stream=event.get("stream"),
            device=event.get("device"),
        )
        for event in kernels
    ]
    effective_start_us, effective_end_us = _effective_window_us(
        event_objs, selected_span, window_ms, full_range
    )
    clipped: list[dict[str, Any]] = []
    for event, obj in zip(kernels, event_objs):
        event_end = obj.ts_us + obj.dur_us
        left = max(obj.ts_us, effective_start_us)
        right = min(event_end, effective_end_us)
        if right <= left:
            continue
        duration_us = (
            obj.dur_us
            if obj.ts_us >= effective_start_us and event_end <= effective_end_us
            else right - left
        )
        clipped.append({**event, "ts_us": left, "dur_us": duration_us})
    if window_ms is not None and not full_range:
        effective_ms = max(0.0, effective_end_us - effective_start_us) / 1000.0
        if abs(float(window_ms) - effective_ms) > 1e-9:
            warnings.append(
                f"{path.name}: requested window {window_ms} ms, effective event "
                f"span {effective_ms} ms"
            )
    wait_index = _wait_index(runtime_waits)
    for event in clipped:
        provenance = event.get("wait_provenance") or _preceding_wait_provenance(
            wait_index, event.get("stream"), float(event["ts_us"])
        )
        event["wait_provenance"] = provenance or {
            "status": "not_available",
            "source": "torch_trace",
            "reason": "no_explicit_trace_wait",
        }
    return clipped, warnings


# ---------------------------------------------------------------------------
# Source entry point
# ---------------------------------------------------------------------------


def _candidate_files(
    path: Path, *, max_files: int, rank: Optional[int]
) -> tuple[list[Path], list[str], bool]:
    if path.is_file():
        files = [path]
        warnings: list[str] = []
    else:
        files, warnings = walk_files(path, max_files=max_files)
    detected = [candidate for candidate in files if detect(candidate) is not None]
    if not detected:
        return [], warnings, False
    candidates: list[Path] = []
    for candidate in detected:
        inferred = _rank_from_name(candidate)
        if rank is not None and inferred is not None and inferred != rank:
            continue
        if rank is not None and inferred is None:
            warnings.append(
                f"{candidate.name}: rank not inferable from filename; kept because --rank was set"
            )
        candidates.append(candidate)
    return candidates, warnings, True


def parse(
    path: Path,
    *,
    root: Optional[Path] = None,
    unit: str = "ms",
    **options: Any,
) -> ParseResult:
    path = Path(path)
    root = Path(root) if root else path
    max_files = int(options.get("max_files", 20000) or 20000)
    rank = options.get("rank")
    rank = int(rank) if rank is not None else None
    step_window = options.get("step_window")
    step_window = int(step_window) if step_window is not None else None
    window_ms = options.get("window_ms")
    window_ms = float(window_ms) if window_ms is not None else None
    full_range = bool(options.get("full_range", False))
    auto_step = bool(options.get("auto_step", False))
    gap_ms = options.get("gap_ms", 5.0)
    gap_ms = float(gap_ms) if gap_ms is not None else None
    max_events = options.get("max_events", DEFAULT_MAX_TRACE_EVENTS)
    max_events = int(max_events) if max_events is not None else None
    annotation_pattern = str(
        options.get("annotation_pattern") or DEFAULT_ANNOTATION_PATTERN
    )
    result = ParseResult(source=NAME, root=root)
    patterns = compile_category_patterns(
        options.get("category_patterns"), warnings=result.warnings
    )
    candidates, warnings, any_trace = _candidate_files(
        path, max_files=max_files, rank=rank
    )
    for warning in warnings:
        result.warn(warning)
    if not candidates:
        if any_trace:
            result.warn(
                f"no torch profiler trace matched rank filter {rank!r} under {path}"
            )
            result.observe(
                "torch_trace.gpu_event_count",
                "count",
                None,
                reason=ReasonCode.EMPTY_WINDOW,
            )
            result.status = "partial"
        else:
            result.warn(f"no torch profiler trace found under {path}")
            result.observe(
                "torch_trace.gpu_event_count",
                "count",
                None,
                reason=ReasonCode.TOOL_UNAVAILABLE,
            )
            result.set_status(parsed_any=False, complete=False)
        return result

    traces: list[dict[str, Any]] = []
    failed_traces: list[str] = []
    for candidate in candidates:
        result.add_file(candidate, "chrome_trace")
        try:
            trace_result = _analyze_trace(
                candidate,
                rank=_rank_from_name(candidate),
                unit=unit,
                step_window=step_window,
                window_ms=window_ms,
                full_range=full_range,
                auto_step=auto_step,
                gap_ms=gap_ms,
                patterns=patterns,
                annotation_pattern=annotation_pattern,
                max_events=max_events,
            )
        except (
            OSError,
            ValueError,
            UnicodeError,
            EOFError,
            IjsonJSONError,
        ) as exc:
            failed_traces.append(candidate.name)
            result.warn(
                f"{candidate.name}: malformed trace parse failed: "
                f"{type(exc).__name__}: {exc}"
            )
            continue
        for warning in trace_result.get("warnings") or []:
            result.warn(warning)
        traces.append(trace_result)
        provenance = [local_provenance(candidate, root)]
        suffix = (
            f"rank{trace_result['rank']}"
            if trace_result.get("rank") is not None
            else _slug(candidate.stem)
        )
        _emit_trace_observations(
            result,
            trace_result,
            prefix=f"torch_trace.{suffix}",
            unit=unit,
            qualified=bool(trace_result.get("selection_qualified", True)),
            provenance=provenance,
        )
        if not trace_result.get("empty"):
            result.records.append(trace_result["summary"])
            result.records.extend(trace_result["categories"])
            result.records.extend(trace_result["kernels"])
            result.records.extend(trace_result["idle_gaps"])
            result.records.extend(trace_result.get("occurrences") or [])

    if not traces:
        if failed_traces:
            # A malformed artifact is a data error, not an empty measurement.
            result.observe(
                "torch_trace.gpu_event_count",
                "count",
                None,
                reason=ReasonCode.INSUFFICIENT_EVIDENCE,
            )
            result.set_status(parsed_any=False, complete=False)
            result.status = "error"
        else:
            result.observe(
                "torch_trace.gpu_event_count",
                "count",
                None,
                reason=ReasonCode.EMPTY_WINDOW,
            )
            result.set_status(parsed_any=False, complete=False)
            # Trace artifacts exist but none could be analyzed: partial, not
            # "tool unavailable", because the tool/file discovery succeeded.
            result.status = "partial"
        return result

    # Representative trace for stable source-level observation names.
    ranked = sorted(
        traces,
        key=lambda item: (
            item.get("rank") is None,
            item.get("rank") if item.get("rank") is not None else 0,
            item.get("trace", ""),
        ),
    )
    representative = ranked[0]
    representative_path = next(
        (candidate for candidate in candidates if candidate.name == representative["trace"]),
        candidates[0],
    )
    provenance = [local_provenance(representative_path, root)]
    if len(traces) > 1:
        result.warn(
            f"{len(traces)} traces parsed; source-level torch_trace observations use "
            f"representative {representative['trace']!r}"
        )
    _emit_trace_observations(
        result,
        representative,
        prefix="torch_trace",
        unit=unit,
        qualified=(
            len(traces) == 1
            and bool(representative.get("selection_qualified", True))
        ),
        provenance=provenance,
    )
    if any("trace truncated at max_events" in warning for warning in result.warnings):
        result.observe(
            "torch_trace.truncated",
            "count",
            None,
            reason=ReasonCode.INSUFFICIENT_EVIDENCE,
        )
    result.tables = {
        "traces": [
            {
                "trace": trace["trace"],
                "rank": trace.get("rank"),
                "empty": trace.get("empty"),
                "gpu_event_count": trace.get("gpu_event_count"),
                "steps": trace.get("steps"),
            }
            for trace in traces
        ],
        "category_patterns": [
            {"category": category, "pattern": pattern.pattern}
            for category, pattern in patterns
        ],
        "step_window": step_window,
        "window_ms": window_ms,
        "full_range": full_range,
        "auto_step": auto_step,
        "gap_ms": gap_ms,
    }
    any_kernels = any(not trace.get("empty") for trace in traces)
    result.set_status(
        parsed_any=any_kernels,
        complete=any_kernels and len(traces) == 1 and not result.warnings,
    )
    if not any_kernels:
        result.status = "partial"
    return result
