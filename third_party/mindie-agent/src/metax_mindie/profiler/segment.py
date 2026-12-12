"""Explicit rank discovery and step/time-window selection.

Source files (read-only port provenance):
  profiler/mindie_profiler/segment.py


Ported from ``mindie-agent-ref/profiler/mindie_profiler/segment.py``.  The
Ascend capture layouts (``ascend_pytorch_profiler*.db``, msprof CSV,
``ASCEND_PROFILER_OUTPUT``) and their parser imports were removed.  Discovery
is now driven by rank/device directory names plus caller-configurable source
suffixes, so a MACA adapter can feed any tool's output directory.

[Role]
  Discover rank directories and their candidate source files, parse
  caller-supplied step windows and plain time windows, and resolve explicit
  rank filters.

[Invariants]
  * No step is inferred from kernel order, timestamps, or a header.  A step
    exists only when the caller supplies ``STEP=START:END`` (or a steps file);
    an unlabelled window stays unlabelled.
  * Multiple source candidates in one rank directory are never resolved by
    newest mtime.  The caller must pass an explicit file/source mode, and
    ``discover_rank_sources`` lists every candidate it saw.
  * Units are explicit at the CLI/API boundary and converted once to integer
    nanoseconds.  Report values are milliseconds.
  * Duplicate/ambiguous rank ids are rejected rather than silently paired.

[Timeouts & Locks]
  Discovery is a bounded filesystem walk (no symlink following); no locks.

[Side-Effect Policy]
  Read-only directory listing.  No files are created or modified.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Sequence

from .events import ProfilerUsageError, Window, remote_guide_hint

_RANK_PATTERNS = (
    re.compile(r"(dp\d+_pp\d+_tp\d+_dcp\d+_ep\d+_rank\d+)", re.IGNORECASE),
    re.compile(r"(rank[_-]?\d+)", re.IGNORECASE),
    re.compile(r"(device[_-]?\d+)", re.IGNORECASE),
)
_CANONICAL_RANK_DIR_RE = re.compile(
    r"(?:dp\d+_pp\d+_tp\d+_dcp\d+_ep\d+_)?(?:rank|device)[_-]?\d+$",
    re.IGNORECASE,
)
_INDEX_RE = re.compile(r"(?:rank|device)[_-]?(\d+)", re.IGNORECASE)
_SAFE_RE = re.compile(r"[^A-Za-z0-9_]+")

# Source kinds are selected by suffix, not by a vendor filename.  A caller can
# pass another set when a new profiler format is integrated.
DEFAULT_SOURCE_SUFFIXES: tuple[str, ...] = (
    ".csv",
    ".csv.gz",
    ".json",
    ".json.gz",
)
_SOURCE_KIND_BY_SUFFIX = {
    ".csv": "csv",
    ".csv.gz": "csv",
    ".json": "json",
    ".json.gz": "json",
}
_SOURCE_MODES = {"auto", "csv", "json"}


@dataclass(frozen=True, slots=True)
class RankSource:
    """One rank directory and the explicit source file chosen for it."""

    rank_id: str
    rank_index: int | None
    rank_dir: str
    kind: str | None
    source_path: str | None = None
    candidates: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


def _source_kind(path: Path) -> str | None:
    name = path.name.lower()
    for suffix in sorted(_SOURCE_KIND_BY_SUFFIX, key=len, reverse=True):
        if name.endswith(suffix):
            return _SOURCE_KIND_BY_SUFFIX[suffix]
    return None


def _is_source_file(path: Path, suffixes: Sequence[str]) -> bool:
    name = path.name.lower()
    return any(name.endswith(suffix.lower()) for suffix in suffixes)


def _matching_rank_text(name: str) -> str | None:
    for pattern in _RANK_PATTERNS:
        match = pattern.search(name)
        if match:
            return match.group(1)
    return None


def _rank_text(
    rank_dir: Path,
    *,
    stop_at: Path | None = None,
) -> str | None:
    """Find the rank label in the bundle path, bounded within the caller root."""
    resolved_dir = rank_dir.resolve()
    resolved_at = stop_at.resolve() if stop_at is not None else None
    fallback: str | None = None
    for depth, base in enumerate((resolved_dir, *list(resolved_dir.parents)[:4])):
        matched = _matching_rank_text(base.name)
        if matched is not None:
            if _CANONICAL_RANK_DIR_RE.fullmatch(base.name):
                return matched
            if fallback is None:
                fallback = matched
        if resolved_at is not None and base == resolved_at:
            break
        if depth >= 4:
            break
    return fallback


def infer_rank_id(
    rank_dir: Path,
    ordinal: int = 0,
    *,
    stop_at: Path | None = None,
) -> str:
    text = _rank_text(rank_dir, stop_at=stop_at) or rank_dir.name
    for pattern in _RANK_PATTERNS:
        match = pattern.search(text)
        if match:
            value = match.group(1)
            simple = re.fullmatch(r"(?i)rank[_-]?(\d+)", value)
            if simple:
                return f"rank_{int(simple.group(1))}"
            simple = re.fullmatch(r"(?i)device[_-]?(\d+)", value)
            if simple:
                return f"device_{int(simple.group(1))}"
            return _SAFE_RE.sub("_", value).strip("_").lower()
    safe = _SAFE_RE.sub("_", text).strip("_").lower()
    return safe or f"rank_{ordinal}"


def infer_rank_index(
    rank_dir_text: str | Path,
    *,
    stop_at: Path | None = None,
) -> int | None:
    if isinstance(rank_dir_text, Path):
        text = _rank_text(rank_dir_text, stop_at=stop_at) or rank_dir_text.name
    else:
        text = rank_dir_text
    matches = _INDEX_RE.findall(text)
    return int(matches[-1]) if matches else None


def find_source_candidates(
    rank_dir: Path | str,
    *,
    suffixes: Sequence[str] = DEFAULT_SOURCE_SUFFIXES,
) -> list[Path]:
    """Return every source candidate in deterministic name order (never mtime)."""
    base_dir = Path(rank_dir)
    if not base_dir.is_dir():
        return []
    found = [
        candidate
        for candidate in base_dir.iterdir()
        if candidate.is_file() and _is_source_file(candidate, suffixes)
    ]
    return sorted(found, key=lambda item: item.name)


def _select_candidate(
    candidates: Sequence[Path],
    *,
    source: str,
) -> tuple[Path | None, tuple[str, ...]]:
    allowed = {
        "csv": {"csv"},
        "json": {"json"},
        "auto": {"csv", "json"},
    }[source]
    selected = [path for path in candidates if _source_kind(path) in allowed]
    if not selected:
        return None, ()
    if len(selected) > 1:
        names = ", ".join(item.name for item in selected)
        return None, (f"{len(selected)} source candidates ({names}); pass one explicitly",)
    return selected[0], ()


def _source_for_dir(
    rank_dir: Path,
    *,
    ordinal: int,
    source: str,
    explicit_file: Path | None = None,
    suffixes: Sequence[str],
    stop_at: Path | None,
) -> RankSource | None:
    candidates = find_source_candidates(rank_dir, suffixes=suffixes)
    if explicit_file is not None:
        kind = _source_kind(explicit_file) or "file"
        return RankSource(
            rank_id=infer_rank_id(rank_dir, ordinal, stop_at=stop_at),
            rank_index=infer_rank_index(rank_dir, stop_at=stop_at),
            rank_dir=str(rank_dir.resolve()),
            kind=kind,
            source_path=str(explicit_file.resolve()),
            candidates=tuple(str(item.resolve()) for item in candidates),
        )
    selected, notes = _select_candidate(candidates, source=source)
    if selected is None:
        if notes:
            raise ProfilerUsageError(
                f"rank {infer_rank_id(rank_dir, ordinal, stop_at=stop_at)!r}: {notes[0]}"
            )
        return None
    return RankSource(
        rank_id=infer_rank_id(rank_dir, ordinal, stop_at=stop_at),
        rank_index=infer_rank_index(rank_dir, stop_at=stop_at),
        rank_dir=str(rank_dir.resolve()),
        kind=_source_kind(selected),
        source_path=str(selected.resolve()),
        candidates=tuple(str(item.resolve()) for item in candidates),
        notes=notes,
    )


def _rank_dir_for_file(path: Path) -> Path:
    return path.parent


def discover_rank_sources(
    root: str | Path,
    *,
    source: str = "auto",
    max_dirs: int = 4096,
    suffixes: Sequence[str] = DEFAULT_SOURCE_SUFFIXES,
) -> list[RankSource]:
    """Discover rank sources under ``root``.

    Directories that directly contain a source file become rank roots; the
    walk does not descend into them.  A directory whose own name carries a
    rank/device label is also accepted when it contains sources.
    """
    if source not in _SOURCE_MODES:
        raise ProfilerUsageError(f"unknown source mode {source!r}; expected {sorted(_SOURCE_MODES)}")
    root_path = Path(root).expanduser()
    if not root_path.exists():
        raise ProfilerUsageError(remote_guide_hint(f"profiling root not found: {root_path}"))
    if root_path.is_file():
        rank_dir = _rank_dir_for_file(root_path)
        item = _source_for_dir(
            rank_dir,
            ordinal=0,
            source=source,
            explicit_file=root_path,
            suffixes=suffixes,
            stop_at=None,
        )
        if item is None:
            raise ProfilerUsageError(f"no usable {source} source at {root_path}")
        return [item]
    root_path = root_path.resolve()
    own_candidates = find_source_candidates(root_path, suffixes=suffixes)
    if own_candidates:
        item = _source_for_dir(
            root_path, ordinal=0, source=source, suffixes=suffixes, stop_at=root_path
        )
        if item is not None:
            return [item]

    discovered: list[Path] = []
    seen: set[Path] = set()
    walked = 0
    for current, dirnames, filenames in os.walk(root_path, followlinks=False):
        walked += 1
        if walked > max_dirs:
            raise ProfilerUsageError(
                f"rank discovery exceeded {max_dirs} directories under {root_path}"
            )
        current_path = Path(current)
        dirnames.sort()
        prefixed_files = [
            name for name in filenames if _is_source_file(Path(name), suffixes)
        ]
        if prefixed_files:
            if current_path not in seen:
                discovered.append(current_path)
                seen.add(current_path)
            dirnames[:] = []
    items = [
        item
        for ordinal, rank_dir in enumerate(sorted(discovered, key=str))
        if (
            item := _source_for_dir(
                rank_dir,
                ordinal=ordinal,
                source=source,
                suffixes=suffixes,
                stop_at=root_path,
            )
        )
        is not None
    ]
    if not items:
        raise ProfilerUsageError(
            f"no rank source ({', '.join(suffixes)}) found under {root_path} for source={source}"
        )
    ids: dict[str, str] = {}
    for item in items:
        if item.rank_id in ids and ids[item.rank_id] != item.rank_dir:
            raise ProfilerUsageError(
                f"duplicate rank id {item.rank_id!r}: {ids[item.rank_id]} and {item.rank_dir}; "
                "pass a rank directory or a unique root"
            )
        ids[item.rank_id] = item.rank_dir
    return items


def resolve_ranks(sources: Sequence[RankSource], selected: Iterable[str] | None) -> list[RankSource]:
    if selected is None:
        return list(sources)
    wanted = [str(value).strip() for value in selected if str(value).strip()]
    if not wanted:
        return list(sources)
    resolved: list[RankSource] = []
    for token in wanted:
        exact = [item for item in sources if item.rank_id == token]
        if exact:
            resolved.extend(exact)
            continue
        token_match = re.fullmatch(r"(?:rank|device)[_-]?(\d+)", token, flags=re.IGNORECASE)
        if token_match:
            token = token_match.group(1)
        index_matches = [
            item for item in sources if item.rank_index is not None and str(item.rank_index) == token
        ]
        if len(index_matches) == 1:
            resolved.append(index_matches[0])
            continue
        if len(index_matches) > 1:
            raise ProfilerUsageError(
                f"rank {token!r} is ambiguous; choose one of {[item.rank_id for item in index_matches]}"
            )
        raise ProfilerUsageError(
            f"rank {token!r} not found; available={[item.rank_id for item in sources]}"
        )
    unique: dict[str, RankSource] = {item.rank_id: item for item in resolved}
    return list(unique.values())


_UNIT_TO_NS = {
    "ns": Decimal(1),
    "us": Decimal(1_000),
    "ms": Decimal(1_000_000),
    "s": Decimal(1_000_000_000),
}


def _to_ns(value: object, unit: str) -> int:
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ProfilerUsageError(f"non-numeric time bound {value!r}") from exc
    key = str(unit).strip().lower()
    multiplier = _UNIT_TO_NS.get(key)
    if multiplier is None:
        raise ProfilerUsageError(
            f"unsupported time unit {unit!r}; use one of ns, us, ms, s"
        )
    return int((number * multiplier).to_integral_value())


def _pair(text: str, unit: str) -> tuple[int, int]:
    part = text.strip()
    if ":" not in part:
        raise ProfilerUsageError(f"window {text!r} must be START:END")
    left, right = part.split(":", 1)
    return _to_ns(left, unit), _to_ns(right, unit)


def parse_step_windows(specs: Iterable[str], *, unit: str = "us") -> list[Window]:
    windows: list[Window] = []
    seen_steps: set[int] = set()
    for spec in specs:
        text = str(spec).strip()
        if not text:
            continue
        if "=" not in text:
            raise ProfilerUsageError(
                f"step window {text!r} must be STEP=START:END (microseconds by default)"
            )
        step_text, range_text = text.split("=", 1)
        try:
            step = int(step_text)
        except ValueError as exc:
            raise ProfilerUsageError(f"step window {text!r} has a non-integer step") from exc
        if step in seen_steps:
            raise ProfilerUsageError(f"step {step} supplied more than once; merge the window explicitly")
        seen_steps.add(step)
        start_ns, end_ns = _pair(range_text, unit)
        windows.append(Window(start_ns=start_ns, end_ns=end_ns, step=step, label=f"step_{step}"))
    return windows


def parse_windows(specs: Iterable[str], *, unit: str = "us") -> list[Window]:
    windows: list[Window] = []
    for index, spec in enumerate(specs):
        text = str(spec).strip()
        if not text:
            continue
        start_ns, end_ns = _pair(text, unit)
        windows.append(Window(start_ns=start_ns, end_ns=end_ns, step=None, label=f"window_{index}"))
    return windows


def load_steps_file(path: str | Path, *, unit: str = "us") -> list[Window]:
    source = Path(path)
    try:
        doc: Any = json.loads(source.read_text(encoding="utf-8"), parse_float=Decimal)
    except FileNotFoundError as exc:
        raise ProfilerUsageError(f"steps file not found: {source}") from exc
    except json.JSONDecodeError as exc:
        raise ProfilerUsageError(f"{source.name}: invalid JSON: {exc}") from exc
    records = doc.get("steps") if isinstance(doc, dict) else doc
    if not isinstance(records, list) or not records:
        raise ProfilerUsageError(f"{source.name}: expected a non-empty 'steps' list")
    file_unit = str(doc.get("time_unit", unit)) if isinstance(doc, dict) else unit
    windows: list[Window] = []
    seen: set[int] = set()
    for record in records:
        if not isinstance(record, dict):
            raise ProfilerUsageError(f"{source.name}: every step must be an object")
        try:
            step = int(record["step"])
            if "start_us" in record or "end_us" in record:
                start = record["start_us"]
                end = record["end_us"]
                record_unit = "us"
            else:
                start = record["start"]
                end = record["end"]
                record_unit = file_unit
        except (KeyError, TypeError, ValueError) as exc:
            raise ProfilerUsageError(f"{source.name}: step needs step/start_us/end_us: {record!r}") from exc
        if step in seen:
            raise ProfilerUsageError(f"{source.name}: duplicate step {step}")
        seen.add(step)
        windows.append(
            Window(
                start_ns=_to_ns(start, record_unit),
                end_ns=_to_ns(end, record_unit),
                step=step,
                label=f"step_{step}",
            )
        )
    return windows


def validate_selection(windows: Sequence[Window], *, full_range: bool) -> None:
    if not windows and not full_range:
        raise ProfilerUsageError(
            "an explicit --step-window, --window, or --full-range is required; "
            "kernel detail rows carry no step id, so this tool will not infer one"
        )
    if windows and full_range:
        raise ProfilerUsageError("--full-range cannot be combined with explicit windows")


__all__ = [
    "DEFAULT_SOURCE_SUFFIXES",
    "RankSource",
    "discover_rank_sources",
    "find_source_candidates",
    "infer_rank_id",
    "infer_rank_index",
    "load_steps_file",
    "parse_step_windows",
    "parse_windows",
    "resolve_ranks",
    "validate_selection",
]
