"""msprobe (MindStudio Probe) dump parser.

vLLM-metax wires msprobe through ``--additional-config`` and writes::

    dump_path/step{N}/rank{ID}/dump.json
    dump_path/step{N}/rank{ID}/construct.json      # level L0 / mix
    dump_path/step{N}/rank{ID}/dump_tensor_data/   # task tensor

``dump.json`` carries ``task`` / ``level`` / ``data``; the per-tensor payload
schema differs across mindstudio-probe versions (``statistics.list`` was
renamed to ``tensor_list`` in some branches), so tensor records are recognized
by their stat keys (``max`` / ``min`` / ``mean`` / ``norm`` / ``shape`` /
``dtype``) rather than by a fixed container path. The parser reports counts
and per-op aggregates. It is precision evidence, not a timing source, and it
never turns an absent dump into zero.

Scope limitation: msprobe's reported precision evidence requires eager mode
(``--enforce-eager``). This parser does not generalise it to graph/compiled
mode; every parsed result carries that scope warning and a ``scope`` table so
a consumer cannot silently treat the dump as graph-mode evidence.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterator, Optional

from metax_mindie.contracts import ReasonCode, schema

from . import (
    DEFAULT_MAX_TEXT_BYTES,
    SOURCE_MSPROBE,
    Detection,
    ParseResult,
    display_path,
    local_provenance,
    missing_observation,
    parse_int,
    read_head,
    read_text_capped,
    walk_files,
)

NAME = SOURCE_MSPROBE

_STEP_DIR_RE = re.compile(r"^step[_-]?(\d+)$", re.IGNORECASE)
_RANK_DIR_RE = re.compile(r"^rank[_-]?(\d+)$", re.IGNORECASE)
_STAT_KEYS = {
    "max",
    "min",
    "mean",
    "norm",
    "l2 norm",
    "l2_norm",
    "l2norm",
    "abs max",
    "abs_max",
    "abs mean",
    "abs_mean",
}
_OVERFLOW_KEYS = {"overflow", "is_overflow", "has_overflow", "nan", "inf", "has_nan", "has_inf"}


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def detect(path: Path) -> Optional[Detection]:
    path = Path(path)
    if not path.is_file() or path.suffix.lower() != ".json":
        return None
    name = path.name.lower()
    head = read_head(path, 8192).lstrip()
    if schema.MODEL_STRUCTURE in head or schema.PROFILE_BINDINGS in head:
        return None
    if name == "dump.json" and head.startswith("{"):
        return Detection(NAME, path, "dump_json", "msprobe dump")
    if name == "construct.json" and head.startswith("{"):
        return Detection(NAME, path, "construct_json", "msprobe construct graph")
    if head.startswith("{") and '"dump_data_dir"' in head and '"task"' in head:
        return Detection(NAME, path, "dump_json", "msprobe dump")
    return None


# ---------------------------------------------------------------------------
# Layout / filters
# ---------------------------------------------------------------------------


def _infer_component(path: Path, pattern: re.Pattern[str]) -> Optional[int]:
    for parent in path.parents:
        match = pattern.match(parent.name)
        if match:
            return int(match.group(1))
    return None


def _job_filters(
    paths: list[Path],
    *,
    rank: Optional[int],
    step_window: Optional[int],
    auto_step: bool,
    full_range: bool,
    warnings: list[str],
) -> set[Optional[int]]:
    steps = sorted(
        {
            step
            for path in paths
            for step in [_infer_component(path, _STEP_DIR_RE)]
            if step is not None
        }
    )
    if not steps:
        if (auto_step or step_window is not None) and not full_range:
            warnings.append("no step{N} directories found; step filter ignored")
        return set()
    if full_range:
        return set(steps)
    if auto_step:
        return {steps[-1]}
    if step_window is not None:
        return set(steps[-max(1, int(step_window)) :])
    return set(steps)


# ---------------------------------------------------------------------------
# dump.json tensor stat extraction
# ---------------------------------------------------------------------------


def _normalized_keys(record: dict[str, Any]) -> dict[str, Any]:
    return {str(key).strip().lower().replace("  ", " "): value for key, value in record.items()}


def _is_stat_record(record: dict[str, Any]) -> bool:
    keys = set(_normalized_keys(record))
    return bool(keys & _STAT_KEYS)


def _iter_stat_records(value: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], dict[str, Any]]]:
    if isinstance(value, dict):
        if _is_stat_record(value):
            yield path, value
            return
        for key, child in value.items():
            yield from _iter_stat_records(child, path + (str(key),))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _iter_stat_records(child, path + (f"[{index}]",))


def _numeric_stats(record: dict[str, Any]) -> dict[str, Optional[float]]:
    normalized = _normalized_keys(record)
    stats: dict[str, Optional[float]] = {}
    for key, value in normalized.items():
        if key not in _STAT_KEYS:
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            stats[key] = float(value) if math.isfinite(float(value)) else None
        else:
            try:
                parsed = float(str(value))
            except (TypeError, ValueError):
                continue
            stats[key] = parsed if math.isfinite(parsed) else None
    return stats


def _record_overflow(record: dict[str, Any], stats: dict[str, Optional[float]]) -> bool:
    normalized = _normalized_keys(record)
    for key, value in normalized.items():
        if key in _OVERFLOW_KEYS:
            if isinstance(value, bool) and value:
                return True
            if isinstance(value, (int, float)) and value:
                return True
            if isinstance(value, str) and value.strip().lower() in {"1", "true", "yes", "nan", "inf"}:
                return True
    for key, value in normalized.items():
        if key in _STAT_KEYS:
            if isinstance(value, (int, float)) and not math.isfinite(float(value)):
                return True
            if isinstance(value, str) and value.strip().lower() in {
                "inf",
                "+inf",
                "-inf",
                "infinity",
                "nan",
            }:
                return True
    return False


def _record_dtype_shape(record: dict[str, Any]) -> tuple[Optional[str], Any]:
    normalized = _normalized_keys(record)
    dtype = normalized.get("dtype")
    shape = normalized.get("shape")
    return (None if dtype is None else str(dtype), shape)


def _parse_dump(
    path: Path,
    *,
    step: Optional[int],
    rank: Optional[int],
    root: Optional[Path],
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    truncated: Optional[list[str]] = None,
) -> dict[str, Any]:
    text, was_truncated = read_text_capped(path, max_bytes=max_text_bytes)
    if was_truncated and truncated is not None:
        truncated.append(str(path))
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("dump.json is not a JSON object")
    task = data.get("task")
    level = data.get("level")
    framework = data.get("framework")
    payload = data.get("data", data)
    stat_records = list(_iter_stat_records(payload))
    stat_keys: set[str] = set()
    dtype_counts: dict[str, int] = {}
    overflow_count = 0
    op_stats: dict[str, dict[str, Any]] = {}
    for record_path, record in stat_records:
        stats = _numeric_stats(record)
        stat_keys.update(stats)
        dtype, _shape = _record_dtype_shape(record)
        if dtype:
            dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
        if _record_overflow(record, stats):
            overflow_count += 1
        op = record_path[0] if record_path else (record.get("name") or "unknown")
        op = str(op)
        bucket = op_stats.setdefault(
            op, {"op": op, "tensor_stat_count": 0, "dtypes": set(), "stat_keys": set()}
        )
        bucket["tensor_stat_count"] += 1
        if dtype:
            bucket["dtypes"].add(dtype)
        bucket["stat_keys"].update(stats)
    tensor_data_dir = path.parent / "dump_tensor_data"
    tensor_data_files: Optional[int] = None
    tensor_data_bytes: Optional[int] = None
    if tensor_data_dir.is_dir():
        files = [child for child in tensor_data_dir.rglob("*") if child.is_file()]
        tensor_data_files = len(files)
        tensor_data_bytes = sum(child.stat().st_size for child in files)
    return {
        "kind": "msprobe_dump",
        "step": step,
        "rank": rank,
        "task": task,
        "level": level,
        "framework": framework,
        "tensor_stat_count": len(stat_records),
        "stat_keys": sorted(stat_keys),
        "dtype_counts": dtype_counts,
        "overflow_count": overflow_count,
        "tensor_data_files": tensor_data_files,
        "tensor_data_bytes": tensor_data_bytes,
        "ops": [
            {
                "op": bucket["op"],
                "tensor_stat_count": bucket["tensor_stat_count"],
                "dtypes": sorted(bucket["dtypes"]),
                "stat_keys": sorted(bucket["stat_keys"]),
            }
            for bucket in sorted(op_stats.values(), key=lambda item: item["op"])
        ],
        "file": display_path(path, root),
    }


def _parse_construct(
    path: Path,
    *,
    step: Optional[int],
    rank: Optional[int],
    root: Optional[Path],
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    truncated: Optional[list[str]] = None,
) -> dict[str, Any]:
    text, was_truncated = read_text_capped(path, max_bytes=max_text_bytes)
    if was_truncated and truncated is not None:
        truncated.append(str(path))
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("construct.json is not a JSON object")

    def count(value: Any) -> tuple[int, int]:
        if isinstance(value, dict):
            child_values = [
                child
                for child in value.values()
                if isinstance(child, (dict, list)) and child not in ({}, [])
            ]
            nodes = 1
            leaves = 0 if child_values else 1
            for child in child_values:
                child_nodes, child_leaves = count(child)
                nodes += child_nodes
                leaves += child_leaves
            return nodes, leaves
        if isinstance(value, list):
            nodes = 0
            leaves = 0
            for child in value:
                child_nodes, child_leaves = count(child)
                nodes += child_nodes
                leaves += child_leaves
            return nodes, leaves
        return 0, 0

    node_count, leaf_count = count(data)
    return {
        "kind": "msprobe_construct",
        "step": step,
        "rank": rank,
        "node_count": node_count,
        "leaf_count": leaf_count,
        "top_level_keys": sorted(str(key) for key in data.keys()),
        "file": display_path(path, root),
    }


# ---------------------------------------------------------------------------
# Source entry point
# ---------------------------------------------------------------------------


def _candidate_files(path: Path, *, max_files: int) -> tuple[list[Path], list[str]]:
    if path.is_file():
        files = [path]
        warnings: list[str] = []
    else:
        files, warnings = walk_files(path, max_files=max_files)
    candidates = [candidate for candidate in files if detect(candidate) is not None]
    return candidates, warnings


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
    auto_step = bool(options.get("auto_step", False))
    full_range = bool(options.get("full_range", False))
    max_text_bytes = int(
        options.get("max_text_bytes", DEFAULT_MAX_TEXT_BYTES) or DEFAULT_MAX_TEXT_BYTES
    )
    truncated: list[str] = []
    result = ParseResult(source=NAME, root=root)
    candidates, warnings = _candidate_files(path, max_files=max_files)
    for warning in warnings:
        result.warn(warning)
    if not candidates:
        result.warn(f"no msprobe dump found under {path}")
        result.observations.append(
            missing_observation("msprobe.dump_count", "count", ReasonCode.TOOL_UNAVAILABLE)
        )
        result.set_status(parsed_any=False, complete=False)
        return result

    dump_paths = [candidate for candidate in candidates if candidate.name.lower() == "dump.json"]
    construct_paths = [
        candidate for candidate in candidates if candidate.name.lower() == "construct.json"
    ]
    selected_steps = _job_filters(
        dump_paths or construct_paths,
        rank=rank,
        step_window=step_window,
        auto_step=auto_step,
        full_range=full_range,
        warnings=result.warnings,
    )

    dumps: list[dict[str, Any]] = []
    constructs: list[dict[str, Any]] = []
    used_files: list[Path] = []

    for candidate in dump_paths:
        step = _infer_component(candidate, _STEP_DIR_RE)
        inferred_rank = _infer_component(candidate, _RANK_DIR_RE)
        if selected_steps and step is not None and step not in selected_steps:
            continue
        if rank is not None and inferred_rank is not None and inferred_rank != rank:
            continue
        if rank is not None and inferred_rank is None:
            result.warn(f"{candidate.name}: rank not inferable from path; kept because --rank was set")
        try:
            dumps.append(
                _parse_dump(
                    candidate,
                    step=step,
                    rank=inferred_rank,
                    root=root,
                    max_text_bytes=max_text_bytes,
                    truncated=truncated,
                )
            )
        except (json.JSONDecodeError, ValueError, OSError) as exc:
            result.warn(f"{display_path(candidate, root)}: {exc}")
            continue
        result.add_file(candidate, "dump_json")
        used_files.append(candidate)

    for candidate in construct_paths:
        step = _infer_component(candidate, _STEP_DIR_RE)
        inferred_rank = _infer_component(candidate, _RANK_DIR_RE)
        if selected_steps and step is not None and step not in selected_steps:
            continue
        if rank is not None and inferred_rank is not None and inferred_rank != rank:
            continue
        try:
            constructs.append(
                _parse_construct(
                    candidate,
                    step=step,
                    rank=inferred_rank,
                    root=root,
                    max_text_bytes=max_text_bytes,
                    truncated=truncated,
                )
            )
        except (json.JSONDecodeError, ValueError, OSError) as exc:
            result.warn(f"{display_path(candidate, root)}: {exc}")
            continue
        result.add_file(candidate, "construct_json")
        used_files.append(candidate)

    result.records.extend(dumps)
    result.records.extend(constructs)
    provenance = [local_provenance(file, root) for file in used_files]
    scope = {
        "mode": "eager_required",
        "evidence": "precision",
        "graph_mode": "not_generalized",
        "limitation": (
            "msprobe requires eager mode (--enforce-eager); precision dumps "
            "do not generalise to graph/compiled mode"
        ),
    }
    if dumps or constructs:
        result.warn(scope["limitation"])
    if truncated:
        for path_name in truncated:
            result.warn(
                f"{path_name}: truncated at {max_text_bytes} bytes; only the decoded prefix is analyzed"
            )
        result.observe(
            "msprobe.truncated",
            "count",
            None,
            reason=ReasonCode.INSUFFICIENT_EVIDENCE,
            provenance=provenance,
        )
    if not dumps and not constructs:
        result.tables = {"scope": scope}
        result.warn(f"msprobe layout matched but no records were parsed under {path}")
        result.observe(
            "msprobe.dump_count",
            "count",
            None,
            reason=ReasonCode.EMPTY_WINDOW,
            provenance=provenance,
        )
        result.observe(
            "msprobe.construct_node_count",
            "count",
            None,
            reason=ReasonCode.EMPTY_WINDOW,
            provenance=provenance,
        )
        result.status = "partial"
        return result
    dump_count = len(dumps)
    stat_count = sum(dump["tensor_stat_count"] for dump in dumps)
    overflow_count = sum(dump["overflow_count"] for dump in dumps)
    overflow_task = any(
        str(dump.get("task") or "").lower() == "overflow_check" for dump in dumps
    )
    steps = sorted({dump["step"] for dump in dumps if dump.get("step") is not None})
    ranks = sorted({dump["rank"] for dump in dumps if dump.get("rank") is not None})
    result.observe(
        "msprobe.dump_count",
        "count",
        dump_count if dump_count else None,
        reason=None if dump_count else ReasonCode.OPTIONAL_TABLE_MISSING,
        provenance=provenance,
    )
    result.observe(
        "msprobe.step_count",
        "count",
        len(steps) if steps else None,
        reason=None if steps else ReasonCode.OPTIONAL_TABLE_MISSING,
        provenance=provenance,
    )
    result.observe(
        "msprobe.rank_count",
        "count",
        len(ranks) if ranks else None,
        reason=None if ranks else ReasonCode.OPTIONAL_TABLE_MISSING,
        provenance=provenance,
    )
    result.observe(
        "msprobe.tensor_stat_count",
        "count",
        stat_count if stat_count else None,
        reason=(
            None
            if stat_count
            else (ReasonCode.OPTIONAL_TABLE_MISSING if dump_count else ReasonCode.EMPTY_WINDOW)
        ),
        provenance=provenance,
    )
    if overflow_count:
        result.observe(
            "msprobe.overflow_count",
            "count",
            overflow_count,
            provenance=provenance,
        )
    elif overflow_task:
        result.observe(
            "msprobe.overflow_count",
            "count",
            None,
            reason=ReasonCode.OPTIONAL_TABLE_MISSING,
            provenance=provenance,
        )
    construct_nodes = sum(item["node_count"] for item in constructs)
    result.observe(
        "msprobe.construct_node_count",
        "count",
        construct_nodes if constructs else None,
        reason=None if constructs else ReasonCode.OPTIONAL_TABLE_MISSING,
        provenance=provenance,
    )
    result.tables = {
        "scope": scope,
        "dumps": dumps,
        "constructs": constructs,
        "steps": steps,
        "ranks": ranks,
        "selected_steps": sorted(step for step in selected_steps if step is not None),
    }
    result.set_status(
        parsed_any=bool(dumps) or bool(constructs),
        complete=bool(dumps) and stat_count > 0 and not result.warnings,
    )
    return result
