"""Analysis and comparison for MetaX MindIE profile artifacts.

This module turns parser records into an aggregate ``metax-profile-report/1``
document:

* benchmark rows grouped by ``variant`` (op/module + dtype/shape/parameters)
  or ``kernel`` (op/module only),
* trace category and kernel aggregates plus idle-gap evidence,
* mcoplib op-call / parameter summaries,
* profilerScope counter declarations and measured samples,
* msprobe step/rank/precision-dump summaries.

All measurements are ``measured`` observations in
:mod:`metax_mindie.contracts`; missing tables use an explicit reason code and
``None``. No pass/fail threshold is applied here. ``compare`` computes deltas
only and reports a configurable ``min_delta_pct`` opt-in marker.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Optional, Sequence

from metax_mindie import __version__ as package_version
from metax_mindie.contracts import (
    EnvFingerprint,
    KV_LENGTH_CONTRACTS,
    ProfileReport,
    ReasonCode,
    schema,
)

from .accounting import DEFAULT_EVENT_BLOCKS, account_window
from .compare import compare_profiles
from .events import ProfilerUsageError

from .sources import (
    DEFAULT_MAX_TEXT_BYTES,
    DEFAULT_MAX_TRACE_EVENTS,
    PARSER_BY_NAME,
    SOURCE_GPU_BENCHMARK,
    SOURCE_MCOPLIB_DUMP,
    SOURCE_MSPROBE,
    SOURCE_MXBENCH,
    SOURCE_PROFILER_SCOPE,
    SOURCE_TORCH_TRACE,
    ParseResult,
    canonical_json,
    detect_all,
    display_path,
    expand_source_filter,
    file_size,
    load_sha256_manifest,
    make_observation,
    missing_observation,
    ms_to_unit,
    normalize_unit,
    read_text_capped,
    sha256_file,
    stats,
    unavailable_result,
)

_TOP_DEFAULT = 20
_COMPARE_METRICS = ("gpu_time", "metric")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_profile_report(kind: str, document: dict[str, Any]) -> dict[str, Any]:
    """Validate the producer payload through the shared report envelope."""
    payload = dict(document)
    payload.pop("schema", None)
    payload.pop("kind", None)
    return ProfileReport.create(kind, **payload)


def _dedupe(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------


def _all_present(values: Sequence[Optional[float]]) -> bool:
    return bool(values) and all(value is not None for value in values)


def _benchmark_aggregate(
    reports: Sequence[ParseResult],
    *,
    group_by: str,
    top: Optional[int],
    unit: str,
) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    record_count = 0

    def group_for(source: str, key: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
        marker = canonical_json(key)
        group = groups.setdefault(
            marker,
            {
                "source": source,
                "key": key,
                "records": 0,
                "gpu_time_ms": [],
                "bw_gbps": [],
                "bw_util_pct": [],
                "metric_values": [],
                "metric_unit": record.get("metric_unit"),
                "failed_records": 0,
                "exit_codes": [],
            },
        )
        return group

    for report in reports:
        for record in report.records:
            kind = record.get("kind")
            if report.source == SOURCE_MXBENCH and kind == "benchmark":
                key: dict[str, Any] = {
                    "op": record.get("op"),
                    "device": record.get("device_name") or record.get("device"),
                    "dtype": record.get("dtype"),
                }
                if group_by == "variant":
                    key["shape"] = record.get("shape")
                    key["measurement"] = record.get("measurement")
                group = group_for(report.source, key, record)
                group["records"] += 1
                group["gpu_time_ms"].append(record.get("gpu_time_ms"))
                group["bw_gbps"].append(record.get("bw_gbps"))
                group["bw_util_pct"].append(record.get("bw_util_pct"))
                record_count += 1
            elif report.source == SOURCE_GPU_BENCHMARK and kind == "run":
                key = {"module": record.get("module")}
                if group_by == "variant":
                    case = record.get("case") or {}
                    key["parameters"] = case.get("parameters")
                    key["metric_unit"] = record.get("metric_unit")
                group = group_for(report.source, key, record)
                group["records"] += 1
                if record.get("succeeded") is not True:
                    # A failed run is not a valid measurement. Keep the row
                    # visible with its exit code, but exclude its metric.
                    group["failed_records"] += 1
                    exit_code = record.get("exit_code")
                    if exit_code is not None and exit_code not in group["exit_codes"]:
                        group["exit_codes"].append(exit_code)
                    group["metric_values"].append(None)
                else:
                    group["metric_values"].append(record.get("metric_value"))
                group["metric_unit"] = record.get("metric_unit") or group.get("metric_unit")
                record_count += 1

    rows: list[dict[str, Any]] = []
    for group in groups.values():
        converted_gpu = [ms_to_unit(value, unit) for value in group["gpu_time_ms"]]
        gpu_stats = stats(converted_gpu)
        metric_stats = stats(group["metric_values"])
        row: dict[str, Any] = {
            "source": group["source"],
            "key": group["key"],
            "records": group["records"],
            "qualified": (
                _all_present(group["gpu_time_ms"])
                and not group["failed_records"]
            )
            if group["gpu_time_ms"]
            else (
                _all_present(group["metric_values"])
                and not group["failed_records"]
            ),
            "gpu_time": gpu_stats,
            "gpu_time_unit": unit,
            "bandwidth_gbps": stats(group["bw_gbps"]),
            "bw_util_pct": stats(group["bw_util_pct"]),
        }
        if group["failed_records"]:
            row["failed_records"] = group["failed_records"]
            row["failure_exit_codes"] = sorted(group["exit_codes"])
            row["excluded_reason"] = "failed_runs"
        if row["qualified"] is False:
            row["qualification_reason"] = (
                "failed_runs_excluded"
                if group["failed_records"]
                else "metric_incomplete"
            )
        if group["metric_values"]:
            row["metric"] = metric_stats
            row["metric_unit"] = group.get("metric_unit")
        rows.append(row)

    def primary(row: dict[str, Any]) -> float:
        for key in _COMPARE_METRICS:
            value = row.get(key)
            if value and value.get("sum") is not None:
                return float(value["sum"])
        for key in ("bandwidth_gbps", "bw_util_pct"):
            value = row.get(key)
            if value and value.get("sum") is not None:
                return float(value["sum"])
        return 0.0

    rows.sort(key=lambda row: (primary(row), row["records"]), reverse=True)
    if top is not None and top > 0:
        rows = rows[:top]
    return {
        "group_by": group_by,
        "unit": unit,
        "record_count": record_count,
        "rows": rows,
    }


def _trace_aggregate(
    reports: Sequence[ParseResult],
    *,
    top: Optional[int],
    unit: str,
) -> dict[str, Any]:
    category_groups: dict[str, dict[str, Any]] = {}
    kernel_groups: dict[str, dict[str, Any]] = {}
    traces: set[str] = set()
    for report in reports:
        if report.source != SOURCE_TORCH_TRACE:
            continue
        for record in report.records:
            kind = record.get("kind")
            trace = record.get("trace")
            if trace:
                traces.add(str(trace))
            if kind == "trace_category":
                category = str(record.get("category"))
                bucket = category_groups.setdefault(
                    category,
                    {"category": category, "gpu_time_ms": 0.0, "calls": 0, "traces": set()},
                )
                bucket["gpu_time_ms"] += float(record.get("gpu_time_ms") or 0.0)
                bucket["calls"] += int(record.get("calls") or 0)
                if trace:
                    bucket["traces"].add(str(trace))
            elif kind == "trace_kernel":
                kernel = str(record.get("kernel"))
                bucket = kernel_groups.setdefault(
                    kernel,
                    {
                        "kernel": kernel,
                        "category": record.get("category"),
                        "gpu_time_ms": 0.0,
                        "calls": 0,
                        "traces": set(),
                    },
                )
                bucket["gpu_time_ms"] += float(record.get("gpu_time_ms") or 0.0)
                bucket["calls"] += int(record.get("calls") or 0)
                if trace:
                    bucket["traces"].add(str(trace))

    total_ms = sum(bucket["gpu_time_ms"] for bucket in category_groups.values())
    category_rows = []
    for bucket in sorted(
        category_groups.values(), key=lambda item: -item["gpu_time_ms"]
    ):
        category_rows.append(
            {
                "category": bucket["category"],
                "gpu_time": ms_to_unit(bucket["gpu_time_ms"], unit),
                "gpu_time_unit": unit,
                "share_pct": 100.0 * bucket["gpu_time_ms"] / total_ms if total_ms else None,
                "calls": bucket["calls"],
                "traces": len(bucket["traces"]),
                "qualified": len(bucket["traces"]) <= 1,
                "qualification_reason": (
                    None
                    if len(bucket["traces"]) <= 1
                    else "multi_trace_aggregate"
                ),
            }
        )
    kernel_rows = []
    for bucket in sorted(kernel_groups.values(), key=lambda item: -item["gpu_time_ms"]):
        kernel_rows.append(
            {
                "kernel": bucket["kernel"],
                "category": bucket["category"],
                "gpu_time": ms_to_unit(bucket["gpu_time_ms"], unit),
                "gpu_time_unit": unit,
                "calls": bucket["calls"],
                "traces": len(bucket["traces"]),
                "qualified": len(bucket["traces"]) <= 1,
                "qualification_reason": (
                    None
                    if len(bucket["traces"]) <= 1
                    else "multi_trace_aggregate"
                ),
            }
        )
    if top is not None and top > 0:
        kernel_rows = kernel_rows[:top]
    return {
        "trace_count": len(traces),
        "categories": category_rows,
        "kernels": kernel_rows,
    }


def _operator_aggregate(
    reports: Sequence[ParseResult], *, top: Optional[int]
) -> dict[str, Any]:
    functions: dict[str, dict[str, Any]] = {}
    for report in reports:
        if report.source != SOURCE_MCOPLIB_DUMP:
            continue
        for record in report.records:
            if record.get("kind") != "op_call":
                continue
            function = str(record.get("function"))
            bucket = functions.setdefault(
                function,
                {
                    "function": function,
                    "calls": 0,
                    "parameters": set(),
                    "tensor_parameters": set(),
                    "dtypes": set(),
                    "shapes": set(),
                    "total_bytes": 0,
                    "bytes_seen": False,
                    "bytes_complete": True,
                },
            )
            bucket["calls"] += 1
            for parameter in record.get("parameters") or []:
                if parameter.get("name"):
                    bucket["parameters"].add(parameter["name"])
                    if parameter.get("is_tensor"):
                        bucket["tensor_parameters"].add(parameter["name"])
                if parameter.get("dtype"):
                    bucket["dtypes"].add(parameter["dtype"])
                if parameter.get("shape"):
                    bucket["shapes"].add(parameter["shape"])
                if parameter.get("bytes") is not None:
                    bucket["total_bytes"] += int(parameter["bytes"])
                    bucket["bytes_seen"] = True
                else:
                    bucket["bytes_complete"] = False
    rows = []
    for bucket in functions.values():
        rows.append(
            {
                "function": bucket["function"],
                "calls": bucket["calls"],
                "parameter_count": len(bucket["parameters"]),
                "tensor_parameter_count": len(bucket["tensor_parameters"]),
                "dtypes": sorted(bucket["dtypes"]),
                "shapes": sorted(bucket["shapes"]),
                "total_bytes": bucket["total_bytes"] if bucket["bytes_seen"] else None,
                "bytes_complete": bucket["bytes_complete"],
            }
        )
    rows.sort(key=lambda row: (row["calls"], row["total_bytes"] or 0), reverse=True)
    if top is not None and top > 0:
        rows = rows[:top]
    return {"function_count": len(functions), "rows": rows}


def _counter_aggregate(reports: Sequence[ParseResult]) -> dict[str, Any]:
    samples: dict[tuple[str, str], list[float]] = {}
    contracts = 0
    kernel_filters: list[str] = []
    for report in reports:
        if report.source != SOURCE_PROFILER_SCOPE:
            continue
        for record in report.records:
            kind = record.get("kind")
            if kind == "counter_contract":
                contracts += 1
                names = (record.get("conditions") or {}).get("kernelnames") or []
                kernel_filters.extend(str(name) for name in names)
            elif kind == "counter_sample":
                key = (str(record.get("block")), str(record.get("counter")))
                try:
                    value = float(record.get("value"))
                except (TypeError, ValueError):
                    continue
                samples.setdefault(key, []).append(value)
    rows = []
    for (block, counter), values in sorted(samples.items()):
        summary = stats(values)
        if summary is None:
            continue
        rows.append(
            {
                "block": block,
                "counter": counter,
                "count": summary["count"],
                "sum": summary["sum"],
                "min": summary["min"],
                "max": summary["max"],
                "mean": summary["mean"],
            }
        )
    return {
        "contract_count": contracts,
        "kernel_filters": sorted(set(kernel_filters)),
        "samples": rows,
    }


def _msprobe_aggregate(reports: Sequence[ParseResult]) -> dict[str, Any]:
    dumps: list[dict[str, Any]] = []
    constructs: list[dict[str, Any]] = []
    for report in reports:
        if report.source != SOURCE_MSPROBE:
            continue
        for record in report.records:
            if record.get("kind") == "msprobe_dump":
                dumps.append(record)
            elif record.get("kind") == "msprobe_construct":
                constructs.append(record)
    tasks = sorted({str(dump.get("task")) for dump in dumps if dump.get("task")})
    levels = sorted({str(dump.get("level")) for dump in dumps if dump.get("level")})
    steps = sorted({dump.get("step") for dump in dumps if dump.get("step") is not None})
    ranks = sorted({dump.get("rank") for dump in dumps if dump.get("rank") is not None})
    return {
        "dump_count": len(dumps),
        "construct_count": len(constructs),
        "steps": steps,
        "ranks": ranks,
        "tasks": tasks,
        "levels": levels,
        "tensor_stat_count": sum(int(dump.get("tensor_stat_count") or 0) for dump in dumps),
        "overflow_count": sum(int(dump.get("overflow_count") or 0) for dump in dumps),
        "dumps": [
            {
                "step": dump.get("step"),
                "rank": dump.get("rank"),
                "task": dump.get("task"),
                "level": dump.get("level"),
                "tensor_stat_count": dump.get("tensor_stat_count"),
                "overflow_count": dump.get("overflow_count"),
                "tensor_data_files": dump.get("tensor_data_files"),
                "tensor_data_bytes": dump.get("tensor_data_bytes"),
                "file": dump.get("file"),
            }
            for dump in dumps
        ],
        "constructs": constructs,
    }


def _compile_rows(reports: Sequence[ParseResult]) -> list[dict[str, Any]]:
    rows = []
    for report in reports:
        if report.source != SOURCE_GPU_BENCHMARK:
            continue
        for record in report.records:
            if record.get("kind") != "compile":
                continue
            rows.append(
                {
                    "module": record.get("module"),
                    "duration_ms": record.get("duration_ms"),
                    "exit_code": record.get("exit_code"),
                    "succeeded": record.get("succeeded"),
                    "file": record.get("file"),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Case / environment / window / provenance blocks
# ---------------------------------------------------------------------------


def _load_input_document(value: Any, label: str, warnings: list[str]) -> Optional[dict[str, Any]]:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if hasattr(value, "to_dict") and callable(value.to_dict):
        converted = value.to_dict()
        return converted if isinstance(converted, dict) else None
    if isinstance(value, (str, Path)):
        path = Path(value)
        try:
            text, truncated = read_text_capped(path)
        except OSError as exc:
            warnings.append(f"{label} input {path} could not be read: {exc}")
            return None
        if truncated:
            warnings.append(
                f"{label} input {path} exceeds {DEFAULT_MAX_TEXT_BYTES} bytes; "
                "not parsed"
            )
            return None
        try:
            loaded = json.loads(text)
        except (OSError, ValueError) as exc:
            warnings.append(f"{label} input {path} could not be read: {exc}")
            return None
        return loaded if isinstance(loaded, dict) else None
    warnings.append(f"{label} input has unsupported type {type(value).__name__}")
    return None


def _parse_env_text(text: str) -> dict[str, Any]:
    """Extract static stack facts from an ``env.txt`` evidence dump.

    Recognized sections are ``mx-smi -L`` (first GPU model), ``MACA``
    (``Version:``) and the pip stack (torch/sglang/mcoplib/triton). Hostname,
    kernel, paths and free-memory fields are deliberately excluded.
    """
    values: dict[str, Any] = {}
    section = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        heading = re.match(r"^==\s*(.*?)\s*==$", line)
        if heading:
            section = heading.group(1).strip().lower()
            continue
        if "mx-smi -l" in section:
            gpu = re.match(r"GPU#\d+\s+(\S+)", line)
            if gpu and "sku" not in values:
                values["sku"] = gpu.group(1)
        elif section == "maca":
            version = re.match(r"Version:\s*(\S+)", line, re.IGNORECASE)
            if version:
                values["maca_version"] = version.group(1)
        elif "pip" in section:
            match = re.match(r"(torch|sglang|mcoplib|triton|vllm)\s+(\S+)", line)
            if not match:
                continue
            package, version = match.groups()
            if package == "torch":
                values["torch_version"] = version
                maca = re.search(r"\+metax([^+]+)", version)
                if maca:
                    values["torch_maca_version"] = maca.group(1)
            elif package == "sglang":
                values["sglang_version"] = version
                commit = re.search(r"(?:detached\.|\.g)([0-9a-f]{7,40})", version)
                if commit:
                    values["sglang_commit"] = commit.group(1)
            elif package == "mcoplib":
                values["mcoplib_version"] = version
            elif package == "triton":
                values["triton_version"] = version
            elif package == "vllm":
                values["vllm_version"] = version
    return values


def _discover_env_inputs(
    root: Path, case: Any, env: Any
) -> tuple[Any, Any, Optional[str]]:
    """Fill missing case/env inputs from conventional evidence files.

    Discovery is limited to the analysis root (or the file's parent):
    ``case.json``, ``env.json`` and the raw ``env.txt`` evidence dump. This
    keeps the report environment-bound when the capture bundle carries its
    environment evidence, without inventing facts for a bare trace.
    """
    base = root if root.is_dir() else root.parent
    case_value = case
    env_value = env
    env_source: Optional[str] = None
    if case_value is None:
        candidate = base / "case.json"
        if candidate.is_file():
            case_value = str(candidate)
    if env_value is None:
        candidate = base / "env.json"
        if candidate.is_file():
            env_value = str(candidate)
            env_source = str(candidate)
        else:
            candidate = base / "env.txt"
            if candidate.is_file():
                env_text, env_truncated = read_text_capped(candidate)
                parsed = _parse_env_text(env_text) if not env_truncated else {}
                if env_truncated:
                    warnings.append(
                        f"{candidate}: environment evidence truncated at "
                        f"{DEFAULT_MAX_TEXT_BYTES} bytes"
                    )
                if parsed:
                    env_value = {"values": parsed}
                    env_source = str(candidate)
    return case_value, env_value, env_source


def _case_values(case_doc: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(case_doc, dict):
        return {}
    machine = case_doc.get("machine") if isinstance(case_doc.get("machine"), dict) else {}
    runtime = case_doc.get("runtime") if isinstance(case_doc.get("runtime"), dict) else {}
    extra = runtime.get("extra") if isinstance(runtime.get("extra"), dict) else {}
    candidates = {
        "sku": machine.get("sku"),
        "xcore_arch": machine.get("xcore_arch"),
        "driver_version": machine.get("driver_version"),
        "maca_version": machine.get("maca_version"),
        "maca_inner_version": machine.get("maca_inner_version"),
        "maca_packages": machine.get("maca_packages"),
        "torch_version": runtime.get("torch_version"),
        "torch_maca_version": runtime.get("torch_maca_version"),
        "mcoplib_version": runtime.get("mcoplib_version"),
        "vllm_commit": runtime.get("vllm_commit"),
        "sglang_commit": runtime.get("sglang_commit"),
        "triton_version": runtime.get("triton_version"),
        "custom_op_libs": runtime.get("custom_op_libs"),
        "timing_protocol_id": runtime.get("timing_protocol_id"),
        "cache_partition": extra.get("cache_partition")
        if extra
        else runtime.get("cache_partition"),
    }
    return {key: value for key, value in candidates.items() if value is not None}


def _env_values(env_doc: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(env_doc, dict):
        return {}
    if isinstance(env_doc.get("values"), dict):
        return {
            str(key): value
            for key, value in env_doc["values"].items()
            if value is not None
        }
    return {
        str(key): value
        for key, value in env_doc.items()
        if key not in {"schema", "schema_version", "static_keys", "bucket_key"}
        and value is not None
    }


def _build_env_block(
    case_doc: Optional[dict[str, Any]],
    env_doc: Optional[dict[str, Any]],
    warnings: list[str],
) -> tuple[Optional[dict[str, Any]], dict[str, Any]]:
    values: dict[str, Any] = _case_values(case_doc)
    values.update(_env_values(env_doc))
    static_keys: Optional[tuple[str, ...]] = None
    if isinstance(env_doc, dict) and isinstance(env_doc.get("static_keys"), list):
        static_keys = tuple(str(item) for item in env_doc["static_keys"])
    if not values:
        return None, {}
    values.setdefault("profiler_version", package_version)
    fingerprint = (
        EnvFingerprint(values, static_keys=static_keys)
        if static_keys
        else EnvFingerprint(values)
    )
    block = fingerprint.to_dict()
    projected = block.get("values") or {}
    present = sum(1 for value in projected.values() if value is not None)
    block["fields_present"] = present
    block["fields_total"] = len(projected)
    block["complete"] = present == len(projected) and present > 0
    non_profiler_present = any(
        value is not None for key, value in projected.items() if key != "profiler_version"
    )
    if present == 0 or not non_profiler_present:
        return None, values
    if not block["complete"]:
        warnings.append(
            "environment fingerprint is partial; "
            f"{present}/{len(projected)} static fields are known"
        )
    return block, values


def _revision_block(
    explicit_revision: Optional[str],
    case_doc: Optional[dict[str, Any]],
    env_values: dict[str, Any],
) -> Optional[dict[str, Any]]:
    revision = explicit_revision
    if revision is None and isinstance(case_doc, dict):
        revision = case_doc.get("revision") or case_doc.get("repository_revision")
        runtime = case_doc.get("runtime") if isinstance(case_doc.get("runtime"), dict) else {}
        if revision is None:
            revision = runtime.get("revision")
        if revision is None and isinstance(runtime.get("extra"), dict):
            revision = runtime["extra"].get("revision")
    commits = {
        key: env_values.get(key)
        for key in ("vllm_commit", "sglang_commit")
        if env_values.get(key)
    }
    if revision is None and not commits:
        return None
    return {
        "repository": "local-input",
        "revision": None if revision is None else str(revision),
        "commits": commits,
    }


def _window_block(
    reports: Sequence[ParseResult],
    *,
    rank: Optional[int],
    step_window: Optional[int],
    window_ms: Optional[float],
    full_range: bool,
    auto_step: bool,
) -> dict[str, Any]:
    sources: list[dict[str, Any]] = []
    for report in reports:
        if report.source == SOURCE_TORCH_TRACE:
            summaries = {
                record.get("trace"): record
                for record in report.records
                if record.get("kind") == "trace_summary" and record.get("trace")
            }
            traces = []
            for row in report.tables.get("traces") or []:
                summary = summaries.get(row.get("trace")) or {}
                traces.append(
                    {
                        **row,
                        "span_ms": summary.get("span_ms"),
                        "gpu_busy_ms": summary.get("gpu_busy_ms"),
                    }
                )
            sources.append({"source": report.source, "traces": traces})
        elif report.source == SOURCE_MSPROBE:
            sources.append(
                {
                    "source": report.source,
                    "steps": report.tables.get("steps") or [],
                    "ranks": report.tables.get("ranks") or [],
                    "selected_steps": report.tables.get("selected_steps") or [],
                }
            )
    if full_range:
        mode = "full_range"
    elif auto_step:
        mode = "auto_step"
    elif step_window is not None:
        mode = f"last_{int(step_window)}_steps"
    else:
        mode = "all"
    if window_ms is not None:
        mode = f"{mode}+last_{window_ms}_ms"
    return {
        "mode": mode,
        "rank": rank,
        "step_window": step_window,
        "window_ms": window_ms,
        "full_range": full_range,
        "auto_step": auto_step,
        "sources": sources,
    }


def _provenance_block(
    root: Path,
    reports: Sequence[ParseResult],
    *,
    revision: Optional[str],
    warnings: list[str],
) -> dict[str, Any]:
    base = root if root.is_dir() else root.parent
    manifest_path = base / "MANIFEST.sha256"
    manifest_entries: dict[str, str] = {}
    manifest_basenames: dict[str, str] = {}
    duplicate_basenames: set[str] = set()
    manifest_info: Optional[dict[str, Any]] = None
    if manifest_path.is_file():
        manifest_entries, manifest_warnings = load_sha256_manifest(manifest_path)
        warnings.extend(manifest_warnings)
        for relative, digest in manifest_entries.items():
            name = Path(relative).name
            if name in manifest_basenames and manifest_basenames[name] != digest:
                duplicate_basenames.add(name)
            else:
                manifest_basenames[name] = digest
        manifest_info = {
            "path": display_path(manifest_path, root),
            "entries": len(manifest_entries),
            "verified": 0,
            "mismatched": 0,
        }
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for report in reports:
        for file in report.files:
            relative = display_path(file, root)
            marker = (report.source, relative)
            if marker in seen:
                continue
            seen.add(marker)
            digest = sha256_file(file)
            expected = manifest_entries.get(relative)
            if expected is None:
                basename = Path(relative).name
                if basename not in duplicate_basenames:
                    expected = manifest_basenames.get(basename)
            verified = (
                None if expected is None or digest is None else expected == digest
            )
            if manifest_info is not None and verified is True:
                manifest_info["verified"] += 1
            if verified is False:
                manifest_info["mismatched"] += 1
                warnings.append(
                    f"{relative}: sha256 {digest} does not match manifest {expected}"
                )
            rows.append(
                {
                    "source": report.source,
                    "path": relative,
                    "size_bytes": file_size(file),
                    "sha256": digest,
                    "manifest_sha256": expected,
                    "verified": verified,
                }
            )
    return {
        "repository": "local-input",
        "revision": revision,
        "manifest": manifest_info,
        "files": rows,
    }


# ---------------------------------------------------------------------------
# Structure mapping bridge
# ---------------------------------------------------------------------------

_BINDINGS_SCHEMA = schema.PROFILE_BINDINGS

_INPUT_SHAPE_KEYS = (
    "input_shapes",
    "Input Shapes",
    "input_shape",
    "Input Dims",
    "input_dims",
)
_OUTPUT_SHAPE_KEYS = (
    "output_shapes",
    "Output Shapes",
    "output_shape",
    "Output Dims",
    "output_dims",
)
_INPUT_DTYPE_KEYS = (
    "input_dtypes",
    "Input type",
    "input_type",
    "Input dtype",
    "input_dtype",
    "dtype",
)
_OUTPUT_DTYPE_KEYS = (
    "output_dtypes",
    "Output type",
    "output_type",
    "Output dtype",
    "output_dtype",
)
_INPUT_FORMAT_KEYS = (
    "input_formats",
    "Input format",
    "input_format",
    "Input Strides",
    "layout",
)
_OUTPUT_FORMAT_KEYS = (
    "output_formats",
    "Output format",
    "output_format",
    "output_layout",
)


def _read_json_schema(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    try:
        text, truncated = read_text_capped(Path(path))
    except OSError:
        return None
    if truncated:
        return None
    try:
        data = json.loads(text)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    schema_name = data.get("schema", data.get("schema_version"))
    return str(schema_name) if schema_name is not None else None


def _resolve_structure_inputs(
    structure_path: Optional[str],
    sim_case: Optional[str],
    bindings: Optional[str],
) -> tuple[Optional[Any], Optional[str], list[str]]:
    """Route ``--structure-path`` / ``--sim-case`` / ``--bindings`` inputs.

    ``--bindings`` is accepted as either a ``metax-model-structure/1`` document
    (the coordinator's single-node example) or as explicit
    ``metax-profile-bindings/1`` occurrence evidence. The declared schema is
    what decides; a path is never guessed to be one or the other.
    """
    warnings: list[str] = []
    structure = structure_path
    sim_schema = _read_json_schema(sim_case)
    bindings_schema = _read_json_schema(bindings)

    if structure is None and sim_case and sim_schema == schema.MODEL_STRUCTURE:
        structure = sim_case
    if structure is None and sim_case and sim_schema == schema.SIM_CASE:
        try:
            from metax_mindie.sim.structure import structure_from_case_file

            structure = structure_from_case_file(sim_case)
        except (OSError, ValueError, TypeError) as exc:
            warnings.append(
                f"sim case {sim_case!r} could not be converted to a structure: {exc}"
            )
    if structure is None and bindings and bindings_schema == schema.MODEL_STRUCTURE:
        structure = bindings
    explicit_bindings = (
        bindings
        if bindings
        and bindings != structure
        and bindings_schema == _BINDINGS_SCHEMA
        else None
    )
    if structure is None and sim_case and sim_schema not in (None, _BINDINGS_SCHEMA):
        structure = sim_case
    if structure is None and bindings and bindings_schema not in (None, _BINDINGS_SCHEMA):
        structure = bindings
    if bindings and bindings != structure and explicit_bindings is None:
        if bindings_schema is not None and bindings_schema not in (
            schema.MODEL_STRUCTURE,
            _BINDINGS_SCHEMA,
        ):
            warnings.append(
                f"bindings path {bindings!r} has schema {bindings_schema!r}; "
                "expected metax-model-structure/1 or metax-profile-bindings/1"
            )
    return structure, explicit_bindings, warnings


def _trace_arg(args: dict[str, Any], names: Sequence[str]) -> Any:
    for name in names:
        if name in args:
            return args[name]
    wanted = {name.lower() for name in names}
    for key, value in args.items():
        if str(key).lower() in wanted:
            return value
    return None


def _contract_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return value
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _tensor_count(value: Any) -> int:
    """Infer how many tensors a compact contract spelling describes."""
    if value is None:
        return 0
    if isinstance(value, (list, tuple)):
        if not value:
            return 0
        if all(isinstance(item, (list, tuple)) for item in value):
            return len(value)
        return 1
    text = str(value).strip()
    if not text:
        return 0
    bracketed = re.findall(r"\[[^\[\]]*\]", text)
    if bracketed:
        return len(bracketed)
    if ";" in text:
        return len([part for part in text.split(";") if part.strip()])
    return 1


def _token_tensor_count(value: Any) -> int:
    """Count tensors in a dtype/format list where commas separate tensors."""
    if value is None:
        return 0
    if isinstance(value, (list, tuple)):
        return len(value)
    text = str(value).strip()
    if not text:
        return 0
    if ";" in text:
        return len([part for part in text.split(";") if part.strip()])
    return len([part for part in text.split(",") if part.strip()])


def _contract_triplet(
    args: dict[str, Any],
    shape_keys: Sequence[str],
    dtype_keys: Sequence[str],
    format_keys: Sequence[str],
) -> tuple[Any, Any, Any]:
    """Build a declared-comparable (shapes, dtypes, formats) triple.

    The core mapper compares signatures positionally. When a trace does not
    declare formats (or dtypes), the missing slots are explicit ``None`` per
    tensor rather than dropped: dropping them changes the arity and would turn
    a candidate match into a false mismatch.
    """
    shapes = _trace_arg(args, shape_keys)
    dtypes = _trace_arg(args, dtype_keys)
    formats = _trace_arg(args, format_keys)
    count = (
        _tensor_count(shapes)
        or _token_tensor_count(dtypes)
        or _token_tensor_count(formats)
    )

    def normalize(value: Any) -> Any:
        if value is None:
            return [None] * count if count else ""
        return _contract_value(value)

    return normalize(shapes), normalize(dtypes), normalize(formats)


def _build_structure_analysis(
    root: Path,
    *,
    structure_path: Optional[str],
    sim_case: Optional[str],
    bindings: Optional[str],
    rank: Optional[int],
    step_window: Optional[int],
    window_ms: Optional[float],
    full_range: bool,
    auto_step: bool,
    max_files: int,
    max_events: Optional[int],
) -> tuple[Optional[dict[str, Any]], list[Any], list[str]]:
    """Map parsed trace occurrences onto a declared structure via the core."""
    structure_input, explicit_bindings, warnings = _resolve_structure_inputs(
        structure_path, sim_case, bindings
    )
    if structure_input is None:
        warnings.append(
            "structure mapping requested but no metax-model-structure/1 document "
            "was provided (use --structure-path, --sim-case or --bindings)"
        )
        return (
            None,
            [
                missing_observation(
                    "profile.structure", "count", ReasonCode.OPTIONAL_TABLE_MISSING
                )
            ],
            warnings,
        )

    try:
        from . import events as core_events
        from .sources import torch_trace as trace_source
        from .structure_mapping import map_structure
        from .wait_provenance import valid_events
    except ImportError as exc:  # pragma: no cover - import failure is environmental
        warnings.append(f"structure mapping support unavailable: {exc}")
        return (
            None,
            [
                missing_observation(
                    "profile.structure", "count", ReasonCode.TOOL_UNAVAILABLE
                )
            ],
            warnings,
        )

    candidates, trace_warnings = trace_source.trace_files(
        root, rank=rank, max_files=max_files
    )
    warnings.extend(trace_warnings)
    observations: list[Any] = []
    for candidate in candidates:
        raw_events, load_warnings = trace_source.load_structure_events(
            candidate,
            step_window=step_window,
            window_ms=window_ms,
            full_range=full_range,
            auto_step=auto_step,
            max_events=max_events,
        )
        warnings.extend(load_warnings)
        if not raw_events:
            continue
        rank_value = trace_source.rank_from_name(candidate)
        rank_id = f"rank{rank_value}" if rank_value is not None else "rank_unknown"
        core_event_list = []
        for raw in raw_events:
            args = raw.get("args") if isinstance(raw.get("args"), dict) else {}
            start_ns = int(round(float(raw["ts_us"]) * 1000.0))
            end_ns = int(round((float(raw["ts_us"]) + float(raw["dur_us"])) * 1000.0))
            if end_ns <= start_ns:
                continue
            input_shapes, input_dtypes, input_formats = _contract_triplet(
                args, _INPUT_SHAPE_KEYS, _INPUT_DTYPE_KEYS, _INPUT_FORMAT_KEYS
            )
            output_shapes, output_dtypes, output_formats = _contract_triplet(
                args, _OUTPUT_SHAPE_KEYS, _OUTPUT_DTYPE_KEYS, _OUTPUT_FORMAT_KEYS
            )
            core_event_list.append(
                core_events.Event(
                    rank_id=rank_id,
                    rank_index=rank_value,
                    name=str(raw["name"]),
                    op_type=str(
                        _trace_arg(args, ("op_type", "operator")) or raw["name"]
                    ),
                    task_type="task",
                    core="unknown",
                    stream_id="" if raw.get("stream") is None else str(raw["stream"]),
                    task_id=str(raw["index"]),
                    device_id="" if raw.get("device") is None else str(raw["device"]),
                    start_ns=start_ns,
                    end_ns=end_ns,
                    source_kind="torch_trace",
                    table="traceEvents",
                    input_shapes=input_shapes,
                    input_dtypes=input_dtypes,
                    input_formats=input_formats,
                    output_shapes=output_shapes,
                    output_dtypes=output_dtypes,
                    output_formats=output_formats,
                    locator={
                        "trace": candidate.name,
                        "path": str(candidate),
                        "event_index": raw["index"],
                    },
                    wait_provenance=dict(raw.get("wait_provenance") or {}),
                )
            )
        if not core_event_list:
            continue
        start_ns = min(event.start_ns for event in core_event_list)
        end_ns = max(event.end_ns for event in core_event_list)
        if end_ns <= start_ns:
            continue
        size = file_size(candidate)
        digest = sha256_file(candidate)
        notes = list(load_warnings)
        if size is None:
            notes.append("source size unavailable")
        source_ref = core_events.SourceRef(
            rank_id=rank_id,
            rank_index=rank_value,
            kind="torch_trace",
            path=str(candidate),
            basename=candidate.name,
            sha256=digest,
            size_bytes=size if size is not None else 0,
            schema_version="chrome-trace/1",
            schema_variant="kernel",
            notes=tuple(notes),
        )
        window = core_events.Window(
            start_ns=start_ns,
            end_ns=end_ns,
            step=None,
            label=candidate.name,
            source="torch_trace",
        )
        stats = core_events.QueryStats(
            rank_id=rank_id,
            window_label=candidate.name,
            rows_read=len(raw_events),
            rows_selected=len(core_event_list),
        )
        observation = core_events.Observation(
            rank_id=rank_id,
            rank_index=rank_value,
            window=window,
            accounting=None,
            events=core_event_list,
            source=source_ref,
            stats=stats,
        )
        observation_id = observation.identity()["observation_id"]
        for event in core_event_list:
            event.source_sha256 = digest
            event.observation_id = observation_id
            event.step = window.step
            event.window_label = window.label
            event.window_start_ns = window.start_ns
            event.window_end_ns = window.end_ns
        # Wait-anchor consumers require exact event identity. Validate the
        # mapped event set once here so a malformed interval is visible rather
        # than silently attached later.
        valid, limitations = valid_events(core_event_list)
        if limitations:
            warnings.append(
                f"{candidate.name}: {len(limitations)} event(s) are not valid "
                f"wait-anchor evidence: {', '.join(limitations[:3])}"
            )
        observations.append(observation)

    if not observations:
        warnings.append(
            f"structure mapping found no torch profiler kernel events under {root}"
        )
        return (
            None,
            [
                missing_observation(
                    "profile.structure", "count", ReasonCode.EMPTY_WINDOW
                )
            ],
            warnings,
        )

    try:
        mapping = map_structure(
            observations,
            structure_input,
            bindings=explicit_bindings,
        )
    except (ProfilerUsageError, OSError, UnicodeError, ValueError, TypeError) as exc:
        # Expected data-boundary failures become an explicit gap.  Programming
        # errors are not downgraded to "insufficient evidence".
        warnings.append(f"structure mapping failed: {type(exc).__name__}: {exc}")
        return (
            None,
            [
                missing_observation(
                    "profile.structure", "count", ReasonCode.INSUFFICIENT_EVIDENCE
                )
            ],
            warnings,
        )

    event_count = int(mapping.get("event_window_count") or 0)
    status_counts = mapping.get("status_counts") or {}
    bound_count = int(status_counts.get("bound", 0))
    candidate_count = int(status_counts.get("candidate", 0))
    ambiguous_count = int(status_counts.get("ambiguous", 0))
    # Only bound + candidate rows are attached to a declared node. Ambiguous
    # rows are unmatched_observed and must not inflate attribution.
    attributed_count = bound_count + candidate_count
    if event_count:
        if bound_count == event_count:
            mapping["status"] = "mapped"
        elif attributed_count:
            mapping["status"] = "partial"
        else:
            mapping["status"] = "unresolved"
        mapping["status_basis"] = "bound+candidate; ambiguous_excluded"
    empty_reason = None if event_count else ReasonCode.EMPTY_WINDOW
    structure_observations = []

    def add_count(name: str, value: Optional[int]) -> None:
        structure_observations.append(
            make_observation(
                name,
                "count",
                value,
                reason=empty_reason if value is None else None,
            )
        )

    add_count("profile.structure.event_count", event_count if event_count else None)
    for status in ("bound", "candidate", "ambiguous", "unmapped"):
        add_count(
            f"profile.structure.{status}_event_count",
            int(status_counts.get(status, 0)) if event_count else None,
        )
    add_count(
        "profile.structure.matched_event_count",
        attributed_count if event_count else None,
    )
    add_count(
        "profile.structure.unobserved_declared_count",
        len(mapping.get("unobserved_declared") or []),
    )
    add_count("profile.structure.cohort_count", len(mapping.get("cohorts") or []))
    add_count(
        "profile.structure.cohort_event_count",
        int(mapping.get("cohort_event_window_count") or 0),
    )
    return mapping, structure_observations, warnings


# ---------------------------------------------------------------------------
# C7-shaped accounting sections consumed by compare_profiles()
# ---------------------------------------------------------------------------

_ACCOUNTING_MS_FIELDS = (
    "observed_event_span_ms",
    "device_busy_union_ms",
    "device_activity_sum_ms",
    "exposed_comm_ms",
    "device_uncovered_ms",
    "total_cost_ms",
)


_ACCOUNTING_BLOCK_FALLBACK = "Unclassified"


def _accounting_block(category: str, block_map: Mapping[str, str]) -> str:
    """Map a trace category to its declared accounting block.

    The category -> block mapping is data in the category pattern document
    (the same file that owns the regexes). A category without a declared block
    is explicitly ``Unclassified``; no semantic name matching is compiled into
    this module.
    """
    return str(block_map.get(str(category), _ACCOUNTING_BLOCK_FALLBACK))


def _event_block_names(block_map: Mapping[str, str]) -> tuple[str, ...]:
    """Declared block vocabulary for interval accounting (data-driven)."""
    return tuple(
        dict.fromkeys(
            (*DEFAULT_EVENT_BLOCKS, *block_map.values(), _ACCOUNTING_BLOCK_FALLBACK)
        )
    )


def _median_or_none(values: Sequence[Optional[float]]) -> Optional[float]:
    present = [float(value) for value in values if value is not None]
    return median(present) if present else None


@dataclass
class _AccountingWindow:
    start_ns: int
    end_ns: int

    @property
    def span_ns(self) -> int:
        return self.end_ns - self.start_ns


@dataclass
class _AccountingEvent:
    """Minimal integer-ns event accepted by ``accounting.account_window``."""

    start_ns: int
    end_ns: int
    block: str
    stream_id: str = ""
    is_comm: bool = False

    def clipped(self, start_ns: int, end_ns: int) -> tuple[int, int] | None:
        left = max(self.start_ns, start_ns)
        right = min(self.end_ns, end_ns)
        return (left, right) if right > left else None

    def complete_in(self, start_ns: int, end_ns: int) -> bool:
        return self.start_ns >= start_ns and self.end_ns <= end_ns


def _trace_window_rows(
    reports: Sequence[ParseResult],
    *,
    block_map: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Build one integer-ns accounting row per selected rank window.

    The row is produced by the core ``accounting.account_window`` over clipped
    integer-nanosecond occurrences, not by summing float millisecond category
    values. Block unions are true interval unions, so overlapping kernels do
    not double-count. An analyze run covers one window set, so the step ordinal
    is 0 with an explicit ``window_ordinal`` basis.
    """
    summaries: list[dict[str, Any]] = []
    occurrences: dict[str, list[dict[str, Any]]] = {}
    for report in reports:
        if report.source != SOURCE_TORCH_TRACE:
            continue
        for record in report.records:
            kind = record.get("kind")
            if kind == "trace_summary" and record.get("trace"):
                summaries.append(record)
            elif kind == "trace_occurrence" and record.get("trace"):
                occurrences.setdefault(str(record["trace"]), []).append(record)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for summary in summaries:
        rank = summary.get("rank")
        rank_id = f"rank{rank}" if rank is not None else "rank_unknown"
        grouped.setdefault(rank_id, []).append(summary)

    rows: list[dict[str, Any]] = []
    event_blocks = _event_block_names(block_map)
    for rank_id in sorted(grouped):
        candidates = sorted(
            grouped[rank_id],
            key=lambda row: str(row.get("trace") or ""),
        )
        summary = candidates[0]
        trace = str(summary.get("trace") or "")
        raw_occurrences = occurrences.get(trace) or []
        if not raw_occurrences:
            continue
        start_ns = summary.get("window_start_ns")
        end_ns = summary.get("window_end_ns")
        if start_ns is None and summary.get("window_start_ms") is not None:
            start_ns = int(round(float(summary["window_start_ms"]) * 1_000_000.0))
        if end_ns is None and summary.get("window_end_ms") is not None:
            end_ns = int(round(float(summary["window_end_ms"]) * 1_000_000.0))
        if start_ns is None:
            start_ns = min(int(item["start_ns"]) for item in raw_occurrences)
        if end_ns is None:
            end_ns = max(int(item["end_ns"]) for item in raw_occurrences)
        start_ns, end_ns = int(start_ns), int(end_ns)
        if end_ns <= start_ns:
            end_ns = start_ns + 1
        events = [
            _AccountingEvent(
                start_ns=int(item["start_ns"]),
                end_ns=int(item["end_ns"]),
                block=_accounting_block(str(item.get("category") or ""), block_map),
                stream_id="" if item.get("stream") is None else str(item["stream"]),
                is_comm=(
                    _accounting_block(str(item.get("category") or ""), block_map)
                    == "Comm"
                ),
            )
            for item in raw_occurrences
        ]
        account = account_window(
            events,
            _AccountingWindow(start_ns, end_ns),
            event_blocks=event_blocks,
            all_blocks=(*event_blocks, "Host_Gap"),
        )
        block_union_ms = {
            block: round(ns / 1_000_000.0, 9)
            for block, ns in account.block_union_ns.items()
        }
        block_event_count: dict[str, int | None] = {
            block: int(count) for block, count in account.block_event_count.items()
        }
        block_event_count["Host_Gap"] = None
        row = {
            "step": 0,
            "window_ordinal": 0,
            "rank_id": rank_id,
            "trace": trace,
            "trace_count": len(candidates),
            "window_mode": "analyze_window",
            "window_start_ns": start_ns,
            "window_end_ns": end_ns,
            "observed_event_span_ms": account.metric_ms("observed_event_span"),
            "device_busy_union_ms": account.metric_ms("busy_union"),
            "device_activity_sum_ms": account.metric_ms("device_activity_sum"),
            "exposed_comm_ms": (
                account.metric_ms("exposed_comm")
                if account.comm_event_count
                else None
            ),
            "device_uncovered_ms": account.metric_ms("device_uncovered"),
            "total_cost_ms": account.metric_ms("total_cost"),
            "underfeed_bubble_ratio": account.underfeed_ratio,
            "coverage_ratio_p50": account.coverage_ratio,
            "block_union_ms": block_union_ms,
            "block_event_count": block_event_count,
            "block_mapping_rule": "accounting.account_window",
            "comparison_complete": False,
            "basis": (
                "integer_ns_clipped_intervals; window_ordinal; one analyze "
                "window set is one comparison window"
            ),
        }
        rows.append(row)
    return rows


def _scene_block(
    case_doc: Optional[dict[str, Any]],
    env_block: Optional[dict[str, Any]],
    structure_mapping: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Derive declared scene facts for the shared comparison consumer.

    ``scene_source`` is ``provided`` because every emitted fact comes from a
    declared case/env/structure input to this analyze run; unknowns stay
    ``"unknown"``/``None`` and are independently gated by ``compare_reports``.
    """
    values = dict((env_block or {}).get("values") or {})
    case = case_doc if isinstance(case_doc, dict) else {}
    runtime = case.get("runtime") if isinstance(case.get("runtime"), dict) else {}
    parallel = case.get("parallel") if isinstance(case.get("parallel"), dict) else {}
    framework = None
    for key, name in (
        ("framework", None),
        ("sglang_version", "sglang"),
        ("sglang_commit", "sglang"),
        ("vllm_version", "vllm"),
        ("vllm_commit", "vllm"),
        ("tensorrt_llm_version", "tensorrt_llm"),
    ):
        if key == "framework":
            candidate = runtime.get("framework") or values.get("framework")
        else:
            candidate = values.get(key)
        if framework is None and candidate not in (None, ""):
            framework = name or str(candidate)
    phase = None
    if isinstance(structure_mapping, dict):
        phase = structure_mapping.get("observed_phase")
    if phase in (None, ""):
        execution = case.get("execution")
        if isinstance(execution, dict):
            phase = execution.get("phase")
    if phase in (None, ""):
        phase = values.get("phase")
    workload = case.get("workload")
    model = case.get("model")
    input_signature = workload if workload not in (None, {}, []) else model
    return {
        "scene_source": "provided",
        "scene_source_detail": "derived from declare-case/env/structure inputs",
        "framework": str(framework) if framework not in (None, "") else "unknown",
        "phase": str(phase) if phase not in (None, "") else "unknown",
        "tp": parallel.get("tp") if parallel else None,
        "dp": parallel.get("dp") if parallel else None,
        "graph_mode": values.get("graph_mode") or runtime.get("graph_mode"),
        "clock_domain": "unknown",
        "input_signature": input_signature,
    }


def _accounting_sections(
    reports: Sequence[ParseResult],
    *,
    case_doc: Optional[dict[str, Any]],
    env_block: Optional[dict[str, Any]],
    structure_mapping: Optional[dict[str, Any]],
    block_map: Mapping[str, str],
) -> dict[str, Any]:
    rows = _trace_window_rows(reports, block_map=block_map)
    scene = _scene_block(case_doc, env_block, structure_mapping)
    step_accounting: dict[str, Any] = {
        "rank_scope": sorted({str(row["rank_id"]) for row in rows}),
        "steady_steps": sorted({int(row["step"]) for row in rows}),
        "observed_steps": sorted({int(row["step"]) for row in rows}),
        "steady_steps_basis": "window_ordinal",
        "steady_steps_note": (
            "an analyze run contributes one window ordinal; this is not a "
            "training-step label and window counts are not step counts"
        ),
        "window_count": len(rows),
    }
    for field in _ACCOUNTING_MS_FIELDS:
        step_accounting[f"{field}_p50"] = _median_or_none(
            [row.get(field) for row in rows]
        )
    step_accounting["underfeed_bubble_ratio"] = _median_or_none(
        [row.get("underfeed_bubble_ratio") for row in rows]
    )
    step_accounting["coverage_ratio_p50"] = _median_or_none(
        [row.get("coverage_ratio_p50") for row in rows]
    )
    slowest_rank = None
    slowest_span = None
    for row in rows:
        span = row.get("observed_event_span_ms")
        if span is not None and (slowest_span is None or float(span) > slowest_span):
            slowest_span = float(span)
            slowest_rank = row["rank_id"]
    step_accounting["slowest_rank"] = (
        {"rank_id": slowest_rank, "observed_event_span_ms": slowest_span}
        if slowest_rank is not None
        else None
    )
    step_accounting["by_rank"] = {
        str(row["rank_id"]): {
            field: row.get(field) for field in _ACCOUNTING_MS_FIELDS
        }
        for row in rows
    }

    observed_blocks = {
        str(block)
        for row in rows
        for block in (row.get("block_union_ms") or {})
        if block is not None
    }
    block_order: list[str] = list(DEFAULT_EVENT_BLOCKS)
    for block in sorted(observed_blocks):
        if block != "Host_Gap" and block not in block_order:
            block_order.append(block)
    block_rows: list[dict[str, Any]] = []
    for block in (*block_order, "Host_Gap"):
        values = [
            float(row["block_union_ms"][block])
            for row in rows
            if isinstance(row.get("block_union_ms"), dict)
            and row["block_union_ms"].get(block) is not None
        ]
        union_p50 = median(values) if values else None
        event_count = (
            None
            if not rows or block == "Host_Gap"
            else sum(
                int((row.get("block_event_count") or {}).get(block, 0))
                for row in rows
            )
        )
        block_rows.append(
            {
                "block": block,
                "busy_union_ms_p50": union_p50,
                "event_count": event_count,
                "mapping_rule": "accounting.account_window",
                "basis": "integer-ns clipped intervals; block union is interval union",
            }
        )
    block_medians = [
        block.get("busy_union_ms_p50")
        for block in block_rows
        if block["block"] != "Host_Gap"
        and block.get("busy_union_ms_p50") is not None
    ]
    denominator = sum(float(value) for value in block_medians) if block_medians else None
    for block in block_rows:
        union = block.get("busy_union_ms_p50")
        is_host_gap = block["block"] == "Host_Gap"
        block["share_of_busy_pct"] = (
            None
            if is_host_gap
            else (
                100.0 * union / denominator
                if union is not None and denominator not in (None, 0)
                else None
            )
        )
        block["share_denominator"] = "sum_of_attributed_block_unions"
        block["share_denominator_ms_p50"] = None if is_host_gap else denominator
    return {
        "scene": scene,
        "step_accounting": step_accounting,
        "window_accounting": rows,
        "semantic_block_breakdown": block_rows,
    }


# ---------------------------------------------------------------------------
# Data-driven block map, optional cross-rank/wait blocks, observation fields
# ---------------------------------------------------------------------------


def _category_block_map(
    category_patterns: Any, warnings: list[str]
) -> dict[str, str]:
    """Load the declared category -> accounting block map from the same data."""
    from .sources.torch_trace import category_blocks

    return category_blocks(category_patterns, warnings=warnings)


def _load_explicit_mapping(value: Any, label: str) -> Optional[dict[str, Any]]:
    """Load an explicit JSON policy mapping; malformed input is a usage error."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        return dict(value)
    path = Path(value)
    text, truncated = read_text_capped(path)
    if truncated:
        raise ValueError(f"{label} exceeds {DEFAULT_MAX_TEXT_BYTES} bytes")
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"{label} {path} is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} {path} must be a JSON object")
    return parsed


def _block_events_for_rank(
    trace: str,
    rank: Optional[int],
    occurrences: Sequence[Mapping[str, Any]],
    block_map: Mapping[str, str],
):
    """Build core events and a window for one trace/rank occurrence set."""
    from . import events as core_events

    rank_id = f"rank{rank}" if rank is not None else "rank_unknown"
    event_rows = []
    for index, item in enumerate(occurrences):
        block = _accounting_block(str(item.get("category") or ""), block_map)
        event_rows.append(
            core_events.Event(
                rank_id=rank_id,
                rank_index=rank,
                name=str(item.get("kernel") or "?"),
                op_type=str(item.get("kernel") or "?"),
                task_type="task",
                core="unknown",
                stream_id="" if item.get("stream") is None else str(item["stream"]),
                task_id=f"{trace}:{index}",
                device_id="" if item.get("device") is None else str(item["device"]),
                start_ns=int(item["start_ns"]),
                end_ns=int(item["end_ns"]),
                source_kind="torch_trace",
                table="traceEvents",
                block=block,
                is_comm=block == "Comm",
                wait_provenance=dict(item.get("wait_provenance") or {}),
                locator={"trace": trace, "event_index": index},
            )
        )
    return rank_id, event_rows


def _cross_rank_block(
    reports: Sequence[ParseResult],
    *,
    block_map: Mapping[str, str],
    straggler_policy: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Measure multi-rank skew; classification stays policy-gated."""
    from . import events as core_events
    from .cross_rank import cross_rank_stats

    summaries: list[Mapping[str, Any]] = []
    occurrences: dict[str, list[Mapping[str, Any]]] = {}
    for report in reports:
        if report.source != SOURCE_TORCH_TRACE:
            continue
        for record in report.records:
            if record.get("kind") == "trace_summary" and record.get("trace"):
                summaries.append(record)
            elif record.get("kind") == "trace_occurrence" and record.get("trace"):
                occurrences.setdefault(str(record["trace"]), []).append(record)
    ranks = sorted(
        {
            int(summary["rank"])
            for summary in summaries
            if summary.get("rank") is not None
        }
    )
    if len(ranks) < 2:
        return {
            "schema": "metax-profiler-cross-rank/1",
            "status": "not_applicable",
            "reason": "multi_rank_data_required",
            "rank_count": len(ranks),
            "ranks": ranks,
        }
    observations = []
    seen_traces: set[str] = set()
    for summary in sorted(summaries, key=lambda row: str(row.get("trace") or "")):
        trace = str(summary.get("trace") or "")
        if not trace or trace in seen_traces:
            continue
        raw_occurrences = occurrences.get(trace) or []
        if not raw_occurrences:
            continue
        seen_traces.add(trace)
        rank = summary.get("rank")
        rank_value = int(rank) if rank is not None else None
        rank_id, events = _block_events_for_rank(
            trace, rank_value, raw_occurrences, block_map
        )
        start_ns = summary.get("window_start_ns")
        end_ns = summary.get("window_end_ns")
        if start_ns is None:
            start_ns = min(int(item["start_ns"]) for item in raw_occurrences)
        if end_ns is None:
            end_ns = max(int(item["end_ns"]) for item in raw_occurrences)
        start_ns, end_ns = int(start_ns), int(end_ns)
        if end_ns <= start_ns:
            end_ns = start_ns + 1
        window = core_events.Window(
            start_ns=start_ns,
            end_ns=end_ns,
            step=None,
            # One analyze run is one window set; the rank-independent label is
            # what lets collective events from different rank files group.
            label="analyze_window",
            source="torch_trace",
        )
        source = core_events.SourceRef(
            rank_id=rank_id,
            rank_index=rank_value,
            kind="torch_trace",
            path=trace,
            basename=trace,
            sha256=None,
            size_bytes=0,
            schema_version="chrome-trace/1",
            schema_variant="kernel",
        )
        stats = core_events.QueryStats(
            rank_id=rank_id,
            window_label=trace,
            rows_read=len(raw_occurrences),
            rows_selected=len(events),
        )
        observations.append(
            core_events.Observation(
                rank_id=rank_id,
                rank_index=rank_value,
                window=window,
                accounting=account_window(
                    events,
                    window,
                    event_blocks=_event_block_names(block_map),
                    all_blocks=(
                        *_event_block_names(block_map),
                        "Host_Gap",
                    ),
                ),
                events=events,
                source=source,
                stats=stats,
            )
        )
    if len(observations) < 2:
        return {
            "schema": "metax-profiler-cross-rank/1",
            "status": "not_applicable",
            "reason": "multi_rank_observations_required",
            "rank_count": len(ranks),
            "ranks": ranks,
        }
    measured = cross_rank_stats(
        observations, straggler_policy=straggler_policy
    )
    attribution = measured.get("straggler_and_link_attribution") or {}
    measured["status"] = attribution.get("status")
    measured["thresholds_configured"] = attribution.get("thresholds_configured")
    measured["threshold_source"] = attribution.get("threshold_source")
    measured["reason"] = attribution.get("reason")
    measured["thresholds"] = attribution.get("thresholds")
    measured["primary_classification"] = attribution.get("primary_classification")
    measured["classification_counts"] = attribution.get("classification_counts")
    measured["schema"] = "metax-profiler-cross-rank/1"
    measured["rank_count"] = len(observations)
    measured["ranks"] = ranks
    measured["basis"] = (
        "torch_trace occurrence intervals per rank/window; "
        "classification requires explicit straggler policy"
    )
    measured["policy_supplied"] = isinstance(straggler_policy, Mapping)
    return measured


def _wait_provenance_block(reports: Sequence[ParseResult]) -> dict[str, Any]:
    """Aggregate trace wait evidence; never invent a wait duration."""
    status_counts: dict[str, int] = {}
    total_wait_ns = 0
    kernel_count = 0
    explicit_count = 0
    preceding_count = 0
    by_category: dict[str, dict[str, Any]] = {}
    runtime_wait_event_count = 0
    runtime_wait_total_us = 0.0
    runtime_wait_names: set[str] = set()
    for report in reports:
        if report.source != SOURCE_TORCH_TRACE:
            continue
        for record in report.records:
            if record.get("kind") == "trace_occurrence":
                kernel_count += 1
                provenance = record.get("wait_provenance")
                status = (
                    str(provenance.get("status"))
                    if isinstance(provenance, Mapping)
                    else "not_available"
                )
                status_counts[status] = status_counts.get(status, 0) + 1
                wait_ns = (
                    provenance.get("wait_ns")
                    if isinstance(provenance, Mapping)
                    else None
                )
                if isinstance(wait_ns, (int, float)) and not isinstance(wait_ns, bool):
                    total_wait_ns += int(wait_ns)
                if status == "explicit":
                    explicit_count += 1
                elif status == "trace_wait_preceding":
                    preceding_count += 1
                category = str(record.get("category") or "unclassified")
                bucket = by_category.setdefault(
                    category, {"kernel_count": 0, "wait_evidence_count": 0, "wait_ns": 0}
                )
                bucket["kernel_count"] += 1
                if wait_ns is not None:
                    bucket["wait_evidence_count"] += 1
                    bucket["wait_ns"] += int(wait_ns)
            elif record.get("kind") == "trace_summary":
                count = record.get("runtime_wait_event_count")
                if isinstance(count, int) and not isinstance(count, bool):
                    runtime_wait_event_count += count
                total = record.get("runtime_wait_total_us")
                if isinstance(total, (int, float)) and not isinstance(total, bool):
                    runtime_wait_total_us += float(total)
                for name in record.get("runtime_wait_names") or []:
                    runtime_wait_names.add(str(name))
    if explicit_count or preceding_count:
        status = "available"
        reason = None
    elif runtime_wait_event_count:
        status = "trace_scope_only"
        reason = "runtime_waits_not_linkable_to_kernels"
    else:
        status = "not_available"
        reason = "no_trace_wait_evidence"
    return {
        "schema": "metax-profiler-wait-provenance/1",
        "status": status,
        "reason": reason,
        "basis": (
            "torch_trace explicit wait fields or a preceding runtime wait API "
            "on the same stream; no wait duration is inferred"
        ),
        "kernel_count": kernel_count,
        "wait_status_counts": status_counts,
        "explicit_wait_count": explicit_count,
        "preceding_wait_count": preceding_count,
        "total_wait_ns": total_wait_ns,
        "runtime_wait_events": {
            "count": runtime_wait_event_count,
            "total_us": round(runtime_wait_total_us, 6),
            "names": sorted(runtime_wait_names),
        },
        "by_category": dict(sorted(by_category.items())),
    }


def _wait_anchor_block(
    reports: Sequence[ParseResult],
    *,
    block_map: Mapping[str, str],
    top: Optional[int],
) -> dict[str, Any]:
    """Assess wait-evidenced kernel occurrences with the core wait-anchor API.

    A hotspot occurrence whose declared wait interval is fully covered by a
    peer event in the same observation/window is marked as a false-hotspot
    risk. Full coverage is a structural rule (ratio 1.0), not a calibrated
    threshold; no overlap is invented for events without wait evidence.
    """
    from . import events as core_events
    from .wait_provenance import (
        WaitOverlapIndex,
        attach_wait_anchor,
        event_scope,
        overlap_scope,
        same_wait_scope,
    )

    summaries: list[Mapping[str, Any]] = []
    occurrences: dict[str, list[Mapping[str, Any]]] = {}
    for report in reports:
        if report.source != SOURCE_TORCH_TRACE:
            continue
        for record in report.records:
            if record.get("kind") == "trace_summary" and record.get("trace"):
                summaries.append(record)
            elif record.get("kind") == "trace_occurrence" and record.get("trace"):
                occurrences.setdefault(str(record["trace"]), []).append(record)
    all_events: list[Any] = []
    row_specs: list[tuple[Any, str, str, Mapping[str, Any]]] = []
    seen_traces: set[str] = set()
    for summary in sorted(summaries, key=lambda row: str(row.get("trace") or "")):
        trace = str(summary.get("trace") or "")
        if not trace or trace in seen_traces:
            continue
        raw_occurrences = occurrences.get(trace) or []
        if not raw_occurrences:
            continue
        seen_traces.add(trace)
        rank = summary.get("rank")
        rank_value = int(rank) if rank is not None else None
        rank_id, events = _block_events_for_rank(
            trace, rank_value, raw_occurrences, block_map
        )
        start_ns = summary.get("window_start_ns")
        end_ns = summary.get("window_end_ns")
        if start_ns is None:
            start_ns = min(int(item["start_ns"]) for item in raw_occurrences)
        if end_ns is None:
            end_ns = max(int(item["end_ns"]) for item in raw_occurrences)
        start_ns, end_ns = int(start_ns), int(end_ns)
        if end_ns <= start_ns:
            end_ns = start_ns + 1
        window = core_events.Window(
            start_ns=start_ns,
            end_ns=end_ns,
            step=None,
            label="analyze_window",
            source="torch_trace",
        )
        source = core_events.SourceRef(
            rank_id=rank_id,
            rank_index=rank_value,
            kind="torch_trace",
            path=trace,
            basename=trace,
            sha256=None,
            size_bytes=0,
            schema_version="chrome-trace/1",
            schema_variant="kernel",
        )
        stats = core_events.QueryStats(
            rank_id=rank_id,
            window_label="analyze_window",
            rows_read=len(raw_occurrences),
            rows_selected=len(events),
        )
        observation = core_events.Observation(
            rank_id=rank_id,
            rank_index=rank_value,
            window=window,
            accounting=account_window(
                events,
                window,
                event_blocks=_event_block_names(block_map),
                all_blocks=(*_event_block_names(block_map), "Host_Gap"),
            ),
            events=events,
            source=source,
            stats=stats,
        )
        observation_id = observation.identity()["observation_id"]
        for event, occurrence in zip(events, raw_occurrences):
            event.observation_id = observation_id
            event.window_label = window.label
            event.window_start_ns = window.start_ns
            event.window_end_ns = window.end_ns
            provenance = occurrence.get("wait_provenance")
            if isinstance(provenance, Mapping) and provenance.get("wait_ns") is not None:
                event.wait_ns = int(provenance["wait_ns"])
                event.wait_status = "measured"
                event.wait_source = str(provenance.get("source") or "")
                event.wait_provenance = dict(provenance)
                row_specs.append(
                    (
                        event,
                        str(occurrence.get("kernel") or event.name),
                        str(occurrence.get("category") or ""),
                        {
                            "window_start_ns": window.start_ns,
                            "window_end_ns": window.end_ns,
                        },
                    )
                )
        all_events.extend(events)
    if not row_specs:
        return {
            "schema": "metax-profiler-wait-anchor/1",
            "status": "not_applicable",
            "reason": "no_wait_evidence",
            "basis": "wait intervals from trace wait records; full-coverage peer overlap only",
            "summary": {
                "wait_evidenced_event_count": 0,
                "assessed_row_count": 0,
                "confirmed_false_hotspot_count": 0,
            },
            "rows": [],
            "findings": [],
        }
    index = WaitOverlapIndex(all_events)
    rows: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    for event, kernel_name, category, bounds in row_specs:
        wait_ns = int(event.wait_ns or 0)
        wait_start_ns = int(event.start_ns) - wait_ns
        row: dict[str, Any] = {
            "kernel": kernel_name,
            "category": category,
            "semantic_block": event.block,
            "wait_ns": wait_ns,
            "wait_source": event.wait_source,
            "evidence_locator": {
                "event_ids": [event.event_id],
                "source_sha256": None,
                "window_bounds_ns": [
                    [bounds["window_start_ns"], bounds["window_end_ns"]]
                ],
            },
        }
        rows.append(row)
        matched = index.find(
            event,
            (float(wait_start_ns), float(event.start_ns)),
            min_overlap_ratio=1.0,
        )
        if matched is None:
            continue
        peer, ratio, overlap_ns = matched
        if not same_wait_scope(event, peer):
            continue
        findings.append(
            {
                "is_false_hotspot_risk": True,
                "observation_id": event.observation_id,
                "semantic_block": event.block,
                "op_name": kernel_name,
                "candidate_event_count": 1,
                "confirmed_event_count": 1,
                "confirmed_event_ids": [event.event_id],
                "confirmed_events": [event_scope(event)],
                "candidate_events": [event_scope(peer)],
                "overlap_pairs": [overlap_scope(event, peer, ratio, overlap_ns)],
                "evidence": [
                    "the declared wait interval is fully covered by a peer "
                    "event in the same observation/window"
                ],
            }
        )
    attach_wait_anchor(rows, {"status": "assessed", "findings": findings})
    confirmed = sum(1 for row in rows if row.get("wait_anchor_false_hotspot") is True)
    assessed_rows = len(rows)
    if top is not None and int(top) > 0:
        rows = sorted(rows, key=lambda row: -int(row["wait_ns"]))[: int(top)]
    return {
        "schema": "metax-profiler-wait-anchor/1",
        "status": "assessed",
        "reason": None,
        "basis": (
            "wait intervals from trace wait records; a peer event in the same "
            "observation/window must fully cover the wait interval (ratio 1.0)"
        ),
        "summary": {
            "wait_evidenced_event_count": len(row_specs),
            "assessed_row_count": assessed_rows,
            "confirmed_false_hotspot_count": confirmed,
        },
        "rows": rows,
        "findings": findings,
    }


_CLOCK_OPERATOR_SUFFIXES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        (
            "gpu_busy",
            "busy_union_ms",
            "device_busy_union_ms",
            "busy_union",
        ),
        "busy_union",
    ),
    (
        (
            "window_effective",
            "observed_event_span_ms",
            "observed_event_span",
            "event_span_ms",
            "span_ms",
        ),
        "elapsed_span",
    ),
)
_MANIFEST_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _clock_operator_for(name: str) -> Optional[str]:
    low = name.lower()
    for suffixes, operator in _CLOCK_OPERATOR_SUFFIXES:
        if any(low == suffix or low.endswith("." + suffix) for suffix in suffixes):
            return operator
    return None


def _set_field_reason(document: dict[str, Any], field: str, reason: str) -> None:
    reasons = document.get("field_reasons")
    if not isinstance(reasons, dict):
        reasons = {}
    reasons[field] = reason
    document["field_reasons"] = reasons


def _qualification_reason(
    document: Mapping[str, Any], source_warnings: Sequence[str]
) -> str:
    name = str(document.get("name") or "")
    if document.get("reason"):
        return str(document["reason"])
    if name.endswith("env.fields_present") or name in ("profile.env",):
        return "env_fingerprint_incomplete"
    if name.endswith("provenance.digest_count"):
        return "provenance_digest_missing"
    if "manifest_verified_count" in name:
        return "provenance_manifest_mismatch"
    if name.endswith("records.embedded_count"):
        return "records_truncated"
    if name.startswith("mcoplib_param_dump."):
        return "source_fields_incomplete"
    if any("representative" in warning for warning in source_warnings):
        return "representative_trace_selection"
    if any("partial" in warning.lower() for warning in source_warnings):
        return "source_partial"
    return "not_qualified"


def _enrich_observation_document(
    document: dict[str, Any],
    *,
    env_values: Mapping[str, Any],
    case_doc: Optional[Mapping[str, Any]],
    source_warnings: Sequence[str],
) -> None:
    """Populate contract fields where evidence exists; otherwise add a reason.

    The contracts owner adds these fields to the shared ``Observation``; the
    producer uses ``setdefault`` so a future shared field is not overwritten
    and an absent one never becomes a silent null.
    """
    name = str(document.get("name") or "")
    case = case_doc if isinstance(case_doc, Mapping) else {}
    runtime = case.get("runtime") if isinstance(case.get("runtime"), Mapping) else {}
    workload = (
        case.get("workload") if isinstance(case.get("workload"), Mapping) else {}
    )
    if document.get("clock_operator") is None:
        operator = _clock_operator_for(name)
        if operator is not None:
            document["clock_operator"] = operator
        else:
            _set_field_reason(
                document, "clock_operator", "clock_operator_not_applicable"
            )
    if document.get("kv_len_contract") is None:
        declared = (
            env_values.get("kv_len_contract")
            or runtime.get("kv_len_contract")
            or workload.get("kv_len_contract")
        )
        if isinstance(declared, str) and declared in KV_LENGTH_CONTRACTS:
            document["kv_len_contract"] = declared
        else:
            _set_field_reason(
                document, "kv_len_contract", "kv_len_contract_not_declared"
            )
    if document.get("training_manifest_sha256") is None:
        digest = (
            env_values.get("training_manifest_sha256")
            or runtime.get("training_manifest_sha256")
            or case.get("training_manifest_sha256")
        )
        if isinstance(digest, str) and _MANIFEST_SHA256_RE.match(digest):
            document["training_manifest_sha256"] = digest
        else:
            _set_field_reason(
                document, "training_manifest_sha256", "no_training_manifest"
            )
    if document.get("qualified") is False:
        document.setdefault(
            "qualification_reason",
            _qualification_reason(document, source_warnings),
        )


def _enrich_observations(
    documents: Sequence[dict[str, Any]],
    *,
    env_values: Mapping[str, Any],
    case_doc: Optional[Mapping[str, Any]],
    source_warnings: Sequence[str],
) -> None:
    for document in documents:
        if isinstance(document, dict):
            _enrich_observation_document(
                document,
                env_values=env_values,
                case_doc=case_doc,
                source_warnings=source_warnings,
            )


# ---------------------------------------------------------------------------
# Analysis entry point
# ---------------------------------------------------------------------------


def analyze(
    root: Path,
    *,
    source: str = "auto",
    rank: Optional[int] = None,
    step_window: Optional[int] = None,
    window_ms: Optional[float] = None,
    full_range: bool = False,
    auto_step: bool = False,
    unit: str = "ms",
    top: Optional[int] = _TOP_DEFAULT,
    group_by: str = "variant",
    include_structure: bool = False,
    structure_path: Optional[str] = None,
    sim_case: Optional[str] = None,
    bindings: Optional[str] = None,
    case: Any = None,
    env: Any = None,
    revision: Optional[str] = None,
    include_hash: bool = False,
    gap_ms: Optional[float] = 5.0,
    max_files: int = 20000,
    category_patterns: Any = None,
    max_value_chars: int = 4096,
    max_events: Optional[int] = DEFAULT_MAX_TRACE_EVENTS,
    records_sidecar: Optional[str] = None,
    straggler_policy: Any = None,
) -> dict[str, Any]:
    """Build a ``metax-profile-report/1`` analysis document.

    Embedded source ``records`` are bounded by ``top`` (when positive). A
    caller that needs every row can request ``records_sidecar``; the full
    record stream is written there and the compact report references its
    digest instead of carrying the rows.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"analysis root does not exist: {root}")
    unit = normalize_unit(unit)
    if group_by not in {"variant", "kernel"}:
        raise ValueError("group_by must be 'variant' or 'kernel'")
    if step_window is not None and int(step_window) < 0:
        raise ValueError("step_window must be >= 0")
    if window_ms is not None and float(window_ms) < 0:
        raise ValueError("window_ms must be >= 0")
    if top is not None and int(top) < 0:
        raise ValueError("top must be >= 0")
    if gap_ms is not None and float(gap_ms) < 0:
        raise ValueError("gap_ms must be >= 0")
    if full_range and (step_window is not None or window_ms is not None or auto_step):
        raise ValueError(
            "--full-range cannot be combined with --window, --step-window "
            "or --auto-step"
        )
    if auto_step and step_window is not None:
        raise ValueError("--auto-step cannot be combined with --step-window")
    selected = expand_source_filter(source)
    detections, scan_warnings = detect_all(root, max_files=max_files)
    available = {detection.source for detection in detections}

    reports: list[ParseResult] = []
    warnings: list[str] = list(scan_warnings)
    # Explicit inputs are validated once, before any parsing. A malformed
    # category override or straggler policy is a usage error, never a silent
    # fallback to packaged defaults or universal cut-offs.
    block_map = _category_block_map(category_patterns, warnings)
    straggler_policy_doc = _load_explicit_mapping(
        straggler_policy, "straggler policy"
    )
    for name in selected:
        parser = PARSER_BY_NAME[name]
        if name not in available:
            report = unavailable_result(
                name, root, f"{name}: no artifacts detected under {root}"
            )
        else:
            try:
                report = parser.parse(
                    root,
                    root=root,
                    unit=unit,
                    rank=rank,
                    step_window=step_window,
                    window_ms=window_ms,
                    full_range=full_range,
                    auto_step=auto_step,
                    gap_ms=gap_ms,
                    include_hash=include_hash,
                    max_files=max_files,
                    category_patterns=category_patterns,
                    max_value_chars=max_value_chars,
                    max_events=max_events,
                )
            except (OSError, UnicodeError, ValueError) as exc:
                # Expected data-boundary failures become an explicit error
                # source. Programming errors are not downgraded to
                # "tool unavailable".
                report = ParseResult(source=name, root=root, status="error")
                report.warn(
                    f"{name}: parser data error: {type(exc).__name__}: {exc}"
                )
                report.observations.append(
                    missing_observation(
                        f"{name}.available", "count", ReasonCode.INSUFFICIENT_EVIDENCE
                    )
                )
        reports.append(report)
        warnings.extend(report.warnings)

    case, env, env_source = _discover_env_inputs(root, case, env)
    case_doc = _load_input_document(case, "case", warnings)
    env_doc = _load_input_document(env, "env", warnings)
    env_block, env_values = _build_env_block(case_doc, env_doc, warnings)
    revision_block = _revision_block(revision, case_doc, env_values)

    extra_observations: list[Any] = []
    structure_mapping: Optional[dict[str, Any]] = None
    structure_requested = bool(
        include_structure or structure_path or sim_case or bindings
    )
    if structure_requested:
        if SOURCE_TORCH_TRACE not in selected:
            extra_observations.append(
                missing_observation(
                    "profile.structure", "count", ReasonCode.TOOL_UNAVAILABLE
                )
            )
            warnings.append(
                "structure mapping requires the torch_trace source; no trace source "
                "was selected"
            )
        else:
            structure_mapping, structure_observations, structure_warnings = (
                _build_structure_analysis(
                    root,
                    structure_path=structure_path,
                    sim_case=sim_case,
                    bindings=bindings,
                    rank=rank,
                    step_window=step_window,
                    window_ms=window_ms,
                    full_range=full_range,
                    auto_step=auto_step,
                    max_files=max_files,
                    max_events=max_events,
                )
            )
            extra_observations.extend(structure_observations)
            warnings.extend(structure_warnings)

    observations = [obs for report in reports for obs in report.observations]
    observations.extend(extra_observations)
    found_sources = sum(1 for report in reports if report.status != "unavailable")
    record_count = sum(len(report.records) for report in reports)
    observations.append(
        make_observation(
            "profile.sources_found",
            "count",
            found_sources if found_sources else None,
            reason=None if found_sources else ReasonCode.TOOL_UNAVAILABLE,
        )
    )
    data_error_sources = [
        report.source for report in reports if report.status == "error"
    ]
    observations.append(
        make_observation(
            "profile.records",
            "count",
            record_count if record_count else None,
            reason=(
                None
                if record_count
                else (
                    ReasonCode.INSUFFICIENT_EVIDENCE
                    if data_error_sources
                    else ReasonCode.EMPTY_WINDOW
                )
            ),
        )
    )

    window_block = _window_block(
        reports,
        rank=rank,
        step_window=step_window,
        window_ms=window_ms,
        full_range=full_range,
        auto_step=auto_step,
    )
    provenance_block = _provenance_block(
        root,
        reports,
        revision=(revision_block or {}).get("revision"),
        warnings=warnings,
    )
    if env_block is not None:
        observations.append(
            make_observation(
                "profile.env.fields_present",
                "count",
                env_block["fields_present"],
                qualified=env_block.get("complete"),
            )
        )
    else:
        observations.append(
            missing_observation(
                "profile.env", "count", ReasonCode.OPTIONAL_TABLE_MISSING
            )
        )
    if revision_block is not None:
        observations.append(
            make_observation("profile.revision.present", "count", 1)
        )
    else:
        observations.append(
            missing_observation(
                "profile.revision", "count", ReasonCode.OPTIONAL_TABLE_MISSING
            )
        )
    if case_doc is not None:
        observations.append(
            make_observation("profile.case.present", "count", 1)
        )
    else:
        observations.append(
            missing_observation(
                "profile.case", "count", ReasonCode.OPTIONAL_TABLE_MISSING
            )
        )
    provenance_files = provenance_block.get("files") or []
    if provenance_files:
        digest_count = sum(
            1 for row in provenance_files if row.get("sha256") is not None
        )
        observations.append(
            make_observation(
                "profile.provenance.file_count", "count", len(provenance_files)
            )
        )
        observations.append(
            make_observation(
                "profile.provenance.digest_count",
                "count",
                digest_count,
                qualified=digest_count == len(provenance_files),
            )
        )
    else:
        observations.append(
            missing_observation(
                "profile.provenance.file_count", "count", ReasonCode.EMPTY_WINDOW
            )
        )
        observations.append(
            missing_observation(
                "profile.provenance.digest_count", "count", ReasonCode.EMPTY_WINDOW
            )
        )
    manifest = provenance_block.get("manifest")
    if manifest is not None:
        observations.append(
            make_observation(
                "profile.provenance.manifest_verified_count",
                "count",
                manifest.get("verified", 0),
                qualified=manifest.get("mismatched", 0) == 0,
            )
        )
        observations.append(
            make_observation(
                "profile.provenance.manifest_mismatch_count",
                "count",
                manifest.get("mismatched", 0),
            )
        )
    else:
        observations.append(
            missing_observation(
                "profile.provenance.manifest_verified_count",
                "count",
                ReasonCode.OPTIONAL_TABLE_MISSING,
            )
        )
        observations.append(
            missing_observation(
                "profile.provenance.manifest_mismatch_count",
                "count",
                ReasonCode.OPTIONAL_TABLE_MISSING,
            )
        )
    observations.append(
        make_observation(
            "profile.window.selected_sources",
            "count",
            len(window_block.get("sources") or []),
        )
    )

    aggregates = {
        "benchmarks": _benchmark_aggregate(
            reports, group_by=group_by, top=top, unit=unit
        ),
        "trace": _trace_aggregate(reports, top=top, unit=unit),
        "operators": _operator_aggregate(reports, top=top),
        "profiler_scope": _counter_aggregate(reports),
        "msprobe": _msprobe_aggregate(reports),
        "compile": _compile_rows(reports),
        "structure": structure_mapping,
        "cohorts": (structure_mapping or {}).get("cohorts", []),
    }

    source_summary = []
    for report in reports:
        source_summary.append(
            {
                "source": report.source,
                "status": report.status,
                "file_count": len(report.files),
                "record_count": len(report.records),
                "observation_count": len(report.observations),
                "warnings": report.warnings,
            }
        )
    kind_counts = Counter(record.get("kind") or "unknown" for report in reports for record in report.records)
    warnings = _dedupe(warnings)
    gaps = [
        {
            "name": observation.name,
            "unit": observation.unit,
            "reason": observation.reason.value if observation.reason else None,
            "qualified": observation.qualified,
        }
        for observation in observations
        if observation.value is None
    ]
    structure_summary = None
    if structure_mapping is not None:
        structure_summary = {
            "status": structure_mapping.get("status"),
            "graph_id": structure_mapping.get("graph_id"),
            "event_window_count": structure_mapping.get("event_window_count"),
            "status_counts": structure_mapping.get("status_counts") or {},
            "unobserved_declared_count": len(
                structure_mapping.get("unobserved_declared") or []
            ),
            "cohort_count": len(structure_mapping.get("cohorts") or []),
        }

    accounting = _accounting_sections(
        reports,
        case_doc=case_doc,
        env_block=env_block,
        structure_mapping=structure_mapping,
        block_map=block_map,
    )
    cross_rank_block = _cross_rank_block(
        reports,
        block_map=block_map,
        straggler_policy=straggler_policy_doc,
    )
    wait_provenance_block = _wait_provenance_block(reports)
    wait_anchor_block = _wait_anchor_block(
        reports, block_map=block_map, top=top
    )
    window_rows = accounting["window_accounting"]
    accounting_gap_reason = (
        ReasonCode.INSUFFICIENT_EVIDENCE
        if data_error_sources
        else ReasonCode.EMPTY_WINDOW
    )
    observations.append(
        make_observation(
            "profile.accounting.window_count",
            "count",
            len(window_rows) if window_rows else None,
            reason=None if window_rows else accounting_gap_reason,
        )
    )
    observations.append(
        make_observation(
            "profile.accounting.steady_step_count",
            "count",
            len(accounting["step_accounting"].get("steady_steps") or [])
            if window_rows
            else None,
            reason=None if window_rows else accounting_gap_reason,
        )
    )
    record_limit = int(top) if top is not None and int(top) > 0 else None
    source_documents: list[dict[str, Any]] = []
    full_records_payload = {
        "schema": "metax-profile-records/1",
        "kind": "source_records",
        "generated_at": _now_iso(),
        "root": str(root),
        "sources": [
            {
                "source": report.source,
                "status": report.status,
                "files": [display_path(file, root) for file in report.files],
                "record_count": len(report.records),
                "records": report.records,
            }
            for report in reports
        ],
    }
    records_artifact = None
    if records_sidecar:
        sidecar_path = Path(records_sidecar)
        sidecar_path.parent.mkdir(parents=True, exist_ok=True)
        sidecar_text = canonical_json(full_records_payload) + "\n"
        sidecar_path.write_text(sidecar_text, encoding="utf-8")
        records_artifact = {
            "schema": "metax-profile-records/1",
            "path": str(sidecar_path),
            "sha256": hashlib.sha256(sidecar_text.encode("utf-8")).hexdigest(),
            "record_count": record_count,
            "source_count": len(reports),
        }
    embedded_records = 0
    env_values = (env_block or {}).get("values") or {}
    for report in reports:
        document = report.to_dict()
        _enrich_observations(
            document.get("observations") or [],
            env_values=env_values,
            case_doc=case_doc,
            source_warnings=report.warnings,
        )
        records = list(document.get("records") or [])
        total = len(records)
        document["record_count"] = total
        if record_limit is not None and total > record_limit:
            document["records"] = records[:record_limit]
            document["records_truncated"] = True
        else:
            document["records"] = records
            document["records_truncated"] = False
        embedded_records += len(document["records"])
        source_documents.append(document)
    if records_artifact is not None:
        observations.append(
            make_observation(
                "profile.records.sidecar_count",
                "count",
                records_artifact["record_count"],
                qualified=True,
            )
        )
    observations.append(
        make_observation(
            "profile.records.embedded_count",
            "count",
            embedded_records if record_count else None,
            reason=None if record_count else accounting_gap_reason,
            qualified=embedded_records == record_count,
        )
    )
    gaps = [
        {
            "name": observation.name,
            "unit": observation.unit,
            "reason": observation.reason.value if observation.reason else None,
            "qualified": observation.qualified,
        }
        for observation in observations
        if observation.value is None
    ]

    observation_documents = [observation.to_dict() for observation in observations]
    _enrich_observations(
        observation_documents,
        env_values=env_values,
        case_doc=case_doc,
        source_warnings=warnings,
    )
    document = {
        "schema": schema.PROFILE_REPORT,
        "kind": "analysis",
        "generated_at": _now_iso(),
        "root": str(root),
        "unit": unit,
        "case": case_doc,
        "env": env_block,
        "window": window_block,
        "revision": revision_block,
        "provenance": provenance_block,
        "gaps": gaps,
        "options": {
            "source": source,
            "rank": rank,
            "step_window": step_window,
            "window_ms": window_ms,
            "full_range": full_range,
            "auto_step": auto_step,
            "unit": unit,
            "top": top,
            "group_by": group_by,
            "include_structure": include_structure,
            "structure_path": structure_path,
            "sim_case": sim_case,
            "bindings": bindings,
            "case": str(case) if isinstance(case, (str, Path)) else None,
            "env": str(env) if isinstance(env, (str, Path)) else None,
            "env_source": env_source,
            "revision": revision,
            "include_hash": include_hash,
            "category_patterns": str(category_patterns)
            if isinstance(category_patterns, (str, Path))
            else None,
            "straggler_policy": str(straggler_policy)
            if isinstance(straggler_policy, (str, Path))
            else None,
            "gap_ms": gap_ms,
            "max_files": max_files,
            "max_value_chars": max_value_chars,
            "max_events": max_events,
        },
        "sources": source_documents,
        "observations": observation_documents,
        "aggregates": aggregates,
        "groups": aggregates["benchmarks"]["rows"],
        "scene": accounting["scene"],
        "step_accounting": accounting["step_accounting"],
        "window_accounting": accounting["window_accounting"],
        "semantic_block_breakdown": accounting["semantic_block_breakdown"],
        "cross_rank": cross_rank_block,
        "wait_provenance": wait_provenance_block,
        "wait_anchor": wait_anchor_block,
        "structure_mapping": structure_mapping,
        "cohorts": (structure_mapping or {}).get("cohorts", []),
        "records_artifact": records_artifact,
        "summary": {
            "sources": source_summary,
            "sources_found": found_sources,
            "sources_unavailable": len(reports) - found_sources,
            "record_count": record_count,
            "records_embedded": embedded_records,
            "records_truncated": embedded_records != record_count,
            "records_artifact": records_artifact,
            "observation_count": len(observations),
            "warning_count": len(warnings),
            "record_kinds": dict(sorted(kind_counts.items())),
            "structure": structure_summary,
            "env_bucket_key": (env_block or {}).get("bucket_key"),
            "revision": (revision_block or {}).get("revision"),
            "provenance_file_count": len(provenance_block.get("files") or []),
            "provenance_manifest": provenance_block.get("manifest"),
            "accounting_window_count": len(window_rows),
            "steady_step_count": len(
                accounting["step_accounting"].get("steady_steps") or []
            ),
            "gap_count": len(gaps),
        },
        "warnings": warnings,
    }
    return _as_profile_report("analysis", document)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def _load_report(path: Path) -> dict[str, Any]:
    path = Path(path)
    text, truncated = read_text_capped(path)
    if truncated:
        raise ValueError(
            f"{path}: report exceeds {DEFAULT_MAX_TEXT_BYTES} bytes and was not loaded"
        )
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: report must be a JSON object")
    return data


def _collect_observations(report: dict[str, Any]) -> list[dict[str, Any]]:
    top_level = report.get("observations")
    if isinstance(top_level, list):
        return [observation for observation in top_level if isinstance(observation, dict)]
    collected: list[dict[str, Any]] = []
    for source in report.get("sources") or []:
        if not isinstance(source, dict):
            continue
        for observation in source.get("observations") or []:
            if isinstance(observation, dict):
                collected.append(observation)
    return collected


def _delta_fields(
    before_value: Optional[float],
    after_value: Optional[float],
    *,
    min_delta_pct: Optional[float],
) -> dict[str, Any]:
    if before_value is None and after_value is None:
        return {
            "status": "missing_both",
            "delta": None,
            "delta_pct": None,
            "ratio": None,
            "threshold_met": None,
        }
    if before_value is None:
        return {
            "status": "missing_before",
            "delta": None,
            "delta_pct": None,
            "ratio": None,
            "threshold_met": None,
        }
    if after_value is None:
        return {
            "status": "missing_after",
            "delta": None,
            "delta_pct": None,
            "ratio": None,
            "threshold_met": None,
        }
    delta = float(after_value) - float(before_value)
    delta_pct = (delta / float(before_value) * 100.0) if before_value != 0 else None
    ratio = (float(after_value) / float(before_value)) if before_value != 0 else None
    threshold_met = (
        None
        if min_delta_pct is None or delta_pct is None
        else (delta != 0 and abs(delta_pct) >= float(min_delta_pct))
    )
    return {
        "status": "compared",
        "delta": delta,
        "delta_pct": delta_pct,
        "ratio": ratio,
        "threshold_met": threshold_met,
    }


_TRACE_METRIC_NAMES = {
    "gpu_event_count",
    "kernel_total",
    "gpu_busy",
    "gpu_idle",
    "gpu_busy_pct",
    "gpu_idle_pct",
    "window_effective",
    "window_requested",
    "window_gap",
    "clipped_event_count",
    "annotation_event_count",
}


def _is_trace_metric(metric: str) -> bool:
    if metric in _TRACE_METRIC_NAMES:
        return True
    if metric.startswith("category."):
        return metric.endswith(".gpu_time") or metric.endswith(".share_pct")
    return False


def _scope_and_canonical(name: str) -> tuple[Optional[str], str]:
    """Split a per-trace observation name into ``(scope, canonical metric)``.

    A report from one trace names its scoped observations
    ``torch_trace.<trace>.kernel_total`` while the next capture uses a
    different filename. Comparison must align on the metric key, not report
    the name difference as missing evidence.
    """
    if not name.startswith("torch_trace."):
        return None, name
    rest = name[len("torch_trace.") :]
    if _is_trace_metric(rest):
        return None, name
    parts = rest.split(".")
    for index in range(1, len(parts)):
        metric = ".".join(parts[index:])
        if _is_trace_metric(metric):
            return ".".join(parts[:index]), "torch_trace." + metric
    return None, name


def _group_observations(
    observations: Sequence[dict[str, Any]],
) -> dict[tuple[str, str], list[tuple[Optional[str], dict[str, Any]]]]:
    grouped: dict[tuple[str, str], list[tuple[Optional[str], dict[str, Any]]]] = {}
    for observation in observations:
        name = str(observation.get("name"))
        unit = str(observation.get("unit"))
        scope, canonical = _scope_and_canonical(name)
        grouped.setdefault((canonical, unit), []).append((scope, observation))
    return grouped


def _scope_order(scope: Optional[str]) -> tuple[bool, str]:
    return (scope is not None, scope or "")


def _benchmark_rows(report: dict[str, Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    aggregate = (report.get("aggregates") or {}).get("benchmarks") or {}
    for row in aggregate.get("rows") or []:
        if not isinstance(row, dict):
            continue
        key = canonical_json(row.get("key"))
        for metric in _COMPARE_METRICS:
            value = row.get(metric)
            if not isinstance(value, dict):
                continue
            rows[(str(row.get("source")), key, metric)] = {
                "source": row.get("source"),
                "key": row.get("key"),
                "metric": metric,
                "unit": row.get("gpu_time_unit") if metric == "gpu_time" else row.get("metric_unit"),
                "value": value.get("sum"),
            }
    return rows


def _pair_observation_groups(
    before_items: Sequence[tuple[Optional[str], dict[str, Any]]],
    after_items: Sequence[tuple[Optional[str], dict[str, Any]]],
) -> list[
    tuple[
        Optional[dict[str, Any]],
        Optional[dict[str, Any]],
        str,
        Optional[str],
        Optional[str],
    ]
]:
    """Pair the same canonical metric across differing per-trace scopes."""
    before_map = {scope: observation for scope, observation in before_items}
    after_map = {scope: observation for scope, observation in after_items}
    pairs: list[
        tuple[
            Optional[dict[str, Any]],
            Optional[dict[str, Any]],
            str,
            Optional[str],
            Optional[str],
        ]
    ] = []
    used_before: set[Optional[str]] = set()
    used_after: set[Optional[str]] = set()
    for scope in sorted(set(before_map) & set(after_map), key=_scope_order):
        pairs.append(
            (before_map[scope], after_map[scope], "scope", scope, scope)
        )
        used_before.add(scope)
        used_after.add(scope)
    before_rest = sorted(set(before_map) - used_before, key=_scope_order)
    after_rest = sorted(set(after_map) - used_after, key=_scope_order)
    for before_scope, after_scope in zip(before_rest, after_rest):
        pairs.append(
            (
                before_map[before_scope],
                after_map[after_scope],
                "metric_key",
                before_scope,
                after_scope,
            )
        )
        used_before.add(before_scope)
        used_after.add(after_scope)
    for before_scope in sorted(set(before_map) - used_before, key=_scope_order):
        pairs.append(
            (before_map[before_scope], None, "scope_mismatch", before_scope, None)
        )
    for after_scope in sorted(set(after_map) - used_after, key=_scope_order):
        pairs.append(
            (None, after_map[after_scope], "scope_mismatch", None, after_scope)
        )
    return pairs


def _report_env_bucket(report: dict[str, Any]) -> Optional[str]:
    env = report.get("env")
    if isinstance(env, dict):
        bucket = env.get("bucket_key")
        if bucket not in (None, ""):
            return str(bucket)
    return None


def _report_window_identity(report: dict[str, Any]) -> dict[str, Any]:
    window = report.get("window")
    if not isinstance(window, dict):
        return {}
    return {
        key: window.get(key)
        for key in (
            "mode",
            "rank",
            "step_window",
            "window_ms",
            "full_range",
            "auto_step",
        )
    }


def _core_comparison_summary(core: Mapping[str, Any]) -> dict[str, Any]:
    """Compact projection of the authoritative ``compare_profiles`` result."""
    matching = core.get("matching") if isinstance(core.get("matching"), Mapping) else {}
    return {
        "schema": core.get("schema"),
        "status": core.get("status"),
        "comparable": core.get("comparable"),
        "partial": core.get("partial"),
        "reason_codes": [
            str(reason.get("code"))
            for reason in core.get("reasons") or []
            if isinstance(reason, Mapping) and reason.get("code")
        ],
        "limitation_codes": [
            str(limit.get("code"))
            for limit in core.get("limitations") or []
            if isinstance(limit, Mapping) and limit.get("code")
        ],
        "applicability": core.get("applicability"),
        "steps": matching.get("steps"),
        "rank_scope": matching.get("rank_scope"),
        "input": matching.get("input"),
        "clock_domain": {
            key: (matching.get("clock_domain") or {}).get(key)
            for key in (
                "status",
                "timeline_alignment_available",
                "timeline_alignment_reason",
            )
        }
        if isinstance(matching.get("clock_domain"), Mapping)
        else None,
    }


def _comparability_block(
    before: dict[str, Any], after: dict[str, Any]
) -> dict[str, Any]:
    """Gate comparison on environment, window, rank scope and provenance.

    The per-metric comparison itself is delegated to the authoritative
    ``compare_profiles()`` engine; this block only adds report-envelope gates
    that the deep engine does not own (environment bucket, window definition,
    source set, provenance manifest). A hard mismatch of either kind
    suppresses every delta.
    """
    reasons: list[dict[str, Any]] = []
    gates: dict[str, Any] = {}
    core = compare_profiles(before, after)
    core_summary = _core_comparison_summary(core)
    gates["core_comparison"] = core_summary
    if core.get("status") == "not_comparable" or core.get("comparable") is False:
        add_detail = (
            "core compare_profiles() rejected the pair: "
            + ", ".join(core_summary.get("reason_codes") or [])
        )
        reasons.append(
            {
                "code": "core_comparison_not_comparable",
                "severity": "hard",
                "detail": add_detail,
                "before": core.get("status"),
                "after": core.get("status"),
            }
        )

    def add(
        code: str,
        severity: str,
        detail: str,
        before_value: Any,
        after_value: Any,
    ) -> None:
        reasons.append(
            {
                "code": code,
                "severity": severity,
                "detail": detail,
                "before": before_value,
                "after": after_value,
            }
        )

    b_env, c_env = _report_env_bucket(before), _report_env_bucket(after)
    if b_env is None and c_env is None:
        add(
            "env_bucket_unavailable",
            "unknown",
            "neither report carries an environment bucket",
            None,
            None,
        )
    elif b_env is None or c_env is None:
        add(
            "env_bucket_incomplete",
            "hard",
            "only one report carries an environment bucket",
            b_env,
            c_env,
        )
    elif b_env != c_env:
        add(
            "env_bucket_mismatch",
            "hard",
            "environment bucket keys differ",
            b_env,
            c_env,
        )
    gates["env_bucket"] = {"before": b_env, "after": c_env}

    b_window, c_window = _report_window_identity(before), _report_window_identity(after)
    if not b_window and not c_window:
        add(
            "window_identity_unavailable",
            "unknown",
            "neither report carries a window block",
            None,
            None,
        )
    elif not b_window or not c_window:
        add(
            "window_identity_incomplete",
            "hard",
            "only one report carries a window block",
            b_window or None,
            c_window or None,
        )
    else:
        for key in ("mode", "step_window", "window_ms", "full_range", "auto_step"):
            b_value, c_value = b_window.get(key), c_window.get(key)
            if b_value != c_value:
                add(
                    f"window_{key}_mismatch",
                    "hard",
                    f"window.{key} differs",
                    b_value,
                    c_value,
                )
    gates["window"] = {"before": b_window, "after": c_window}

    b_sources = sorted(
        {
            str(row.get("source"))
            for row in before.get("sources") or []
            if isinstance(row, dict) and row.get("source")
        }
    )
    c_sources = sorted(
        {
            str(row.get("source"))
            for row in after.get("sources") or []
            if isinstance(row, dict) and row.get("source")
        }
    )
    if b_sources and c_sources and b_sources != c_sources:
        add(
            "source_set_mismatch",
            "hard",
            "the reports cover different source kinds",
            b_sources,
            c_sources,
        )
    elif not b_sources and not c_sources:
        add(
            "source_set_unavailable",
            "unknown",
            "neither report lists its sources",
            None,
            None,
        )
    gates["sources"] = {"before": b_sources, "after": c_sources}

    def provenance(report: dict[str, Any]) -> dict[str, Any]:
        block = report.get("provenance")
        return block if isinstance(block, dict) else {}

    b_prov, c_prov = provenance(before), provenance(after)
    b_manifest, c_manifest = b_prov.get("manifest"), c_prov.get("manifest")
    if b_manifest is not None or c_manifest is not None:
        for label, manifest in (("before", b_manifest), ("after", c_manifest)):
            if isinstance(manifest, dict) and manifest.get("mismatched", 0):
                add(
                    "provenance_manifest_mismatch",
                    "hard",
                    f"{label} input failed its SHA-256 manifest check",
                    manifest.get("mismatched"),
                    manifest.get("mismatched"),
                )
        if b_manifest is None or c_manifest is None:
            add(
                "provenance_incomplete",
                "unknown",
                "only one report carries a verified provenance manifest",
                b_manifest,
                c_manifest,
            )
    else:
        add(
            "provenance_unavailable",
            "unknown",
            "neither report carries a SHA-256 provenance manifest",
            None,
            None,
        )
    b_files = len(b_prov.get("files") or [])
    c_files = len(c_prov.get("files") or [])
    gates["provenance"] = {
        "before_files": b_files,
        "after_files": c_files,
        "manifest": {"before": b_manifest, "after": c_manifest},
    }

    b_revision = (before.get("revision") or {}).get("revision") if isinstance(
        before.get("revision"), dict
    ) else None
    c_revision = (after.get("revision") or {}).get("revision") if isinstance(
        after.get("revision"), dict
    ) else None
    if b_revision is not None or c_revision is not None:
        if b_revision != c_revision:
            add(
                "revision_differs",
                "info",
                "repository revisions differ; this is a legitimate A/B axis, not a comparability error",
                b_revision,
                c_revision,
            )
    else:
        add(
            "revision_unavailable",
            "unknown",
            "neither report declares a repository revision",
            None,
            None,
        )
    gates["revision"] = {"before": b_revision, "after": c_revision}

    hard = [reason for reason in reasons if reason["severity"] == "hard"]
    return {
        "status": "not_comparable" if hard else "comparable",
        "hard": bool(hard),
        "reasons": reasons,
        "gates": gates,
    }


def compare_reports(
    before_path: Path,
    after_path: Path,
    *,
    min_delta_pct: Optional[float] = 0.0,
    top: Optional[int] = 50,
) -> dict[str, Any]:
    """Compare two analysis reports by observation name and benchmark group.

    Deltas are emitted only when the environment, window definition, rank
    scope, source set, input identity and provenance are comparable. A gate
    failure marks every row ``not_comparable`` and leaves delta fields null.
    """
    before_path = Path(before_path)
    after_path = Path(after_path)
    before_report = _load_report(before_path)
    after_report = _load_report(after_path)
    for label, path, report in (
        ("before", before_path, before_report),
        ("after", after_path, after_report),
    ):
        declared_schema = report.get("schema")
        if declared_schema != schema.PROFILE_REPORT:
            raise ProfilerUsageError(
                f"{label} report {path}: comparison requires "
                f"{schema.PROFILE_REPORT}, got {declared_schema!r}"
            )
        if report.get("kind") != "analysis":
            raise ProfilerUsageError(
                f"{label} report {path}: comparison requires kind='analysis', "
                f"got {report.get('kind')!r}"
            )
    comparability = _comparability_block(before_report, after_report)
    not_comparable = comparability["hard"]
    before_observations = _group_observations(
        _collect_observations(before_report)
    )
    after_observations = _group_observations(
        _collect_observations(after_report)
    )
    keys = sorted(set(before_observations) | set(after_observations))

    comparison: list[dict[str, Any]] = []
    for name, unit in keys:
        before_items = before_observations.get((name, unit), [])
        after_items = after_observations.get((name, unit), [])
        for before, after, aligned_by, before_scope, after_scope in (
            _pair_observation_groups(before_items, after_items)
        ):
            before_value = before.get("value") if before else None
            after_value = after.get("value") if after else None
            if before is None or after is None:
                fields = {
                    "status": "scope_mismatch",
                    "delta": None,
                    "delta_pct": None,
                    "ratio": None,
                    "threshold_met": None,
                }
                missing_side = "after" if after is None else "before"
            else:
                if not_comparable:
                    fields = {
                        "status": "not_comparable",
                        "delta": None,
                        "delta_pct": None,
                        "ratio": None,
                        "threshold_met": None,
                    }
                else:
                    fields = _delta_fields(
                        None if before_value is None else float(before_value),
                        None if after_value is None else float(after_value),
                        min_delta_pct=min_delta_pct,
                    )
                missing_side = None
            comparison.append(
                {
                    "scope": "observation",
                    "name": name,
                    "unit": unit,
                    "before": before_value,
                    "after": after_value,
                    "before_scope": before_scope,
                    "after_scope": after_scope,
                    "aligned_by": aligned_by,
                    "missing_side": missing_side,
                    "before_reason": before.get("reason") if before else None,
                    "after_reason": after.get("reason") if after else None,
                    "missing_reason": "scope_mismatch"
                    if missing_side is not None
                    else None,
                    **fields,
                }
            )

    before_groups = _benchmark_rows(before_report)
    after_groups = _benchmark_rows(after_report)
    group_keys = sorted(set(before_groups) | set(after_groups))
    group_comparison: list[dict[str, Any]] = []
    for key in group_keys:
        before_row = before_groups.get(key)
        after_row = after_groups.get(key)
        before_value = before_row.get("value") if before_row else None
        after_value = after_row.get("value") if after_row else None
        if not_comparable:
            fields = {
                "status": "not_comparable",
                "delta": None,
                "delta_pct": None,
                "ratio": None,
                "threshold_met": None,
            }
        else:
            fields = _delta_fields(
                None if before_value is None else float(before_value),
                None if after_value is None else float(after_value),
                min_delta_pct=min_delta_pct,
            )
        row = before_row or after_row or {}
        before_reason = None
        if before_row is None or before_value is None:
            before_reason = ReasonCode.OPTIONAL_TABLE_MISSING.value
        after_reason = None
        if after_row is None or after_value is None:
            after_reason = ReasonCode.OPTIONAL_TABLE_MISSING.value
        group_comparison.append(
            {
                "scope": "benchmark",
                "source": row.get("source"),
                "key": row.get("key"),
                "metric": row.get("metric"),
                "unit": row.get("unit"),
                "before": before_value,
                "after": after_value,
                "before_reason": before_reason,
                "after_reason": after_reason,
                **fields,
            }
        )

    comparison.sort(
        key=lambda row: (
            abs(row["delta_pct"]) if row.get("delta_pct") is not None else -1.0,
            str(row.get("name") or row.get("key")),
        ),
        reverse=True,
    )
    group_comparison.sort(
        key=lambda row: (
            abs(row["delta_pct"]) if row.get("delta_pct") is not None else -1.0,
            canonical_json(row.get("key")),
        ),
        reverse=True,
    )
    all_comparison = list(comparison)
    all_groups = list(group_comparison)
    if top is not None and top > 0:
        comparison = comparison[:top]
        group_comparison = group_comparison[:top]

    def count(rows: Sequence[dict[str, Any]], status: str) -> int:
        return sum(1 for row in rows if row.get("status") == status)

    all_rows = list(all_comparison) + list(all_groups)
    summary = {
        "compared": count(all_rows, "compared"),
        "changed": sum(
            1
            for row in all_rows
            if row.get("status") == "compared" and row.get("delta") not in (None, 0)
        ),
        "threshold_met": sum(1 for row in all_rows if row.get("threshold_met") is True),
        "missing_before": count(all_rows, "missing_before"),
        "missing_after": count(all_rows, "missing_after"),
        "missing_both": count(all_rows, "missing_both"),
        "scope_mismatch": count(all_rows, "scope_mismatch"),
        "aligned_by_metric_key": sum(
            1 for row in all_comparison if row.get("aligned_by") == "metric_key"
        ),
        "aligned_by_scope": sum(
            1 for row in all_comparison if row.get("aligned_by") == "scope"
        ),
        "comparability_status": comparability["status"],
        "core_comparison_status": (comparability.get("gates") or {})
        .get("core_comparison", {})
        .get("status"),
        "not_comparable_rows": count(all_rows, "not_comparable"),
        "comparability_reasons": [
            reason["code"]
            for reason in comparability["reasons"]
            if reason["severity"] == "hard"
        ],
    }
    warnings: list[str] = []
    for reason in comparability["reasons"]:
        if reason["severity"] == "hard":
            warnings.append(f"not comparable: {reason['code']}: {reason['detail']}")
    document = {
        "schema": schema.PROFILE_REPORT,
        "kind": "compare",
        "status": "not_comparable" if not_comparable else "comparable",
        "generated_at": _now_iso(),
        "before": str(before_path),
        "after": str(after_path),
        "options": {
            "min_delta_pct": min_delta_pct,
            "top": top,
        },
        "comparability": comparability,
        "core_comparison": (comparability.get("gates") or {}).get(
            "core_comparison"
        ),
        "comparison": comparison,
        "groups": group_comparison,
        "summary": summary,
        "warnings": warnings,
    }
    return _as_profile_report("compare", document)


# Convenience alias matching the CLI verb.
def compare(
    before_path: Path,
    after_path: Path,
    *,
    min_delta_pct: Optional[float] = 0.0,
    top: Optional[int] = 50,
) -> dict[str, Any]:
    return compare_reports(
        before_path, after_path, min_delta_pct=min_delta_pct, top=top
    )


__all__ = ["analyze", "compare_reports", "compare"]
