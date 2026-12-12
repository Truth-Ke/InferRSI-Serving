"""CPU-op -> GPU-kernel correlation from Chrome trace metadata.

Torch profiler traces link host operator calls to device kernels with an
``External id`` (and, for runtime launches, a ``correlation`` id shared with
the ``ac2g`` flow event). This module reports that observed linkage; it does
not infer a link from time order or kernel names. A trace without such
metadata is ``N/A`` with a reason.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

from .sources import DEFAULT_MAX_TRACE_EVENTS, SOURCE_TORCH_TRACE
from .sources import torch_trace

CORRELATION_SCHEMA = "metax-profiler-correlation/1"
_GPU_CATS = ("kernel", "gpu_memcpy", "gpu_memset", "gpu_op")


def _is_gpu_row(event: Mapping[str, Any]) -> bool:
    category = str(event.get("cat") or "").lower()
    if "annotation" in category:
        return False
    return any(hint in category for hint in _GPU_CATS)


def _is_cpu_op_row(event: Mapping[str, Any]) -> bool:
    return "cpu_op" in str(event.get("cat") or "").lower()


def _is_runtime_row(event: Mapping[str, Any]) -> bool:
    category = str(event.get("cat") or "").lower()
    return "runtime" in category or "cuda" in category


def correlate_trace(
    path: Path,
    *,
    max_events: Optional[int] = DEFAULT_MAX_TRACE_EVENTS,
    top: Optional[int] = 50,
) -> dict[str, Any]:
    """Correlate one trace's CPU operators and GPU kernels by External id."""
    path = Path(path)
    warnings: list[str] = []
    cpu_ops: dict[str, dict[str, Any]] = {}
    runtime_external: dict[str, str] = {}
    kernels: list[dict[str, Any]] = []
    saw_external_metadata = False
    for event in torch_trace.iter_events(
        path, warnings=warnings, max_events=max_events
    ):
        if not isinstance(event, Mapping) or event.get("ph") != "X":
            continue
        if event.get("dur") is None:
            continue
        name = str(event.get("name") or "")
        args = event.get("args") if isinstance(event.get("args"), dict) else {}
        external = args.get("External id", args.get("external_id"))
        correlation = args.get("correlation")
        if external is not None:
            saw_external_metadata = True
        if _is_cpu_op_row(event) and external is not None:
            cpu_ops.setdefault(
                str(external),
                {
                    "external_id": external,
                    "name": name,
                    "category": event.get("cat"),
                    "start_us": torch_trace.parse_number(event.get("ts")),
                    "duration_us": torch_trace.parse_number(event.get("dur")),
                },
            )
        elif _is_runtime_row(event) and correlation is not None and external is not None:
            runtime_external.setdefault(str(correlation), str(external))
        elif _is_gpu_row(event):
            kernels.append(
                {
                    "name": name,
                    "category": event.get("cat"),
                    "start_us": torch_trace.parse_number(event.get("ts")),
                    "duration_us": torch_trace.parse_number(event.get("dur")),
                    "stream": args.get("stream"),
                    "device": args.get("device"),
                    "external_id": external,
                    "correlation": correlation,
                }
            )
    rows: dict[str, dict[str, Any]] = {}
    unmatched: list[dict[str, Any]] = []
    matched_gpu = 0
    for kernel in kernels:
        external = kernel.get("external_id")
        basis = "external_id"
        if external is None and kernel.get("correlation") is not None:
            external = runtime_external.get(str(kernel["correlation"]))
            basis = "runtime_correlation"
        cpu = cpu_ops.get(str(external)) if external is not None else None
        if cpu is None:
            unmatched.append(
                {
                    "kernel": kernel["name"],
                    "duration_us": kernel["duration_us"],
                    "stream": kernel.get("stream"),
                    "device": kernel.get("device"),
                    "external_id": kernel.get("external_id"),
                    "correlation": kernel.get("correlation"),
                    "reason": (
                        "no_external_id_metadata"
                        if kernel.get("external_id") is None
                        and kernel.get("correlation") is None
                        else "no_matching_cpu_op"
                    ),
                }
            )
            continue
        matched_gpu += 1
        row = rows.setdefault(
            str(external),
            {
                "external_id": external,
                "cpu_op": cpu["name"],
                "cpu_category": cpu.get("category"),
                "cpu_start_us": cpu.get("start_us"),
                "cpu_duration_us": cpu.get("duration_us"),
                "gpu_kernel_count": 0,
                "gpu_time_us": 0.0,
                "match_basis": basis,
                "kernels": [],
            },
        )
        duration = kernel.get("duration_us")
        value = float(duration) if isinstance(duration, (int, float)) else 0.0
        row["gpu_kernel_count"] += 1
        row["gpu_time_us"] += value
        row["match_basis"] = (
            "external_id" if "external_id" in {row["match_basis"], basis}
            else "runtime_correlation"
        )
        row["kernels"].append(
            {
                "kernel": kernel["name"],
                "duration_us": duration,
                "stream": kernel.get("stream"),
                "device": kernel.get("device"),
            }
        )
    ordered = sorted(
        rows.values(), key=lambda row: (-row["gpu_time_us"], row["external_id"])
    )
    for row in ordered:
        row["gpu_time_us"] = round(row["gpu_time_us"], 6)
    if top is not None and top > 0:
        ordered = ordered[:top]
    if not kernels and not cpu_ops:
        status = "not_available"
        reason = "no_trace_events"
    elif matched_gpu == 0:
        status = "not_available"
        reason = (
            "no_external_id_metadata"
            if not saw_external_metadata
            else "no_matching_cpu_op"
        )
    else:
        status = "available"
        reason = None
    return {
        "schema": CORRELATION_SCHEMA,
        "kind": "correlation",
        "trace": path.name,
        "status": status,
        "reason": reason,
        "basis": "Chrome trace External id (fallback: runtime correlation id)",
        "summary": {
            "cpu_op_count": len(cpu_ops),
            "gpu_kernel_count": len(kernels),
            "matched_cpu_op_count": len(rows),
            "matched_gpu_kernel_count": matched_gpu,
            "unmatched_gpu_kernel_count": len(unmatched),
        },
        "rows": ordered,
        "unmatched_gpu_kernels": unmatched[: max(0, int(top or 0)) or None],
        "warnings": warnings,
    }


def correlate_root(
    root: Path,
    *,
    rank: Optional[int] = None,
    max_files: int = 20000,
    max_events: Optional[int] = DEFAULT_MAX_TRACE_EVENTS,
    top: Optional[int] = 50,
) -> dict[str, Any]:
    """Correlate every detected trace under ``root``."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"correlation root does not exist: {root}")
    candidates, warnings = torch_trace.trace_files(
        root, rank=rank, max_files=max_files
    )
    traces = [
        correlate_trace(candidate, max_events=max_events, top=top)
        for candidate in candidates
    ]
    matched = sum(trace["summary"]["matched_gpu_kernel_count"] for trace in traces)
    available = [trace for trace in traces if trace["status"] == "available"]
    if not traces:
        status, reason = "not_available", "no_trace_files"
    elif not available:
        status = "not_available"
        reason = (
            "no_external_id_metadata"
            if all(trace["reason"] == "no_external_id_metadata" for trace in traces)
            else "no_matching_cpu_op"
        )
    else:
        status, reason = "available", None
    return {
        "schema": CORRELATION_SCHEMA,
        "kind": "correlation",
        "root": str(root),
        "source": SOURCE_TORCH_TRACE,
        "status": status,
        "reason": reason,
        "basis": "Chrome trace External id (fallback: runtime correlation id)",
        "summary": {
            "trace_count": len(traces),
            "traces_with_matches": len(available),
            "cpu_op_count": sum(t["summary"]["cpu_op_count"] for t in traces),
            "gpu_kernel_count": sum(t["summary"]["gpu_kernel_count"] for t in traces),
            "matched_gpu_kernel_count": matched,
            "unmatched_gpu_kernel_count": sum(
                t["summary"]["unmatched_gpu_kernel_count"] for t in traces
            ),
        },
        "traces": traces,
        "warnings": warnings,
    }


__all__ = [
    "CORRELATION_SCHEMA",
    "correlate_root",
    "correlate_trace",
]
