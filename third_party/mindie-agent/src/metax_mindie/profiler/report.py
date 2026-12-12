"""Rendering for ``metax-profile-report/1`` documents.

The JSON document is the machine-readable artifact; this module renders the
same document as Markdown (default for ``report``) or plain text. Rendering is
purely presentational: it never recomputes, fills in, or rounds a missing
observation into a number.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import token_budget
from .sources import DEFAULT_MAX_TEXT_BYTES, read_text_capped

FORMATS = ("markdown", "text", "json")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fmt(value: Any, *, digits: int = 6) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _escape(value: Any) -> str:
    return _fmt(value).replace("|", "\\|").replace("\n", " ")


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(_escape(cell) for cell in row) + " |")
    return lines


def _stat(stat: Any, key: str = "sum") -> Any:
    if not isinstance(stat, dict):
        return None
    return stat.get(key)


def _key_text(key: Any) -> str:
    if isinstance(key, dict):
        parts = []
        for name, value in key.items():
            if value is None:
                continue
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False, sort_keys=True)
            parts.append(f"{name}={value}")
        return "; ".join(parts) or "{}"
    return _fmt(key)


def load_report(path: Path) -> dict[str, Any]:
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


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _render_inventory_markdown(report: dict[str, Any]) -> list[str]:
    lines: list[str] = ["## Sources", ""]
    source_rows = []
    file_rows = []
    for source in report.get("sources") or []:
        files = source.get("files") or []
        formats = sorted({str(item.get("format")) for item in files if item.get("format")})
        source_rows.append(
            [
                source.get("source"),
                source.get("status"),
                len(files),
                ", ".join(formats) or "N/A",
            ]
        )
        for item in files:
            file_rows.append(
                [
                    source.get("source"),
                    item.get("path"),
                    item.get("format"),
                    item.get("size_bytes"),
                    item.get("detail"),
                ]
            )
    lines += _table(["Source", "Status", "Files", "Formats"], source_rows)
    lines.append("")
    if file_rows:
        lines += ["## Files", ""]
        lines += _table(["Source", "Path", "Format", "Bytes", "Detail"], file_rows)
        lines.append("")
    observation_rows = []
    for source in report.get("sources") or []:
        for observation in source.get("observations") or []:
            observation_rows.append(
                [
                    source.get("source"),
                    observation.get("name"),
                    observation.get("value"),
                    observation.get("unit"),
                    observation.get("reason"),
                ]
            )
    if observation_rows:
        lines += ["## Observations", ""]
        lines += _table(
            ["Source", "Name", "Value", "Unit", "Reason"], observation_rows
        )
        lines.append("")
    return lines


def _render_analysis_markdown(report: dict[str, Any]) -> list[str]:
    lines: list[str] = ["## Summary", ""]
    summary = report.get("summary") or {}
    for key in (
        "sources_found",
        "sources_unavailable",
        "record_count",
        "observation_count",
        "warning_count",
    ):
        if key in summary:
            lines.append(f"- {key}: {_fmt(summary[key])}")
    if summary.get("record_kinds"):
        lines.append(
            "- record_kinds: "
            + ", ".join(
                f"{kind}={count}" for kind, count in summary["record_kinds"].items()
            )
        )
    lines.append("")

    env = report.get("env")
    if isinstance(env, dict):
        lines += ["## Environment", ""]
        lines.append(f"- schema: `{env.get('schema')}`")
        lines.append(f"- bucket_key: `{env.get('bucket_key')}`")
        lines.append(
            f"- fields: {_fmt(env.get('fields_present'))}/{_fmt(env.get('fields_total'))}"
        )
        for key, value in (env.get("values") or {}).items():
            if value is not None:
                lines.append(f"- {key}: {_fmt(value)}")
        lines.append("")
    elif "env" in report:
        lines += ["## Environment", "", "- N/A (no case/env fingerprint supplied)", ""]

    window = report.get("window")
    if isinstance(window, dict):
        lines += ["## Window", ""]
        lines.append(f"- mode: {window.get('mode')}")
        lines.append(f"- rank: {_fmt(window.get('rank'))}")
        lines.append(f"- step_window: {_fmt(window.get('step_window'))}")
        lines.append(f"- window_ms: {_fmt(window.get('window_ms'))}")
        for source in window.get("sources") or []:
            if source.get("source") == "torch_trace":
                for trace in source.get("traces") or []:
                    lines.append(
                        f"- trace `{trace.get('trace')}` rank={_fmt(trace.get('rank'))} "
                        f"span_ms={_fmt(trace.get('span_ms'))}"
                    )
            else:
                lines.append(
                    f"- {source.get('source')}: selected_steps="
                    f"{source.get('selected_steps')}"
                )
        lines.append("")

    revision = report.get("revision")
    if isinstance(revision, dict):
        lines += ["## Revision", ""]
        lines.append(f"- repository: {revision.get('repository')}")
        lines.append(f"- revision: {_fmt(revision.get('revision'))}")
        for key, value in (revision.get("commits") or {}).items():
            lines.append(f"- {key}: {_fmt(value)}")
        lines.append("")

    provenance = report.get("provenance")
    if isinstance(provenance, dict):
        lines += ["## Provenance", ""]
        manifest = provenance.get("manifest")
        if isinstance(manifest, dict):
            lines.append(
                f"- manifest `{manifest.get('path')}`: verified="
                f"{_fmt(manifest.get('verified'))} mismatched="
                f"{_fmt(manifest.get('mismatched'))}"
            )
        else:
            lines.append("- manifest: N/A")
        file_rows = provenance.get("files") or []
        if file_rows:
            lines += _table(
                ["Source", "Path", "Bytes", "SHA-256", "Verified"],
                [
                    [
                        row.get("source"),
                        row.get("path"),
                        row.get("size_bytes"),
                        row.get("sha256"),
                        row.get("verified"),
                    ]
                    for row in file_rows
                ],
            )
        lines.append("")

    gaps = report.get("gaps") or []
    if gaps:
        lines += ["## Gaps", ""]
        lines += _table(
            ["Name", "Unit", "Reason", "Qualified"],
            [
                [
                    row.get("name"),
                    row.get("unit"),
                    row.get("reason"),
                    row.get("qualified"),
                ]
                for row in gaps
            ],
        )
        lines.append("")

    lines += ["## Sources", ""]
    source_rows = []
    for source in summary.get("sources") or []:
        source_rows.append(
            [
                source.get("source"),
                source.get("status"),
                source.get("file_count"),
                source.get("record_count"),
                source.get("observation_count"),
                len(source.get("warnings") or []),
            ]
        )
    if source_rows:
        lines += _table(
            ["Source", "Status", "Files", "Records", "Observations", "Warnings"],
            source_rows,
        )
        lines.append("")

    observations = report.get("observations") or []
    if observations:
        lines += ["## Observations", ""]
        lines += _table(
            ["Name", "Value", "Unit", "Reason", "Qualified"],
            [
                [
                    observation.get("name"),
                    observation.get("value"),
                    observation.get("unit"),
                    observation.get("reason"),
                    observation.get("qualified"),
                ]
                for observation in observations
            ],
        )
        lines.append("")

    aggregates = report.get("aggregates") or {}
    benchmark = aggregates.get("benchmarks") or {}
    benchmark_rows = []
    for row in benchmark.get("rows") or []:
        benchmark_rows.append(
            [
                row.get("source"),
                _key_text(row.get("key")),
                row.get("records"),
                _stat(row.get("gpu_time")),
                row.get("gpu_time_unit"),
                _stat(row.get("bandwidth_gbps")),
                _stat(row.get("bw_util_pct")),
                _stat(row.get("metric")),
                row.get("metric_unit"),
            ]
        )
    if benchmark_rows:
        lines += ["## Benchmarks", ""]
        lines += _table(
            [
                "Source",
                "Key",
                "Records",
                "GPU time",
                "Unit",
                "Bandwidth (GB/s)",
                "BW util (%)",
                "Metric",
                "Metric unit",
            ],
            benchmark_rows,
        )
        lines.append("")

    trace = aggregates.get("trace") or {}
    if trace.get("categories"):
        lines += ["## Trace categories", ""]
        lines += _table(
            ["Category", "GPU time", "Unit", "Share %", "Calls", "Traces", "Qualified"],
            [
                [
                    row.get("category"),
                    row.get("gpu_time"),
                    row.get("gpu_time_unit"),
                    row.get("share_pct"),
                    row.get("calls"),
                    row.get("traces"),
                    row.get("qualified"),
                ]
                for row in trace.get("categories") or []
            ],
        )
        lines.append("")
    if trace.get("kernels"):
        lines += ["## Top kernels", ""]
        lines += _table(
            ["Kernel", "Category", "GPU time", "Unit", "Calls", "Traces"],
            [
                [
                    row.get("kernel"),
                    row.get("category"),
                    row.get("gpu_time"),
                    row.get("gpu_time_unit"),
                    row.get("calls"),
                    row.get("traces"),
                ]
                for row in trace.get("kernels") or []
            ],
        )
        lines.append("")

    operators = aggregates.get("operators") or {}
    if operators.get("rows"):
        lines += ["## mcoplib parameter dumps", ""]
        lines += _table(
            ["Function", "Calls", "Parameters", "Tensor params", "Bytes", "Bytes complete"],
            [
                [
                    row.get("function"),
                    row.get("calls"),
                    row.get("parameter_count"),
                    row.get("tensor_parameter_count"),
                    row.get("total_bytes"),
                    row.get("bytes_complete"),
                ]
                for row in operators.get("rows") or []
            ],
        )
        lines.append("")

    counters = aggregates.get("profiler_scope") or {}
    if counters.get("samples"):
        lines += ["## profilerScope counters", ""]
        lines += _table(
            ["Block", "Counter", "Count", "Sum", "Min", "Max", "Mean"],
            [
                [
                    row.get("block"),
                    row.get("counter"),
                    row.get("count"),
                    row.get("sum"),
                    row.get("min"),
                    row.get("max"),
                    row.get("mean"),
                ]
                for row in counters.get("samples") or []
            ],
        )
        lines.append("")

    msprobe = aggregates.get("msprobe") or {}
    if msprobe.get("dumps"):
        lines += ["## msprobe dumps", ""]
        lines += _table(
            ["Step", "Rank", "Task", "Level", "Tensor stats", "Overflow", "Data files", "File"],
            [
                [
                    row.get("step"),
                    row.get("rank"),
                    row.get("task"),
                    row.get("level"),
                    row.get("tensor_stat_count"),
                    row.get("overflow_count"),
                    row.get("tensor_data_files"),
                    row.get("file"),
                ]
                for row in msprobe.get("dumps") or []
            ],
        )
        lines.append("")

    compile_rows = aggregates.get("compile") or []
    if compile_rows:
        lines += ["## gpuBenchmark compile results", ""]
        lines += _table(
            ["Module", "Duration (ms)", "Exit code", "Succeeded", "File"],
            [
                [
                    row.get("module"),
                    row.get("duration_ms"),
                    row.get("exit_code"),
                    row.get("succeeded"),
                    row.get("file"),
                ]
                for row in compile_rows
            ],
        )
        lines.append("")

    structure = aggregates.get("structure")
    if isinstance(structure, dict):
        lines += ["## Structure mapping", ""]
        for key in (
            "status",
            "graph_id",
            "event_window_count",
            "status_counts",
        ):
            if key in structure:
                value = structure.get(key)
                if isinstance(value, dict):
                    value = json.dumps(value, ensure_ascii=False, sort_keys=True)
                lines.append(f"- {key}: {_fmt(value)}")
        lines.append(
            f"- unobserved_declared_count: "
            f"{len(structure.get('unobserved_declared') or [])}"
        )
        lines.append("")
        mappings = structure.get("mappings") or []
        if mappings:
            lines += _table(
                ["Event", "Node", "State", "Grade", "Evidence"],
                [
                    [
                        row.get("observed_id"),
                        row.get("node_id"),
                        row.get("state"),
                        row.get("grade"),
                        ", ".join(row.get("evidence") or []),
                    ]
                    for row in mappings
                ],
            )
            lines.append("")
        unobserved = structure.get("unobserved_declared") or []
        if unobserved:
            lines += ["### Unobserved declared nodes", ""]
            lines += _table(
                ["Node", "State", "Grade", "Evidence"],
                [
                    [
                        row.get("node_id"),
                        row.get("state"),
                        row.get("grade"),
                        ", ".join(row.get("evidence") or []),
                    ]
                    for row in unobserved
                ],
            )
            lines.append("")

    cohorts = aggregates.get("cohorts") or []
    if cohorts:
        lines += ["## Cohorts", ""]
        lines += _table(
            ["Cohort", "Targets", "Calls", "Mean ns", "p50 ns", "Busy union ns"],
            [
                [
                    row.get("id"),
                    ", ".join(row.get("node_ids") or []),
                    row.get("call_count"),
                    row.get("mean_ns"),
                    row.get("p50_ns"),
                    row.get("busy_union_ns"),
                ]
                for row in cohorts
            ],
        )
        lines.append("")
    return lines


def _render_compare_markdown(report: dict[str, Any]) -> list[str]:
    lines: list[str] = ["## Summary", ""]
    summary = report.get("summary") or {}
    for key in (
        "compared",
        "changed",
        "threshold_met",
        "missing_before",
        "missing_after",
        "missing_both",
        "scope_mismatch",
        "aligned_by_metric_key",
    ):
        if key in summary:
            lines.append(f"- {key}: {_fmt(summary[key])}")
    lines.append("")
    if report.get("before"):
        lines.append(f"- before: `{report.get('before')}`")
    if report.get("after"):
        lines.append(f"- after: `{report.get('after')}`")
    lines.append("")

    comparison = report.get("comparison") or []
    if comparison:
        lines += ["## Observation comparison", ""]
        lines += _table(
            [
                "Name",
                "Unit",
                "Before",
                "After",
                "Delta",
                "Delta %",
                "Status",
                "Aligned",
                "Scopes",
                "Threshold",
                "Reasons",
            ],
            [
                [
                    row.get("name"),
                    row.get("unit"),
                    row.get("before"),
                    row.get("after"),
                    row.get("delta"),
                    row.get("delta_pct"),
                    row.get("status"),
                    row.get("aligned_by"),
                    "; ".join(
                        part
                        for part in (
                            f"before={row.get('before_scope')}"
                            if row.get("before_scope")
                            else "",
                            f"after={row.get('after_scope')}"
                            if row.get("after_scope")
                            else "",
                        )
                        if part
                    )
                    or None,
                    row.get("threshold_met"),
                    "; ".join(
                        part
                        for part in (
                            f"before={row.get('before_reason')}" if row.get("before_reason") else "",
                            f"after={row.get('after_reason')}" if row.get("after_reason") else "",
                            f"missing={row.get('missing_reason')}"
                            if row.get("missing_reason")
                            else "",
                        )
                        if part
                    )
                    or None,
                ]
                for row in comparison
            ],
        )
        lines.append("")

    groups = report.get("groups") or []
    if groups:
        lines += ["## Benchmark group comparison", ""]
        lines += _table(
            ["Source", "Key", "Metric", "Unit", "Before", "After", "Delta %", "Status"],
            [
                [
                    row.get("source"),
                    _key_text(row.get("key")),
                    row.get("metric"),
                    row.get("unit"),
                    row.get("before"),
                    row.get("after"),
                    row.get("delta_pct"),
                    row.get("status"),
                ]
                for row in groups
            ],
        )
        lines.append("")
    lines += _render_core_comparison_markdown(report)
    return lines


def _render_core_comparison_markdown(report: dict[str, Any]) -> list[str]:
    core = report.get("core_comparison")
    if not isinstance(core, dict):
        return []
    lines = ["## Core comparison", ""]
    for key in ("status", "comparable", "partial"):
        if key in core:
            lines.append(f"- {key}: {_fmt(core[key])}")
    applicability = core.get("applicability")
    if isinstance(applicability, dict):
        for key in sorted(applicability):
            value = applicability[key]
            if isinstance(value, (str, int, float, bool)) or value is None:
                lines.append(f"- {key}: {_fmt(value)}")
    for label, codes in (
        ("reason_codes", core.get("reason_codes") or []),
        ("limitation_codes", core.get("limitation_codes") or []),
    ):
        if codes:
            lines.append(f"- {label}: {', '.join(str(code) for code in codes)}")
    lines.append("")
    return lines


def render_markdown(report: dict[str, Any]) -> str:
    kind = report.get("kind")
    lines = ["# MetaX Profiler Report", ""]
    meta = [
        ("Schema", report.get("schema")),
        ("Kind", kind),
        ("Generated", report.get("generated_at")),
        ("Root", report.get("root")),
        ("Unit", report.get("unit")),
    ]
    for label, value in meta:
        if value is not None:
            lines.append(f"- {label}: `{value}`")
    lines.append("")
    if kind == "inventory":
        lines += _render_inventory_markdown(report)
    elif kind == "compare":
        lines += _render_compare_markdown(report)
    else:
        lines += _render_analysis_markdown(report)
    warnings = report.get("warnings") or []
    if warnings:
        lines += ["## Warnings", ""]
        for warning in warnings:
            lines.append(f"- {warning}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Plain text
# ---------------------------------------------------------------------------


def _text_observation(observation: dict[str, Any]) -> str:
    value = observation.get("value")
    rendered = "N/A" if value is None else _fmt(value)
    suffix = ""
    if value is None and observation.get("reason"):
        suffix = f" ({observation.get('reason')})"
    if observation.get("qualified"):
        suffix += " [qualified]"
    return f"  - {observation.get('name')} = {rendered} {observation.get('unit') or ''}{suffix}"


def render_text(report: dict[str, Any]) -> str:
    kind = report.get("kind")
    lines = [
        "MetaX Profiler Report",
        f"schema: {report.get('schema')}",
        f"kind: {kind}",
    ]
    if report.get("root"):
        lines.append(f"root: {report.get('root')}")
    if report.get("unit"):
        lines.append(f"unit: {report.get('unit')}")
    if report.get("before"):
        lines.append(f"before: {report.get('before')}")
    if report.get("after"):
        lines.append(f"after: {report.get('after')}")
    lines.append("")

    summary = report.get("summary") or {}
    lines.append("Summary:")
    for key, value in summary.items():
        if key == "sources":
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            lines.append(f"  - {key}: {_fmt(value)}")
    lines.append("")

    sources = (
        summary.get("sources")
        if kind == "analysis"
        else [
            {
                "source": source.get("source"),
                "status": source.get("status"),
                "file_count": len(source.get("files") or []),
            }
            for source in report.get("sources") or []
        ]
    )
    if sources:
        lines.append("Sources:")
        for source in sources:
            lines.append(
                f"  - {source.get('source')}: {source.get('status')} "
                f"files={_fmt(source.get('file_count'))} "
                f"records={_fmt(source.get('record_count'))}"
            )
        lines.append("")

    env = report.get("env")
    if isinstance(env, dict):
        lines.append(
            f"Environment: bucket_key={env.get('bucket_key')} "
            f"fields={_fmt(env.get('fields_present'))}/{_fmt(env.get('fields_total'))}"
        )
    window = report.get("window")
    if isinstance(window, dict):
        lines.append(
            f"Window: mode={window.get('mode')} rank={_fmt(window.get('rank'))} "
            f"step_window={_fmt(window.get('step_window'))} "
            f"window_ms={_fmt(window.get('window_ms'))}"
        )
    revision = report.get("revision")
    if isinstance(revision, dict):
        lines.append(
            f"Revision: {_fmt(revision.get('revision'))} "
            f"commits={revision.get('commits') or {}}"
        )
    provenance = report.get("provenance")
    if isinstance(provenance, dict):
        manifest = provenance.get("manifest") or {}
        lines.append(
            f"Provenance: files={len(provenance.get('files') or [])} "
            f"manifest_verified={_fmt(manifest.get('verified'))} "
            f"manifest_mismatched={_fmt(manifest.get('mismatched'))}"
        )
    gaps = report.get("gaps") or []
    if gaps:
        lines.append(f"Gaps: {len(gaps)} reason-coded missing observations")
    if env or window or revision or provenance or gaps:
        lines.append("")

    observations = report.get("observations") or []
    if observations:
        lines.append("Observations:")
        lines.extend(_text_observation(observation) for observation in observations)
        lines.append("")

    aggregates = report.get("aggregates") or {}
    for row in (aggregates.get("benchmarks") or {}).get("rows") or []:
        lines.append(
            f"Benchmark {row.get('source')} {_key_text(row.get('key'))}: "
            f"gpu_time={_fmt(_stat(row.get('gpu_time')))} {row.get('gpu_time_unit') or ''} "
            f"records={_fmt(row.get('records'))}"
        )
    trace = aggregates.get("trace") or {}
    for row in trace.get("categories") or []:
        lines.append(
            f"Trace category {row.get('category')}: "
            f"{_fmt(row.get('gpu_time'))} {row.get('gpu_time_unit') or ''} "
            f"share={_fmt(row.get('share_pct'))}% calls={_fmt(row.get('calls'))}"
        )
    for row in trace.get("kernels") or []:
        lines.append(
            f"Kernel {row.get('kernel')}: {_fmt(row.get('gpu_time'))} "
            f"{row.get('gpu_time_unit') or ''} ({row.get('category')})"
        )
    structure = aggregates.get("structure")
    if isinstance(structure, dict):
        lines.append(
            f"Structure mapping: status={structure.get('status')} "
            f"events={_fmt(structure.get('event_window_count'))} "
            f"status_counts={structure.get('status_counts') or {}} "
            f"cohorts={len(structure.get('cohorts') or [])}"
        )
        for mapping in structure.get("mappings") or []:
            lines.append(
                f"  - {mapping.get('observed_id')} -> {mapping.get('node_id')} "
                f"state={mapping.get('state')} grade={mapping.get('grade')}"
            )
        for mapping in structure.get("unobserved_declared") or []:
            lines.append(
                f"  - declared {mapping.get('node_id')}: {mapping.get('state')}"
            )
    for cohort in aggregates.get("cohorts") or []:
        lines.append(
            f"Cohort {cohort.get('id')}: targets={cohort.get('node_ids')} "
            f"calls={_fmt(cohort.get('call_count'))} "
            f"mean_ns={_fmt(cohort.get('mean_ns'))}"
        )
    if aggregates.get("benchmarks") or aggregates.get("trace") or structure:
        lines.append("")

    comparison = report.get("comparison") or []
    if comparison:
        lines.append("Comparison:")
        for row in comparison:
            lines.append(
                f"  - {row.get('name')} [{row.get('unit')}]: "
                f"before={_fmt(row.get('before'))} after={_fmt(row.get('after'))} "
                f"delta_pct={_fmt(row.get('delta_pct'))} status={row.get('status')}"
            )
        lines.append("")
    groups = report.get("groups") or []
    if groups:
        lines.append("Benchmark groups:")
        for row in groups:
            lines.append(
                f"  - {row.get('source')} {_key_text(row.get('key'))} {row.get('metric')}: "
                f"before={_fmt(row.get('before'))} after={_fmt(row.get('after'))} "
                f"delta_pct={_fmt(row.get('delta_pct'))} status={row.get('status')}"
            )
        lines.append("")

    core = report.get("core_comparison")
    if isinstance(core, dict):
        lines.append("Core comparison:")
        for key in ("status", "comparable", "partial"):
            if key in core:
                lines.append(f"  - {key}: {_fmt(core[key])}")
        applicability = core.get("applicability")
        if isinstance(applicability, dict):
            for key in sorted(applicability):
                value = applicability[key]
                if isinstance(value, (str, int, float, bool)) or value is None:
                    lines.append(f"  - {key}: {_fmt(value)}")
        for label, codes in (
            ("reason_codes", core.get("reason_codes") or []),
            ("limitation_codes", core.get("limitation_codes") or []),
        ):
            if codes:
                lines.append(f"  - {label}: {', '.join(str(code) for code in codes)}")
        lines.append("")

    warnings = report.get("warnings") or []
    if warnings:
        lines.append("Warnings:")
        lines.extend(f"  - {warning}" for warning in warnings)
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Dispatch / IO
# ---------------------------------------------------------------------------


def _fit_compact(
    body: dict[str, Any], *, token_limit: int, stage: str, list_limit: int
) -> dict[str, Any] | None:
    """Return ``body`` with a truthful receipt when it fits, else None."""
    candidate = json.loads(json.dumps(body, ensure_ascii=False))
    estimate = token_budget.estimate_tokens(candidate)
    for _ in range(12):
        receipt = {
            "tokenizer": token_budget.TOKENIZER_ID,
            "token_estimate": estimate,
            "token_limit": int(token_limit),
            "within_budget": True,
            "stage": stage,
            "list_limit": int(list_limit),
        }
        candidate["receipt"] = receipt
        full = token_budget.estimate_tokens(candidate)
        if full == estimate:
            break
        estimate = full
    candidate["receipt"]["token_estimate"] = estimate
    candidate["receipt"]["within_budget"] = estimate <= int(token_limit)
    if not candidate["receipt"]["within_budget"]:
        return None
    return candidate


def compact_report(
    report: dict[str, Any],
    *,
    token_limit: int,
    list_limit: int = 20,
) -> dict[str, Any]:
    """Fit a report into an estimated token budget without faking values.

    The token estimate comes from :mod:`metax_mindie.profiler.token_budget`
    (a conservative byte-level upper bound), and the returned document carries
    its own receipt. Reduction is progressive and explicit: drop embedded
    source records, then source file detail, then optional blocks, and finally
    bound lists to ``list_limit``. If even the terminal document cannot fit,
    ``ValueError`` is raised; the function never reports ``within_budget=False``.
    """
    limit = int(token_limit)
    if limit < 32:
        raise ValueError("token budget must be >= 32")
    if list_limit < 1:
        raise ValueError("list_limit must be >= 1")
    base = json.loads(json.dumps(report, ensure_ascii=False))

    def without_records(document: dict[str, Any]) -> dict[str, Any]:
        out = json.loads(json.dumps(document, ensure_ascii=False))
        for source in out.get("sources") or []:
            if isinstance(source, dict) and isinstance(source.get("records"), list):
                source["records_omitted"] = len(source["records"])
                source["records"] = []
        return out

    def without_source_detail(document: dict[str, Any]) -> dict[str, Any]:
        out = without_records(document)
        for source in out.get("sources") or []:
            if isinstance(source, dict):
                source["files"] = source.get("files", [])[:list_limit]
        provenance = out.get("provenance")
        if isinstance(provenance, dict) and isinstance(provenance.get("files"), list):
            provenance["files_total"] = len(provenance["files"])
            provenance["files"] = provenance["files"][:list_limit]
        return out

    def bounded_lists(document: dict[str, Any]) -> dict[str, Any]:
        out = without_source_detail(document)
        for key in ("observations", "gaps", "warnings", "cohorts"):
            if isinstance(out.get(key), list):
                out[f"{key}_total"] = len(out[key])
                out[key] = out[key][:list_limit]
        aggregates = out.get("aggregates")
        if isinstance(aggregates, dict):
            for name, block in list(aggregates.items()):
                if not isinstance(block, dict):
                    continue
                for key in ("rows", "categories", "kernels", "idle_gaps", "records"):
                    if isinstance(block.get(key), list):
                        block[f"{key}_total"] = len(block[key])
                        block[key] = block[key][:list_limit]
        if isinstance(out.get("groups"), list):
            out["groups_total"] = len(out["groups"])
            out["groups"] = out["groups"][:list_limit]
        if isinstance(out.get("window_accounting"), list):
            out["window_accounting_total"] = len(out["window_accounting"])
            out["window_accounting"] = out["window_accounting"][:list_limit]
        return out

    def essential(document: dict[str, Any]) -> dict[str, Any]:
        out = bounded_lists(document)
        for key in (
            "sources",
            "window_accounting",
            "semantic_block_breakdown",
            "step_accounting",
            "revision",
            "cross_rank",
            "wait_provenance",
            "structure_mapping",
        ):
            out.pop(key, None)
        aggregates = out.get("aggregates")
        if isinstance(aggregates, dict):
            out["aggregates"] = {
                key: aggregates[key]
                for key in ("trace", "benchmarks", "operators")
                if key in aggregates
            }
        return out

    def terminal(
        document: dict[str, Any], observation_limit: int
    ) -> dict[str, Any]:
        return {
            "schema": document.get("schema"),
            "kind": document.get("kind"),
            "root": document.get("root"),
            "unit": document.get("unit"),
            "generated_at": document.get("generated_at"),
            "summary": document.get("summary"),
            "observations": (document.get("observations") or [])[:observation_limit],
            "gaps": (document.get("gaps") or [])[:observation_limit],
            "gaps_total": len(document.get("gaps") or []),
            "observations_total": len(document.get("observations") or []),
        }

    stages = (
        ("full", lambda doc: doc),
        ("without_records", without_records),
        ("without_source_detail", without_source_detail),
        ("bounded_lists", bounded_lists),
        ("essential", essential),
    )
    for name, transform in stages:
        candidate = _fit_compact(
            transform(base),
            token_limit=limit,
            stage=name,
            list_limit=list_limit,
        )
        if candidate is not None:
            return candidate
    for observation_limit in (list_limit, 8, 4, 2, 1, 0):
        candidate = _fit_compact(
            terminal(base, observation_limit),
            token_limit=limit,
            stage="terminal",
            list_limit=observation_limit,
        )
        if candidate is not None:
            return candidate
    minimal = {
        "schema": base.get("schema"),
        "kind": base.get("kind"),
        "root": base.get("root"),
        "unit": base.get("unit"),
        "generated_at": base.get("generated_at"),
    }
    candidate = _fit_compact(
        minimal, token_limit=limit, stage="minimal", list_limit=0
    )
    if candidate is not None:
        return candidate
    raise ValueError(
        f"report cannot be represented within {limit} estimated tokens"
    )


def render(report: dict[str, Any], fmt: str = "markdown") -> str:
    fmt = str(fmt or "markdown").strip().lower()
    if fmt in {"markdown", "md"}:
        return render_markdown(report)
    if fmt in {"text", "txt"}:
        return render_text(report)
    if fmt == "json":
        return json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    raise ValueError(f"unsupported report format {fmt!r}; use one of {FORMATS}")


def write_report(report: dict[str, Any], path: Path, fmt: str = "json") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if str(fmt).lower() == "json":
        path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        path.write_text(render(report, fmt), encoding="utf-8")
    return path


__all__ = [
    "FORMATS",
    "compact_report",
    "load_report",
    "render",
    "render_markdown",
    "render_text",
    "write_report",
]
