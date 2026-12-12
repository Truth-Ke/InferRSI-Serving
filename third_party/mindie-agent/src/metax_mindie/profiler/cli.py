"""``metax-profiler`` command line interface.

Subcommands align with the profiler section of the plan:

``inventory``
    list detected artifacts per data source,
``analyze``
    parse a profile root and emit a ``metax-profile-report/1`` analysis
    document (optionally written with ``--output``),
``compare``
    diff two analysis reports by observation name and benchmark group,
``report``
    re-render an existing report as Markdown, text or JSON.

The module is also callable through ``metax-mindie profiler ...``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .analyze import analyze as run_analysis
from .capture import ACTIONS, run_capture_http
from .compare import compare_reports
from .correlate import correlate_root
from .doctor import render_document as render_diagnostic
from .doctor import run_doctor, version_document
from .events import ProfilerError
from .inventory import build_inventory
from .op_inspect import inspect_op, inspect_op_abi, repro_op
from .report import FORMATS, compact_report, load_report, render, write_report
from .sim_bridge import export_sim_case
from .sources import DURATION_UNITS, SOURCE_NAMES
from .sql import run_sql


def _add_format(parser: argparse.ArgumentParser, default: str) -> None:
    parser.add_argument(
        "--format",
        choices=list(FORMATS),
        default=default,
        help=f"stdout rendering format (default: {default})",
    )


def _add_output(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output",
        help="write the report to this path (inventory/analyze write JSON; "
        "compare/report follow --format)",
    )


def _artifact_format(path: str, fmt: str, *, default_json: bool) -> str:
    """Choose a file format from the output suffix first, then the flag."""
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix in {".md", ".markdown"}:
        return "markdown"
    if suffix == ".txt":
        return "text"
    return "json" if default_json else fmt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metax-profiler",
        description="MetaX MindIE profiler: inventory, analyze, compare, report, sql, kernels, export-sim-case, correlate, capture, inspect-op, version, doctor",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inventory = subparsers.add_parser(
        "inventory", help="detect profiler artifacts under a root"
    )
    inventory.add_argument("--root", required=True, help="profile root (file or directory)")
    inventory.add_argument(
        "--source",
        default="auto",
        help=f"source filter (default: auto); aliases include csv/json/trace or {', '.join(SOURCE_NAMES)}",
    )
    inventory.add_argument("--max-files", type=int, default=20000, help="scan cap")
    inventory.add_argument(
        "--category-patterns",
        default=None,
        help="category pattern document/list used for validation and report metadata",
    )
    _add_output(inventory)
    _add_format(inventory, "text")
    inventory.set_defaults(func=_cmd_inventory)

    analyze = subparsers.add_parser(
        "analyze", help="parse a profile root and build an analysis report"
    )
    analyze.add_argument("--root", required=True, help="profile root (file or directory)")
    analyze.add_argument(
        "--source",
        default="auto",
        help="auto | csv | json | trace | mxbench | mcoplib_param_dump | "
        "gpu_benchmark | profiler_scope | torch_trace | msprobe",
    )
    analyze.add_argument("--rank", type=int, default=None, help="rank filter")
    analyze.add_argument(
        "--step-window",
        type=int,
        default=None,
        help="use the last N profiler steps / msprobe step directories",
    )
    analyze.add_argument(
        "--window",
        dest="window_ms",
        type=float,
        default=None,
        help="use the last N milliseconds of the trace span",
    )
    analyze.add_argument(
        "--full-range", action="store_true", help="disable step/window filtering"
    )
    analyze.add_argument(
        "--auto-step", action="store_true", help="use the last profiler step"
    )
    analyze.add_argument(
        "--unit", choices=list(DURATION_UNITS), default="ms", help="duration unit"
    )
    analyze.add_argument("--top", type=int, default=20, help="top aggregate rows")
    analyze.add_argument(
        "--group-by",
        choices=["variant", "kernel"],
        default="variant",
        help="benchmark grouping",
    )
    analyze.add_argument(
        "--structure",
        dest="include_structure",
        action="store_true",
        help="map trace occurrences onto a declared metax-model-structure/1 document",
    )
    analyze.add_argument(
        "--structure-path",
        default=None,
        help="declared structure JSON (metax-model-structure/1)",
    )
    analyze.add_argument(
        "--sim-case", default=None, help="sim case / structure document path"
    )
    analyze.add_argument(
        "--bindings",
        default=None,
        help="explicit bindings JSON (metax-profile-bindings/1) or, when "
        "--structure is set and no --structure-path is given, the structure document",
    )
    analyze.add_argument(
        "--case",
        default=None,
        help="five-key Case JSON used for the environment fingerprint",
    )
    analyze.add_argument(
        "--env-json",
        dest="env",
        default=None,
        help="metax-bench-env/1 document or a static-values JSON mapping",
    )
    analyze.add_argument(
        "--revision",
        default=None,
        help="repository revision recorded in the report provenance",
    )
    analyze.add_argument("--hash", action="store_true", help="include signature hashes")
    analyze.add_argument(
        "--idle-gap-ms",
        dest="gap_ms",
        type=float,
        default=5.0,
        help="report trace idle gaps at least this long (ms)",
    )
    analyze.add_argument("--max-files", type=int, default=20000, help="scan cap")
    analyze.add_argument(
        "--records-sidecar",
        default=None,
        help="write all source records to this JSON artifact; the report keeps "
        "at most --top records per source and references the sidecar digest",
    )
    analyze.add_argument(
        "--category-patterns",
        default=None,
        help="category pattern document/list (shipped document shape: patterns[])",
    )
    analyze.add_argument(
        "--straggler-policy",
        default=None,
        help="JSON policy mapping with min_skew_ms, entry_skew_share_threshold, "
        "tight_exit_ratio_threshold, tight_exit_floor_ms, victim_lead_share "
        "(and optional transport_floors_gbps); no classification without it",
    )
    _add_output(analyze)
    _add_format(analyze, "text")
    analyze.set_defaults(func=_cmd_analyze)

    compare = subparsers.add_parser(
        "compare", help="compare two analysis reports"
    )
    compare.add_argument("before", help="baseline analysis report JSON")
    compare.add_argument("after", help="current analysis report JSON")
    compare.add_argument(
        "--min-delta-pct",
        type=float,
        default=0.0,
        help="mark |delta %%| at/above this value (display only)",
    )
    compare.add_argument("--top", type=int, default=50, help="top comparison rows")
    _add_output(compare)
    _add_format(compare, "text")
    compare.set_defaults(func=_cmd_compare)

    report = subparsers.add_parser(
        "report", help="render an existing metax-profile-report/1 document"
    )
    report.add_argument("--input", required=True, help="report JSON path")
    report.add_argument(
        "--token-budget",
        type=int,
        default=None,
        help="fit the report to this estimated token budget (token_budget receipt)",
    )
    report.add_argument(
        "--token-budget-list-limit",
        type=int,
        default=20,
        help="per-list cap used by --token-budget (default: 20)",
    )
    _add_output(report)
    _add_format(report, "markdown")
    report.set_defaults(func=_cmd_report)

    sql = subparsers.add_parser(
        "sql",
        help="run one bounded read-only query against a profiler SQLite capture",
    )
    sql.add_argument("db", help="existing profiler SQLite database (opened read-only)")
    sql.add_argument("--query", required=True, help="one SELECT/WITH/EXPLAIN/VALUES statement")
    sql.add_argument("--limit", type=int, default=50, help="row limit (default: 50)")
    sql.add_argument(
        "--timeout", type=float, default=10.0, help="query deadline in seconds"
    )
    sql.add_argument(
        "--no-resolve-strings",
        action="store_true",
        help="keep raw string ids without _resolved companion columns",
    )
    _add_output(sql)
    _add_format(sql, "json")
    sql.set_defaults(func=_cmd_sql)

    kernels = subparsers.add_parser(
        "kernels", help="top-kernel view from an analysis report"
    )
    kernels.add_argument("--input", required=True, help="analysis report JSON")
    kernels.add_argument("--top", type=int, default=30, help="top kernel rows")
    _add_output(kernels)
    _add_format(kernels, "json")
    kernels.set_defaults(func=_cmd_kernels)

    export = subparsers.add_parser(
        "export-sim-case",
        help="export measured profiler data as a schema-valid Sim Case",
    )
    export.add_argument("--input", required=True, help="analysis report JSON")
    export.add_argument(
        "--machine",
        default=None,
        help="machine JSON object or JSON file; defaults to the report case machine",
    )
    export.add_argument(
        "--model",
        default=None,
        help="model JSON object or JSON file; defaults to the report case model",
    )
    export.add_argument("--workload", default=None, help="declared workload JSON")
    export.add_argument("--runtime", default=None, help="declared runtime JSON")
    export.add_argument("--slo", default=None, help="declared SLO JSON")
    export.add_argument("--output", default=None, help="write the Case JSON here")
    export.set_defaults(func=_cmd_export_sim_case)

    capture = subparsers.add_parser(
        "capture", help="call the serving profiler HTTP control API"
    )
    capture_transports = capture.add_subparsers(
        dest="capture_transport", required=True
    )
    http_capture = capture_transports.add_parser(
        "http", help="HTTP profile-control transport"
    )
    capture_actions = http_capture.add_subparsers(
        dest="capture_action", required=True
    )
    for action in ACTIONS:
        action_parser = capture_actions.add_parser(
            action, help=f"POST the {action.replace('_', ' ')} control call"
        )
        action_parser.add_argument(
            "--endpoint",
            default=None,
            help="serving base URL, e.g. http://127.0.0.1:30000 "
            "(default: $METAX_MINDIE_PROFILE_ENDPOINT)",
        )
        action_parser.add_argument("--output-dir", default=None, help="trace output directory")
        action_parser.add_argument("--profile-id", default=None, help="trace/profile id")
        action_parser.add_argument(
            "--activities",
            default=None,
            help="comma-separated activities, e.g. CPU,GPU",
        )
        action_parser.add_argument(
            "--gear",
            choices=["fast", "deep"],
            default=None,
            help="fast: CPU/GPU without stacks/shapes; deep: with stacks and shapes",
        )
        action_parser.add_argument(
            "--body", default=None, help="extra start-profile JSON object or JSON file"
        )
        action_parser.add_argument(
            "--timeout", type=float, default=60.0, help="HTTP timeout seconds"
        )
        _add_output(action_parser)
        _add_format(action_parser, "json")
        action_parser.set_defaults(func=_cmd_capture)

    correlate = subparsers.add_parser(
        "correlate", help="CPU-op -> GPU-kernel correlation using External id"
    )
    correlate.add_argument("--root", required=True, help="trace file or directory")
    correlate.add_argument("--rank", type=int, default=None, help="rank filter")
    correlate.add_argument("--top", type=int, default=50, help="top correlated rows")
    correlate.add_argument("--max-files", type=int, default=20000, help="scan cap")
    correlate.add_argument(
        "--max-events", type=int, default=None, help="per-trace event cap"
    )
    _add_output(correlate)
    _add_format(correlate, "text")
    correlate.set_defaults(func=_cmd_correlate)

    for name, help_text in (
        ("inspect-op", "show observed mcoplib parameter dumps for one operator"),
        ("inspect-op-abi", "show the observed call ABI per mcoplib operator"),
        ("repro-op", "build a deterministic single-operator repro recipe"),
    ):
        inspect = subparsers.add_parser(name, help=help_text)
        inspect.add_argument("--root", required=True, help="mcoplib param-dump root")
        inspect.add_argument("--function", default=None, help="operator/function filter")
        inspect.add_argument("--top", type=int, default=20, help="top rows")
        inspect.add_argument(
            "--call-index", type=int, default=None, help="call index for repro-op"
        )
        inspect.add_argument("--max-files", type=int, default=20000, help="scan cap")
        inspect.add_argument(
            "--max-value-chars", type=int, default=4096, help="value excerpt cap"
        )
        _add_output(inspect)
        _add_format(inspect, "json")
        inspect.set_defaults(func=_cmd_inspect_op, inspect_command=name)

    version = subparsers.add_parser(
        "version", help="print profiler version and runtime details"
    )
    _add_format(version, "json")
    version.set_defaults(func=_cmd_version)

    doctor = subparsers.add_parser(
        "doctor", help="check profiler dependencies, data and optional tools"
    )
    _add_format(doctor, "json")
    doctor.set_defaults(func=_cmd_doctor)

    return parser


def _json_argument(value: str, label: str) -> Any:
    """Parse an inline JSON object or a JSON file path for a CLI argument."""
    path = Path(value)
    if path.is_file():
        text = path.read_text(encoding="utf-8-sig")
    else:
        text = value
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"{label} is not valid JSON or a JSON file: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must be a JSON object")
    return parsed


def _table_lines(headers: list[str], rows: list[list[Any]]) -> list[str]:
    def cell(value: Any) -> str:
        if value is None:
            return "N/A"
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(cell(item) for item in row) + " |")
    return lines


def _render_tabular(
    document: dict[str, Any], columns: list[str], rows: list[dict[str, Any]], fmt: str
) -> str:
    if fmt == "json":
        return json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    if fmt == "markdown":
        lines = [f"# {document.get('kind', 'view')}", ""]
        lines += _table_lines(columns, [[row.get(column) for column in columns] for row in rows])
        return "\n".join(lines).rstrip() + "\n"
    lines = [f"{document.get('schema')} ({document.get('kind')})", ""]
    lines.append("\t".join(columns))
    for row in rows:
        lines.append("\t".join("N/A" if row.get(column) is None else str(row.get(column)) for column in columns))
    return "\n".join(lines).rstrip() + "\n"


def _kernel_view(report: dict[str, Any], *, top: int) -> dict[str, Any]:
    trace = (report.get("aggregates") or {}).get("trace") or {}
    raw_rows = trace.get("kernels") if isinstance(trace, dict) else None
    kernel_rows = [row for row in (raw_rows or []) if isinstance(row, dict)]

    def primary(row: dict[str, Any]) -> float:
        value = row.get("gpu_time")
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0

    ordered = sorted(kernel_rows, key=primary, reverse=True)
    selected = ordered[: max(0, int(top))] if top and top > 0 else ordered
    columns = ["kernel", "category", "gpu_time", "gpu_time_unit", "calls", "traces", "qualified"]
    return {
        "schema": "metax-profiler-kernels/1",
        "kind": "kernels",
        "source_report": str(report.get("root") or ""),
        "source_kind": report.get("kind"),
        "unit": report.get("unit"),
        "row_count": len(ordered),
        "top": top,
        "rows": [{column: row.get(column) for column in columns} for row in selected],
        "warnings": list(report.get("warnings") or []),
    }


def _cmd_inventory(args: argparse.Namespace) -> int:
    document = build_inventory(
        Path(args.root),
        source=args.source,
        max_files=args.max_files,
        category_patterns=args.category_patterns,
    )
    if args.output:
        write_report(
            document,
            Path(args.output),
            _artifact_format(args.output, args.format, default_json=True),
        )
    sys.stdout.write(render(document, args.format))
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    document = run_analysis(
        Path(args.root),
        source=args.source,
        rank=args.rank,
        step_window=args.step_window,
        window_ms=args.window_ms,
        full_range=args.full_range,
        auto_step=args.auto_step,
        unit=args.unit,
        top=args.top,
        group_by=args.group_by,
        include_structure=bool(
            args.include_structure
            or args.structure_path
            or args.sim_case
            or args.bindings
        ),
        structure_path=args.structure_path,
        sim_case=args.sim_case,
        bindings=args.bindings,
        case=args.case,
        env=args.env,
        revision=args.revision,
        include_hash=args.hash,
        gap_ms=args.gap_ms,
        max_files=args.max_files,
        category_patterns=args.category_patterns,
        records_sidecar=args.records_sidecar,
        straggler_policy=args.straggler_policy,
    )
    if args.output:
        write_report(
            document,
            Path(args.output),
            _artifact_format(args.output, args.format, default_json=True),
        )
    sys.stdout.write(render(document, args.format))
    errored = [
        source.get("source")
        for source in document.get("sources") or []
        if source.get("status") == "error"
    ]
    if errored:
        print(
            "error: malformed source data for " + ", ".join(str(item) for item in errored),
            file=sys.stderr,
        )
        return 2
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    document = compare_reports(
        Path(args.before),
        Path(args.after),
        min_delta_pct=args.min_delta_pct,
        top=args.top,
    )
    if args.output:
        write_report(
            document,
            Path(args.output),
            _artifact_format(args.output, args.format, default_json=False),
        )
    sys.stdout.write(render(document, args.format))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    document = load_report(Path(args.input))
    if args.token_budget is not None:
        document = compact_report(
            document,
            token_limit=args.token_budget,
            list_limit=args.token_budget_list_limit,
        )
    if args.output:
        write_report(
            document,
            Path(args.output),
            _artifact_format(args.output, args.format, default_json=False),
        )
    sys.stdout.write(render(document, args.format))
    return 0


def _cmd_sql(args: argparse.Namespace) -> int:
    document = run_sql(
        args.db,
        args.query,
        limit=args.limit,
        timeout_s=args.timeout,
        resolve_strings=not args.no_resolve_strings,
    )
    text = _render_tabular(
        document,
        [str(column) for column in document.get("columns") or []],
        [row for row in document.get("rows") or [] if isinstance(row, dict)],
        args.format,
    )
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


def _cmd_kernels(args: argparse.Namespace) -> int:
    report = load_report(Path(args.input))
    document = _kernel_view(report, top=args.top)
    columns = [
        "kernel",
        "category",
        "gpu_time",
        "gpu_time_unit",
        "calls",
        "traces",
        "qualified",
    ]
    text = _render_tabular(document, columns, document["rows"], args.format)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


def _cmd_export_sim_case(args: argparse.Namespace) -> int:
    report = load_report(Path(args.input))
    case = report.get("case") if isinstance(report.get("case"), dict) else {}
    machine = (
        _json_argument(args.machine, "--machine")
        if args.machine is not None
        else case.get("machine")
    )
    model = (
        _json_argument(args.model, "--model")
        if args.model is not None
        else case.get("model")
    )
    if not isinstance(machine, dict) or not machine.get("sku"):
        raise ValueError(
            "export-sim-case requires --machine with a non-empty sku "
            "(no machine is present in the report case)"
        )
    if not isinstance(model, dict) or not model.get("name"):
        raise ValueError(
            "export-sim-case requires --model with a non-empty name "
            "(no model is present in the report case)"
        )
    optional = {
        "workload": _json_argument(args.workload, "--workload")
        if args.workload is not None
        else None,
        "runtime": _json_argument(args.runtime, "--runtime")
        if args.runtime is not None
        else None,
        "slo": _json_argument(args.slo, "--slo") if args.slo is not None else None,
    }
    payload = export_sim_case(
        report,
        machine=machine,
        model=model,
        output=args.output,
        **optional,
    )
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return 0


def _diagnostic_text(document: dict[str, Any], keys: list[str] | None = None) -> str:
    lines = [
        f"{document.get('schema')} ({document.get('kind')}) "
        f"status={document.get('status')}"
    ]
    for key in keys or []:
        if key in document:
            lines.append(f"{key}: {json.dumps(document[key], ensure_ascii=False)}")
    if document.get("reason"):
        lines.append(f"reason: {document['reason']}")
    return "\n".join(lines) + "\n"


def _cmd_capture(args: argparse.Namespace) -> int:
    body = _json_argument(args.body, "--body") if args.body is not None else None
    document = run_capture_http(
        args.capture_action,
        endpoint=args.endpoint,
        output_dir=args.output_dir,
        profile_id=args.profile_id,
        activities=args.activities,
        gear=args.gear,
        body=body,
        timeout_s=args.timeout,
    )
    text = (
        json.dumps(document, ensure_ascii=False, indent=2) + "\n"
        if args.format == "json"
        else _diagnostic_text(
            document, ["action", "endpoint", "http_status", "elapsed_ms", "error"]
        )
    )
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0 if document["status"] == "completed" else 1


def _cmd_correlate(args: argparse.Namespace) -> int:
    document = correlate_root(
        Path(args.root),
        rank=args.rank,
        max_files=args.max_files,
        max_events=args.max_events,
        top=args.top,
    )
    rows = [
        {
            "trace": trace.get("trace"),
            "cpu_op": row.get("cpu_op"),
            "external_id": row.get("external_id"),
            "gpu_kernel_count": row.get("gpu_kernel_count"),
            "gpu_time_us": row.get("gpu_time_us"),
            "match_basis": row.get("match_basis"),
        }
        for trace in document.get("traces") or []
        for row in trace.get("rows") or []
    ]
    view = {
        "schema": document.get("schema"),
        "kind": document.get("kind"),
        "status": document.get("status"),
        "reason": document.get("reason"),
        "summary": document.get("summary"),
        "rows": rows,
        "warnings": document.get("warnings"),
    }
    columns = [
        "trace",
        "cpu_op",
        "external_id",
        "gpu_kernel_count",
        "gpu_time_us",
        "match_basis",
    ]
    text = _render_tabular(document if args.format == "json" else view, columns, rows, args.format)
    if args.format == "json":
        text = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


def _cmd_inspect_op(args: argparse.Namespace) -> int:
    common = {
        "function": args.function,
        "max_files": args.max_files,
        "max_value_chars": args.max_value_chars,
    }
    if args.inspect_command == "inspect-op":
        document = inspect_op(Path(args.root), top=args.top, **common)
    elif args.inspect_command == "inspect-op-abi":
        document = inspect_op_abi(Path(args.root), top=args.top, **common)
    else:
        document = repro_op(
            Path(args.root), call_index=args.call_index, **common
        )
    if args.format == "json":
        text = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    else:
        text = _diagnostic_text(
            document,
            ["function", "call_count_selected", "registry_status", "replay"],
        )
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


def _cmd_version(args: argparse.Namespace) -> int:
    document = version_document()
    text = (
        json.dumps(document, ensure_ascii=False, indent=2) + "\n"
        if args.format == "json"
        else _diagnostic_text(document, ["version", "python", "platform"])
    )
    sys.stdout.write(text)
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    document = run_doctor()
    text = (
        render_diagnostic(document, "json")
        if args.format == "json"
        else render_diagnostic(document, "text")
    )
    sys.stdout.write(text)
    return 0 if document.get("status") == "ok" else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except ProfilerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
