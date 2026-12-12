"""``metax-debugger`` command line.

Commands:
- ``triage`` decodes discovered or explicit MACA/framework logs.
- ``decode-code`` resolves a stable ``MXTR-*`` code from the YAML catalog.
- ``precision`` forwards to the separately owned precision package.
- ``graph`` probes MXMACA Graph availability and evaluates a capture guard.

All triage and graph output is JSON-ready; ``--json`` emits a single document.
Importing this module creates no device context.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from metax_mindie.contracts.schema import DEBUG_TRIAGE_CODE, DEBUG_TRIAGE_REPORT

from .graph.mxmaca import (
    format_availability,
    format_guard,
    guard_graph,
    probe_graph_availability,
)
from .remote_guide import build_remote_guide, format_remote_guide
from .triage.engine import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_HITS_PER_CODE,
    LogSourceError,
    TriageEngine,
    discover_log_sources,
    entry_to_dict,
    filter_window,
    read_log_tail,
    select_latest,
)
from .triage.loader import TriageDataError

TRIAGE_REPORT_SCHEMA = DEBUG_TRIAGE_REPORT
TRIAGE_CODE_SCHEMA = DEBUG_TRIAGE_CODE


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False))


def _format_entry(entry: dict) -> str:
    lines = [
        f"{entry['code']} [{entry['severity']}] {entry['title']}",
        f"  domain: {entry['domain']} / subsystem: {entry['subsystem']} / confidence: {entry['confidence']}",
        "  triggers:",
    ]
    for trigger in entry["triggers"]:
        description = f"  # {trigger['description']}" if trigger["description"] else ""
        lines.append(f"    - {trigger['pattern']}{description}")
    lines.append("  workarounds:")
    lines.extend(f"    - {item}" for item in entry["workarounds"])
    lines.append("  provenance:")
    lines.extend(f"    - {item['source']}" for item in entry["provenance"])
    if entry.get("conditions"):
        lines.append(f"  conditions: {entry['conditions']}")
    if entry["notes"]:
        lines.append(f"  notes: {entry['notes']}")
    return "\n".join(lines)


def _parse_stack(pairs: Sequence[str], sku: str | None) -> dict[str, str]:
    facts: dict[str, str] = {}
    for raw in pairs:
        text = str(raw).strip()
        if not text:
            continue
        if "=" not in text:
            raise ValueError(f"--stack expects KEY=VALUE, got {text!r}")
        key, value = text.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            raise ValueError(f"--stack expects a non-empty KEY=VALUE, got {text!r}")
        facts[key] = value
    if sku is not None:
        sku_text = str(sku).strip()
        if not sku_text:
            raise ValueError("--sku must be non-empty")
        facts["sku"] = sku_text
    return facts


def _load_engine(
    table_dir: str | None, max_hits: int, facts: dict[str, str] | None = None
) -> TriageEngine:
    return TriageEngine.from_tables(
        table_dir, max_hits_per_code=max_hits, facts=facts
    )


def _cmd_triage(ns: argparse.Namespace) -> int:
    try:
        facts = _parse_stack(ns.stack, ns.sku)
        engine = _load_engine(ns.table_dir, ns.max_hits, facts)
    except (TriageDataError, ValueError) as exc:
        print(f"triage tables error: {exc}", file=sys.stderr)
        return 2

    try:
        sources = discover_log_sources(
            files=ns.log,
            dirs=ns.log_dir,
            pid=ns.pid,
            window_sec=ns.window_sec,
            recursive=ns.recursive,
        )
    except LogSourceError as exc:
        print(f"triage source error: {exc}", file=sys.stderr)
        return 2

    if ns.latest:
        latest = select_latest(sources)
        sources = [latest] if latest is not None else []

    if not sources:
        payload = {
            "schema": TRIAGE_REPORT_SCHEMA,
            "status": "N/A",
            "reason_code": "NO_LOG_SOURCES",
            "detail": (
                "no MACA log sources found; pass --log/--log-dir/--pid or set "
                "METAX_MINDIE_DEBUGGER_LOG_DIRS"
            ),
            "stack": facts,
            "sources": [],
            "findings": [],
            "count": 0,
        }
        if ns.json:
            _print_json(payload)
        else:
            print(f"N/A: {payload['detail']}")
        return 0

    source_records: list[dict] = []
    findings = []
    for source in sources:
        record = source.to_dict()
        try:
            text = read_log_tail(source.path, ns.max_bytes)
        except (OSError, ValueError) as exc:
            if source.origin == "file":
                print(f"triage source error: {exc}", file=sys.stderr)
                return 2
            record["error"] = str(exc)
            source_records.append(record)
            continue
        text = filter_window(text, ns.window_sec)
        decoded = engine.decode_text(text, source=str(source.path))
        record["lines"] = len(text.splitlines())
        record["findings"] = len(decoded)
        source_records.append(record)
        findings.extend(decoded)

    payload = {
        "schema": TRIAGE_REPORT_SCHEMA,
        "status": "DECODED" if findings else "NO_MATCH",
        "stack": facts,
        "sources": source_records,
        "findings": [finding.to_dict() for finding in findings],
        "count": len(findings),
    }
    if ns.json:
        _print_json(payload)
        return 0

    if not findings:
        scanned = sum(record.get("lines", 0) for record in source_records)
        print(
            f"NO_MATCH: scanned {scanned} line(s) from {len(source_records)} source(s); "
            "no known MACA error signature matched."
        )
        return 0
    for finding in findings:
        print(f"{finding.code} [{finding.severity}] {finding.title}")
        print(f"  {finding.source}:{finding.line}")
        print(f"  match: {finding.excerpt}")
        print(f"  workaround: {finding.workarounds[0]}")
        if len(finding.workarounds) > 1:
            for extra in finding.workarounds[1:]:
                print(f"              {extra}")
        print()
    print(f"{len(findings)} finding(s) in {len(source_records)} source(s).")
    return 0


def _cmd_decode_code(ns: argparse.Namespace) -> int:
    try:
        engine = _load_engine(ns.table_dir, DEFAULT_MAX_HITS_PER_CODE)
    except (TriageDataError, ValueError) as exc:
        print(f"triage tables error: {exc}", file=sys.stderr)
        return 2

    entries: list[dict] = []
    unknown: list[dict] = []
    for raw_code in ns.codes:
        code = raw_code.strip().upper()
        entry = engine.get(code)
        if entry is None:
            unknown.append(
                {
                    "code": code,
                    "status": "N/A",
                    "reason_code": "UNKNOWN_CODE",
                    "detail": "code is not present in the triage catalog",
                }
            )
            continue
        entries.append(entry_to_dict(entry))

    payload = {
        "schema": TRIAGE_CODE_SCHEMA,
        "entries": entries,
        "unknown": unknown,
    }
    if ns.json:
        _print_json(payload)
    else:
        for entry in entries:
            print(_format_entry(entry))
            print()
        for item in unknown:
            print(f"N/A: unknown triage code {item['code']} (UNKNOWN_CODE)")
    return 1 if unknown else 0


def _cmd_precision(ns: argparse.Namespace) -> int:
    forwarded = list(ns.args)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    from .precision.cli import main as precision_main

    return int(precision_main(forwarded) or 0)


def _cmd_graph(ns: argparse.Namespace) -> int:
    command = ns.graph_command or "inspect"
    if command == "guard":
        report = guard_graph(require_capture=ns.require_capture, runtime_lib=ns.runtime_lib)
        if ns.json:
            _print_json(report)
        else:
            print(format_guard(report))
        return 0 if report["verdict"] == "PASS" else 1

    availability = probe_graph_availability(runtime_lib=ns.runtime_lib)
    if ns.json:
        _print_json(availability.to_dict())
    else:
        print(format_availability(availability))
    return 0


def _cmd_remote_guide(ns: argparse.Namespace) -> int:
    payload = build_remote_guide(
        host=ns.host,
        container=ns.container,
        log_path=ns.log,
        table_dir=ns.table_dir,
    )
    if ns.json:
        _print_json(payload)
    else:
        print(format_remote_guide(payload))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metax-debugger",
        description="MetaX MACA fault triage, precision delegation and MXMACA Graph tools.",
    )
    subparsers = parser.add_subparsers(dest="command")

    triage = subparsers.add_parser(
        "triage", help="decode MACA/framework logs against the triage tables"
    )
    triage.add_argument("--log", action="append", default=[], metavar="PATH", help="explicit log file")
    triage.add_argument(
        "--log-dir", action="append", default=[], metavar="DIR", help="scan a log directory"
    )
    triage.add_argument("--pid", type=int, help="discover logs from a process PID")
    triage.add_argument(
        "--latest", action="store_true", help="only decode the most recently modified source"
    )
    triage.add_argument(
        "--window-sec",
        type=float,
        help="file recency window and line timestamp window in seconds",
    )
    triage.add_argument(
        "--max-bytes", type=int, default=DEFAULT_MAX_BYTES, help="tail bytes per source"
    )
    triage.add_argument(
        "--max-hits",
        type=int,
        default=DEFAULT_MAX_HITS_PER_CODE,
        help="maximum findings per code",
    )
    triage.add_argument("--recursive", action="store_true", help="scan log directories recursively")
    triage.add_argument(
        "--stack",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="stack fact for version/SKU conditions; repeatable (for example vllm_metax=0.29.0)",
    )
    triage.add_argument("--sku", help="GPU SKU fact for SKU-conditioned entries")
    triage.add_argument("--table-dir", help="override the triage table directory")
    triage.add_argument("--json", action="store_true", help="emit one JSON document")
    triage.set_defaults(func=_cmd_triage)

    decode = subparsers.add_parser("decode-code", help="explain a stable MXTR-* code")
    decode.add_argument("codes", nargs="+", metavar="CODE")
    decode.add_argument("--table-dir", help="override the triage table directory")
    decode.add_argument("--json", action="store_true", help="emit one JSON document")
    decode.set_defaults(func=_cmd_decode_code)

    precision = subparsers.add_parser(
        "precision",
        help="forward to the debugger precision package (inspect-capsule, replay-call, ...)",
    )
    precision.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="arguments forwarded verbatim to metax_mindie.debugger.precision",
    )
    precision.set_defaults(func=_cmd_precision)

    guide = subparsers.add_parser(
        "remote-guide",
        help="print read-only guidance for staging triage/graph diagnostics on a remote MACA host",
    )
    guide.add_argument("--host", help="remote host label used only in rendered examples")
    guide.add_argument("--container", help="remote container name used only in rendered examples")
    guide.add_argument("--log", help="example log path used only in rendered examples")
    guide.add_argument("--table-dir", help="example triage table directory used only in rendered examples")
    guide.add_argument("--json", action="store_true", help="emit one JSON document")
    guide.set_defaults(func=_cmd_remote_guide)

    graph = subparsers.add_parser("graph", help="MXMACA Graph availability tools")
    graph_sub = graph.add_subparsers(dest="graph_command")
    inspect = graph_sub.add_parser("inspect", help="report Graph/stream-capture availability")
    inspect.add_argument("--runtime-lib", help="explicit libmc_runtime path")
    inspect.add_argument("--json", action="store_true", help="emit one JSON document")
    inspect.set_defaults(func=_cmd_graph)

    guard = graph_sub.add_parser("guard", help="evaluate a Graph capability gate")
    guard.add_argument("--runtime-lib", help="explicit libmc_runtime path")
    guard.add_argument(
        "--require-capture",
        action="store_true",
        help="require mcStreamBeginCapture/mcStreamEndCapture in addition to graph construction",
    )
    guard.add_argument("--json", action="store_true", help="emit one JSON document")
    guard.set_defaults(func=_cmd_graph)
    graph.set_defaults(func=_cmd_graph, graph_command=None, runtime_lib=None, require_capture=False, json=False)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)
    if not hasattr(ns, "func"):
        parser.print_help(sys.stderr)
        return 2
    return int(ns.func(ns) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
