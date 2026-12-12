"""Remote staging guidance for the debugger triage workflow.

[Role] Render a deterministic, read-only guide for running triage/graph
diagnostics on a remote MACA host.
[Invariants] No connection is made, no command is executed, and no credential
or host-specific secret is embedded. Caller-supplied host/container/log/table
values are shell-quoted in the rendered examples; literal placeholders remain
for values the caller did not supply. Missing remote capability remains N/A.
[Timeouts & Locks] None; pure text construction.
[Side-Effect Policy] None.
"""
from __future__ import annotations

import shlex


def _q(value: str | None, placeholder: str) -> str:
    return shlex.quote(value) if value else placeholder


def _ssh(host: str | None, remote_command: str) -> str:
    """Render one read-only ``ssh`` example with a correctly quoted command."""
    return f"ssh {_q(host, '<remote-host>')} {shlex.quote(remote_command)}"


def build_remote_guide(
    host: str | None = None,
    container: str | None = None,
    log_path: str | None = None,
    table_dir: str | None = None,
) -> dict:
    log = _q(log_path, "<log-path>")
    container_prefix = (
        f"<container-runtime> exec {_q(container, '<container>')}"
        if container
        else "<container-runtime> exec <container>"
    )
    table_suffix = f" --table-dir {shlex.quote(table_dir)}" if table_dir else ""
    precision_actions = shlex.quote(
        "<inspect-capsule|replay-call|check-call|compare-traces|slim-moe|watch>"
    )

    steps = [
        {
            "name": "environment-evidence",
            "read_only": True,
            "goal": "Record SKU, MACA SDK, driver, torch_maca, mcoplib, vLLM-MetaX and SGLang versions.",
            "commands": [
                _ssh(host, "mx-smi -L"),
                _ssh(host, 'cat "$MACA_PATH/Version.txt"'),
                _ssh(
                    host,
                    f"{container_prefix} python -m pip list "
                    '| grep -Ei "torch|mcoplib|vllm|sglang"',
                ),
            ],
            "evidence": ["command output", "exit status", "resolved library/tool paths"],
        },
        {
            "name": "log-discovery",
            "read_only": True,
            "goal": "Locate the target log from a PID, a directory, or the configured log roots.",
            "commands": [
                _ssh(
                    host,
                    "METAX_MINDIE_DEBUGGER_LOG_DIRS=<log-dir> "
                    "metax-mindie debugger triage --latest --window-sec 300 --json",
                ),
                _ssh(
                    host,
                    "metax-mindie debugger triage --pid <pid> --latest --json",
                ),
                _ssh(host, f"metax-mindie debugger triage --log {log} --json"),
            ],
            "evidence": ["source path", "modification time", "scanned line count", "NO_MATCH or N/A reason"],
        },
        {
            "name": "stack-conditioned-triage",
            "read_only": True,
            "goal": "Supply stack facts so version/SKU-conditioned entries can match; unknown facts never match.",
            "commands": [
                _ssh(
                    host,
                    f"metax-mindie debugger triage --log {log} "
                    "--stack vllm_metax=<version> --stack mcoplib=<version> "
                    f"--stack sku=<sku>{table_suffix} --json",
                ),
            ],
            "evidence": ["stack facts echoed in the report", "matched conditions per finding"],
        },
        {
            "name": "decode-stable-code",
            "read_only": True,
            "goal": "Explain a stable MXTR code, its triggers, workarounds and provenance.",
            "commands": [
                _ssh(host, "metax-mindie debugger decode-code MXTR-XXXX-XXX --json"),
            ],
            "evidence": ["conditions", "workarounds", "provenance source_sha256"],
        },
        {
            "name": "graph-capability",
            "read_only": True,
            "goal": "Check MXMACA Graph construction and stream-capture availability before recommending capture.",
            "commands": [
                _ssh(host, "metax-mindie debugger graph inspect --json"),
                _ssh(host, "metax-mindie debugger graph guard --require-capture --json"),
            ],
            "evidence": ["AVAILABLE/PARTIAL/N/A", "reason_code", "missing symbols"],
        },
        {
            "name": "precision-handoff",
            "read_only": True,
            "goal": "Forward to the precision package for capsule inspection, replay or trace comparison when available.",
            "commands": [
                _ssh(
                    host,
                    f"metax-mindie debugger precision {precision_actions} ...",
                ),
            ],
            "evidence": ["precision report status", "reason code", "artifacts referenced by path, not embedded"],
        },
    ]

    return {
        "kind": "remote-guide",
        "status": "GUIDANCE",
        "remote_execution": "not-performed",
        "target": {
            "host": host or None,
            "container": container or None,
            "log_path": log_path or None,
            "table_dir": table_dir or None,
        },
        "steps": steps,
        "safety": [
            "All steps are read-only by default; this command never connects to a host or executes a command.",
            "Host, port and credentials come from ambient remote configuration, never inline arguments or files.",
            "Remote or irreversible writes require a whitelist, explicit confirmation and a receipt.",
            "Missing tools or capabilities are reported as N/A with a reason code; do not fabricate results.",
            "Redact prompts, tokens and raw tensor dumps before sharing evidence.",
        ],
        "n_a_reasons": [
            "REMOTE_ACCESS_NOT_CONFIGURED: no host/container was supplied; commands remain placeholders.",
            "GRAPH_RUNTIME_NOT_FOUND: libmc_runtime is absent on the target.",
        ],
    }


def format_remote_guide(guide: dict) -> str:
    lines = [
        "Remote debugger staging guide (read-only; no remote execution performed)",
        f"target host: {guide['target']['host'] or '<remote-host>'}",
        f"target container: {guide['target']['container'] or '<container>'}",
        "",
    ]
    for index, step in enumerate(guide["steps"], 1):
        lines.append(f"{index}. {step['name']} (read-only)")
        lines.append(f"   goal: {step['goal']}")
        for command in step["commands"]:
            lines.append(f"   $ {command}")
        if step.get("evidence"):
            lines.append(f"   evidence: {', '.join(step['evidence'])}")
        lines.append("")
    lines.append("Safety:")
    lines.extend(f"- {item}" for item in guide["safety"])
    return "\n".join(lines)


__all__ = ["build_remote_guide", "format_remote_guide"]
