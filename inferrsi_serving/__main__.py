"""Internal commands used by the deployment optimization skill."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from ._commands import probe_command
from ._metax import _mx_smi_records, inspect_runtime
from ._metax_demo import resolve_sglang_source, verify_target_python
from ._records import atomic_write_json
from .accuracy import assess, accepted
from .benchmark import recommend
from .coverage import STAGES, validate_stage, search_gaps, can_checkpoint
from .workflow import run_trial
from .optimize import optimize


def read(path):
    return json.loads(Path(path).read_text())


def discover(args):
    source = resolve_sglang_source(args.sglang_source)
    env = os.environ.copy()
    if source:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(source), env.get("PYTHONPATH")]))
    origin = verify_target_python(args.python, env, source)
    devices = probe_command(["mx-smi", "-L"])
    package_probe = """
import json
from importlib.metadata import PackageNotFoundError, version
packages = {}
for name in ("sglang", "torch", "triton", "sgl-kernel", "mcoplib", "sglang-router", "mooncake-transfer-engine"):
    try:
        packages[name] = version(name)
    except PackageNotFoundError:
        packages[name] = None
print(json.dumps(packages))
"""
    version = subprocess.run(
        [args.python, "-c", package_probe], env=env, capture_output=True, text=True, timeout=20,
    )
    packages = json.loads(version.stdout.splitlines()[-1]) if version.returncode == 0 else {}
    revision = probe_command(["git", "-C", str(Path(origin).parent), "rev-parse", "HEAD"])
    target = {
        "python": args.python,
        "sglang_origin": origin,
        "installed_sglang_distribution": packages.get("sglang"),
        "sglang_source": str(source) if source else None,
        "revision": revision if revision["returncode"] == 0 else None,
        "packages": packages,
        "topology": probe_command(["mx-smi", "topo", "-m"]),
        "utilization": probe_command(["mx-smi", "--show-usage"]),
        "devices": _mx_smi_records(devices["stdout"]),
        "runtime": inspect_runtime(probe_command),
        "processes": probe_command(["mx-smi", "--show-all-process"]),
        "memory": probe_command(["mx-smi", "--show-memory"]),
        "device_probe": devices,
    }
    if args.model:
        model_config = Path(args.model) / "config.json"
        target["model"] = {"path": args.model, "config": read(model_config) if model_config.is_file() else None}
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, target)
    return target


def read_trials(root):
    trials = [
        {"path": str(path), **read(path)}
        for path in sorted(root.glob("*/trial.json"))
    ]
    return sorted(trials, key=lambda t: t.get("finished_at", 0))


def report(task, root):
    return recommend(task, read_trials(root))


def environment_history(roots, model):
    """Return observed batches from existing trials, keeping failures scoped to their deployment."""
    history = []
    for root in dict.fromkeys(roots):
        host = read(root / "host.json") if (root / "host.json").is_file() else {}
        for path in sorted(root.glob("*/trial.json")):
            trial = read(path)
            task = trial.get("task", {})
            deployment = path.with_name("deployment.json")
            if task.get("model") != model or not deployment.is_file():
                continue
            if trial.get("stage") and trial["stage"] != "environment":
                continue
            if trial.get("checkpoint") and not trial["rows"] and not trial["failure"]:
                continue
            config = read(deployment)
            delta = {key for item in trial.get("configuration", {}).get("evidence", [])
                     for key in item["env"]}
            overrides = {}
            for service in config["services"]:
                changes = {key: value for key, value in service.get("overrides", {}).items()
                           if key not in {"MACA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"}
                           and (not delta or key in delta)}
                if changes:
                    overrides[service["name"]] = changes
            if not overrides:
                continue
            points = []
            for row in trial["rows"]:
                workload = row.get("workload", {})
                metrics = row.get("metrics", {})
                points.append({
                    "name": row["scenario"], "status": row["status"], "level": row["level"],
                    "concurrency": workload.get("concurrency"), "rate": workload.get("request_rate"),
                    "throughput": metrics.get("output_throughput"),
                    "ttft_ms": metrics.get("median_ttft_ms"), "tpot_ms": metrics.get("median_tpot_ms"),
                })
            history.append({
                "trial": str(path), "candidate": trial["candidate"], "kind": config["kind"],
                "gpus": task.get("gpus"), "source": config.get("sglang_origin"),
                "device_models": sorted({gpu["name"] for gpu in host.get("devices", [])}),
                "runtime": host.get("runtime"), "packages": host.get("packages"),
                "revision": (host.get("revision") or {}).get("stdout", "").strip() or None,
                "overrides": overrides, "failure": trial.get("failure"), "points": points,
            })
    return history


def environment_summary(history):
    """Count distinct measured worker overrides, excluding formal reruns."""
    batches = {}
    variables = set()
    for trial in history:
        if any(p["level"] == "L3" for p in trial["points"]):
            continue
        overrides = trial["overrides"]
        key = json.dumps([trial["kind"], trial["gpus"], overrides], sort_keys=True)
        batch = batches.setdefault(key, {"overrides": overrides, "trials": [], "l2_completed": False})
        batch["trials"].append(trial["trial"])
        batch["l2_completed"] |= not trial["failure"] and any(
            p["level"] == "L2" and p["status"] == "ok" for p in trial["points"])
        for changes in overrides.values():
            variables.update(changes)
    return {"variables": sorted(variables), "distinct_override_sets": len(batches),
            "sets_with_l2": sum(item["l2_completed"] for item in batches.values()),
            "sets": list(batches.values())}


def triage(args):
    """Pass saved trial logs to the optional MindIE debugger."""
    logs = sorted(args.trial.glob("*.log"))
    if not logs:
        raise ValueError(f"no trial logs in {args.trial}")
    argv = [args.mindie, "debugger", "triage", "--json"]
    for log in logs:
        argv.extend(["--log", str(log)])
    if args.sku:
        argv.extend(["--sku", args.sku])
    completed = subprocess.run(argv, capture_output=True, text=True)
    if completed.returncode:
        raise ValueError(completed.stderr.strip() or completed.stdout.strip())
    return json.loads(completed.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("discover")
    probe.add_argument("--python", default=sys.executable)
    probe.add_argument("--sglang-source", default="")
    probe.add_argument("--output")
    probe.add_argument("--model", help="local checkpoint directory")
    trial = commands.add_parser("trial")
    trial.add_argument("--task", required=True)
    trial.add_argument("--candidate", required=True)
    trial.add_argument("--scenarios")
    trial.add_argument("--stage", required=True, choices=["baseline", "topology", "environment", "cli",
                                           "final-baseline", "final-candidate"])
    trial.add_argument("--limited-reason", default="", help="evidence for an unavoidable stage shortfall")
    trial.add_argument("--checkpoint", action="store_true", help="run GSM8K after timing a stage winner")
    trial.add_argument("--accuracy-only", action="store_true", help="restore a released stage winner for GSM8K")
    trial.add_argument("--output", type=Path, required=True)
    profile = commands.add_parser("profile", help="capture Phase 2 trace evidence")
    profile.add_argument("--task", required=True)
    profile.add_argument("--candidate", required=True)
    profile.add_argument("--output", type=Path, required=True)
    profile.add_argument("--options")
    summary = commands.add_parser("report")
    summary.add_argument("--task", required=True)
    summary.add_argument("--runs", type=Path, required=True)
    summary.add_argument("--output", type=Path)
    history = commands.add_parser("env-history", help="read environment batches from previous runs")
    history.add_argument("--runs", type=Path, nargs="+", required=True)
    history.add_argument("--model", required=True)
    history.add_argument("--summary", action="store_true", help="count distinct overrides and L2 coverage")
    debug = commands.add_parser("debug", help="triage recorded logs using MindIE Agent")
    debug.add_argument("--trial", type=Path, required=True)
    debug.add_argument("--mindie", default="metax-mindie")
    debug.add_argument("--sku")
    debug.add_argument("--output", type=Path)
    workflow = commands.add_parser("optimize", help="run baseline, staged search and L3")
    workflow.add_argument("--task", required=True)
    workflow.add_argument("--plan", required=True)
    workflow.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "discover":
            result = discover(args)
        elif args.command == "profile":
            from .profile import capture

            result = capture(read(args.task), read(args.candidate), args.output,
                             read(args.options) if args.options else {})
        elif args.command == "trial":
            task = read(args.task)
            scenarios = read(args.scenarios) if args.scenarios else task["acceptance_scenarios"]
            candidate = read(args.candidate)
            if args.accuracy_only:
                scenarios = []
            stage = args.stage
            if any(row["level"] == "L3" for row in scenarios) != stage.startswith("final-"):
                raise ValueError("use L3 only for final stages")
            if not args.accuracy_only and not any(row["level"] in {"L2", "L3"} for row in scenarios):
                raise ValueError("stage trials need L2 or L3")
            if args.accuracy_only and stage not in {"topology", "environment", "cli"}:
                raise ValueError("restore a topology, environment or cli stage winner")
            checkpoint = args.checkpoint or args.accuracy_only or stage in {"baseline", "final-baseline", "final-candidate"}
            history = [t for t in read_trials(args.output.parent) if t["task"] == task]
            directions = validate_stage(stage, task, candidate, history, args.accuracy_only)
            limited = args.limited_reason.strip()
            if stage in STAGES and checkpoint:
                if args.accuracy_only:
                    gaps = search_gaps(stage, history, task)
                    if gaps and not limited:
                        print(json.dumps({"status": "needs_research", "stage": stage, "gaps": gaps}))
                        return 1
                else:
                    def accept_winner(rows, startup=None):
                        return can_checkpoint(stage, history, task, candidate, rows, directions, limited, startup)
                    checkpoint = accept_winner
            result = run_trial(task, candidate, scenarios, args.output, stage=stage, checkpoint=checkpoint)
            result["directions"] = directions
            if stage in STAGES:
                gaps = search_gaps(stage, [*history, result], task)
                if gaps:
                    result["gaps"] = gaps
                    if result.get("checkpoint") and limited:
                        result["limited_reason"] = limited
                    elif args.checkpoint:
                        result["status"] = "needs_research"
                if args.checkpoint and not result.get("checkpoint") and not gaps and not result["failure"]:
                    result["status"] = "duplicate_deployment"
            assess(result, history, args.output, run_trial)
            atomic_write_json(args.output / "trial.json", result)
        elif args.command == "env-history":
            result = environment_history(args.runs, args.model)
            if args.summary:
                result = environment_summary(result)
        elif args.command == "report":
            result = report(read(args.task), args.runs)
        elif args.command == "optimize":
            task = read(args.task)
            facts = discover(argparse.Namespace(
                python=task["python"], model=task["model"], sglang_source=task.get("sglang_source", ""), output=None,
            ))
            result = optimize(task, read(args.plan), args.output)
            atomic_write_json(args.output / "host.json", facts)
            atomic_write_json(args.output / "report.json", result)
        else:
            result = triage(args)
        if args.command in {"debug", "report"} and args.output:
            atomic_write_json(args.output, result)
    except (OSError, TypeError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"inferrsi-serving: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if args.command in {"trial", "optimize"} and result.get("status") in {"needs_research", "duplicate_deployment"}:
        return 1
    if args.command in {"trial", "profile"}:
        if result["failure"] or not result["cleanup_ok"]:
            return 2
        if result.get("checkpoint") and not accepted(result):
            return 1
        if any(worker["missing"] for worker in result.get("inventory", {}).values()):
            return 1
        if any(row["acceptance"] and row["status"] != "ok" for row in result.get("rows", [])):
            return 1
    if args.command == "optimize" and result["status"] in {"baseline_failed", "accuracy_unresolved"}:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
