"""Bridge the Phase 1 deployment to the bundled eager inventory scripts."""

import argparse
import copy
from collections import Counter
import json
import signal
import subprocess
import sys
from pathlib import Path

from ._records import atomic_write_json
from .eager.scripts.launch_eager import detect_eager_flags
from .eager.scripts.parse_trace import rank_of
from .workflow import _failure_logs, _interrupt, deployment, prepare_deployment

SCRIPTS = Path(__file__).parent / "eager" / "scripts"


def eager_args(argv, flags):
    """Replace graph selectors on a temporary copy of the server command."""
    result = []
    remaining = iter(argv)
    for arg in remaining:
        name, equals, _ = arg.partition("=")
        if name in {"--cuda-graph-backend-decode", "--cuda-graph-backend-prefill", "--cuda-graph-config"}:
            if not equals:
                next(remaining, None)
        elif name != "--disable-cuda-graph":
            result.append(arg)
    return result + flags


def capture(task, candidate, output: Path, options):
    """Capture one deployment and release the GPUs before parsing each worker."""
    output = output.resolve()
    mode = options.get("mode", "eager")
    steps = options.get("steps", 3)
    if steps < 1 or mode not in {"eager", "normal"}:
        raise ValueError("use positive steps and mode eager or normal")

    def configure(processes, env):
        if mode == "normal":
            return
        flags = detect_eager_flags(task["python"], "sglang.launch_server", env=env)
        for service in processes:
            if service["name"] == "router":
                continue
            argv = eager_args(service["argv"], flags)
            for setting in ("disable_overlap_schedule", "disable_radix_cache"):
                flag = "--" + setting.replace("_", "-")
                if options.get(setting) and flag not in argv:
                    argv.append(flag)
            service["argv"] = argv

    deployment_candidate = copy.deepcopy(candidate)
    base, processes, entry, source_info = prepare_deployment(task, candidate, output, profile_flags=configure)
    workers = [service for service in processes if service["name"] != "router"]
    if candidate["kind"] == "replicas":
        worker = workers[options.get("replica_index", 0)]
        workers = [worker]
        entry = f'http://127.0.0.1:{worker["port"]}'
    traces = output / "traces"
    command = [
        sys.executable, str(SCRIPTS / "capture_eager.py"), "--base-url", entry,
        "--out-dir", str(traces), "--profile-id", "inventory", "--num-steps", str(steps),
        "--max-new-tokens", str(options.get("max_new_tokens", steps + 5)),
    ]
    for key in ("prompt_file", "prompt_reps", "warmup_prompt_file", "warmup_steps", "timeout"):
        if key in options:
            command.extend(["--" + key.replace("_", "-"), str(options[key])])
    for worker in workers:
        command.extend(["--worker", f'{worker["name"]}=http://127.0.0.1:{worker["port"]}'])
    cleanup = {}
    record = {"candidate": candidate.get("id"), "mode": mode, "command": command,
              "deployment_candidate": deployment_candidate, "source_info": source_info,
              "model": task["model"], "sglang_source": task.get("sglang_source"), "gpus": task["gpus"], "cleanup": cleanup, "failure": None}
    old_handler = signal.signal(signal.SIGTERM, _interrupt)
    try:
        with deployment(processes, output, task.get("ready_timeout", 2400), cleanup):
            with (output / "capture.log").open("w") as log:
                subprocess.run(command, env=base, stdout=log, stderr=subprocess.STDOUT, check=True)
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        record["failure"] = str(exc) or type(exc).__name__
        record["failure_logs"] = _failure_logs(output)
    finally:
        signal.signal(signal.SIGTERM, old_handler)
        record["cleanup_ok"] = all(item["status"] == "completed" for item in cleanup.values())
        atomic_write_json(output / "capture.json", record)
    if record["failure"] or not record["cleanup_ok"]:
        return record
    try:
        record["inventory"] = parse_capture(output)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        record["failure"] = str(exc)
    atomic_write_json(output / "capture.json", record)
    return record


def parse_capture(output):
    """Use only the capture script's new files, keeping worker inventories separate."""
    traces = output / "traces"
    meta = json.loads((traces / "inventory.capture_meta.json").read_text())
    if not meta["trace_files_are_new"]:
        raise ValueError("capture produced no new trace")
    capture_path = output / "capture.json"
    mode = json.loads(capture_path.read_text())["mode"] if capture_path.exists() else "eager"
    tp_sizes = {}
    deployment_path = output / "deployment.json"
    if deployment_path.exists():
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        parser.add_argument("--tp", "--tp-size", "--tensor-parallel-size", type=int)
        for service in json.loads(deployment_path.read_text())["services"]:
            if service["name"] in meta["workers"]:
                args, _ = parser.parse_known_args(service["argv"])
                tp_sizes[service["name"]] = args.tp
    summary = {}
    for worker in meta["workers"]:
        paths = [traces / path for path in meta["trace_files"] if Path(path).parts[0] == worker]
        directory = output / "inventory" / worker
        required = {"prefill", "decode"}
        if worker.startswith(("prefill-", "decode-")):
            required = {worker.split("-")[0]}
        if not paths:
            summary[worker] = {"missing": sorted(required)}
            continue
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "parse.log").open("w") as log:
            subprocess.run([sys.executable, str(SCRIPTS / "parse_trace.py"), *paths,
                            "--worker", worker, "--mode", mode, "--out-dir", directory, "--top", "0"],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        rows = json.loads((directory / "op_inventory.json").read_text())
        ranks = {rank_of(str(path)) for path in paths}
        if tp_sizes.get(worker) and (ranks != {-1} or tp_sizes[worker] > 1):
            ranks.update(range(tp_sizes[worker]))
        expected = {(rank, stage) for rank in ranks for stage in required}
        observed = {(row["rank"], row["phase"]) for row in rows}
        summary[worker] = {
            "work_kinds": dict(Counter(row["work_kind"] for row in rows)),
            "warmup_shape_match": meta.get("warmup_shape_match"),
            "rows": len(rows), "calls": sum(row["calls"] for row in rows),
            "missing": [f"TP{rank}:{phase}" for rank, phase in sorted(expected - observed)],
            "path": str(directory / "op_inventory.json"),
        }
    return summary
