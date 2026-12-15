"""Execute one deployment trial, with a fresh output directory per attempt."""

import os
import re
import shlex
import signal
import subprocess
import time
import urllib.request
from contextlib import ExitStack, contextmanager
from pathlib import Path

from ._commands import probe_command
from .coverage import SCHEDULING
from ._metax_demo import (
    _OPENER, assert_port_free, parse_gpu_ids, require_service, resolve_sglang_source,
    start_service, stop_service, verify_target_python, wait_ready,
)
from ._records import atomic_write_json
from .benchmark import timing_policy, benchmark_command, last_result, normalize, with_functional_checks


@contextmanager
def deployment(processes, output, timeout, cleanup):
    with ExitStack() as stack:
        for process in processes:
            assert_port_free(process["port"])
        running = []
        for process in processes:
            log = stack.enter_context((output / f'{process["name"]}.log').open("w"))
            child, owner = start_service(process["argv"], process["environment"], log)

            def retire(child, owner, name):
                try:
                    cleanup[name] = stop_service(child, owner)
                except (Exception, SystemExit) as exc:
                    cleanup[name] = {"status": "failed", "error": str(exc)}

            stack.callback(retire, child, owner, process["name"])
            running.append((process, child, owner))
        for process, child, owner in running:
            port = process["port"]
            pd_router = process["name"] == "router" and any(
                service["name"].startswith("prefill-") for service in processes
            )
            wait_ready(f"http://127.0.0.1:{port}", timeout, child, owner, port, pd_router=pd_router)
        def check_running():
            for process, child, owner in running:
                require_service(child, owner, process["port"])

        yield check_running
        check_running()


def config_processes(task, candidate, base):
    kind = candidate["kind"]
    workers = candidate["workers"]
    roles = [worker.get("role", "worker") for worker in workers]
    router = candidate.get("router")
    valid_shape = (
        (kind == "single" and roles == ["worker"] and router is None)
        or (kind == "replicas" and len(roles) >= 2 and set(roles) == {"worker"} and router)
        or (kind == "pd" and set(roles) == {"prefill", "decode"} and router)
    )
    if not valid_shape:
        raise ValueError("candidate workers and router do not match the deployment kind")
    ids = [str(gpu) for worker in workers for gpu in worker["gpus"]]
    allocation = [str(gpu) for gpu in task["gpus"]]
    parse_gpu_ids(",".join(ids), None)
    if sorted(ids) != sorted(allocation):
        raise ValueError("workers must use exactly the task's fixed GPU allocation, once each")
    processes = []
    worker_flags = {"--model-path", "--host", "--port", "--disaggregation-mode"}
    visible = {"MACA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"}
    for index, worker in enumerate(workers):
        devices = ",".join(map(str, worker["gpus"]))
        if not devices:
            raise ValueError("each worker must have GPUs")
        extra = worker.get("args", [])
        if any(arg.split("=", 1)[0] in worker_flags for arg in extra):
            raise ValueError("model, host, port and role are set by the worker record")
        env_overrides = candidate.get("env", {}) | worker.get("env", {})
        if (visible | {"PYTHONPATH"}) & env_overrides.keys():
            raise ValueError("GPU visibility and SGLang source are set by the task and worker record")
        argv = [
            task["python"], "-u", "-m", "sglang.launch_server",
            "--model-path", task["model"], "--host", "127.0.0.1",
            "--port", str(worker["port"]),
        ]
        if kind == "pd":
            argv.extend(["--disaggregation-mode", roles[index]])
        argv.extend(extra)
        if not any(arg.split("=", 1)[0] in {"--tp", "--tp-size", "--tensor-parallel-size"} for arg in extra):
            argv.extend(["--tp-size", str(len(worker["gpus"]))])
        processes.append({
            "name": f"{roles[index]}-{index}", "port": worker["port"], "argv": argv,
            "overrides": env_overrides | dict.fromkeys(visible, devices),
            "environment": base | env_overrides | dict.fromkeys(visible, devices),
        })
    if router:
        processes.append({
            "name": "router", "port": router["port"], "argv": router["argv"],
            "overrides": router.get("env", {}), "environment": base | router.get("env", {}),
        })
    ports = [process["port"] for process in processes]
    if any(type(port) is not int or not 0 < port <= 65535 for port in ports):
        raise ValueError("provide a valid port for every service")
    if len(ports) != len(set(ports)):
        raise ValueError("each service needs a distinct port")
    return processes


def startup_evidence(path):
    """Read backend settings and fallback notices, without inferring kernel execution."""
    try:
        with path.open("rb") as log:
            lines = log.read(512 * 1024).decode(errors="replace").splitlines()
    except OSError:
        return {}
    evidence = {}
    notices = []
    for line in lines:
        if "server_args=" in line:
            for key, value in re.findall(r"'([a-z0-9_]+)': ('[^']*'|[^,} ]+)", line):
                flag = "--" + key.replace("_", "-")
                if key.endswith("_backend") or key.startswith("cuda_graph_backend_") or flag in SCHEDULING:
                    evidence[key] = value.strip("'")
        elif re.search(r"all.?reduce.*(?:failed|falling back)", line, re.I):
            notice = line.split("] ")[-1][:240]
            if notice not in notices:
                notices.append(notice)
    if notices:
        evidence["communication_notices"] = notices[:3]
    return evidence


def _failure_logs(output):
    """Surface a saved exception without another diagnostic run."""
    evidence = []
    for path in sorted(output.glob("*.log")):
        try:
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 65536))
                tail = stream.read().decode(errors="replace")
        except OSError:
            continue
        lines = tail.splitlines()
        issue = next((line.strip() for line in lines
                      if re.match(r"\w*(?:Error|Exception): |.*\bout of memory\b", line)), None)
        if issue:
            evidence.append({"log": path.name, "exception": issue})
    return evidence


def prepare_deployment(task, candidate, output, *, profile_flags=None):
    """Resolve and snapshot the services used for one measurement or capture."""
    source = resolve_sglang_source(task.get("sglang_source", ""))
    base = os.environ.copy()
    base.pop("INFERRSI_RESULT_PATH", None)
    base["NO_PROXY"] = base["no_proxy"] = "localhost,127.0.0.1,::1"
    if source:
        base["PYTHONPATH"] = os.pathsep.join(filter(None, [str(source), base.get("PYTHONPATH")]))
    processes = config_processes(task, candidate, base)
    origin = verify_target_python(task["python"], base, source)
    if profile_flags:
        profile_flags(processes, base)
    if task.get("require_idle_gpus"):
        for gpu in task["gpus"]:
            probe = probe_command(["mx-smi", "--show-process", "-i", str(gpu)])
            usage = probe_command(["mx-smi", "--show-usage", "-i", str(gpu)])
            idle = re.search(r"^\s*GPU\s*:\s*0(?:\.0+)?\s*%", usage["stdout"], re.MULTILINE)
            if (probe["returncode"] != 0 or "no process found" not in probe["stdout"].lower()
                    or usage["returncode"] != 0 or not idle):
                raise RuntimeError(f"GPU {gpu} is in use or its process state could not be verified")
    source_info = {"origin": origin}
    if Path(origin).is_file():
        version = probe_command(["git", "-C", str(Path(origin).parent), "rev-parse", "HEAD"])
        if version["returncode"] == 0:
            source_info["revision"] = version["stdout"].strip()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    entry = f'http://127.0.0.1:{processes[-1]["port"]}'
    effective = [{key: val for key, val in item.items() if key != "environment"} for item in processes]
    atomic_write_json(output / "deployment.json", {
        "kind": candidate["kind"], "sglang_origin": origin, "services": effective, "source_info": source_info,
        "sglang_source": str(source) if source else None, "entry": entry,
    })
    return base, processes, entry, source_info


def flush_worker_caches(processes, flushed):
    """Separate L1 prefix state from timing without clearing the benchmark warmup."""
    for service in processes:
        if service["name"] == "router":
            continue
        url = f"http://127.0.0.1:{service['port']}/flush_cache?timeout=30"
        request = urllib.request.Request(url, method="POST")
        try:
            with _OPENER.open(request, timeout=40) as response:
                flushed[service["name"]] = response.status
        except OSError as exc:
            raise RuntimeError(f"{service['name']} /flush_cache failed before timing: {exc}") from exc


def run_trial(task, candidate, scenarios, output: Path, *, stage=None, checkpoint=False):
    started = time.monotonic()
    accuracy_only = checkpoint is True and not scenarios
    baseline = stage == "baseline" or (
        stage is None and "baseline_id" in task and candidate.get("id") == task["baseline_id"]
    )
    if not accuracy_only:
        scenarios = with_functional_checks(task, scenarios, baseline=baseline)
    if not scenarios and not accuracy_only:
        raise ValueError("provide at least one scenario")
    if any(item["level"] not in {"L1", "L2", "L3"} for item in scenarios):
        raise ValueError("scenario level must be L1, L2 or L3")
    if {"L2", "L3"} <= {point["level"] for point in scenarios}:
        raise ValueError("run L3 in a fresh deployment after L2")
    if checkpoint:
        from .gsm8k import protocol_settings
        protocol_settings(task)
    for point in scenarios:
        timing_policy(point)
    # Run functional checks before any timing, preserving order within each level.
    scenarios = sorted(scenarios, key=lambda point: point["level"] != "L1")
    output = output.resolve()
    base, processes, entry, source_info = prepare_deployment(task, candidate, output)
    base.pop("SGLANG_IS_IN_CI", None)
    rows = []
    startup_seconds = None
    accuracy = None
    flushed = {}
    cleanup = {}
    failure = None
    old_handler = signal.signal(signal.SIGTERM, _interrupt)
    try:
        launch = time.monotonic()
        with deployment(processes, output, task.get("ready_timeout", 2400), cleanup) as check_running:
            startup_seconds = round(time.monotonic() - launch, 3)
            for index, scenario in enumerate(scenarios):
                if scenario["level"] != "L1" and any(
                    row["level"] == "L1" and row["status"] != "ok" and row["acceptance"]
                    for row in rows
                ):
                    break
                if (scenario["level"] != "L1" and rows and rows[-1]["level"] == "L1"
                        and task.get("flush_after_l1", bool(task.get("verification_checks")))):
                    flush_worker_caches(processes, flushed)
                reset = {}
                if "cache_mode" in scenario and scenario["level"] != "L1":
                    if rows and rows[-1]["level"] == "L1" and flushed:
                        reset = flushed
                    else:
                        flush_worker_caches(processes, reset)
                path = output / f"benchmark-{index}.jsonl"
                argv = benchmark_command(task["python"], task["model"], entry, scenario, path)
                row = {
                    "scenario": scenario["name"], "level": scenario["level"],
                    "acceptance": scenario.get("acceptance", False),
                    "timing": timing_policy(scenario), "reset_before_warmup": reset,
                    "raw": path.name, "command": shlex.join(argv), "workload": scenario,
                }
                try:
                    with (output / f"benchmark-{index}.log").open("w") as log:
                        subprocess.run(
                            argv, env=base, stdout=log, stderr=subprocess.STDOUT,
                            timeout=scenario.get("timeout", task.get("benchmark_timeout", 3600)),
                            check=True,
                        )
                    row.update(status="ok", metrics=normalize(
                        last_result(path), scenario, {"ttft_ms": 2900, "tpot_ms": 24} | task.get("sla", {}),
                    ))
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    row.update(status="failed", error=str(exc))
                rows.append(row)
                atomic_write_json(output / "results.json", rows)
                if row["status"] == "failed" and check_running:
                    check_running()
            if callable(checkpoint):
                startup = {service["name"]: startup_evidence(output / (service["name"] + ".log"))
                           for service in processes if service["name"] != "router"}
                checkpoint = checkpoint(rows, startup)
            timed = [r for r in rows if r["level"] != "L1"]
            valid = any(r["status"] == "ok" for r in timed)
            if any(r["level"] == "L3" for r in timed):
                valid = all(r["status"] == "ok" for r in timed)
            if checkpoint and (accuracy_only or valid):
                from .gsm8k import evaluate
                if check_running:
                    check_running()
                accuracy = evaluate(task, entry, output)
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        failure = str(exc) or type(exc).__name__
    finally:
        signal.signal(signal.SIGTERM, old_handler)
        cleaned = all(item["status"] == "completed" for item in cleanup.values())
        result = {"task": task, "candidate": candidate.get("id"), "rows": rows, "cleanup": cleanup,
                  "cleanup_ok": cleaned, "failure": failure, "flushed_after_l1": flushed}
        result.update(stage=stage, checkpoint=checkpoint is True, configuration=candidate, source_info=source_info,
                      accuracy=accuracy, startup_seconds=startup_seconds, elapsed_seconds=round(time.monotonic() - started, 3),
                      finished_at=time.time())
        result["startup_evidence"] = {
            service["name"]: startup_evidence(output / (service["name"] + ".log"))
            for service in processes if service["name"] != "router"
        }
        if failure or any(row["status"] == "failed" for row in rows):
            result["failure_logs"] = _failure_logs(output)
        atomic_write_json(output / "trial.json", result)
    return result


def _interrupt(_signal, _frame):
    raise KeyboardInterrupt
