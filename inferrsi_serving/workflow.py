"""Execute one deployment trial, with a fresh output directory per attempt."""

import os
import shlex
import signal
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path

from ._metax_demo import (
    assert_port_free, parse_gpu_ids, require_service, resolve_sglang_source,
    start_service, stop_service, verify_target_python, wait_ready,
)
from ._records import atomic_write_json
from .benchmark import benchmark_command, last_result, normalize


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
            wait_ready(f"http://127.0.0.1:{port}", timeout, child, owner, port)
        yield
        for process, child, owner in running:
            require_service(child, owner, process["port"])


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


def run_trial(task, candidate, scenarios, output: Path):
    if not scenarios or len({item["name"] for item in scenarios}) != len(scenarios):
        raise ValueError("provide at least one uniquely named scenario")
    if any(item["level"] not in {"L1", "L2", "L3"} for item in scenarios):
        raise ValueError("scenario level must be L1, L2 or L3")
    source = resolve_sglang_source(task.get("sglang_source", ""))
    base = os.environ.copy()
    base.pop("INFERRSI_RESULT_PATH", None)
    base["NO_PROXY"] = base["no_proxy"] = "localhost,127.0.0.1,::1"
    if source:
        base["PYTHONPATH"] = os.pathsep.join(filter(None, [str(source), base.get("PYTHONPATH")]))
    processes = config_processes(task, candidate, base)
    origin = verify_target_python(task["python"], base, source)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    entry = f'http://127.0.0.1:{processes[-1]["port"]}'
    effective = [{key: val for key, val in item.items() if key != "environment"} for item in processes]
    atomic_write_json(output / "deployment.json", {
        "kind": candidate["kind"], "sglang_origin": origin, "services": effective,
        "sglang_source": str(source) if source else None, "entry": entry,
    })
    rows = []
    cleanup = {}
    failure = None
    old_handler = signal.signal(signal.SIGTERM, _interrupt)
    try:
        with deployment(processes, output, task.get("ready_timeout", 2400), cleanup):
            for index, scenario in enumerate(scenarios):
                if scenario["level"] != "L1" and any(
                    row["level"] == "L1" and row["status"] != "ok" and row["acceptance"]
                    for row in rows
                ):
                    break
                path = output / f"benchmark-{index}.jsonl"
                argv = benchmark_command(task["python"], task["model"], entry, scenario, path)
                row = {
                    "scenario": scenario["name"], "level": scenario["level"],
                    "acceptance": scenario.get("acceptance", False),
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
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        failure = str(exc) or type(exc).__name__
    finally:
        signal.signal(signal.SIGTERM, old_handler)
        cleaned = all(item["status"] == "completed" for item in cleanup.values())
        result = {"task": task, "candidate": candidate.get("id"), "rows": rows, "cleanup": cleanup,
                  "cleanup_ok": cleaned, "failure": failure}
        atomic_write_json(output / "trial.json", result)
    return result


def _interrupt(_signal, _frame):
    raise KeyboardInterrupt
