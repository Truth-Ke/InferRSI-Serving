#!/usr/bin/env python3
"""Run a matrix of model/dtype/quantization captures through the skill scripts.

Each case is one launch -> capture -> stop -> parse cycle. Cases run in
parallel up to --max-parallel, so put them on different GPUs. A failure is
recorded in the case's result file without stopping the other cases.

Cases file (JSON list):
[
  {"name": "qwen35_08b_bf16", "model": "/model2/Qwen3.5-0.8B", "gpu": "0",
   "port": 30010, "dtype": "bfloat16", "mem_fraction": 0.5},
  {"name": "qwen35_4b_fp16", "model": "/model2/Qwen3.5-4B", "gpu": "1",
   "port": 30011, "dtype": "float16", "mem_fraction": 0.6},
  {"name": "qwen3_30b_moe_tp2", "model": "/model2/Qwen3-30B-A3B", "gpu": "0,1",
   "port": 30012, "tp": 2, "mem_fraction": 0.85}
]

Optional per-case keys: quantization, kv_cache_dtype, server_args (list),
env (dict), num_steps, prompt_reps, max_new_tokens, wait.

Usage:
  python matrix_test.py --cases cases.json --out runs/matrix --max-parallel 2
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))


def tail(path: str, n: int = 30) -> str:
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""


def call(cmd: list[str], log_path: str, timeout: float):
    with open(log_path, "w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                              timeout=timeout, text=True)
    return proc.returncode


def run_case(case: dict, args) -> dict:
    name = case["name"]
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)
    server_dir = os.path.join(out, "server")
    traces = os.path.join(out, "traces")
    inventory = os.path.join(out, "inventory")
    port = int(case.get("port", 30000))
    gpu = str(case.get("gpu", "0"))
    tp = int(case.get("tp", 1))
    result = {"name": name, "model": case["model"], "gpu": gpu, "port": port,
              "tp": tp, "dtype": case.get("dtype"), "quantization": case.get("quantization"),
              "kv_cache_dtype": case.get("kv_cache_dtype"), "status": "unknown",
              "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        launch = [sys.executable, os.path.join(HERE, "launch_eager.py"),
                  "--model-path", case["model"], "--out-dir", server_dir,
                  "--port", str(port), "--gpu", gpu, "--tp", str(tp),
                  "--mem-fraction-static", str(case.get("mem_fraction", 0.85)),
                  "--wait", str(case.get("wait", 600))]
        for key, flag in (("dtype", "--dtype"), ("quantization", "--quantization"),
                          ("kv_cache_dtype", "--kv-cache-dtype")):
            if case.get(key):
                launch += [flag, str(case[key])]
        for extra in case.get("server_args", []):
            launch.append(f"--server-arg={extra}")
        if case.get("trust_remote_code"):
            launch.append("--trust-remote-code")
        if case.get("language_model_only"):
            launch.append("--language-model-only")
        for k, v in case.get("env", {}).items():
            launch += ["--env", f"{k}={v}"]
        rc = call(launch, os.path.join(out, "launch.log"), timeout=case.get("wait", 600) + 120)
        if rc != 0:
            result.update(status="launch_failed", detail=tail(os.path.join(server_dir, "server.log")))
            return result

        capture = [sys.executable, os.path.join(HERE, "capture_eager.py"),
                   "--base-url", f"http://127.0.0.1:{port}", "--out-dir", traces,
                   "--profile-id", name,
                   "--num-steps", str(case.get("num_steps", 4)),
                   "--prompt-reps", str(case.get("prompt_reps", 120)),
                   "--max-new-tokens", str(case.get("max_new_tokens", 8)),
                   "--wait-ready", "120"]
        rc = call(capture, os.path.join(out, "capture.log"), timeout=1800)
        if rc != 0:
            result.update(status="capture_failed", detail=tail(os.path.join(out, "capture.log")))
            return result

        call([sys.executable, os.path.join(HERE, "launch_eager.py"),
              "--out-dir", server_dir, "--stop"],
             os.path.join(out, "stop.log"), timeout=120)

        trace_glob = os.path.join(traces, "*.trace.json.gz")
        parse = [sys.executable, os.path.join(HERE, "parse_trace.py"), trace_glob,
                 "--rank", "0", "--out-dir", inventory]
        rc = call(parse, os.path.join(out, "parse.log"), timeout=900)
        if rc != 0:
            result.update(status="parse_failed", detail=tail(os.path.join(out, "parse.log")))
            return result
        result.update(status="ok", inventory=os.path.join(inventory, "op_inventory.json"))
        return result
    except Exception as e:  # keep the matrix alive
        result.update(status="error", detail=repr(e))
        return result
    finally:
        try:
            subprocess.run([sys.executable, os.path.join(HERE, "launch_eager.py"),
                            "--out-dir", server_dir, "--stop"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        except Exception:
            pass
        with open(os.path.join(out, "case.json"), "w") as f:
            json.dump({"case": case, "result": result}, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-parallel", type=int, default=2)
    args = ap.parse_args()
    cases = json.load(open(args.cases))
    os.makedirs(args.out, exist_ok=True)

    results = []
    with ThreadPoolExecutor(max_workers=args.max_parallel) as ex:
        futures = [ex.submit(run_case, c, args) for c in cases]
        for fut in as_completed(futures):
            r = fut.result()
            results.append(r)
            print(f"[{r['status']}] {r['name']}")
    results.sort(key=lambda r: r["name"])
    with open(os.path.join(args.out, "matrix_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    ok = sum(1 for r in results if r["status"] == "ok")
    print(f"done: {ok}/{len(results)} ok; results in {args.out}/matrix_results.json")


if __name__ == "__main__":
    main()