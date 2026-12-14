#!/usr/bin/env python3
"""Launch (or stop) an SGLang server configured for eager operator capture.

CUDA graphs must be off, otherwise the profiler sees a single graph launch
instead of the operators inside it.  torch.compile is left at its default: the
goal here is "the operators production actually runs", not a graph replay.

The launch command is always written to <out-dir>/launch_meta.json together
with the environment overrides, so an experiment is reproducible even when the
server has long exited.

Examples:
  python launch_eager.py --model-path /path/to/model --gpu 0 --port 30000 \
      --out-dir runs/qwen3 --env SGLANG_FORCE_FUSED_OP_BACKEND=torch
  python launch_eager.py --out-dir runs/qwen3 --stop
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request


def detect_eager_flags(python: str, module: str, *, env=None) -> list[str]:
    """Pick the flag spelling this SGLang build understands."""
    try:
        out = subprocess.run(
            [python, "-m", module, "--help"],
            capture_output=True, text=True, timeout=180, env=env,
        ).stdout
    except Exception:
        out = ""
    if "--cuda-graph-backend-decode" in out and "--cuda-graph-backend-prefill" in out:
        return [
            "--cuda-graph-backend-decode", "disabled",
            "--cuda-graph-backend-prefill", "disabled",
        ]
    return ["--disable-cuda-graph"]


def build_cmd(args) -> list[str]:
    module = args.module
    if args.eager_style == "new":
        eager = ["--cuda-graph-backend-decode", "disabled", "--cuda-graph-backend-prefill", "disabled"]
    elif args.eager_style == "old":
        eager = ["--disable-cuda-graph"]
    else:
        eager = detect_eager_flags(args.python, module)
    cmd = [args.python, "-m", module, "--model-path", args.model_path,
           "--host", args.host, "--port", str(args.port), *eager]
    if not args.keep_overlap:
        cmd.append("--disable-overlap-schedule")
    if not args.keep_radix_cache:
        cmd.append("--disable-radix-cache")
    if args.mem_fraction_static is not None:
        cmd += ["--mem-fraction-static", str(args.mem_fraction_static)]
    if args.tp is not None:
        cmd += ["--tp", str(args.tp)]
    if args.log_level:
        cmd += ["--log-level", args.log_level]
    if args.dtype:
        cmd += ["--dtype", args.dtype]
    if args.quantization:
        cmd += ["--quantization", args.quantization]
    if args.kv_cache_dtype:
        cmd += ["--kv-cache-dtype", args.kv_cache_dtype]
    if args.language_model_only:
        cmd.append("--language-model-only")
    if args.trust_remote_code:
        cmd.append("--trust-remote-code")
    for extra in args.server_arg:
        cmd += shlex.split(extra)
    return cmd


def ensure_dir(out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def pid_path(out_dir: str) -> str:
    return os.path.join(out_dir, "server.pid")


def read_pid(out_dir: str):
    try:
        with open(pid_path(out_dir)) as f:
            return int(f.read().strip())
    except Exception:
        return None


def wait_ready(url: str, timeout: float, proc=None) -> str:
    """Return 'ready', 'exited' or 'timeout'."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return "exited"
        try:
            with urllib.request.urlopen(url + "/health_generate", timeout=3) as r:
                if r.status == 200:
                    return "ready"
        except Exception:
            pass
        time.sleep(2)
    return "timeout"


def source_identity(python: str) -> dict:
    """Best-effort identity of the interpreter that will run the server."""
    code = (
        "import json,torch,sglang;"
        "print('__ID__'+json.dumps({'torch':torch.__version__,"
        "'sglang':getattr(sglang,'__version__',None),"
        "'sglang_path':sglang.__file__}))"
    )
    try:
        out = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=180).stdout
        for line in reversed(out.splitlines()):
            if line.startswith("__ID__"):
                return json.loads(line[len("__ID__"):])
    except Exception as e:
        return {"error": repr(e)}
    return {"error": "no identity line"}


def tail(path: str, n: int = 25) -> str:
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""


def stop(out_dir: str) -> int:
    pid = read_pid(out_dir)
    if pid is None:
        print(f"no pid file in {out_dir}")
        return 1
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except ProcessLookupError:
        print(f"pid {pid} already gone")
        return 0
    for _ in range(30):
        time.sleep(0.5)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            print(f"stopped {pid}")
            return 0
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    print(f"killed {pid}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--module", default="sglang.launch_server")
    ap.add_argument("--gpu", help="value for CUDA_VISIBLE_DEVICES")
    ap.add_argument("--tp", type=int)
    ap.add_argument("--mem-fraction-static", type=float)
    ap.add_argument("--log-level", default="info")
    ap.add_argument("--dtype", default=None, help="e.g. bfloat16, float16, float32, auto")
    ap.add_argument("--quantization", default=None, help="e.g. w8a8_int8, fp8, awq, gptq, compressed-tensors")
    ap.add_argument("--kv-cache-dtype", default=None, help="e.g. auto, fp8_e4m3, fp8_e5m2, int8")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--server-arg", action="append", default=[], help="extra argument(s), can repeat; use --server-arg=--foo for flags")
    ap.add_argument("--language-model-only", action="store_true", help="add --language-model-only (not supported by every arch)")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--env", action="append", default=[], metavar="K=V", help="environment override, can repeat")
    ap.add_argument("--eager-style", choices=["auto", "new", "old"], default="auto")
    ap.add_argument("--keep-overlap", action="store_true", help="do not pass --disable-overlap-schedule")
    ap.add_argument("--keep-radix-cache", action="store_true", help="do not pass --disable-radix-cache")
    ap.add_argument("--wait", type=float, default=600, help="seconds to wait for readiness; 0 = do not wait")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stop", action="store_true")
    args = ap.parse_args()

    out_dir = ensure_dir(args.out_dir)
    if args.stop:
        raise SystemExit(stop(out_dir))
    if not args.model_path:
        raise SystemExit("--model-path is required unless --stop is used")

    env = dict(os.environ)
    for item in args.env:
        if "=" not in item:
            raise SystemExit(f"--env expects K=V, got {item!r}")
        k, v = item.split("=", 1)
        env[k] = v
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    cmd = build_cmd(args)

    meta = {
        "cmd": cmd,
        "env_overrides": {k: v for k, v in env.items() if os.environ.get(k) != v},
        "cwd": os.getcwd(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_url": f"http://{args.host}:{args.port}",
        "source_identity": source_identity(args.python),
    }
    with open(os.path.join(out_dir, "launch_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(" ".join(shlex.quote(c) for c in cmd))
    if args.dry_run:
        return

    log = open(os.path.join(out_dir, "server.log"), "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True, cwd=out_dir)
    with open(pid_path(out_dir), "w") as f:
        f.write(str(proc.pid))
    print(f"launched pid {proc.pid}, log {out_dir}/server.log")
    if args.wait and args.wait > 0:
        status = wait_ready(meta["base_url"], args.wait, proc)
        if status == "ready":
            print("READY")
            raise SystemExit(0)
        print(f"NOT READY ({status}); last server.log lines:")
        print(tail(os.path.join(out_dir, "server.log")))
        raise SystemExit(2)


if __name__ == "__main__":
    main()