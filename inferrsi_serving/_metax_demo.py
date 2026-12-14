"""InferRSI MetaX service ownership, readiness, and target Python checks."""

from __future__ import annotations

import errno
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from ._server import launch_server, stop_server

LOOPBACK = "127.0.0.1"
LOCAL_NO_PROXY = "127.0.0.1,localhost,::1"
_DEVICE_ID = re.compile(r"^(?:0|[1-9][0-9]*)$")
# The health check must never be taken by an HTTP proxy from the caller's
# environment; MetaX hosts commonly route external traffic through one.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# Resolve the module without importing it, so the probe stays cheap and cannot
# initialize the device runtime before the service starts.
_PROBE = """
import importlib.util, json, sys
try:
    spec = importlib.util.find_spec("sglang")
except Exception as exc:
    print(json.dumps({"error": repr(exc)}))
    raise SystemExit(3)
if spec is None or not spec.origin:
    print(json.dumps({"error": "no importable sglang package"}))
    raise SystemExit(3)
print(json.dumps({"origin": spec.origin, "executable": sys.executable}))
"""


def parse_gpu_ids(value: str, tp_size: int | None) -> str:
    """Validate a single-node device list and return its canonical form."""
    tokens = [token.strip() for token in value.split(",")]
    if not value.strip() or any(not _DEVICE_ID.match(token) for token in tokens):
        raise ValueError(
            "--gpus must be a comma-separated list of non-negative integer device ids "
            "without leading zeros"
        )
    if len(set(tokens)) != len(tokens):
        raise ValueError(f"--gpus contains duplicate device ids: {value!r}")
    if tp_size is not None and tp_size != len(tokens):
        raise ValueError(
            f"--gpus lists {len(tokens)} device id(s) but --tp-size is {tp_size}; "
            "this single-node demo requires one unique GPU per tensor-parallel rank"
        )
    return ",".join(tokens)


def resolve_sglang_source(value: str) -> Path | None:
    """Return the resolved target checkout's python/ directory, if configured."""
    checkout = Path.cwd().resolve()
    supervised = bool(os.environ.get("INFERRSI_RESULT_PATH"))
    source = Path(value).expanduser().resolve() if value.strip() else None
    if supervised:
        if source is None:
            source = checkout if (checkout / "sglang").is_dir() else (checkout / "python").resolve()
        if not source.is_relative_to(checkout):
            raise ValueError("SGLANG_SOURCE must point to a package in the trial checkout")
    if source is None:
        return None
    if not (source / "sglang" / "__init__.py").is_file():
        raise ValueError(
            f"{source} is not a target checkout's python/ directory "
            "(missing sglang/__init__.py)"
        )
    return source


def verify_target_python(
    python: str, environment: dict[str, str], source: Path | None
) -> str:
    """Resolve the sglang import for the target interpreter and check its source."""
    completed = subprocess.run(
        [python, "-c", _PROBE],
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise SystemExit(f"cannot resolve sglang with {python!r}: {detail}")
    try:
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot resolve sglang with {python!r}: {completed.stdout!r}") from exc
    if not isinstance(payload, dict):
        raise SystemExit(f"cannot resolve sglang with {python!r}: {payload!r}")
    origin_value = payload.get("origin")
    if not origin_value:
        raise SystemExit(
            f"cannot resolve sglang with {python!r}: {payload.get('error', 'no origin')}"
        )
    origin = Path(origin_value).resolve()
    if source is not None:
        try:
            origin.relative_to(source)
        except ValueError:
            raise SystemExit(
                f"{python!r} imports sglang from {origin}, outside SGLANG_SOURCE {source}; "
                "serve, benchmark and evaluator must share one target checkout"
            ) from None
    return str(origin)


def start_service(serve_argv, environment: dict[str, str], log):
    """Launch the serve script through the repository's supervised runner."""
    return launch_server(serve_argv, os.getcwd(), environment, log)


def assert_port_free(port: int) -> None:
    """Reject an existing loopback listener before the service can adopt it."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((LOOPBACK, port))
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            raise SystemExit(
                f"port {port} on {LOOPBACK} is already in use; refusing to adopt a "
                "listener this trial does not own"
            ) from exc
        raise SystemExit(f"cannot check port {port} on {LOOPBACK}: {exc}") from exc
    finally:
        probe.close()


def _listening_inodes(port: int) -> set[str]:
    # /proc/net/tcp prints the IPv4 address in little-endian hex. Accept the
    # loopback address the demo binds and the wildcard address a test service
    # may bind; both are reachable through 127.0.0.1.
    suffix = f":{port:04X}"
    targets = {f"0100007F{suffix}", f"00000000{suffix}"}
    try:
        table = Path("/proc/net/tcp").read_text(encoding="ascii")
    except OSError as exc:
        raise SystemExit(f"cannot verify listener ownership: /proc/net/tcp: {exc}") from exc
    inodes = set()
    for line in table.splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 10 and fields[3] == "0A" and fields[1].upper() in targets:
            inodes.add(fields[9])
    return inodes


def _group_members(group: int) -> list[int]:
    try:
        entries = list(Path("/proc").iterdir())
    except OSError as exc:
        raise SystemExit(f"cannot verify listener ownership: /proc: {exc}") from exc
    members = []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text(encoding="ascii").rsplit(")", 1)[1].split()
        except OSError:
            continue
        if len(fields) < 3 or fields[0] == "Z":
            continue
        try:
            process_group = int(fields[2])
            pid = int(entry.name)
        except ValueError:
            continue
        if process_group == group:
            members.append(pid)
    return members


def _process_holds_socket(pid: int, inode: str) -> bool:
    wanted = f"socket:[{inode}]"
    try:
        descriptors = list(Path(f"/proc/{pid}/fd").iterdir())
    except OSError:
        return False
    for descriptor in descriptors:
        try:
            if os.readlink(descriptor) == wanted:
                return True
        except OSError:
            continue
    return False


def assert_owned_listener(port: int, ownership: dict) -> None:
    """Require the loopback listener on ``port`` to belong to the launched group."""
    inodes = _listening_inodes(port)
    if not inodes:
        raise SystemExit(f"no IPv4 loopback listener found on port {port} after readiness")
    group = int(ownership["process_group_id"])
    members = _group_members(group)
    if not members:
        raise SystemExit(
            f"cannot verify listener ownership: service group {group} has no live processes"
        )
    foreign = [
        inode
        for inode in inodes
        if not any(_process_holds_socket(pid, inode) for pid in members)
    ]
    if foreign:
        raise SystemExit(
            f"port {port} is held outside service group {group}; refusing a /health "
            "response that may come from a foreign listener"
        )


def wait_ready(
    base_url: str, timeout: float, process, ownership: dict, port: int, *, pd_router=False
) -> None:
    """Wait for an owned listener to answer /health with 200."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"service exited before ready (rc={process.returncode})")
        try:
            with _OPENER.open(base_url + "/health", timeout=2) as response:
                if response.status == 200:
                    require_service(process, ownership, port)
                    if pd_router:
                        # Router health can precede registration of the first P/D pair.
                        request = urllib.request.Request(
                            base_url + "/generate",
                            data=b'{"text":"warmup","sampling_params":{"max_new_tokens":1}}',
                            headers={"Content-Type": "application/json"},
                        )
                        try:
                            with _OPENER.open(request, timeout=timeout) as warmup:
                                warmup.read()
                        except urllib.error.HTTPError as exc:
                            if exc.code != 503:
                                raise RuntimeError(f"PD warmup failed: {exc}") from exc
                            time.sleep(2)
                            continue
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(2)
    raise SystemExit(f"service not ready within {timeout}s")


def require_service(process, ownership: dict, port: int) -> None:
    if process.poll() is not None:
        raise SystemExit(f"service exited with status {process.returncode}")
    assert_owned_listener(port, ownership)


def stop_service(process, ownership: dict, *, suppress: bool = False) -> dict:
    """Stop the owned service group; a failed cleanup is never silent."""
    cleanup = None
    message = None
    try:
        cleanup = stop_server(process, ownership)
    except Exception as exc:
        message = f"server cleanup failed: {exc}"
    else:
        if cleanup["status"] != "completed" or cleanup["remaining_pids"]:
            message = f"server cleanup failed; remaining pids: {cleanup['remaining_pids']}"
    if message is None:
        return cleanup
    if suppress:
        print(message, file=sys.stderr)
        return {
            "status": "failed",
            "remaining_pids": (cleanup or {}).get("remaining_pids", []),
        }
    raise SystemExit(message)
