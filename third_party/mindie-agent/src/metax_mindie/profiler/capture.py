"""HTTP profile-control capture commands (plan §7.1 ``capture``).

The SGLang/vLLM serving stack exposes profiler control as HTTP endpoints
(``POST /start_profile`` and ``POST /stop_profile``). This module makes those
calls with the Python standard library only; it never fabricates a capture
receipt. The endpoint is explicit configuration (``--endpoint`` or the
``METAX_MINDIE_PROFILE_ENDPOINT`` environment variable); no host or port is
hard-coded.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Mapping

CAPTURE_SCHEMA = "metax-profiler-capture/1"
ENDPOINT_ENV = "METAX_MINDIE_PROFILE_ENDPOINT"
DEFAULT_TIMEOUT_S = 60.0

ACTIONS: dict[str, tuple[str, bool]] = {
    # action -> (path suffix, sends a start body)
    "start": ("/start_profile", True),
    "start_profile": ("/start_profile", True),
    "stop": ("/stop_profile", False),
    "stop_profile": ("/stop_profile", False),
}

#: ``--gear`` selects the declared recording depth; it never synthesises
#: profiler output. ``deep`` records stacks and tensor shapes.
GEARS: dict[str, dict[str, Any]] = {
    "fast": {"with_stack": False, "record_shapes": False},
    "deep": {"with_stack": True, "record_shapes": True},
}


def resolve_endpoint(endpoint: str | None, *, environ: Mapping[str, str] | None = None) -> str:
    """Return a validated endpoint URL from the flag or environment."""
    env = os.environ if environ is None else environ
    raw = endpoint if endpoint is not None else env.get(ENDPOINT_ENV)
    if not raw:
        raise ValueError(
            "capture endpoint is not configured; pass --endpoint URL or set "
            f"{ENDPOINT_ENV}"
        )
    parsed = urllib.parse.urlsplit(str(raw).strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            "capture endpoint must be an http(s) URL with a host, got "
            f"{raw!r}"
        )
    if parsed.username or parsed.password:
        raise ValueError("capture endpoint must not embed credentials")
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", "")
    )


def _start_body(
    *,
    output_dir: str | None,
    profile_id: str | None,
    activities: str | None,
    gear: str | None,
    body: Mapping[str, Any] | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = dict(body or {})
    if output_dir is not None:
        payload["output_dir"] = output_dir
    if profile_id is not None:
        payload["profile_id"] = profile_id
    if activities is not None:
        payload["activities"] = [
            item.strip() for item in str(activities).split(",") if item.strip()
        ]
    if gear is not None:
        if gear not in GEARS:
            raise ValueError(f"gear must be one of {sorted(GEARS)}, got {gear!r}")
        payload.update(GEARS[gear])
    return payload


def _send(
    url: str,
    payload: Mapping[str, Any] | None,
    *,
    timeout_s: float,
) -> tuple[int | None, str, float, str | None]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            body = response.read().decode("utf-8", "replace")
            return response.status, body, time.monotonic() - started, None
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        return exc.code, body, time.monotonic() - started, f"http_status_{exc.code}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return None, "", time.monotonic() - started, f"request_failed: {exc}"


def run_capture_http(
    action: str,
    *,
    endpoint: str | None = None,
    output_dir: str | None = None,
    profile_id: str | None = None,
    activities: str | None = None,
    gear: str | None = None,
    body: Mapping[str, Any] | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Perform one real profile-control call and return its receipt.

    ``status`` is ``completed`` only for a 2xx response; an HTTP or network
    failure is ``failed`` with a reason and the call returns a nonzero exit
    code at the CLI boundary.
    """
    if action not in ACTIONS:
        raise ValueError(f"unknown capture action {action!r}; use {sorted(ACTIONS)}")
    if timeout_s <= 0:
        raise ValueError("capture timeout must be > 0")
    base = resolve_endpoint(endpoint, environ=environ)
    suffix, sends_body = ACTIONS[action]
    payload = (
        _start_body(
            output_dir=output_dir,
            profile_id=profile_id,
            activities=activities,
            gear=gear,
            body=body,
        )
        if sends_body
        else None
    )
    url = base + suffix
    status_code, response_body, elapsed, failure = _send(
        url, payload, timeout_s=float(timeout_s)
    )
    completed = failure is None and status_code is not None and 200 <= status_code < 300
    return {
        "schema": CAPTURE_SCHEMA,
        "kind": "capture_http",
        "action": action,
        "endpoint": base,
        "request_path": suffix,
        "request": payload,
        "http_status": status_code,
        "elapsed_ms": round(elapsed * 1000.0, 3),
        "response_body_excerpt": response_body[:2000],
        "status": "completed" if completed else "failed",
        "error": None if completed else (failure or f"unexpected_http_status:{status_code}"),
    }


__all__ = [
    "ACTIONS",
    "CAPTURE_SCHEMA",
    "DEFAULT_TIMEOUT_S",
    "ENDPOINT_ENV",
    "GEARS",
    "resolve_endpoint",
    "run_capture_http",
]
