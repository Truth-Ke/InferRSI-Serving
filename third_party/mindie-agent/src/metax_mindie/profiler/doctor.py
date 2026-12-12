"""Profiler ``version`` and ``doctor`` diagnostics (plan §7.1).

Checks are real: an optional external tool that is not installed is reported
as ``not_available`` with a reason, never as success. Required Python
dependencies fail the command; optional data/tools do not.
"""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import sys
from typing import Any

from metax_mindie import __version__ as package_version

from .capture import ENDPOINT_ENV
from .sources import torch_trace

VERSION_SCHEMA = "metax-profiler-version/1"
DOCTOR_SCHEMA = "metax-profiler-doctor/1"


def version_document() -> dict[str, Any]:
    """Return the profiler version/runtime envelope."""
    return {
        "schema": VERSION_SCHEMA,
        "kind": "version",
        "name": "metax-profiler",
        "version": package_version,
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "category_patterns_schema": torch_trace.CATEGORY_PATTERN_SCHEMA,
        "category_patterns_file": str(torch_trace.DEFAULT_CATEGORY_PATTERN_FILE),
    }


def _module_check(name: str, *, required: bool) -> dict[str, Any]:
    found = importlib.util.find_spec(name) is not None
    return {
        "name": f"python_module:{name}",
        "status": "ok" if found else "missing",
        "required": required,
        "reason": None if found else f"python module {name!r} is not installed",
    }


def _tool_check(name: str) -> dict[str, Any]:
    path = shutil.which(name)
    return {
        "name": f"tool:{name}",
        "status": "ok" if path else "not_available",
        "required": False,
        "path": path,
        "reason": None if path else f"{name!r} was not found on PATH",
    }


def _pattern_check() -> dict[str, Any]:
    path = torch_trace.DEFAULT_CATEGORY_PATTERN_FILE
    if not path.is_file():
        return {
            "name": "category_patterns",
            "status": "missing",
            "required": True,
            "path": str(path),
            "reason": "packaged category pattern table is missing",
        }
    try:
        compiled = torch_trace.compile_category_patterns()
    except (OSError, ValueError) as exc:
        return {
            "name": "category_patterns",
            "status": "invalid",
            "required": True,
            "path": str(path),
            "reason": str(exc),
        }
    return {
        "name": "category_patterns",
        "status": "ok",
        "required": True,
        "path": str(path),
        "count": len(compiled),
        "reason": None,
    }


def _endpoint_check() -> dict[str, Any]:
    value = os.environ.get(ENDPOINT_ENV)
    return {
        "name": "capture_endpoint",
        "status": "configured" if value else "not_configured",
        "required": False,
        "env": ENDPOINT_ENV,
        "reason": None if value else f"{ENDPOINT_ENV} is not set",
    }


def run_doctor() -> dict[str, Any]:
    """Return real environment checks; missing optional tools stay N/A."""
    checks = [
        _module_check("ijson", required=True),
        _module_check("yaml", required=True),
        _module_check("torch", required=False),
        _pattern_check(),
        _tool_check("mx-smi"),
        _tool_check("mcc"),
        _endpoint_check(),
    ]
    failed = [
        check
        for check in checks
        if check.get("required") and check.get("status") != "ok"
    ]
    return {
        "schema": DOCTOR_SCHEMA,
        "kind": "doctor",
        "status": "ok" if not failed else "failed",
        "checks": checks,
        "failed_required": [check["name"] for check in failed],
        "summary": {
            "check_count": len(checks),
            "ok_count": sum(1 for check in checks if check["status"] == "ok"),
            "not_available_count": sum(
                1 for check in checks if check["status"] in {"missing", "not_available", "not_configured"}
            ),
        },
    }


def render_document(document: dict[str, Any], fmt: str = "json") -> str:
    if fmt == "json":
        return json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    lines = [
        f"{document.get('schema')} ({document.get('kind')}) status={document.get('status')}",
        "",
    ]
    for check in document.get("checks") or []:
        lines.append(
            "\t".join(
                [
                    str(check.get("name")),
                    str(check.get("status")),
                    str(check.get("reason") or ""),
                ]
            )
        )
    return "\n".join(lines).rstrip() + "\n"


__all__ = [
    "DOCTOR_SCHEMA",
    "VERSION_SCHEMA",
    "render_document",
    "run_doctor",
    "version_document",
]
