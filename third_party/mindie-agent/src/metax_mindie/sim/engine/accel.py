"""Optional native acceleration hook (deferred; pure Python is the engine).

[Role] Provide the stable ``build_accel``/``make_backend`` names callers may
  reference without requiring a C toolchain.
[Invariants] This module never creates a second runtime.  ``make_backend``
  always returns ``None`` and an honest telemetry record; ``build_accel`` is a
  no-op.  The one Engine remains the pure-Python causal engine.
[Timeouts & Locks] None.
[Side-Effect Policy] No build, no file I/O, no device access.
"""
from __future__ import annotations

from typing import Any


def build_accel(*_args: Any, **_kwargs: Any) -> None:
    """No-op: native acceleration is optional and deferred.

    Returns ``None`` so a caller that probes for an accelerator gets the same
    honest answer as a platform without a compiler.
    """
    return None


def make_backend(requested: str | None = None, *, eager_attach: bool = False
                 ) -> tuple[None, dict]:
    """Return the one honest backend record: Python, no native mirror."""
    return None, {
        "accel_backend": "python",
        "requested": requested,
        "eager_attach": bool(eager_attach),
        "backend_reason": "native_acceleration_deferred",
    }


def accel_available() -> bool:
    return False


__all__ = ["accel_available", "build_accel", "make_backend"]
