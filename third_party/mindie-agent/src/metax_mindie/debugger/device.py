"""MACA-neutral device runtime hooks discovered lazily at runtime.

[Role]
  One protocol for backend RNG, synchronization, stream identity and device
  enumeration.  Precision primitives call this protocol instead of importing
  vendor packages or branching on device type names.

[Invariants]
  * Importing this module imports neither ``torch`` nor any vendor extension.
  * Backends are discovered structurally from the already-imported ``torch``
    module: any public attribute exposing ``is_initialized`` plus
    ``synchronize`` or ``get_rng_state`` becomes a hook.  There is no
    device-name allowlist, so MACA's cu-bridge (``torch.cuda``), XPU, MPS and
    future backends are treated identically.
  * A backend method is never called with a device index unless
    ``is_initialized()`` is true.  Discovery itself performs no allocation.
  * ``stream_id`` returns a backend-provided numeric handle or ``None`` when
    the handle is unknowable; it never invents an in-process ``id`` that would
    make cross-process capsule comparison meaningless.
  * Event primitives are not part of this protocol: after the vendor
    ``npu-watch`` ring was removed no ported consumer needs them, and retaining
    them would be dead surface.

[Timeouts & Locks]
  Pure synchronous host bookkeeping.  No sleeps, subprocesses or locks; caller
  timeouts are not swallowed (``TimeoutError`` propagates).

[Side-Effect Policy]
  Read-only backend queries.  No files, network or environment writes.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

__all__ = [
    "DeviceHook",
    "DeviceHooks",
    "TorchBackendHook",
    "collect_device_indices",
    "detect_device_hooks",
    "get_device_hooks",
    "require_torch",
    "split_device_spec",
]

_TORCH = None


def require_torch():
    """Import torch lazily so stdlib-only diagnostics keep working."""
    global _TORCH
    if _TORCH is None:
        try:
            import torch  # noqa: WPS433 - deliberate lazy import
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "PyTorch is required for metax_mindie.debugger runtime primitives"
            ) from exc
        _TORCH = torch
    return _TORCH


@runtime_checkable
class DeviceHook(Protocol):
    """Structural interface every detected device backend must satisfy."""

    name: str

    def is_initialized(self) -> bool: ...

    def device_count(self) -> int | None: ...

    def current_device(self) -> int | None: ...

    def get_rng_state(self, device: int | None = None) -> Any: ...

    def set_rng_state(self, state: Any, device: int | None = None) -> None: ...

    def synchronize(self, device: int | None = None) -> None: ...

    def current_stream(self, device: int | None = None) -> Any | None: ...

    def stream_id(self, stream: Any) -> int | None: ...


def _call_optional(target, name, *args, **kwargs):
    method = getattr(target, name, None)
    if not callable(method):
        return None
    try:
        return method(*args, **kwargs)
    except TimeoutError:
        raise
    except (RuntimeError, OSError, TypeError, NotImplementedError):
        return None


class TorchBackendHook:
    """Wrap one ``torch.<backend>`` object behind the neutral protocol."""

    def __init__(self, name: str, backend: Any):
        if not name or not isinstance(name, str):
            raise ValueError("device hook name must be a non-empty string")
        self.name = str(name)
        self.backend = backend

    def is_initialized(self) -> bool:
        getter = getattr(self.backend, "is_initialized", None)
        if not callable(getter):
            return False
        try:
            return bool(getter())
        except TimeoutError:
            raise
        except (RuntimeError, OSError, TypeError):
            return False

    def device_count(self) -> int | None:
        if not self.is_initialized():
            return None
        value = _call_optional(self.backend, "device_count")
        return int(value) if value is not None else None

    def current_device(self) -> int | None:
        if not self.is_initialized():
            return None
        value = _call_optional(self.backend, "current_device")
        return int(value) if value is not None else None

    def get_rng_state(self, device: int | None = None) -> Any:
        getter = getattr(self.backend, "get_rng_state", None)
        if not callable(getter):
            raise NotImplementedError(f"{self.name} backend exposes no get_rng_state")
        return getter() if device is None else getter(int(device))

    def set_rng_state(self, state: Any, device: int | None = None) -> None:
        setter = getattr(self.backend, "set_rng_state", None)
        if not callable(setter):
            raise NotImplementedError(f"{self.name} backend exposes no set_rng_state")
        if device is None:
            setter(state)
        else:
            setter(state, int(device))

    def synchronize(self, device: int | None = None) -> None:
        sync = getattr(self.backend, "synchronize", None)
        if not callable(sync):
            return
        if device is None:
            sync()
        else:
            sync(int(device))

    def current_stream(self, device: int | None = None) -> Any | None:
        if not self.is_initialized():
            return None
        getter = getattr(self.backend, "current_stream", None)
        if not callable(getter):
            return None
        try:
            return getter() if device is None else getter(int(device))
        except TimeoutError:
            raise
        except (RuntimeError, OSError, TypeError):
            return None

    def stream_id(self, stream: Any) -> int | None:
        """Return a comparable backend stream handle, or ``None`` if unknown.

        Backend stream handles do not share a public attribute name.  A
        numeric handle is required for capsule comparison; an in-process
        ``id`` would be meaningless in a different process, so it is never
        used as a fallback.
        """
        if stream is None:
            return None
        for name in ("stream_id", "stream", "device_ptr", "cuda_stream"):
            value = getattr(stream, name, None)
            if value is None:
                continue
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
        return None


def detect_device_hooks(torch_module: Any | None = None) -> dict[str, TorchBackendHook]:
    """Discover every torch backend exposing the neutral hook surface."""
    torch = torch_module if torch_module is not None else require_torch()
    hooks: dict[str, TorchBackendHook] = {}
    for name in dir(torch):
        if name.startswith("_"):
            continue
        try:
            backend = getattr(torch, name)
        except Exception:  # pragma: no cover - exotic module attributes
            continue
        if not callable(getattr(backend, "is_initialized", None)):
            continue
        if not (
            callable(getattr(backend, "synchronize", None))
            or callable(getattr(backend, "get_rng_state", None))
        ):
            continue
        hooks[name] = TorchBackendHook(name, backend)
    return hooks


class DeviceHooks:
    """Lazily detected device hooks with optional explicit injection."""

    def __init__(self, hooks: dict[str, DeviceHook] | None = None):
        self._hooks = dict(hooks) if hooks is not None else None

    def all(self) -> dict[str, DeviceHook]:
        if self._hooks is None:
            self._hooks = detect_device_hooks()
        return dict(self._hooks)

    def get(self, name: str) -> DeviceHook | None:
        return self.all().get(str(name))

    def initialized(self) -> dict[str, DeviceHook]:
        return {
            name: hook for name, hook in self.all().items() if hook.is_initialized()
        }


_DEFAULT_HOOKS: DeviceHooks | None = None


def get_device_hooks() -> DeviceHooks:
    global _DEFAULT_HOOKS
    if _DEFAULT_HOOKS is None:
        _DEFAULT_HOOKS = DeviceHooks()
    return _DEFAULT_HOOKS


def split_device_spec(raw: Any) -> tuple[str, int | None] | None:
    """Parse ``type[:index]`` text; CPU/meta/empty specs yield ``None``."""
    text = str(raw or "").strip().lower()
    if not text or text.startswith(("cpu", "meta")):
        return None
    device_type, sep, index_text = text.partition(":")
    if not device_type:
        return None
    if sep and index_text.strip().isdigit():
        return device_type, int(index_text)
    return device_type, None


def collect_device_indices(
    specs: Any, hooks: DeviceHooks | None = None
) -> dict[str, set[int]]:
    """Collect referenced indices per device type from device-like values.

    Explicit ``type:index`` specs are recorded even when the backend is not
    initialized, so replay can reject topology changes instead of silently
    dropping device state.  Indexless specs resolve through
    ``current_device()`` only for an initialized hook.
    """
    registry = hooks if hooks is not None else get_device_hooks()
    found: dict[str, set[int]] = {}
    for raw in specs:
        parsed = split_device_spec(raw)
        if parsed is None:
            continue
        device_type, index = parsed
        if index is not None:
            found.setdefault(device_type, set()).add(int(index))
            continue
        hook = registry.get(device_type)
        if hook is None or not hook.is_initialized():
            continue
        current = hook.current_device()
        if current is not None:
            found.setdefault(device_type, set()).add(int(current))
    return found
