"""RNG, execution-mode and distributed-collective capture for call replay.

[Role]
  Snapshot and restore host and device RNG streams plus explicit generators,
  record the caller's grad/autocast/training/distributed execution state, and
  trace distributed collective calls so replay can detect topology changes.

[Invariants]
  * Device work goes through the MACA-neutral ``DeviceHook`` protocol; this
    module never imports a vendor extension and never branches on device type
    names.
  * RNG restoration targets only initialized backends and the exact device
    indices referenced by the captured call.  ``get_rng_state_all`` is never
    called and no backend is imported implicitly.
  * Collective tracing only wraps ``torch.distributed`` while active and always
    restores the exact original callables in ``finally``.
  * The recorded trace is a list of ``(op_name, group_rank, group_world_size)``
    tuples; it never contains tensor payloads.
  * Deterministic-mode environment variables are supplied by a data-driven
    profile/parameter, never hard-coded per vendor.

[Timeouts & Locks]
  Synchronous host-side bookkeeping.  No sleeps, subprocesses or locks.

[Side-Effect Policy]
  ``_apply_det_lock`` may set caller-supplied environment variables.  Tracing
  temporarily monkey-patches ``torch.distributed`` functions and restores them.
"""
from __future__ import annotations

import inspect
import os
import sys
from contextlib import contextmanager

from ..device import collect_device_indices, get_device_hooks

_COLLECTIVE_OPS = (
    "all_reduce",
    "all_gather",
    "all_gather_into_tensor",
    "reduce_scatter",
    "reduce_scatter_tensor",
    "broadcast",
    "reduce",
    "all_to_all",
    "all_to_all_single",
    "barrier",
)


def _require_torch():
    from .storage_graph import _require_torch as getter

    return getter()


def _to_cpu(value):
    move = getattr(value, "to", None)
    return move("cpu") if callable(move) else value


def _hook_map(hooks=None) -> dict:
    registry = hooks if hooks is not None else get_device_hooks()
    return registry.all()


def _autocast_device_types(torch, hooks=None) -> tuple[str, ...]:
    """Return ``cpu`` plus initialized device backends, in stable order."""
    types = ["cpu"]
    for name, hook in sorted(_hook_map(hooks).items()):
        if name == "cpu":
            continue
        if hook.is_initialized():
            types.append(name)
    return tuple(types)


def _referenced_devices(*snapshots, args=None, kwargs=None, module=None, hooks=None):
    """Collect device indices referenced by snapshots, generators or a module."""
    found: dict[str, set[int]] = {}
    specs = []
    for snap in snapshots:
        if snap is None:
            continue
        specs.extend(
            getattr(view, "device_str", None) for view in getattr(snap, "views", ())
        )
        specs.extend(
            getattr(node, "device_str", None)
            for node in getattr(snap, "storages", {}).values()
        )
    if args is not None or kwargs is not None or module is not None:
        specs.extend(
            getattr(generator, "device", None)
            for generator in _generator_map(args, kwargs, module).values()
        )
    for device_type, indices in collect_device_indices(specs, hooks=hooks).items():
        found.setdefault(device_type, set()).update(indices)
    return found


def _capture_rng(devices: dict[str, set[int]] | None = None, hooks=None):
    torch = _require_torch()
    state: dict[str, object] = {"cpu": torch.random.get_rng_state()}
    hook_map = _hook_map(hooks)
    for name, dev_ids in sorted((devices or {}).items()):
        if name == "cpu" or not dev_ids:
            continue
        hook = hook_map.get(name)
        if hook is None or not hook.is_initialized():
            continue
        per_device = {}
        for dev_id in sorted(dev_ids):
            try:
                per_device[int(dev_id)] = _to_cpu(hook.get_rng_state(int(dev_id)))
            except TimeoutError:
                raise
            except (RuntimeError, OSError, TypeError, NotImplementedError):
                continue
        if per_device:
            state[f"{name}_devices"] = per_device
    return state


def _restore_rng(state, devices: dict[str, set[int]] | None = None, hooks=None):
    torch = _require_torch()
    if not state:
        return
    if state.get("cpu") is not None:
        torch.random.set_rng_state(_to_cpu(state["cpu"]))
    hook_map = _hook_map(hooks)
    allowed = devices or {}
    for key, saved_map in state.items():
        if not key.endswith("_devices") or not isinstance(saved_map, dict):
            continue
        name = key[: -len("_devices")]
        hook = hook_map.get(name)
        if hook is None or not hook.is_initialized():
            continue
        permitted = allowed.get(name)
        for raw_dev, rng_tensor in sorted(
            saved_map.items(), key=lambda item: int(item[0])
        ):
            dev_id = int(raw_dev)
            if permitted is not None and dev_id not in permitted:
                continue
            try:
                hook.set_rng_state(_to_cpu(rng_tensor), dev_id)
            except TimeoutError:
                raise
            except (RuntimeError, OSError, TypeError, NotImplementedError):
                continue


def _sync_referenced_devices(
    devices: dict[str, set[int]] | None = None, hooks=None
) -> None:
    hook_map = _hook_map(hooks)
    for name, dev_ids in sorted((devices or {}).items()):
        if name == "cpu" or not dev_ids:
            continue
        hook = hook_map.get(name)
        if hook is None or not hook.is_initialized():
            continue
        for dev_id in sorted(dev_ids):
            try:
                hook.synchronize(int(dev_id))
            except TimeoutError:
                raise
            except (RuntimeError, OSError, TypeError, NotImplementedError):
                continue


def _capture_streams(devices: dict[str, set[int]] | None = None, hooks=None):
    """Record comparable stream handles for every referenced initialized device."""
    hook_map = _hook_map(hooks)
    streams: dict[str, dict[str, dict[str, int]]] = {}
    for name, dev_ids in sorted((devices or {}).items()):
        if name == "cpu" or not dev_ids:
            continue
        hook = hook_map.get(name)
        if hook is None or not hook.is_initialized():
            continue
        per_device = {}
        for dev_id in sorted(dev_ids):
            try:
                stream = hook.current_stream(int(dev_id))
            except TimeoutError:
                raise
            except (RuntimeError, OSError, TypeError, NotImplementedError):
                continue
            if stream is None:
                continue
            stream_id = hook.stream_id(stream)
            if stream_id is None:
                # An unknowable handle is not comparable; record nothing
                # rather than inventing an in-process id.
                continue
            per_device[str(int(dev_id))] = {"stream_id": int(stream_id)}
        if per_device:
            streams[name] = per_device
    return streams


def _stream_mismatch(expected: dict, observed: dict) -> list[dict]:
    """Compare captured stream handles, treating ``None`` capture as unknown."""
    mismatches = []
    for device_type, expected_devices in (expected or {}).items():
        if not isinstance(expected_devices, dict):
            continue
        observed_devices = (observed or {}).get(device_type) or {}
        for raw_index, info in expected_devices.items():
            expected_id = info.get("stream_id") if isinstance(info, dict) else None
            if expected_id is None:
                continue
            current = observed_devices.get(raw_index) or {}
            observed_id = current.get("stream_id") if isinstance(current, dict) else None
            if observed_id != expected_id:
                mismatches.append(
                    {
                        "device_type": device_type,
                        "device_index": int(raw_index),
                        "expected_stream_id": expected_id,
                        "observed_stream_id": observed_id,
                    }
                )
    return mismatches


def _generator_map(args, kwargs, module):
    torch = _require_torch()
    from .storage_graph import flatten_tree_with_paths, path_to_string

    result = {}

    def collect(prefix, value):
        for path, leaf in flatten_tree_with_paths(value):
            if isinstance(leaf, torch.Generator):
                result[path_to_string((prefix,) + tuple(path))] = leaf

    if args is not None:
        collect("args", args)
    if kwargs is not None:
        collect("kwargs", kwargs)
    if module is not None:
        for module_name, submodule in module.named_modules(remove_duplicate=False):
            prefix = f"{module_name}." if module_name else ""
            for name, value in vars(submodule).items():
                if isinstance(value, torch.Generator):
                    result[f"module.{prefix}{name}"] = value
    return result


def _capture_generators(args, kwargs, module):
    return {
        path: generator.get_state()
        for path, generator in _generator_map(args, kwargs, module).items()
    }


def _restore_generators(state, args, kwargs, module):
    saved = state.get("generators") if state else None
    if not saved:
        return
    live = _generator_map(args, kwargs, module)
    for path, generator_state in saved.items():
        generator = live.get(path)
        if generator is not None:
            generator.set_state(generator_state)


def _distributed_initialized(torch):
    distributed = getattr(torch, "distributed", None)
    if distributed is None or not hasattr(distributed, "is_initialized"):
        return False
    try:
        return bool(distributed.is_initialized())
    except TimeoutError:
        raise
    except (RuntimeError, OSError):
        return False


def _distributed_topology(torch):
    distributed = getattr(torch, "distributed", None)
    if not _distributed_initialized(torch):
        return None
    try:
        return int(distributed.get_rank()), int(distributed.get_world_size())
    except TimeoutError:
        raise
    except (RuntimeError, OSError, AttributeError):
        return None


def _apply_det_lock(torch, det_lock, det_env=None, hooks=None):
    """Apply caller-profiled deterministic env vars and report preconditions."""
    env = {
        str(key): str(value)
        for key, value in dict(det_env or {}).items()
        if value is not None
    }
    initialized = sorted(
        name
        for name, hook in _hook_map(hooks).items()
        if name != "cpu" and hook.is_initialized()
    )
    report = {
        "requested": bool(det_lock),
        "applied": False,
        "distributed_initialized_before": _distributed_initialized(torch),
        "device_backends_initialized_before": initialized,
    }
    if report["distributed_initialized_before"] or initialized:
        report["warning"] = "backend_already_initialized"
    if det_lock:
        if not env:
            report["reason"] = "deterministic_env_not_configured"
        else:
            os.environ.update(env)
            report["applied"] = True
            report["effective"] = dict(env)
    return report


def _capture_execution_state(fn_or_module, devices=None, hooks=None):
    torch = _require_torch()
    hook_map = _hook_map(hooks)
    state = {
        "grad_enabled": bool(torch.is_grad_enabled()),
        "inference_mode": bool(torch.is_inference_mode_enabled()),
        "autocast": False,
        "autocast_device_type": None,
        "autocast_dtype": None,
        "training": None,
        "submodule_training": None,
        "torch_version": torch.__version__,
        "device_backends": {
            name: {
                "initialized": bool(hook.is_initialized()),
                "device_count": hook.device_count() if hook.is_initialized() else None,
            }
            for name, hook in sorted(hook_map.items())
        },
        "streams": _capture_streams(devices, hooks=hooks),
        "distributed_initialized": _distributed_initialized(torch),
        "distributed_rank": None,
        "distributed_world_size": None,
    }
    topology = _distributed_topology(torch)
    if topology is not None:
        state["distributed_rank"], state["distributed_world_size"] = topology
    if isinstance(fn_or_module, torch.nn.Module):
        state["training"] = bool(fn_or_module.training)
        state["submodule_training"] = {
            name: bool(submodule.training)
            for name, submodule in fn_or_module.named_modules(remove_duplicate=False)
        }
    try:
        state["autocast"] = bool(torch.is_autocast_enabled())
    except TypeError:
        pass
    for device_type in _autocast_device_types(torch, hooks):
        getter = getattr(torch, "get_autocast_dtype", None)
        if getter is None:
            break
        try:
            if torch.is_autocast_enabled(device_type):
                state["autocast"] = True
                state["autocast_device_type"] = device_type
                state["autocast_dtype"] = str(getter(device_type))
                break
        except (TypeError, RuntimeError):
            continue
    return state


def _callable_metadata(fn_or_module):
    torch = _require_torch()
    metadata = {
        "is_module": isinstance(fn_or_module, torch.nn.Module),
        "type": type(fn_or_module).__name__,
        "module": getattr(fn_or_module, "__module__", None),
        "qualname": getattr(fn_or_module, "__qualname__", None),
        "name": getattr(fn_or_module, "__name__", None),
        "torch_version": torch.__version__,
        "distributed_initialized": _distributed_initialized(torch),
    }
    if metadata["is_module"]:
        metadata["class_module"] = type(fn_or_module).__module__
        metadata["class_qualname"] = type(fn_or_module).__qualname__
        metadata["training"] = bool(fn_or_module.training)
        metadata["extra_repr"] = _bounded_repr(fn_or_module)
    else:
        metadata["import_path"] = (
            f"{metadata['module']}:{metadata['qualname']}"
            if metadata["module"]
            and metadata["qualname"]
            and "<" not in metadata["qualname"]
            else None
        )
        metadata["repr"] = _bounded_repr(fn_or_module)
    return metadata


def _bounded_repr(value, limit=512):
    try:
        text = repr(value)
    except Exception:  # pragma: no cover - exotic callables
        return None
    return text if len(text) <= limit else text[:limit] + "..."


def _collective_group(fn, args, kwargs):
    group = kwargs.get("group")
    if group is not None:
        return group
    try:
        bound = inspect.signature(fn).bind_partial(*args, **kwargs)
        return bound.arguments.get("group")
    except (TypeError, ValueError):
        return None


def _record_collective_group(distributed, name, group, trace):
    try:
        rank = int(distributed.get_rank(group))
        world = int(distributed.get_world_size(group))
    except TimeoutError:
        raise
    except (RuntimeError, OSError, TypeError, AttributeError):
        rank = world = None
    trace.append((name, rank, world))


def _record_collective(distributed, name, fn, args, kwargs, trace):
    _record_collective_group(
        distributed, name, _collective_group(fn, args, kwargs), trace
    )


@contextmanager
def trace_collectives(torch, trace):
    """Record ``(op, group_rank, group_world_size)`` while a call executes."""
    distributed = getattr(torch, "distributed", None)
    if distributed is None or not _distributed_initialized(torch):
        yield
        return
    distributed_c10d = getattr(distributed, "distributed_c10d", None)
    targets = [t for t in (distributed, distributed_c10d) if t is not None]
    originals = []
    code_map = {}
    wrapped = set()
    try:
        for target in targets:
            for name in _COLLECTIVE_OPS:
                fn = getattr(target, name, None)
                if not callable(fn):
                    continue
                for candidate in (fn, getattr(fn, "__wrapped__", None)):
                    code = getattr(candidate, "__code__", None)
                    if code is not None and code not in code_map:
                        code_map[code] = (name, fn)
                if id(fn) in wrapped:
                    continue
                wrapped.add(id(fn))
                originals.append((target, name, fn))
                profiling = getattr(fn, "__code__", None) is not None

                def wrapper(*args, __fn=fn, __name=name, __profiled=profiling, **kwargs):
                    if not __profiled:
                        _record_collective(
                            distributed, __name, __fn, args, kwargs, trace
                        )
                    return __fn(*args, **kwargs)

                setattr(target, name, wrapper)

        def profile(frame, event, _arg):
            if event != "call" or frame.f_code not in code_map:
                return
            parent = frame.f_back
            while parent is not None:
                if parent.f_code in code_map:
                    return
                parent = parent.f_back
            name, fn = code_map[frame.f_code]
            args = frame.f_locals.get("args")
            kwargs = frame.f_locals.get("kwargs")
            if isinstance(args, tuple) and isinstance(kwargs, dict):
                group = _collective_group(fn, args, kwargs)
            else:
                group = frame.f_locals.get("group")
            _record_collective_group(distributed, name, group, trace)

        previous = sys.getprofile()
        sys.setprofile(profile)
        try:
            yield
        finally:
            sys.setprofile(previous)
    finally:
        for target, name, fn in originals:
            setattr(target, name, fn)


def normalized_collective_trace(trace):
    return [tuple(item) for item in (trace or ())]
