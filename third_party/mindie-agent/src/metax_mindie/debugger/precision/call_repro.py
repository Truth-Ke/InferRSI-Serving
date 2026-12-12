"""Call freezer, exact-view replayer, jitter and explicit reference evaluators.

[Role]
  Snapshot the shared pre-call storage graph, RNG/execution state and callable
  metadata; execute once; save a capsule; then replay from the captured
  pre-call state for every repeat trial and run optional jitter,
  explicit-reference and explicit fake-quant evaluators.

[Invariants]
  * The default capsule is metadata-only: shape, dtype, stride, device, storage
    aliases, sampled values and statistics, plus RNG and execution state.
    ``full_tensor_dump=True`` is the explicit opt-in that adds storage bytes
    and enables byte-exact replay.
  * A capsule stores shared ``UntypedStorage`` bytes once plus exact tensor
    views; replay reconstructs aliases instead of independent contiguous copies.
  * Every repeat trial re-enters from the pre-call snapshot and restores RNG
    state, so in-place input/parameter mutations never accumulate.
  * ``reference_check`` without an explicit reference function reports
    ``unsupported`` unless ``mode='reference_check'`` requests the automatic
    FP32 enclosure (intermediate half-precision casts stay FP32).
  * ``fakequant_check`` without a contract reports ``unsupported``; original
    weight loss is reported only when original weights are explicitly supplied.
  * Replaying a metadata-only capsule returns ``status='unsupported'`` with
    reason ``full_tensor_dump_required``; it never fabricates an output.
  * Det-lock is reported with a warning when a distributed/device backend was
    already initialized; environment changes are never presented as
    retroactive.  Environment variable names come from caller data, not from
    vendor constants.

[Timeouts & Locks]
  Caller-controlled synchronous execution.  No sleeps, subprocess, network or
  locks.  Replay timings are measured, not promised; device synchronization is
  performed only around timed trials on available backends.

[Side-Effect Policy]
  Capture executes the supplied callable and may write ``save_path`` via
  ``torch.save``.  Replay mutates only reconstructed/live call tensors and
  module buffers.  ``det_lock`` may set caller-supplied environment variables.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ...contracts import DEBUG_CAPSULE
from ..jitter import JitterAccumulator
from ..metrics import _tensor_metrics
from .call_state import (
    _apply_det_lock,
    _callable_metadata,
    _capture_execution_state,
    _capture_generators,
    _capture_rng,
    _capture_streams,
    _distributed_initialized,
    _distributed_topology,
    _referenced_devices,
    _restore_generators,
    _restore_rng,
    _stream_mismatch,
    _sync_referenced_devices,
    normalized_collective_trace,
    trace_collectives,
)
from .fp32_reference import (
    _UnsupportedAutoReferenceError,
    _auto_fp32_reference,
    _fakequant_verdict,
    _replay_verdict,
)
from .storage_graph import (
    CapturePolicy,
    DEFAULT_SAMPLE_SIZE,
    _live_module_map,
    _require_torch,
    capture_state_snapshot,
    flatten_tree_with_paths,
    map_tree,
    path_to_string,
    reconstruct_from_snapshot,
    restore_state_snapshot,
    snapshot_tensor_map,
)

_EVAL_UNSUPPORTED = "unsupported"
CAPSULE_SUMMARY_SCHEMA = "metax-debug-capsule-summary/1"


def _call_user_target(fn_or_module, *args, **kwargs):
    """Local boundary around user code (no diagnostics dependency)."""
    return fn_or_module(*args, **kwargs)


@dataclass
class FakeQuantContract:
    """Explicit fake-quant decomposition; never inferred from a model name."""

    bits: int
    symmetric: bool
    scale_axis: Any
    group_size: int | None = None
    zero_point: Any = None
    round_mode: str = "nearest"
    saturate: bool = True
    accum_dtype: str = "float32"

    def __post_init__(self):
        if not isinstance(self.bits, int) or self.bits < 2 or self.bits > 32:
            raise ValueError("bits must be an integer in [2, 32]")
        if self.round_mode not in {"nearest", "floor", "ceil", "trunc"}:
            raise ValueError("round_mode must be nearest/floor/ceil/trunc")
        if self.group_size is not None and int(self.group_size) <= 0:
            raise ValueError("group_size must be positive")


@dataclass
class CallCapsule:
    """Self-contained captured invocation, serializable with ``torch.save``."""

    pre: Any
    post: Any
    rng_state: dict[str, Any]
    execution_state: dict[str, Any]
    callable_metadata: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    capture_policy: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None
    format_version: int = 2


def capture_call(
    fn_or_module,
    *args,
    save_path=None,
    metadata=None,
    capture_policy=None,
    full_tensor_dump=False,
    sample_size=DEFAULT_SAMPLE_SIZE,
    device_hooks=None,
    **kwargs,
):
    """Capture one call before/after the shared storage graph is mutated."""
    torch = _require_torch()
    if not callable(fn_or_module):
        raise ValueError("fn_or_module must be callable")
    if capture_policy is None:
        capture_policy = CapturePolicy(
            full_tensor_dump=bool(full_tensor_dump), sample_size=int(sample_size)
        )
    if not isinstance(capture_policy, CapturePolicy):
        raise ValueError("capture_policy must be a CapturePolicy")
    module = fn_or_module if isinstance(fn_or_module, torch.nn.Module) else None
    pre = capture_state_snapshot(
        args=args, kwargs=kwargs, module=module, capture_policy=capture_policy
    )
    referenced = _referenced_devices(
        pre, args=args, kwargs=kwargs, module=module, hooks=device_hooks
    )
    rng_state = _capture_rng(referenced, hooks=device_hooks)
    generators = _capture_generators(args, kwargs, module)
    if generators:
        rng_state["generators"] = generators
    execution_state = _capture_execution_state(
        fn_or_module, devices=referenced, hooks=device_hooks
    )
    callable_metadata = _callable_metadata(fn_or_module)
    result = None
    error = None
    collective_trace = []
    try:
        with trace_collectives(torch, collective_trace):
            result = _call_user_target(fn_or_module, *args, **kwargs)
    except BaseException as exc:
        error = {"type": type(exc).__name__, "message": _bounded_text(str(exc))}
        raise
    finally:
        execution_state["collective_trace"] = normalized_collective_trace(
            collective_trace
        )
        post = capture_state_snapshot(
            args=args,
            kwargs=kwargs,
            outputs=result,
            module=module,
            capture_policy=capture_policy,
        )
        capsule = CallCapsule(
            pre=pre,
            post=post,
            rng_state=rng_state,
            execution_state=execution_state,
            callable_metadata=callable_metadata,
            metadata=dict(metadata or {}),
            capture_policy=capture_policy.to_dict(),
            error=error,
        )
        if save_path is not None:
            torch.save(capsule, save_path)
    return capsule


def _load_capsule(capsule_or_path):
    torch = _require_torch()
    if isinstance(capsule_or_path, CallCapsule):
        return capsule_or_path
    if isinstance(capsule_or_path, dict):
        data = capsule_or_path
    else:
        path = Path(capsule_or_path)
        if not path.exists():
            raise FileNotFoundError(path)
        try:
            data = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # pragma: no cover - older torch
            data = torch.load(path, map_location="cpu")
    if isinstance(data, CallCapsule):
        return data
    if isinstance(data, dict) and "pre" in data and "post" in data:
        return CallCapsule(**data)
    raise ValueError("capsule must be a CallCapsule or a saved CallCapsule")


def _bounded_text(value, limit=512):
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "..."


def _artifact_path(capsule_or_path):
    if isinstance(capsule_or_path, (CallCapsule, dict)):
        return None
    return str(Path(capsule_or_path))


def capsule_summary(capsule_or_path):
    """Compact summary with its own debugger-private schema.

    The canonical ``metax-debug-capsule/1`` document is
    :func:`capsule_document`; this summary intentionally uses a different
    schema name so the two payload shapes can never be confused.
    """
    capsule = _load_capsule(capsule_or_path)
    return {
        "schema": CAPSULE_SUMMARY_SCHEMA,
        "document_schema": DEBUG_CAPSULE,
        "format_version": capsule.format_version,
        "callable": _json_safe(capsule.callable_metadata),
        "metadata": _json_safe(capsule.metadata),
        "execution_state": _json_safe(capsule.execution_state),
        "capture": _json_safe(capsule.capture_policy),
        "rng": _rng_document(capsule.rng_state),
        "provenance": _provenance_document(capsule, _artifact_path(capsule_or_path)),
        "replayable": bool(capsule.pre.is_replayable()),
        "error": _json_safe(capsule.error),
        "pre": _snapshot_summary(capsule.pre),
        "post": _snapshot_summary(capsule.post),
    }


def _snapshot_summary(snapshot):
    return {
        "roots": sorted(snapshot.roots),
        "storages": len(snapshot.storages),
        "bytes": sum(node.nbytes for node in snapshot.storages.values()),
        "views": len(snapshot.views),
        "tensor_paths": [view.tree_path for view in snapshot.views],
        "aliases": [
            {"storage_id": storage_id, "paths": paths}
            for (storage_id, _nbytes, _count), paths in sorted(
                _storage_aliases(snapshot).items()
            )
        ],
        "full_tensor_dump": bool(snapshot.is_replayable()),
        "sampled_paths": len(snapshot.samples),
        "statistics_paths": sum(
            1 for record in snapshot.samples.values() if record.statistics is not None
        ),
    }


def _storage_aliases(snapshot):
    aliases = {}
    for storage_id, node in snapshot.storages.items():
        paths = [
            view.tree_path
            for view in snapshot.views
            if view.storage_id == storage_id
        ]
        if len(paths) >= 2:
            aliases[(storage_id, int(node.nbytes), len(paths))] = paths
    return aliases


def _json_scalar(value):
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "nan"
        return "inf" if value > 0 else "-inf"
    return value


def _json_safe(value):
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, str):
        # Normalize str subclasses such as torch.TorchVersion so the JSON and
        # in-memory document shapes agree.
        return str(value)
    if isinstance(value, float):
        return _json_scalar(value)
    if isinstance(value, complex):
        return _json_scalar(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else value
        return [_json_safe(item) for item in items]
    return str(value)


def _snapshot_document(snapshot, include_samples=True):
    return {
        "roots": sorted(snapshot.roots),
        "version": snapshot.version,
        "metadata": _json_safe(snapshot.metadata),
        "storage_count": len(snapshot.storages),
        "storage_bytes": sum(node.nbytes for node in snapshot.storages.values()),
        "full_tensor_dump": bool(snapshot.is_replayable()),
        "storages": [
            {
                "storage_id": node.storage_id,
                "nbytes": node.nbytes,
                "device": node.device_str,
                "dumped": bool(node.dumped),
            }
            for node in snapshot.storages.values()
        ],
        "views": [
            {
                "tree_path": view.tree_path,
                "storage_id": view.storage_id,
                "dtype": view.dtype_str,
                "shape": list(view.shape),
                "stride": list(view.stride),
                "storage_offset": view.storage_offset,
                "device": view.device_str,
                "requires_grad": bool(view.requires_grad),
                "is_conj": bool(view.is_conj),
                "is_neg": bool(view.is_neg),
            }
            for view in snapshot.views
        ],
        "aliases": [
            {"storage_id": storage_id, "paths": paths}
            for (storage_id, _nbytes, _count), paths in sorted(
                _storage_aliases(snapshot).items()
            )
        ],
        "samples": [
            {
                "tree_path": record.tree_path,
                "sample": [_json_scalar(value) for value in record.sample],
                "sample_count": record.sample_count,
                "statistics": _json_safe(record.statistics),
            }
            for record in sorted(snapshot.samples.values(), key=lambda item: item.tree_path)
        ]
        if include_samples
        else [],
    }


def _rng_document(rng_state):
    state = rng_state or {}
    device_states = {
        key[: -len("_devices")]: sorted(int(item) for item in value)
        for key, value in state.items()
        if key.endswith("_devices") and isinstance(value, dict)
    }
    return {
        "cpu": state.get("cpu") is not None,
        "device_states": device_states,
        "generators": sorted((state.get("generators") or {}).keys()),
    }


def _path_root(path):
    for index, char in enumerate(path):
        if char in ".[":
            return path[:index]
    return path


def _descriptor_kind(path):
    root = _path_root(path)
    if root == "args":
        return "argument"
    if root == "kwargs":
        return "keyword_argument"
    if root == "outputs":
        return "output"
    if root == "module":
        if ".parameters." in path:
            return "parameter"
        if ".buffers." in path:
            return "buffer"
        if ".attributes." in path:
            return "attribute"
        return "module_state"
    return root


def _descriptor(view, sample=None, include_samples=True):
    return {
        "tree_path": view.tree_path,
        "kind": _descriptor_kind(view.tree_path),
        "storage_id": view.storage_id,
        "dtype": view.dtype_str,
        "shape": list(view.shape),
        "stride": list(view.stride),
        "storage_offset": view.storage_offset,
        "device": view.device_str,
        "requires_grad": bool(view.requires_grad),
        "is_conj": bool(view.is_conj),
        "is_neg": bool(view.is_neg),
        "sample": [_json_scalar(value) for value in sample.sample]
        if include_samples and sample is not None
        else [],
        "sample_count": sample.sample_count
        if include_samples and sample is not None
        else None,
        "statistics": _json_safe(sample.statistics)
        if include_samples and sample is not None
        else None,
    }


def _input_descriptors(snapshot, include_samples=True):
    descriptors = []
    for view in snapshot.views:
        if _path_root(view.tree_path) == "outputs":
            continue
        descriptors.append(
            _descriptor(
                view, snapshot.samples.get(view.tree_path), include_samples
            )
        )
    return descriptors


def _output_descriptors(snapshot, include_samples=True):
    return [
        _descriptor(view, snapshot.samples.get(view.tree_path), include_samples)
        for view in snapshot.views
        if _path_root(view.tree_path) == "outputs"
    ]


def _env_document(capsule):
    state = capsule.execution_state or {}
    return {
        "torch_version": _json_safe(state.get("torch_version")),
        "device_backends": _json_safe(state.get("device_backends") or {}),
        "distributed_initialized": bool(state.get("distributed_initialized")),
        "distributed_rank": state.get("distributed_rank"),
        "distributed_world_size": state.get("distributed_world_size"),
    }


def _execution_document(capsule):
    state = capsule.execution_state or {}
    return {
        "callable": _json_safe(capsule.callable_metadata),
        "grad_enabled": state.get("grad_enabled"),
        "inference_mode": state.get("inference_mode"),
        "autocast": bool(state.get("autocast")),
        "autocast_device_type": state.get("autocast_device_type"),
        "autocast_dtype": state.get("autocast_dtype"),
        "training": state.get("training"),
        "submodule_training": _json_safe(state.get("submodule_training")),
        "distributed": {
            "initialized": bool(state.get("distributed_initialized")),
            "rank": state.get("distributed_rank"),
            "world_size": state.get("distributed_world_size"),
        },
        "collective_trace": _json_safe(state.get("collective_trace") or []),
        "rng": _rng_document(capsule.rng_state),
        "streams": _json_safe(state.get("streams") or {}),
    }


def _expected_document():
    return {
        "status": "not_recorded",
        "reason": "reference_not_evaluated_at_capture",
    }


def _observed_document(capsule, include_samples=True):
    has_outputs = "outputs" in capsule.post.roots
    return {
        "status": "outputs_captured" if has_outputs else "no_outputs",
        "outputs": _output_descriptors(capsule.post, include_samples)
        if has_outputs
        else [],
        "error": _json_safe(capsule.error),
    }


def _artifact_document(path):
    if path is None:
        return None
    artifact = Path(path)
    if not artifact.is_file():
        return None
    digest = hashlib.sha256()
    with artifact.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(artifact),
        "sha256": digest.hexdigest(),
        "bytes": artifact.stat().st_size,
    }


def _provenance_document(capsule, artifact_path):
    return {
        "producer": "metax_mindie.debugger.precision.capture_call",
        "callable_import_path": capsule.callable_metadata.get("import_path"),
        "torch_version": _json_safe(capsule.execution_state.get("torch_version")),
        "capture_policy": _json_safe(capsule.capture_policy),
        "artifact": _artifact_document(artifact_path),
    }


def capsule_document(capsule_or_path, *, include_samples=True):
    """Serialize the canonical ``metax-debug-capsule/1`` document."""
    artifact_path = _artifact_path(capsule_or_path)
    capsule = _load_capsule(capsule_or_path)
    return {
        "schema": DEBUG_CAPSULE,
        "format_version": capsule.format_version,
        "capture": _json_safe(capsule.capture_policy),
        "provenance": _provenance_document(capsule, artifact_path),
        "metadata": _json_safe(capsule.metadata),
        "inputs": _input_descriptors(capsule.pre, include_samples),
        "env": _env_document(capsule),
        "execution": _execution_document(capsule),
        "expected": _expected_document(),
        "observed": _observed_document(capsule, include_samples),
        "replayable": bool(capsule.pre.is_replayable()),
        "pre": _snapshot_document(capsule.pre, include_samples=include_samples),
        "post": _snapshot_document(capsule.post, include_samples=include_samples),
    }


def _resolve_callable(capsule, fn_or_module):
    if fn_or_module is not None:
        return fn_or_module
    path = capsule.callable_metadata.get("import_path")
    if not path or ":" not in path:
        raise ValueError("callable reconstruction requires fn_or_module=...")
    module_name, qualname = path.split(":", 1)
    try:
        target = __import__(module_name, fromlist=[qualname.split(".")[0]])
        for part in qualname.split("."):
            target = getattr(target, part)
    except (ImportError, AttributeError) as exc:
        raise ValueError("callable reconstruction requires fn_or_module=...") from exc
    if not callable(target):
        raise ValueError("captured import path is not callable")
    return target


def _capsule_policy(capsule):
    raw = capsule.capture_policy or {}
    if isinstance(raw, CapturePolicy):
        return raw
    try:
        return CapturePolicy(
            full_tensor_dump=bool(raw.get("full_tensor_dump", True)),
            sample_size=int(raw.get("sample_size", 0)),
            statistics=bool(raw.get("statistics", False)),
        )
    except (AttributeError, TypeError, ValueError):
        return CapturePolicy(full_tensor_dump=True, sample_size=0, statistics=False)


def _unsupported_replay_result(capsule, repeat, reason, det_env=None, device_hooks=None):
    torch = _require_torch()
    det_report = _apply_det_lock(
        torch, False, det_env=det_env, hooks=device_hooks
    )
    undumped = capsule.pre.undumped_storages()
    return {
        "status": _EVAL_UNSUPPORTED,
        "reason": reason,
        "repeat": int(repeat),
        "cold_start_ms": None,
        "warm_replay_p50_ms": None,
        "warm_replay_p95_ms": None,
        "measurements_ms": [],
        "det_lock": det_report,
        "det_lock_warning": det_report.get("warning"),
        "jitter_repeat": _jitter_repeat([]),
        "reference_check": {"status": _EVAL_UNSUPPORTED, "reason": reason},
        "fakequant_check": {"status": _EVAL_UNSUPPORTED, "reason": reason},
        "verdict": _EVAL_UNSUPPORTED,
        "outputs": None,
        "capture": _json_safe(capsule.capture_policy),
        "missing_dumped_storages": len(undumped),
    }


def _module_storage_overrides(snapshot, module):
    live = _live_module_map(module)
    overrides = {}
    for view in snapshot.views:
        tensor = live.get(view.tree_path)
        if tensor is None:
            continue
        node = snapshot.storages.get(view.storage_id)
        if node is None:
            continue
        storage = tensor.untyped_storage()
        if int(storage.nbytes()) == node.nbytes:
            overrides[view.storage_id] = storage
    return overrides


def _module_tensor_overrides(capsule, module):
    """Map captured tensor identities to live parameters/buffers by path."""
    template = capsule.pre.roots.get("module") or {}
    live = _live_module_map(module)
    by_id = {}
    for table, prefix in (
        ("parameters", "module.parameters"),
        ("buffers", "module.buffers"),
    ):
        for name, ref in template.get(table, {}).items():
            tensor = live.get(f"{prefix}.{name}")
            tensor_id = getattr(ref, "tensor_id", None)
            if tensor is not None and tensor_id is not None:
                by_id[tensor_id] = tensor
    return {
        view.tree_path: by_id[view.tensor_id]
        for view in capsule.pre.views
        if view.tensor_id in by_id
    }


def _prepare_state(capsule, module):
    torch = _require_torch()
    outer_inference = (
        not capsule.execution_state.get("inference_mode")
        and torch.is_inference_mode_enabled()
    )
    with (torch.inference_mode(False) if outer_inference else contextlib.nullcontext()):
        overrides = (
            _module_storage_overrides(capsule.pre, module)
            if module is not None
            else None
        )
        tensor_overrides = (
            _module_tensor_overrides(capsule, module)
            if module is not None
            else None
        )
        state = reconstruct_from_snapshot(
            capsule.pre,
            storage_overrides=overrides,
            tensor_overrides=tensor_overrides,
        )
        args = state.get("args", ())
        kwargs = state.get("kwargs", {})
        if module is not None and "module" in capsule.pre.roots:
            restore_state_snapshot(capsule.pre, module=module)
        restore_state_snapshot(
            capsule.pre,
            args=args if "args" in capsule.pre.roots else None,
            kwargs=kwargs if "kwargs" in capsule.pre.roots else None,
        )
        if outer_inference:
            args = _clone_inference_values(args)
            kwargs = _clone_inference_values(kwargs)
    return args, kwargs


def _clone_inference_values(value):
    torch = _require_torch()
    checker = getattr(torch, "is_inference", None)
    if checker is None:
        return value
    memo = {}

    def convert(leaf):
        if isinstance(leaf, torch.Tensor):
            try:
                if checker(leaf):
                    clone = memo.get(id(leaf))
                    if clone is None:
                        clone = leaf.clone()
                        memo[id(leaf)] = clone
                    return clone
            except (RuntimeError, TypeError):
                pass
        return leaf

    return map_tree(value, convert)


def _run_with_state(fn, args, kwargs, execution_state, module=None, device_hooks=None):
    torch = _require_torch()
    from .call_state import _autocast_device_types

    previous_training = {}
    if module is not None:
        previous_training = {
            name: bool(submodule.training)
            for name, submodule in module.named_modules(remove_duplicate=False)
        }
    try:
        with contextlib.ExitStack() as stack:
            captured_inference = bool(execution_state.get("inference_mode"))
            if captured_inference:
                stack.enter_context(torch.inference_mode())
            elif torch.is_inference_mode_enabled():
                stack.enter_context(torch.inference_mode(False))
            # inference_mode(False) resets grad mode, so re-apply it afterwards.
            stack.enter_context(
                torch.set_grad_enabled(bool(execution_state.get("grad_enabled", True)))
            )
            if execution_state.get("autocast"):
                device_type = execution_state.get("autocast_device_type") or "cpu"
                dtype_name = execution_state.get("autocast_dtype") or ""
                dtype = getattr(torch, dtype_name.rsplit(".", 1)[-1], None)
                if dtype is None:
                    stack.enter_context(torch.autocast(device_type=device_type, enabled=True))
                else:
                    stack.enter_context(
                        torch.autocast(device_type=device_type, dtype=dtype, enabled=True)
                    )
            else:
                # Disable inherited outer autocast for detected backends only.
                for device_type in _autocast_device_types(torch, device_hooks):
                    try:
                        stack.enter_context(
                            torch.autocast(device_type=device_type, enabled=False)
                        )
                    except (RuntimeError, TypeError):
                        continue
            if module is not None:
                targets = execution_state.get("submodule_training")
                if targets:
                    for name, submodule in module.named_modules(remove_duplicate=False):
                        if name in targets:
                            submodule.training = bool(targets[name])
                elif execution_state.get("training") is not None:
                    module.train(bool(execution_state["training"]))
            return _call_user_target(fn, *args, **kwargs)
    finally:
        if module is not None:
            for name, submodule in module.named_modules(remove_duplicate=False):
                if name in previous_training:
                    submodule.training = previous_training[name]


def _trial_output_values(output):
    torch = _require_torch()
    result = {}
    for path, leaf in flatten_tree_with_paths(output, dedupe_containers=True):
        key = path_to_string(("outputs",) + tuple(path))
        if isinstance(leaf, torch.Tensor):
            result[key] = leaf.detach().to("cpu").clone()
        elif leaf is None or isinstance(leaf, (bool, int, float, complex, str, bytes)):
            result[key] = leaf
    return result


def _trial_output_tensors(output):
    return {
        path: value
        for path, value in _trial_output_values(output).items()
        if _require_torch().is_tensor(value)
    }


def _percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(math.ceil(fraction * len(ordered))) - 1))
    return float(ordered[index])


def _jitter_repeat(trials, accumulator=None):
    if accumulator is None:
        accumulator = JitterAccumulator()
        for trial in trials:
            accumulator.update(trial)
    return accumulator.report()


def _scalar_equal(left, right):
    if isinstance(left, float) and isinstance(right, float):
        if math.isnan(left) and math.isnan(right):
            return True
    try:
        return bool(left == right)
    except Exception:
        return left is right


def _reference_check(
    capsule,
    module,
    reference_fn,
    actual_post,
    reference_atol,
    reference_rtol,
    device_hooks=None,
):
    if reference_fn is None:
        return {"status": _EVAL_UNSUPPORTED, "reason": "explicit_reference_fn_required"}
    torch = _require_torch()
    pre_devices = _referenced_devices(
        capsule.pre, module=module, hooks=device_hooks
    )
    _restore_rng(capsule.rng_state, pre_devices, hooks=device_hooks)
    try:
        # Restore the original module even when the reference is a plain
        # function closing over it; otherwise it would see the last trial's
        # in-place mutations.
        args, kwargs = _prepare_state(capsule, module)
        _restore_generators(capsule.rng_state, args, kwargs, module)
        reference_output = _run_with_state(
            reference_fn,
            args,
            kwargs,
            capsule.execution_state,
            module,
            device_hooks=device_hooks,
        )
        ref_post = capture_state_snapshot(
            args=args, kwargs=kwargs, outputs=reference_output, module=module,
            capture_policy=CapturePolicy(full_tensor_dump=True, sample_size=0,
                                         statistics=False),
        )
    except _UnsupportedAutoReferenceError as exc:
        return {"status": _EVAL_UNSUPPORTED, "reason": str(exc)}
    except Exception as exc:
        return {"status": "error", "reason": type(exc).__name__}

    def scalar_leaves(snapshot):
        rebuilt = reconstruct_from_snapshot(snapshot)
        leaves = {}
        for root, value in rebuilt.items():
            for path, leaf in flatten_tree_with_paths(value):
                if not isinstance(leaf, torch.Tensor):
                    leaves[path_to_string((root,) + tuple(path))] = leaf
        return leaves

    actual_leaves = scalar_leaves(actual_post)
    ref_leaves = scalar_leaves(ref_post)
    if set(actual_leaves) != set(ref_leaves):
        return {"status": "fail", "reason": "state_structure_mismatch"}
    scalar_mismatches = [
        path
        for path in actual_leaves
        if not _scalar_equal(ref_leaves[path], actual_leaves[path])
    ]
    ref = snapshot_tensor_map(ref_post, device="cpu")
    act = snapshot_tensor_map(actual_post, device="cpu")
    if set(ref) != set(act):
        return {"status": "fail", "reason": "state_structure_mismatch"}
    mismatches = 0
    max_abs = 0.0
    max_rel = 0.0
    per_path = []
    for path in sorted(ref):
        metric = _tensor_metrics(path, ref[path], act[path], [], None)
        if metric.get("status") != "ok":
            return {
                "status": "fail",
                "reason": f"tensor_metric_{metric.get('status')}",
                "per_path": per_path,
            }
        left, right = act[path], ref[path]
        if not left.dtype.is_floating_point and not left.is_complex():
            count = int((left != right).sum().item())
        elif left.is_complex():
            close = torch.isclose(
                left.to(torch.complex128),
                right.to(torch.complex128),
                atol=float(reference_atol),
                rtol=float(reference_rtol),
                equal_nan=True,
            )
            count = int((~close).sum().item())
        else:
            close = torch.isclose(
                left.to(dtype=torch.float64),
                right.to(dtype=torch.float64),
                atol=float(reference_atol),
                rtol=float(reference_rtol),
                equal_nan=True,
            )
            count = int((~close).sum().item())
        mismatches += count
        max_abs = max(max_abs, float(metric.get("max_abs_err", 0.0)))
        max_rel = max(max_rel, float(metric.get("rel_l2_err", 0.0)))
        per_path.append({"tree_path": path, "mismatch_count": count, **metric})
    report = {
        "status": "pass" if (mismatches == 0 and not scalar_mismatches) else "fail",
        "atol": float(reference_atol),
        "rtol": float(reference_rtol),
        "mismatch_count": mismatches,
        "max_abs_err": max_abs,
        "rel_l2_err": max_rel,
        "per_path": per_path,
    }
    if scalar_mismatches:
        if mismatches == 0:
            report["reason"] = "scalar_state_mismatch"
        report["scalar_mismatch_paths"] = sorted(scalar_mismatches)[:16]
    return report


def _round_values(values, mode):
    if mode == "nearest":
        return values.round()
    if mode == "floor":
        return values.floor()
    if mode == "ceil":
        return values.ceil()
    return values.trunc()


def fake_quantize(tensor, contract: FakeQuantContract):
    """Apply a declared scale-axis/grouping fake-quant contract."""
    torch = _require_torch()
    source = tensor.detach().to(torch.float32)
    original_shape = tuple(source.shape)
    if contract.group_size is not None and source.numel():
        if source.dim() == 0:
            raise ValueError("group_size requires a tensor with a last dimension")
        group = int(contract.group_size)
        if source.shape[-1] % group:
            raise ValueError("group_size must divide the last dimension")
        flat = source.reshape(-1, group)
        return fake_quantize(
            flat,
            FakeQuantContract(
                bits=contract.bits,
                symmetric=contract.symmetric,
                scale_axis=0,
                group_size=None,
                zero_point=contract.zero_point,
                round_mode=contract.round_mode,
                saturate=contract.saturate,
                accum_dtype=contract.accum_dtype,
            ),
        ).reshape(original_shape)
    axis = contract.scale_axis
    if source.dim() == 0 or axis is None:
        reduce_dims = tuple(range(source.dim()))
    elif isinstance(axis, int):
        reduce_dims = tuple(
            index for index in range(source.dim()) if index != axis % source.dim()
        )
    else:
        keep = {int(index) % max(source.dim(), 1) for index in axis}
        reduce_dims = tuple(
            index for index in range(source.dim()) if index not in keep
        )
    if contract.symmetric:
        qmax = float(2 ** (contract.bits - 1) - 1)
        qmin = -qmax
        absmax = (
            source.abs().amax(dim=reduce_dims, keepdim=True)
            if reduce_dims
            else source.abs()
        )
        scale = (absmax / max(qmax, 1.0)).clamp_min(torch.finfo(torch.float32).tiny)
        zero = torch.zeros_like(scale)
    else:
        qmax = float(2 ** contract.bits - 1)
        qmin = 0.0
        minimum = source.amin(dim=reduce_dims, keepdim=True) if reduce_dims else source
        maximum = source.amax(dim=reduce_dims, keepdim=True) if reduce_dims else source
        constant = maximum == minimum
        qrange = max(qmax - qmin, 1.0)
        scale = torch.where(
            constant,
            torch.where(
                maximum.abs() > 0,
                maximum.abs() / qrange,
                torch.ones_like(maximum),
            ),
            (maximum - minimum) / qrange,
        ).clamp_min(torch.finfo(torch.float32).tiny)
        if contract.zero_point is None:
            zero = torch.round(qmin - minimum / scale)
        else:
            zero = torch.as_tensor(
                contract.zero_point, dtype=torch.float32, device=source.device
            )
            zero = torch.broadcast_to(zero, scale.shape)
    quantized = _round_values(source / scale + zero, contract.round_mode)
    if contract.saturate:
        quantized = quantized.clamp(qmin, qmax)
    accum = getattr(torch, contract.accum_dtype, torch.float32)
    return ((quantized - zero) * scale).to(accum).to(torch.float32)


def _find_kernel_weight(module):
    if not isinstance(module, _require_torch().nn.Module):
        return None
    for named in (module.named_parameters(), module.named_buffers()):
        for name, tensor in named:
            if name.endswith("weight") and tensor.is_floating_point():
                return name, tensor
    return None


def _owner_module(module, tensor_name):
    for _, submodule in module.named_modules():
        if tensor_name in submodule._parameters or tensor_name in submodule._buffers:
            return submodule
    return None


def _metric_pair(name, left, right):
    torch = _require_torch()
    metric = _tensor_metrics(
        name,
        left.detach().to(device="cpu", dtype=torch.float32),
        right.detach().to(device="cpu", dtype=torch.float32),
        [],
        None,
    )
    return {
        "status": metric.get("status"),
        "max_abs_err": metric.get("max_abs_err"),
        "rel_l2_err": metric.get("rel_l2_err"),
        "sample_count": metric.get("sample_count", 0),
    }


def _independent_linear_output(owner, args, kwargs, kernel, fake, actual_output):
    torch = _require_torch()
    out_tensors = list(_trial_output_tensors(actual_output).values())
    if len(out_tensors) != 1 or kernel.dim() != 2:
        return None
    target_tensor = out_tensors[0]
    call_args = [
        arg
        for arg in list(args) + list((kwargs or {}).values())
        if isinstance(arg, torch.Tensor)
    ]
    if not call_args:
        return None
    source = residual = None
    if len(call_args) == 1:
        source = call_args[0]
    elif len(call_args) == 2 and call_args[0].dim() and call_args[1].dim():
        first, second = call_args
        if (
            int(second.shape[-1]) == int(kernel.shape[1])
            and (*second.shape[:-1], int(kernel.shape[0])) == tuple(target_tensor.shape)
            and tuple(first.shape) == tuple(target_tensor.shape)
            and int(kernel.shape[0]) != int(kernel.shape[1])
        ):
            source, residual = second, first
        elif (
            int(first.shape[-1]) in (int(kernel.shape[0]), int(kernel.shape[1]))
            and tuple(second.shape) == tuple(target_tensor.shape)
        ):
            source, residual = first, second
    if source is None or source.dim() == 0:
        return None
    if source.is_complex() or bool(source.is_quantized):
        return None
    if int(source.shape[-1]) not in (int(kernel.shape[0]), int(kernel.shape[1])):
        return None
    x_f32 = source.detach().to(torch.float32)
    fake_f32 = fake.detach().to(device=x_f32.device, dtype=torch.float32)
    bias = getattr(owner, "bias", None)
    bias_f32 = None
    if (
        isinstance(bias, torch.Tensor)
        and bias.dim() == 1
        and int(bias.shape[0]) == int(kernel.shape[0])
    ):
        bias_f32 = bias.detach().to(device=x_f32.device, dtype=torch.float32)
    try:
        with torch.no_grad():
            if int(source.shape[-1]) == int(kernel.shape[1]):
                output = torch.nn.functional.linear(x_f32, fake_f32, bias_f32)
            else:
                output = x_f32 @ fake_f32
                if bias_f32 is not None:
                    output = output + bias_f32
            if residual is not None:
                output = output + residual.detach().to(
                    device=x_f32.device, dtype=torch.float32
                )
            return map_tree(
                actual_output,
                lambda leaf: output if isinstance(leaf, torch.Tensor) else leaf,
            )
    except RuntimeError:
        return None


def _fakequant_check(
    capsule,
    fn_or_module,
    contract,
    original_float_weight,
    actual_output,
    device_hooks=None,
):
    if contract is None:
        return {
            "status": _EVAL_UNSUPPORTED,
            "reason": "explicit_fakequant_contract_required",
        }
    if not isinstance(contract, FakeQuantContract):
        raise ValueError("fakequant_contract must be a FakeQuantContract")
    torch = _require_torch()
    module = fn_or_module if isinstance(fn_or_module, torch.nn.Module) else None
    if module is None:
        return {
            "status": _EVAL_UNSUPPORTED,
            "reason": "module_with_weight_required",
            "contract": asdict(contract),
        }
    pre_devices = _referenced_devices(
        capsule.pre, module=module, hooks=device_hooks
    )
    _restore_rng(capsule.rng_state, pre_devices, hooks=device_hooks)
    args, kwargs = _prepare_state(capsule, module)
    _restore_generators(capsule.rng_state, args, kwargs, module)
    found = _find_kernel_weight(module)
    if found is None:
        return {
            "status": _EVAL_UNSUPPORTED,
            "reason": "module_weight_required",
            "contract": asdict(contract),
        }
    name, kernel = found
    owner = _owner_module(module, name)
    if owner is None:
        return {
            "status": _EVAL_UNSUPPORTED,
            "reason": "module_weight_required",
            "contract": asdict(contract),
        }
    source_weight = kernel
    if original_float_weight is not None:
        source_weight = (
            original_float_weight.detach().to(device=kernel.device, dtype=torch.float32)
            if hasattr(original_float_weight, "detach")
            else torch.as_tensor(
                original_float_weight, device=kernel.device, dtype=torch.float32
            )
        )
    fake = fake_quantize(source_weight, contract)
    replacement = fake.to(device=kernel.device, dtype=kernel.dtype)
    independent = _independent_linear_output(
        owner, args, kwargs, kernel, fake, actual_output
    )
    if independent is not None:
        fakequant_output = independent
    elif original_float_weight is not None:
        return {
            "status": _EVAL_UNSUPPORTED,
            "reason": "independent_reference_required",
            "contract": asdict(contract),
        }
    else:
        _restore_rng(capsule.rng_state, pre_devices, hooks=device_hooks)
        saved_parameter = owner._parameters.get(name)
        saved_buffer = owner._buffers.get(name)
        try:
            if name in owner._parameters:
                owner._parameters[name] = torch.nn.Parameter(
                    replacement, requires_grad=bool(kernel.requires_grad)
                )
            else:
                owner._buffers[name] = replacement
            with torch.no_grad():
                fakequant_output = _run_with_state(
                    module,
                    args,
                    kwargs,
                    capsule.execution_state,
                    module,
                    device_hooks=device_hooks,
                )
        finally:
            if name in owner._parameters:
                owner._parameters[name] = saved_parameter
            elif name in owner._buffers:
                owner._buffers[name] = saved_buffer
    reference = _trial_output_tensors(actual_output)
    fakequant = _trial_output_tensors(fakequant_output)
    if set(reference) != set(fakequant):
        output_metric = {"status": "output_structure_mismatch"}
    else:
        per_path = [
            _metric_pair(path, reference[path], fakequant[path])
            for path in sorted(reference)
        ]
        failed = next(
            (item for item in per_path if item.get("status") != "ok"), None
        )
        if failed is not None:
            output_metric = {"status": f"tensor_metric_{failed['status']}"}
        else:
            output_metric = {
                "status": "ok",
                "max_abs_err": max(
                    (item["max_abs_err"] for item in per_path), default=0.0
                ),
                "rel_l2_err": max(
                    (item["rel_l2_err"] for item in per_path), default=0.0
                ),
                "sample_count": sum(item["sample_count"] for item in per_path),
            }
    result = {
        "status": "ok",
        "contract": asdict(contract),
        "fakequant_vs_kernel": output_metric,
        "weight_fakequant_err": _metric_pair("weight", kernel, fake),
        "kernel_sample_count": int(kernel.numel()),
    }
    if original_float_weight is None:
        result["inherent_loss_status"] = "original_weights_unavailable"
    else:
        if hasattr(original_float_weight, "detach"):
            original = original_float_weight.detach().to(torch.float32)
        else:
            original = torch.as_tensor(original_float_weight, dtype=torch.float32)
        result["inherent_loss_status"] = "computed_from_explicit_original"
        result["float_vs_fakequant"] = _metric_pair(
            "weight", original, fake_quantize(original, contract)
        )
    return result


def _distributed_mismatch_result(
    capsule,
    det_report,
    repeat,
    *,
    expected_rank=None,
    expected_world_size=None,
    observed=None,
    expected_trace=None,
    observed_trace=None,
):
    result = {
        "status": "error",
        "reason": "distributed_topology_mismatch",
        "expected_distributed_rank": expected_rank,
        "expected_distributed_world_size": expected_world_size,
        "observed_distributed_rank": observed[0] if observed else None,
        "observed_distributed_world_size": observed[1] if observed else None,
        "repeat": int(repeat),
        "outputs": reconstruct_from_snapshot(capsule.post).get("outputs"),
        "outputs_are_captured": True,
        "jitter_repeat": _jitter_repeat([]),
        "reference_check": {
            "status": _EVAL_UNSUPPORTED,
            "reason": "distributed_topology_mismatch",
        },
        "fakequant_check": {
            "status": _EVAL_UNSUPPORTED,
            "reason": "distributed_topology_mismatch",
        },
        "verdict": "error",
        "det_lock": det_report,
        "det_lock_warning": det_report.get("warning"),
    }
    if expected_trace is not None:
        result["expected_collective_trace"] = [list(item) for item in expected_trace]
        result["observed_collective_trace"] = [
            list(item) for item in (observed_trace or ())
        ]
    return result


def _stream_mismatch_result(capsule, det_report, repeat, expected, observed, mismatches):
    return {
        "status": "error",
        "reason": "stream_context_mismatch",
        "repeat": int(repeat),
        "expected_streams": _json_safe(expected),
        "observed_streams": _json_safe(observed),
        "stream_mismatches": _json_safe(mismatches),
        "outputs": None,
        "jitter_repeat": _jitter_repeat([]),
        "reference_check": {
            "status": _EVAL_UNSUPPORTED,
            "reason": "stream_context_mismatch",
        },
        "fakequant_check": {
            "status": _EVAL_UNSUPPORTED,
            "reason": "stream_context_mismatch",
        },
        "verdict": "error",
        "det_lock": det_report,
        "det_lock_warning": det_report.get("warning"),
    }


def replay_call(
    capsule_or_path,
    fn_or_module=None,
    *,
    repeat=1,
    det_lock=False,
    reference_fn=None,
    reference_atol=1e-3,
    reference_rtol=1e-3,
    fakequant_contract=None,
    original_float_weight=None,
    mode: str | None = None,
    quant_bits: int | None = None,
    det_env=None,
    device_hooks=None,
):
    """Replay a captured call from its pre-call storage state."""
    torch = _require_torch()
    if int(repeat) < 1:
        raise ValueError("repeat must be >= 1")
    if quant_bits is not None and fakequant_contract is None:
        fakequant_contract = FakeQuantContract(
            bits=int(quant_bits), symmetric=True, scale_axis=0
        )
    reference_requested = bool(reference_fn is not None or mode == "reference_check")
    fakequant_requested = bool(fakequant_contract is not None)
    auto_reference = mode == "reference_check" and reference_fn is None
    capsule = _load_capsule(capsule_or_path)
    if not capsule.pre.is_replayable():
        return _unsupported_replay_result(
            capsule,
            repeat,
            "full_tensor_dump_required",
            det_env=det_env,
            device_hooks=device_hooks,
        )
    det_report = _apply_det_lock(
        torch, det_lock, det_env=det_env, hooks=device_hooks
    )
    if capsule.execution_state.get("distributed_initialized"):
        observed = _distributed_topology(torch)
        expected_rank = capsule.execution_state.get("distributed_rank")
        expected_world_size = capsule.execution_state.get("distributed_world_size")
        mismatch = (
            observed is None
            or (expected_rank is not None and observed[0] != expected_rank)
            or (
                expected_world_size is not None
                and observed[1] != expected_world_size
            )
        )
        if mismatch:
            return _distributed_mismatch_result(
                capsule,
                det_report,
                repeat,
                expected_rank=expected_rank,
                expected_world_size=expected_world_size,
                observed=observed,
            )
    fn = _resolve_callable(capsule, fn_or_module)
    module = fn if isinstance(fn, torch.nn.Module) else None
    if "module" in capsule.pre.roots and module is None:
        raise ValueError("captured module state requires fn_or_module=<matching nn.Module>")
    pre_devices = _referenced_devices(
        capsule.pre, module=module, hooks=device_hooks
    )
    expected_streams = capsule.execution_state.get("streams") or {}
    observed_streams = _capture_streams(pre_devices, hooks=device_hooks)
    stream_mismatches = _stream_mismatch(expected_streams, observed_streams)
    if stream_mismatches:
        return _stream_mismatch_result(
            capsule,
            det_report,
            repeat,
            expected_streams,
            observed_streams,
            stream_mismatches,
        )
    previous_grad = torch.is_grad_enabled()
    torch.set_grad_enabled(bool(capsule.execution_state.get("grad_enabled", True)))
    expected_trace = normalized_collective_trace(
        capsule.execution_state.get("collective_trace")
    )
    trials = []
    accumulator = JitterAccumulator()
    timings = []
    actual_post = None
    actual_output = None
    sync_devices = _referenced_devices(
        capsule.pre, capsule.post, module=module, hooks=device_hooks
    )
    policy = _capsule_policy(capsule)
    try:
        for trial in range(int(repeat)):
            _restore_rng(capsule.rng_state, pre_devices, hooks=device_hooks)
            args, kwargs = _prepare_state(capsule, module)
            _restore_generators(capsule.rng_state, args, kwargs, module)
            _restore_rng(capsule.rng_state, pre_devices, hooks=device_hooks)
            _sync_referenced_devices(sync_devices, hooks=device_hooks)
            started = time.perf_counter()
            trial_trace = []
            with trace_collectives(torch, trial_trace):
                output = _run_with_state(
                    fn,
                    args,
                    kwargs,
                    capsule.execution_state,
                    module,
                    device_hooks=device_hooks,
                )
            _sync_referenced_devices(sync_devices, hooks=device_hooks)
            timings.append((time.perf_counter() - started) * 1000.0)
            observed_trace = normalized_collective_trace(trial_trace)
            if (
                expected_trace or _distributed_initialized(torch)
            ) and observed_trace != expected_trace:
                return _distributed_mismatch_result(
                    capsule,
                    det_report,
                    repeat,
                    expected_rank=capsule.execution_state.get("distributed_rank"),
                    expected_world_size=capsule.execution_state.get(
                        "distributed_world_size"
                    ),
                    observed=_distributed_topology(torch),
                    expected_trace=expected_trace,
                    observed_trace=observed_trace,
                )
            values = _trial_output_values(output)
            accumulator.update(values)
            trials.append(values)
            if len(trials) > 2:
                trials.pop(0)
            if trial == int(repeat) - 1:
                actual_post = capture_state_snapshot(
                    args=args,
                    kwargs=kwargs,
                    outputs=output,
                    module=module,
                    capture_policy=policy,
                )
                actual_output = reconstruct_from_snapshot(actual_post).get("outputs")
    finally:
        torch.set_grad_enabled(previous_grad)
    warm = timings[1:]
    if auto_reference:
        reference_fn = _auto_fp32_reference(
            fn, module, actual_output, actual_post, hooks=device_hooks
        )
    reference_result = _reference_check(
        capsule,
        module,
        reference_fn,
        actual_post,
        reference_atol,
        reference_rtol,
        device_hooks=device_hooks,
    )
    fakequant_result = _fakequant_check(
        capsule,
        fn,
        fakequant_contract,
        original_float_weight,
        actual_output,
        device_hooks=device_hooks,
    )
    if reference_result.get("status") in {"pass", "fail"}:
        reference_result["verdict"] = (
            "pass" if reference_result["status"] == "pass" else "real_numerical_bug"
        )
    if fakequant_result.get("status") == "ok":
        fakequant_result["verdict"] = _fakequant_verdict(
            fakequant_result, reference_atol
        )
    result = {
        "status": "ok",
        "repeat": int(repeat),
        "cold_start_ms": timings[0] if timings else None,
        "warm_replay_p50_ms": statistics.median(warm) if warm else None,
        "warm_replay_p95_ms": _percentile(warm, 0.95) if warm else None,
        "measurements_ms": timings,
        "det_lock": det_report,
        "det_lock_warning": det_report.get("warning"),
        "jitter_repeat": _jitter_repeat(trials, accumulator),
        "reference_check": reference_result,
        "fakequant_check": fakequant_result,
        "verdict": _replay_verdict(
            reference_result,
            fakequant_result,
            reference_atol,
            reference_requested=reference_requested,
            fakequant_requested=fakequant_requested,
        ),
        "outputs": actual_output,
    }
    return result
