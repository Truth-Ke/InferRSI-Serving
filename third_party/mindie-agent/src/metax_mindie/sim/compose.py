"""Compose a complete simulation Case from declared inputs.

[Role] Bind a model declaration, a materialized hardware declaration, a
  parallel topology, a workload and an SLO into one five-key Case.
[Invariants] The hardware materializer is the only vendor seam: a SKU string
  selects an input adapter, never a branch inside the sim.  Unknown SKUs or
  missing profiles raise.  No catalog default, serving floor or observed time
  is used.  Parallel degrees must agree with the device grid.
[Timeouts & Locks] Pure metadata assembly; the materializer may read a local
  profile file but performs no device access.
[Side-Effect Policy] Returns new frozen records; inputs are not mutated.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Protocol

from .schema.case import Case, Software
from .schema.common import ModelingError
from .schema.hardware import Hardware
from .schema.model import ModelSpec, SloSpec, WorkloadSpec
from .schema.parallel import ParallelSpec
from .schema.quant import parse_quant

DEFAULT_PROMPT_TOKENS = 1024
DEFAULT_OUTPUT_TOKENS = 256
DEFAULT_CONCURRENCY = 1
DEFAULT_MAX_SEQS = 256
DEFAULT_MAX_BATCHED_TOKENS = 8192
DEFAULT_BLOCK_SIZE = 16


class HardwareMaterializer(Protocol):
    """The MACA hardware adapter shared with ``backends/maca.py``.

    ``materialize(raw)`` takes one declaration mapping containing ``sku`` and
    the device grid (plus optional link overrides) and returns a neutral
    hardware mapping consumed by ``Hardware.from_mapping``.  This is the exact
    shape of ``MacaBackend.materialize`` / ``backends.maca.materialize``.
    ``profiles`` optionally reports the discovered SKU profile mapping.
    """

    def materialize(self, raw: Mapping[str, Any]
                    ) -> Hardware | Mapping[str, Any]: ...

    def profiles(self) -> Mapping[str, Any]: ...


def _materialized_hardware(
    hardware: str | Mapping[str, Any] | Hardware, *,
    required_devices: int, num_devices: int | None,
    ranks_per_node: int | None, overrides: Mapping[str, Any] | None,
    materializer: HardwareMaterializer | None,
) -> tuple[Hardware, int]:
    devices = int(num_devices if num_devices is not None else required_devices)
    if devices < required_devices:
        raise ModelingError(
            f"insufficient_num_devices:{devices}:required:{required_devices}")
    if isinstance(hardware, Hardware):
        hardware.validate_placement(_Placement(required_devices))
        return hardware, devices
    if isinstance(hardware, Mapping):
        raw = {**dict(hardware), **(dict(overrides or {}))}
        if raw.get("devices") or raw.get("dies"):
            parsed = Hardware.from_mapping({
                **raw,
                **({"num_devices": devices} if "num_devices" not in raw else {}),
            })
            parsed.validate_placement(_Placement(required_devices))
            return parsed, devices
        sku = raw.get("sku")
        if not sku:
            raise ModelingError("hardware_sku_required")
        if materializer is None:
            raise ModelingError(
                f"hardware_backend_materialization_required:{raw.get('backend', sku)}")
        merged = {**raw, **(dict(overrides or {}))}
        produced = _call_materializer(
            materializer, {"sku": str(sku), "num_devices": devices,
                           "ranks_per_node": ranks_per_node, **merged})
    elif isinstance(hardware, str):
        if materializer is None:
            raise ModelingError(
                f"hardware_materializer_required:{hardware}")
        produced = _call_materializer(
            materializer, {"sku": str(hardware), "num_devices": devices,
                           "ranks_per_node": ranks_per_node,
                           **(dict(overrides or {}))})
    else:
        raise ModelingError("hardware_declaration_invalid")
    if isinstance(produced, Hardware):
        parsed = produced
    elif isinstance(produced, Mapping):
        parsed = Hardware.from_mapping(produced)
    else:
        raise ModelingError("hardware_materializer_must_return_hardware")
    if len(parsed.dies) < required_devices:
        raise ModelingError(
            f"materialized_devices_below_required:{len(parsed.dies)}:"
            f"{required_devices}")
    if len(parsed.dies) < devices:
        raise ModelingError(
            f"materialized_devices_below_requested:{len(parsed.dies)}:{devices}")
    return parsed, devices




def _call_materializer(materializer, raw: Mapping[str, Any]):
    """Call an object-style or callable adapter with one declaration mapping."""
    if materializer is None:
        raise ModelingError("hardware_materializer_required")
    method = getattr(materializer, "materialize", None)
    if callable(method):
        return method(raw)
    if callable(materializer):
        return materializer(raw)
    raise ModelingError("hardware_materializer_must_be_callable")


class _Placement:
    """Minimal placement view used for the world-size check."""

    def __init__(self, world_size: int):
        self.world_size = world_size


def _partition_layers(layers: int, pp: int) -> tuple[int, ...]:
    base, extra = divmod(int(layers), int(pp))
    if base < 1:
        raise ModelingError(f"pp_exceeds_layers:{pp}>{layers}")
    return tuple(base + (1 if index < extra else 0) for index in range(pp))


def _apply_model_inputs(
    model: ModelSpec | Mapping[str, Any], *,
    quant: str | Mapping[str, Any] | None,
    layers: int | None, num_experts: int | None, top_k: int | None,
) -> ModelSpec:
    spec = model if isinstance(model, ModelSpec) else ModelSpec.from_mapping(model)
    if quant is not None:
        quant_spec = parse_quant(quant)
        spec = replace(
            spec, quant=quant_spec,
            weight_dtype=quant_spec.weight_format,
            activation_dtype=quant_spec.activation_format,
            compute_dtype=quant_spec.activation_format,
            kv_dtype=quant_spec.kv_dtype,
        )
    if layers is not None:
        if spec.layer_plans and int(layers) != len(spec.layer_plans):
            raise ModelingError(
                "model_override_layers_require_explicit_layer_plans")
        spec = replace(spec, layers=int(layers))
    if num_experts is not None:
        spec = replace(spec, num_experts=int(num_experts),
                       ffn="moe" if int(num_experts) > 0 else spec.ffn)
    if top_k is not None:
        spec = replace(spec, top_k=int(top_k))
    if spec.ffn == "moe" and (
            spec.num_experts < 2 or not (1 <= spec.top_k <= spec.num_experts)):
        raise ModelingError("model.moe_configuration_invalid")
    return spec


def compose_case(
    model: ModelSpec | Mapping[str, Any],
    hardware: str | Mapping[str, Any] | Hardware,
    *,
    tp: int = 1, dp: int = 1, ep: int = 1, pp: int = 1, pcp: int = 1,
    cp: int = 1,
    num_devices: int | None = None,
    ranks_per_node: int | None = None,
    materializer: HardwareMaterializer | None = None,
    hardware_overrides: Mapping[str, Any] | None = None,
    quant: str | Mapping[str, Any] | None = None,
    layers: int | None = None,
    num_experts: int | None = None,
    top_k: int | None = None,
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
    output_tokens: int = DEFAULT_OUTPUT_TOKENS,
    prefix_tokens: int = 0,
    concurrency: int = DEFAULT_CONCURRENCY,
    arrival_gap_ms: float = 0.0,
    max_num_seqs: int = DEFAULT_MAX_SEQS,
    max_num_batched_tokens: int = DEFAULT_MAX_BATCHED_TOKENS,
    max_model_len: int | None = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
    enable_chunked_prefill: bool = True,
    graph_capture_mode: str = "none",
    graph_capture_keys: Sequence[int] = (),
    kernel_provider: str | None = None,
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
    runtime_metadata: Mapping[str, Any] | None = None,
) -> Case:
    """Synthesize and validate one complete simulation Case.

    ``hardware`` may be a materialized ``Hardware``/mapping, or a SKU string.
    A SKU string requires ``materializer`` (the MACA backend adapter); the sim
    never embeds a SKU table or a vendor default.
    """
    dimensions = {"tp": tp, "dp": dp, "ep": ep, "pp": pp, "pcp": pcp, "cp": cp}
    for name, value in dimensions.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ModelingError(f"invalid_parallel_dimension:{name}={value}")
    for name, value, minimum in (
            ("prompt_tokens", prompt_tokens, 1),
            ("output_tokens", output_tokens, 1),
            ("concurrency", concurrency, 1),
            ("prefix_tokens", prefix_tokens, 0)):
        if isinstance(value, bool) or not isinstance(value, int) \
                or value < minimum:
            raise ModelingError(f"invalid_workload_dimension:{name}")
    if prefix_tokens > prompt_tokens:
        raise ModelingError("invalid_prefix_tokens")
    if graph_capture_mode not in {"none", "piecewise", "full"}:
        raise ModelingError(f"invalid_graph_capture_mode:{graph_capture_mode}")
    spec = _apply_model_inputs(
        model, quant=quant, layers=layers, num_experts=num_experts,
        top_k=top_k)
    parallel = ParallelSpec(
        dp=int(dp), tp=int(tp), ep=int(ep), pp=int(pp), pcp=int(pcp),
        cp=int(cp), dcp=int(cp))
    required = parallel.world_size
    machine, resolved_devices = _materialized_hardware(
        hardware, required_devices=required, num_devices=num_devices,
        ranks_per_node=ranks_per_node, overrides=hardware_overrides,
        materializer=materializer)
    if resolved_devices < required:
        raise ModelingError(
            f"insufficient_num_devices:{resolved_devices}:required:{required}")
    workload = WorkloadSpec.from_mapping({
        "num_requests": int(concurrency),
        "prompt_tokens": int(prompt_tokens),
        "output_tokens": int(output_tokens),
        "prefix_tokens": int(prefix_tokens),
        "arrival_interval_ms": float(arrival_gap_ms),
        "synthetic": True,
    })
    request_max = int(prompt_tokens) + int(output_tokens)
    resolved_max_len = int(max_model_len if max_model_len is not None
                           else max(request_max, 1))
    if request_max > resolved_max_len:
        raise ModelingError(
            f"request_exceeds_max_model_len:{request_max}>{resolved_max_len}")
    partition = _partition_layers(spec.layers, int(pp))
    runtime_raw: dict[str, Any] = {
        "parallel": parallel.to_dict(),
        "pp_layer_partition": partition,
        "graph_capture_mode": graph_capture_mode,
        "graph_capture_keys": tuple(graph_capture_keys),
        "max_num_seqs": int(max_num_seqs),
        "max_num_batched_tokens": int(max_num_batched_tokens),
        "max_model_len": resolved_max_len,
        "block_size": int(block_size),
        "enable_chunked_prefill": bool(enable_chunked_prefill),
        "kernel_provider": kernel_provider,
    }
    if runtime_metadata:
        runtime_raw["metadata"] = dict(runtime_metadata)
    runtime = Software.from_mapping(runtime_raw)
    case = Case(machine=machine, model=spec, workload=workload,
                runtime=runtime,
                slo=SloSpec(ttft_ms=ttft_slo_ms, tpot_ms=tpot_slo_ms))
    problems = case.validate()
    if problems:
        raise ModelingError("compose_invalid_case:" + "; ".join(problems))
    return case


__all__ = [
    "DEFAULT_BLOCK_SIZE", "DEFAULT_CONCURRENCY", "DEFAULT_MAX_BATCHED_TOKENS",
    "DEFAULT_MAX_SEQS", "DEFAULT_OUTPUT_TOKENS", "DEFAULT_PROMPT_TOKENS",
    "HardwareMaterializer", "compose_case",
]
