"""MACA MoE family: routing, expert GEMMs and combine.

[Role] Price the routed expert computation from token count, hidden/intermediate
  widths, expert count and declared weight format.
[Invariants] Expert work counts gate/up and down contractions only for routed
  rows; weights are charged per declared format bytes.  DeepEP dispatch/combine
  has no MACA source in this repository and is refused as unmodeled; MCCL/EP
  transport is priced by the communication family instead.
[Timeouts & Locks] Pure arithmetic.
[Side-Effect Policy] Read-only over profile/measurements.
"""
from __future__ import annotations

from ..errors import UnmodeledCapabilityError
from ..schema.common import ModelingError, dtype_bytes
from .common import weight_bytes_per_element
from .common import (
    FamilyContext,
    OperatorRequest,
    WorkEstimate,
    compute_ns,
    measured_timing,
    measurement_provenance,
    memory_ns,
    op_setting,
    prediction,
    require_declared_op,
    timing,
)

FAMILY = "moe"
MEMORY_GROUP = "moe_combine"


def _expert_work(request: OperatorRequest) -> WorkEstimate:
    tokens, hidden, intermediate, experts, top_k = (
        request.int_param(name) for name in
        ("tokens", "hidden", "intermediate", "experts", "top_k"))
    if top_k < 1 or experts < 1:
        raise ModelingError("moe_routing_shape_invalid")
    ep_size = request.int_param("ep_size", 1)
    if ep_size < 1 or experts % ep_size:
        raise ModelingError("moe_ep_size_invalid")
    local_experts = experts // ep_size
    routed_rows = tokens * top_k / ep_size
    weight_dtype = str(request.param("weight_dtype") or request.dtype)
    out_dtype = str(request.param("out_dtype") or request.dtype)
    act_bytes = dtype_bytes(request.dtype)
    weight_bytes = weight_bytes_per_element(weight_dtype)
    out_bytes = dtype_bytes(out_dtype)
    router_dtype = str(request.param("router_dtype") or "fp32")
    index_dtype = str(request.param("index_dtype") or "int32")
    router_bytes = dtype_bytes(router_dtype)
    index_bytes = dtype_bytes(index_dtype)
    router_flops = 2.0 * tokens * hidden * experts
    expert_flops = 6.0 * routed_rows * hidden * intermediate
    weight_read = local_experts * 3.0 * hidden * intermediate * weight_bytes
    act_read = tokens * hidden * act_bytes
    write = tokens * hidden * out_bytes
    routing_read = (tokens * experts * router_bytes
                    + tokens * top_k * index_bytes)
    read = weight_read + act_read + routing_read
    return WorkEstimate(
        flops=router_flops + expert_flops,
        hbm_bytes=read + write, read_bytes=read, write_bytes=write,
        details={
            "tokens": tokens, "hidden": hidden,
            "intermediate": intermediate, "experts": experts,
            "top_k": top_k, "ep_size": ep_size,
            "local_experts": local_experts,
            "routed_rows": routed_rows,
            "weight_dtype": weight_dtype,
            "router_dtype": router_dtype, "index_dtype": index_dtype,
            "router_flops": router_flops,
            "expert_flops": expert_flops,
            "ep_communication_included": False,
        },
    )


def _routing_work(request: OperatorRequest) -> WorkEstimate:
    tokens, hidden, experts = (
        request.int_param(name) for name in ("tokens", "hidden", "experts"))
    top_k = request.int_param("top_k", 1)
    act_bytes = dtype_bytes(request.dtype)
    router_dtype = str(request.param("router_dtype") or "fp32")
    index_dtype = str(request.param("index_dtype") or "int32")
    read = (tokens * hidden * act_bytes
            + tokens * experts * dtype_bytes(router_dtype))
    write = tokens * top_k * dtype_bytes(index_dtype)
    return WorkEstimate(
        flops=2.0 * tokens * hidden * experts,
        hbm_bytes=read + write, read_bytes=read, write_bytes=write,
        details={"tokens": tokens, "hidden": hidden, "experts": experts,
                 "top_k": top_k, "router_dtype": router_dtype,
                 "index_dtype": index_dtype, "work_kind": "routing"},
    )


def _combine_work(request: OperatorRequest) -> WorkEstimate:
    tokens, hidden = request.int_param("tokens"), request.int_param("hidden")
    top_k = request.int_param("top_k", 1)
    act_bytes = dtype_bytes(request.dtype)
    read = tokens * top_k * hidden * act_bytes
    write = tokens * hidden * act_bytes
    return WorkEstimate(
        flops=float(tokens * top_k * hidden),
        hbm_bytes=read + write, read_bytes=read, write_bytes=write,
        details={"tokens": tokens, "hidden": hidden, "top_k": top_k,
                 "work_kind": "combine"},
    )


def _guard_capabilities(context: FamilyContext, request: OperatorRequest) -> None:
    if bool(request.param("deepep", False)) or str(
            request.param("all2all_backend") or "").lower() == "deepep":
        raise UnmodeledCapabilityError(
            capability="maca_deepep_transport",
            entry=request.op,
            code="deepep_maca_source_unavailable",
            message=("DeepEP is released as a wheel without a published MACA "
                     "source tree; its dispatch/combine timing is not modeled "
                     "until measured on a live MACA host"),
            blockers=[{"reason": "no_maca_source",
                       "evidence": "MetaX-MACA/DeepEP is upstream H800/CUDA "
                                   "code; release images ship wheels"}],
            minimal_replay_input=request.to_dict(),
        )
    weight_dtype = str(request.param("weight_dtype") or request.dtype).lower()
    declared = context.capability("moe", "weight_formats", default=None)
    if declared is not None and weight_dtype not in {
            str(item).lower() for item in declared}:
        raise UnmodeledCapabilityError(
            capability="maca_moe_weight_format",
            entry=request.op,
            code=f"moe_weight_format_not_declared:{weight_dtype}",
            message=(f"weight format {weight_dtype!r} is not declared for "
                     f"SKU {context.sku!r}"),
            blockers=[{"reason": "format_not_in_profile",
                       "declared": list(declared)}],
            minimal_replay_input=request.to_dict(),
        )


def predict(context: FamilyContext, request: OperatorRequest):
    entry = require_declared_op(context, FAMILY, request)
    _guard_capabilities(context, request)
    kind = str(op_setting(entry, request.op, "work_kind", "expert_gemm"))
    try:
        if kind == "routing":
            work = _routing_work(request)
        elif kind == "combine":
            work = _combine_work(request)
        else:
            work = _expert_work(request)
    except ModelingError:
        measurement = context.measured(request)
        measured = measured_timing(measurement)
        if measured[0] is None:
            raise
        timing_value = timing(
            measured=measured, ideal_candidates=[], predicted_candidates=[],
            launch_ns=None, memory_dominant=True, basis="measured_only",
            detail="exact measured row keyed by shape; no geometry model")
        return prediction(
            context=context, request=request, family=FAMILY,
            work=WorkEstimate(
                flops=None, hbm_bytes=None, read_bytes=None,
                write_bytes=None, vector_ops=None, link_bytes=None,
                details={"shape_only": True,
                         "work_unavailable_reason":
                             "shape_only_measurement"}),
            timing_value=timing_value,
            sources=[entry.get("provenance"),
                     measurement_provenance(measurement)],
            details={"shape_only_measurement": True},
        )

    memory_group = str(op_setting(entry, request.op, "memory_group",
                                  MEMORY_GROUP))
    bw_bps, bw_basis = context.achieved_bw_bps(memory_group)
    measurement = context.measured(request)
    measured = measured_timing(measurement)
    ideal_memory = memory_ns(work.hbm_bytes, context.theoretical_hbm_bps())
    tensor_rate, tensor_reason, tensor_source = context.compute_peak(request.dtype)
    ideal_compute = compute_ns(work.flops, tensor_rate)
    calibrated_rate, calibrated_reason, _ = context.compute_peak(
        request.dtype, calibrated=True)
    predicted_compute = compute_ns(work.flops, calibrated_rate)
    predicted_memory = memory_ns(work.hbm_bytes, bw_bps)
    memory_dominant = (
        ideal_memory is not None and ideal_compute is not None
        and ideal_memory >= ideal_compute)
    timing_value = timing(
        measured=measured,
        ideal_candidates=[("memory", ideal_memory), ("compute", ideal_compute)],
        predicted_candidates=[
            ("memory", predicted_memory), ("compute", predicted_compute)],
        launch_ns=context.launch_ns()[0],
        memory_dominant=memory_dominant,
        basis="calibrated_memory" if memory_dominant
        else "calibrated",
        detail=(
            f"work_kind={kind}; "
            f"tensor_rate_basis={tensor_reason or 'profile_theoretical'}; "
            f"calibrated_tensor_rate={calibrated_reason or 'present'}; "
            f"memory_bw_basis={bw_basis}"),
    )
    details = {
        "work_kind": kind,
        "memory_group": memory_group,
        "tensor_peak_tflops": (
            None if tensor_rate is None else tensor_rate / 1e12),
        "tensor_peak_reason": tensor_reason,
        "calibrated_tensor_peak_tflops": (
            None if calibrated_rate is None else calibrated_rate / 1e12),
        "calibrated_tensor_peak_reason": calibrated_reason,
        "memory_dominant": memory_dominant,
        "ep_communication_included": False,
        "deepep_modeled": False,
    }
    return prediction(
        context=context, request=request, family=FAMILY, work=work,
        timing_value=timing_value,
        sources=[entry.get("provenance"), tensor_source,
                 (context.group_stats(memory_group) or {}).get("source"),
                 measurement_provenance(measurement)],
        details=details,
    )
