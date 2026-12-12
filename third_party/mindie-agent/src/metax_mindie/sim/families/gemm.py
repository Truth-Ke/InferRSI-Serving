"""MACA GEMM / grouped-GEMM family.

[Role] Price dense, quantized and grouped matrix products from shape, dtype
  and the selected MACA profile.
[Invariants] Work is algorithmic ``2*M*N*K`` plus declared epilogues; weight
  bytes follow the declared weight format (W4A16 packs two values per byte).
  Tensor throughput is used only when its provenance exists; an unmeasured
  dense-GEMM efficiency yields N/A rather than a guessed multiplier.
[Timeouts & Locks] Pure arithmetic.
[Side-Effect Policy] Read-only over profile/measurements.
"""
from __future__ import annotations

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

FAMILY = "gemm"
MEMORY_GROUP = "gemm_quant"


def _weight_dtype(request: OperatorRequest) -> str:
    return str(request.param("weight_dtype") or request.dtype)


def _dense_work(request: OperatorRequest) -> WorkEstimate:
    m, n, k = (request.int_param(name) for name in ("M", "N", "K"))
    act_bytes = dtype_bytes(request.dtype)
    weight_bytes = weight_bytes_per_element(_weight_dtype(request))
    out_dtype = str(request.param("out_dtype") or request.dtype)
    out_bytes = dtype_bytes(out_dtype)
    bias = bool(request.param("bias", False))
    groups = request.int_param("groups", 1)
    if groups < 1:
        raise ModelingError("gemm_groups_invalid")
    flops = groups * 2.0 * m * n * k
    if bias:
        flops += groups * m * n
    read = groups * (m * k * act_bytes + n * k * weight_bytes)
    write = groups * m * n * out_bytes
    if bias:
        read += groups * n * out_bytes
    return WorkEstimate(
        flops=flops, hbm_bytes=read + write, read_bytes=read,
        write_bytes=write,
        details={
            "M": m, "N": n, "K": k, "groups": groups,
            "dtype": request.dtype, "weight_dtype": _weight_dtype(request),
            "out_dtype": out_dtype, "bias": bias,
        },
    )


def predict(context: FamilyContext, request: OperatorRequest):
    entry = require_declared_op(context, FAMILY, request)
    work = _dense_work(request)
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
    # Third roofline leg: sustained measured rates.  The memory leg is the
    # measured HBM envelope (never the theoretical datasheet rate); the compute
    # leg is the raw fitted dense-GEMM floor.  Values are only present when the
    # SKU declares that fit group as dense, and they never enter the prediction.
    floor_rate, floor_reason, floor_source = context.measured_floor_peak(
        request.dtype)
    measured_floor_memory = memory_ns(work.hbm_bytes,
                                      context.hbm_bw_bps()[0])
    measured_floor_compute = compute_ns(work.flops, floor_rate)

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
            f"tensor_rate_basis={tensor_reason or 'profile_theoretical'}; "
            f"calibrated_tensor_rate={calibrated_reason or 'present'}; "
            f"memory_bw_basis={bw_basis}"),
        measured_floor_candidates=[
            ("memory", measured_floor_memory),
            ("compute", measured_floor_compute),
        ],
        measured_floor_basis="measured_floor",
    )
    details = {
        "memory_group": memory_group,
        "tensor_peak_tflops": (
            None if tensor_rate is None else tensor_rate / 1e12),
        "tensor_peak_reason": tensor_reason,
        "calibrated_tensor_peak_tflops": (
            None if calibrated_rate is None else calibrated_rate / 1e12),
        "calibrated_tensor_peak_reason": calibrated_reason,
        "measured_floor_tflops": (
            None if floor_rate is None else floor_rate / 1e12),
        "measured_floor_reason": floor_reason,
        "measured_floor_source": [item.to_dict() for item in floor_source],
        "measured_floor_memory_basis": context.hbm_bw_bps()[1],
        "memory_dominant": memory_dominant,
    }
    return prediction(
        context=context, request=request, family=FAMILY, work=work,
        timing_value=timing_value,
        sources=[entry.get("provenance"), tensor_source, floor_source,
                 (context.group_stats(memory_group) or {}).get("source"),
                 measurement_provenance(measurement)],
        details=details,
    )
