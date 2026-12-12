"""MACA norm / RoPE / quantization family.

[Role] Price bandwidth-bound normalization, rotary embedding, elementwise
  activation and quantization kernels from their declared tensor geometry.
[Invariants] Traffic follows the declared read/write tensor set; these kernels
  are memory-dominant by declaration, so a calibrated group bandwidth yields a
  prediction even when a vector peak is unavailable.  FLOPs are recorded as
  vector work, never as tensor-core work.
[Timeouts & Locks] Pure arithmetic.
[Side-Effect Policy] Read-only over profile/measurements.
"""
from __future__ import annotations

from ..schema.common import ModelingError, dtype_bytes
from .common import (
    FamilyContext,
    OperatorRequest,
    WorkEstimate,
    measured_timing,
    measurement_provenance,
    memory_ns,
    op_setting,
    prediction,
    require_declared_op,
    timing,
    vector_ns,
)

FAMILY = "norm_rope_quant"
MEMORY_GROUP = "norm"


def _shape(request: OperatorRequest) -> tuple[int, int]:
    elements = request.params.get("elements")
    if elements is not None:
        count = request.int_param("elements")
        return count, 1
    tokens = request.int_param("tokens")
    hidden = request.int_param("hidden")
    return tokens, hidden


def _norm_work(request: OperatorRequest, kind: str) -> WorkEstimate:
    tokens, hidden = _shape(request)
    elements = tokens * hidden
    act_bytes = dtype_bytes(request.dtype)
    fused_add = bool(request.param("residual", kind == "fused_add_norm"))
    weight_bytes = dtype_bytes(request.param("weight_dtype") or request.dtype)
    read = elements * act_bytes + hidden * weight_bytes
    write = elements * act_bytes
    if fused_add:
        read += elements * act_bytes
        write += elements * act_bytes
    return WorkEstimate(
        hbm_bytes=read + write, read_bytes=read, write_bytes=write,
        vector_ops=4.0 * elements,
        details={
            "work_kind": kind, "tokens": tokens, "hidden": hidden,
            "elements": elements, "residual": fused_add,
        },
    )


def _rope_work(request: OperatorRequest) -> WorkEstimate:
    tokens, hidden = _shape(request)
    heads = request.int_param("heads", 1)
    head_dim = request.int_param("head_dim", hidden if heads == 1 else 0)
    if head_dim < 1:
        raise ModelingError("rope_head_dim_required")
    rotary_dim = request.int_param("rotary_dim", head_dim)
    if rotary_dim < 2 or rotary_dim > head_dim or rotary_dim % 2:
        raise ModelingError("rope_rotary_dim_invalid")
    elements = tokens * heads * head_dim
    act_bytes = dtype_bytes(request.dtype)
    table_elements = tokens * rotary_dim
    read = elements * act_bytes + 2 * table_elements * act_bytes
    write = elements * act_bytes
    return WorkEstimate(
        hbm_bytes=read + write, read_bytes=read, write_bytes=write,
        vector_ops=6.0 * elements,
        details={
            "work_kind": "rope", "tokens": tokens, "heads": heads,
            "head_dim": head_dim, "rotary_dim": rotary_dim,
            "elements": elements,
        },
    )


def _quant_work(request: OperatorRequest) -> WorkEstimate:
    tokens, hidden = _shape(request)
    elements = tokens * hidden
    in_dtype = str(request.param("in_dtype") or request.dtype)
    out_dtype = str(request.param("out_dtype") or "fp8")
    block = request.int_param("block_size", 0)
    scale_dtype = str(request.param("scale_dtype") or "fp32")
    scale_bytes = dtype_bytes(scale_dtype)
    scales = elements / block if block else 1
    read = elements * dtype_bytes(in_dtype) + scales * scale_bytes
    write = elements * dtype_bytes(out_dtype) + scales * scale_bytes
    return WorkEstimate(
        hbm_bytes=read + write, read_bytes=read, write_bytes=write,
        vector_ops=4.0 * elements,
        details={
            "work_kind": "quant", "tokens": tokens, "hidden": hidden,
            "elements": elements, "in_dtype": in_dtype,
            "out_dtype": out_dtype, "scale_dtype": scale_dtype,
            "block_size": block,
        },
    )


def _elementwise_work(request: OperatorRequest) -> WorkEstimate:
    tokens, hidden = _shape(request)
    elements = tokens * hidden
    inputs = request.int_param("inputs", 2)
    act_bytes = dtype_bytes(request.dtype)
    read = elements * act_bytes * inputs
    write = elements * act_bytes
    return WorkEstimate(
        hbm_bytes=read + write, read_bytes=read, write_bytes=write,
        vector_ops=float(elements) * max(inputs, 1),
        details={
            "work_kind": "elementwise", "tokens": tokens,
            "hidden": hidden, "elements": elements, "inputs": inputs,
        },
    )


def _fused_norm_rope_work(request: OperatorRequest) -> WorkEstimate:
    norm = _norm_work(request, "norm")
    tokens, hidden = _shape(request)
    act_bytes = dtype_bytes(request.dtype)
    read = norm.read_bytes + tokens * hidden * act_bytes
    write = norm.write_bytes
    return WorkEstimate(
        hbm_bytes=read + write, read_bytes=read, write_bytes=write,
        vector_ops=10.0 * tokens * hidden,
        details={"work_kind": "fused_norm_rope", "tokens": tokens,
                 "hidden": hidden, "elements": tokens * hidden},
    )


def _work(request: OperatorRequest, kind: str) -> WorkEstimate:
    if kind == "norm":
        return _norm_work(request, kind)
    if kind == "fused_add_norm":
        return _norm_work(request, kind)
    if kind == "rope":
        return _rope_work(request)
    if kind == "quant":
        return _quant_work(request)
    if kind == "elementwise":
        return _elementwise_work(request)
    if kind == "fused_norm_rope":
        return _fused_norm_rope_work(request)
    raise ModelingError(f"norm_rope_quant_work_kind_unknown:{request.op}:{kind}")


def predict(context: FamilyContext, request: OperatorRequest):
    entry = require_declared_op(context, FAMILY, request)
    kind = str(op_setting(entry, request.op, "work_kind", MEMORY_GROUP))
    try:
        work = _work(request, kind)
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
    vector_rate, vector_reason = context.vector_peak()
    ideal_vector = vector_ns(work.vector_ops, vector_rate)
    predicted_memory = memory_ns(work.hbm_bytes, bw_bps)
    predicted_vector = vector_ns(work.vector_ops, None)
    timing_value = timing(
        measured=measured,
        ideal_candidates=[("memory", ideal_memory), ("vector", ideal_vector)],
        predicted_candidates=[
            ("memory", predicted_memory), ("vector", predicted_vector)],
        launch_ns=context.launch_ns()[0],
        memory_dominant=bool(entry.get("memory_dominant", True)),
        basis="calibrated_memory" if predicted_memory is not None
        else "not_calibrated",
        detail=(f"work_kind={kind}; vector_peak_basis={vector_reason or 'present'}; "
                f"memory_bw_basis={bw_basis}"),
    )
    details = {
        "work_kind": kind,
        "memory_group": memory_group,
        "vector_peak_tflops": (
            None if vector_rate is None else vector_rate / 1e12),
        "vector_peak_reason": vector_reason,
        "memory_dominant": bool(entry.get("memory_dominant", True)),
        "memory_efficiency": (
            (context.group_stats(memory_group) or {}).get("efficiency")),
    }
    return prediction(
        context=context, request=request, family=FAMILY, work=work,
        timing_value=timing_value,
        sources=[entry.get("provenance"),
                 (context.group_stats(memory_group) or {}).get("source"),
                 measurement_provenance(measurement)],
        details=details,
    )
