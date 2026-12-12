"""MACA attention / MLA family.

[Role] Price dense GQA/MHA, paged decode and MLA attention from the declared
  shapes and cache representation.
[Invariants] FLOPs count both contractions and the per-score softmax convention;
  cache bytes follow whether K and V are separate (GQA) or share the MLA
  latent cache.  A capability the profile does not declare (FA3, FP8 KV cache,
  an unlisted FlashMLA variant) is refused as unmodeled, not approximated.
[Timeouts & Locks] Pure arithmetic.
[Side-Effect Policy] Read-only over profile/measurements.
"""
from __future__ import annotations

from typing import Any, Mapping

from ..errors import UnmodeledCapabilityError
from ..schema.common import ModelingError, dtype_bytes
from .common import (
    FamilyContext,
    OperatorRequest,
    WorkEstimate,
    compute_ns,
    is_fp8_dtype,
    measured_timing,
    measurement_provenance,
    memory_ns,
    op_setting,
    prediction,
    require_declared_op,
    timing,
)

FAMILY = "attention"
MEMORY_GROUP = "attention_paged"


def _is_mla(request: OperatorRequest) -> bool:
    return (bool(request.param("mla", False))
            or request.op in {"mla", "flash_mla"})


def _declared_kv_heads(request: OperatorRequest) -> int | None:
    for name in ("H_kv", "heads_kv", "kv_heads", "num_kv_heads", "kvheads"):
        if request.params.get(name) is not None:
            try:
                return int(request.params[name])
            except (TypeError, ValueError):
                return None
    return None


def _dims(request: OperatorRequest) -> dict[str, int]:
    aliases = {
        "B": ("B", "batch", "num_seqs", "seqs"),
        "S_q": ("S_q", "Sq", "query_len", "q_len"),
        "S_kv": ("S_kv", "Skv", "kv_len", "seq_len", "seq_lens", "context_len"),
        "H": ("H", "heads", "q_heads", "num_heads", "qheads"),
        "H_kv": ("H_kv", "heads_kv", "kv_heads", "num_kv_heads", "kvheads"),
        "D": ("D", "head_dim", "qk_dim", "head_size"),
        "Dv": ("Dv", "v_head_dim", "head_dim_v", "dv"),
    }
    result: dict[str, int] = {}
    for key, names in aliases.items():
        value = None
        for name in names:
            if request.params.get(name) is not None:
                value = request.params[name]
                break
        if value is None:
            if key in {"H_kv"}:
                continue
            if key == "Dv" and "D" in result:
                continue
            raise ModelingError(
                f"attention_parameter_required:{request.op}:{key}")
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise ModelingError(
                f"attention_parameter_invalid:{request.op}:{key}") from exc
        if number < 1:
            raise ModelingError(f"attention_parameter_invalid:{request.op}:{key}")
        result[key] = number
    if _is_mla(request):
        # MLA stores one shared latent KV cache; a declared grouped-query head
        # count does not multiply cache traffic.
        result["H_kv"] = 1
    else:
        result.setdefault("H_kv", result["H"])
    result.setdefault("Dv", result["D"])
    if result["H"] % result["H_kv"] != 0:
        raise ModelingError("attention_heads_not_divisible_by_kv_heads")
    return result


def _guard_capabilities(context: FamilyContext, request: OperatorRequest) -> None:
    # The effective cache dtype is the explicit KV-cache dtype, or the
    # activation dtype when no override is given: both select the same FP8
    # path and must be refused when the profile does not declare it.
    kv_dtype = str(request.param("kv_cache_dtype") or request.dtype or "")
    if is_fp8_dtype(kv_dtype):
        if not context.capability("attention", "fp8_kv_cache", default=False):
            raise UnmodeledCapabilityError(
                capability="maca_attention_fp8_kv_cache",
                entry=request.op,
                code="fp8_kv_cache_unavailable",
                message=("the loaded MACA profile does not declare an FP8 KV "
                         "cache path for effective cache dtype "
                         f"{kv_dtype!r}; MACA exposes FA2-only KV cache in "
                         "the external release evidence"),
                blockers=[{
                    "reason": "profile_capability_false",
                    "capability": "attention.fp8_kv_cache",
                    "effective_kv_dtype": kv_dtype,
                    "evidence": "vLLM-metax release known issues",
                }],
                minimal_replay_input=request.to_dict(),
            )
    backend = str(request.param("attention_backend") or "").lower()
    if backend == "fa3" and not context.capability(
            "attention", "fa3", default=False):
        raise UnmodeledCapabilityError(
            capability="maca_attention_fa3",
            entry=request.op,
            code="fa3_unavailable",
            message="the loaded MACA profile does not declare an FA3 path",
            blockers=[{"reason": "profile_capability_false",
                       "capability": "attention.fa3"}],
            minimal_replay_input=request.to_dict(),
        )
    variant = request.param("variant")
    if variant is not None:
        declared = context.capability(
            "attention", "flashmla_variants", default=()) or ()
        if str(variant) not in {str(item) for item in declared}:
            raise UnmodeledCapabilityError(
                capability="maca_flashmla_variant",
                entry=str(variant),
                code=f"flashmla_variant_not_declared:{variant}",
                message=(f"FlashMLA variant {variant!r} is not declared for "
                         f"SKU {context.sku!r}"),
                blockers=[{"reason": "variant_not_in_profile",
                           "declared": list(declared)}],
                minimal_replay_input=request.to_dict(),
            )


def _work(request: OperatorRequest,
          entry: Mapping[str, Any]) -> WorkEstimate | None:
    try:
        dims = _dims(request)
    except ModelingError:
        return None
    b, sq, skv = dims["B"], dims["S_q"], dims["S_kv"]
    h, hkv = dims["H"], dims["H_kv"]
    dqk, dv = dims["D"], dims["Dv"]
    causal = bool(request.param("causal", True))
    is_mla = _is_mla(request)
    declared_hkv = _declared_kv_heads(request)
    if causal and sq > skv:
        raise ModelingError("attention_causal_query_exceeds_kv")
    if causal:
        pairs = sq * skv - sq * (sq - 1) // 2
    else:
        pairs = sq * skv
    score_pairs = float(b * h * pairs)
    softmax_flops = request.param(
        "softmax_flops_per_score", entry.get("softmax_flops_per_score"))
    if softmax_flops is None:
        raise ModelingError(
            f"attention_softmax_flops_not_declared:{request.op}")
    flops = score_pairs * (2.0 * dqk + 2.0 * dv + float(softmax_flops))
    act_bytes = dtype_bytes(request.dtype)
    kv_dtype = str(request.param("kv_cache_dtype") or request.dtype)
    kv_bytes = dtype_bytes(kv_dtype)
    out_dtype = str(request.param("out_dtype") or request.dtype)
    out_bytes = dtype_bytes(out_dtype)
    q_read = b * sq * h * dqk * act_bytes
    out_write = b * sq * h * dv * out_bytes
    if is_mla:
        # One latent cache per token: the latent is shared by every query
        # head, so H_kv must not multiply traffic.
        cache_read = b * skv * dqk * kv_bytes
        separate = 0
    else:
        cache_read = b * skv * hkv * (dqk + dv) * kv_bytes
        separate = 1
    read = q_read + cache_read
    write = out_write
    details = {
        "B": b, "S_q": sq, "S_kv": skv, "H": h, "H_kv": hkv,
        "D_qk": dqk, "Dv": dv, "causal": causal, "mla": is_mla,
        "score_pairs": score_pairs,
        "separate_kv": bool(separate),
        "kv_cache_dtype": kv_dtype,
    }
    if is_mla:
        details["latent_kv_heads"] = 1
        if declared_hkv is not None and declared_hkv != 1:
            details["declared_H_kv"] = declared_hkv
            details["declared_kv_heads_ignored"] = True
    return WorkEstimate(
        flops=flops, hbm_bytes=read + write, read_bytes=read,
        write_bytes=write, details=details,
    )


def predict(context: FamilyContext, request: OperatorRequest):
    entry = require_declared_op(context, FAMILY, request)
    _guard_capabilities(context, request)
    work = _work(request, entry)
    if work is None:
        measurement = context.measured(request)
        measured = measured_timing(measurement)
        if measured[0] is None:
            raise ModelingError(
                f"attention_shape_parameters_required:{request.op}")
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
            f"tensor_rate_basis={tensor_reason or 'profile_theoretical'}; "
            f"calibrated_tensor_rate={calibrated_reason or 'present'}; "
            f"memory_bw_basis={bw_basis}"),
    )
    details = {
        "memory_group": memory_group,
        "tensor_peak_tflops": (
            None if tensor_rate is None else tensor_rate / 1e12),
        "tensor_peak_reason": tensor_reason,
        "calibrated_tensor_peak_tflops": (
            None if calibrated_rate is None else calibrated_rate / 1e12),
        "calibrated_tensor_peak_reason": calibrated_reason,
        "memory_dominant": memory_dominant,
        "flashmla_variants": list(
            context.capability("attention", "flashmla_variants", default=()) or ()),
        "fa3": context.capability("attention", "fa3", default=False),
        "fp8_kv_cache": context.capability(
            "attention", "fp8_kv_cache", default=False),
    }
    return prediction(
        context=context, request=request, family=FAMILY, work=work,
        timing_value=timing_value,
        sources=[entry.get("provenance"), tensor_source,
                 (context.group_stats(memory_group) or {}).get("source"),
                 measurement_provenance(measurement)],
        details=details,
    )
