"""MACA collective communication family (MCCL; DeepEP refused).

[Role] Price MCCL all-reduce/all-gather/reduce-scatter/all-to-all from the
  declared message size and world size, and surface the per-SKU acceptance
  threshold without mistaking it for a measured bus bandwidth.
[Invariants] Ring cost is algorithmic and uses only declared latency/busbw.
  A missing busbw is N/A, never a fallback to another SKU or to a nominal
  inter-node number.  The MCCL acceptance floor is reported separately and is
  not used as a prediction.  DeepEP has no MACA source and is unmodeled.
[Timeouts & Locks] Pure arithmetic.
[Side-Effect Policy] Read-only over profile/measurements.
"""
from __future__ import annotations

from typing import Any

from metax_mindie.contracts import ReasonCode

from ..errors import UnmodeledCapabilityError
from ..schema.common import ModelingError
from .common import (
    FamilyContext,
    OperatorRequest,
    TimingEstimate,
    WorkEstimate,
    prediction,
    require_declared_op,
)

FAMILY = "communication"
NS_PER_US = 1e3
#: Ring algorithm factors: per-rank bytes and latency steps.
RING = {
    "allreduce": {"bytes": 2.0, "steps": 2.0},
    "allgather": {"bytes": 1.0, "steps": 1.0},
    "reducescatter": {"bytes": 1.0, "steps": 1.0},
    "alltoall": {"bytes": 1.0, "steps": 1.0},
    "broadcast": {"bytes": 1.0, "steps": 1.0},
}


def _is_deepep(request: OperatorRequest) -> bool:
    return ("deepep" in request.op.lower()
            or bool(request.param("deepep", False))
            or str(request.param("all2all_backend") or "").lower() == "deepep")


def _collective(request: OperatorRequest) -> str:
    value = str(request.param("collective") or request.op).lower()
    for name in RING:
        if name in value:
            return name
    raise ModelingError(f"collective_kind_unknown:{request.op}:{value}")


def _link_config(context: FamilyContext) -> dict[str, Any]:
    config = context.profile.get("communication") or {}
    return dict(config) if isinstance(config, dict) else {}


def _threshold(context: FamilyContext, world_size: int) -> dict[str, Any] | None:
    thresholds = (_link_config(context).get("mccl_busbw_threshold_gbps") or {})
    if not isinstance(thresholds, dict) or not thresholds:
        return None
    value = thresholds.get(str(world_size), thresholds.get("default"))
    if value is None:
        return None
    return {"world_size": world_size, "threshold_gbps": float(value),
            "source": thresholds.get("source")}


def _guard(context: FamilyContext, request: OperatorRequest) -> str:
    if _is_deepep(request):
        raise UnmodeledCapabilityError(
            capability="maca_deepep_transport",
            entry=request.op,
            code="deepep_maca_source_unavailable",
            message=("DeepEP is released as a wheel without a published MACA "
                     "source tree; dispatch/combine timing requires live "
                     "measurement"),
            blockers=[{"reason": "no_maca_source",
                       "evidence": "MetaX-MACA/DeepEP upstream is CUDA code"}],
            minimal_replay_input=request.to_dict(),
        )
    collective = _collective(request)
    if not context.capability("communication", "mccl", default=False):
        raise UnmodeledCapabilityError(
            capability="maca_mccl",
            entry=request.op,
            code="mccl_not_declared",
            message=f"MCCL is not declared for SKU {context.sku!r}",
            minimal_replay_input=request.to_dict(),
        )
    return collective


def predict(context: FamilyContext, request: OperatorRequest):
    entry = require_declared_op(context, FAMILY, request)
    collective = _guard(context, request)
    size_bytes = request.int_param("size_bytes")
    world_size = request.int_param("world_size", request.world_size)
    if world_size < 2:
        raise ModelingError("collective_world_size_invalid")
    factor = RING[collective]
    per_rank = float(size_bytes) * factor["bytes"] * (world_size - 1) / world_size
    work = WorkEstimate(
        link_bytes=per_rank, link_scope="d2d",
        details={
            "collective": collective, "world_size": world_size,
            "size_bytes": size_bytes, "algorithm": "ring",
            "per_rank_link_bytes": per_rank,
        },
    )
    config = _link_config(context)
    alpha_us = config.get("alpha_us")
    measured_busbw = config.get("measured_busbw_gbps")
    link_bw = config.get("link_bw_gbps")
    busbw = measured_busbw if measured_busbw is not None else link_bw
    predicted_ns: float | None = None
    predicted_reason: ReasonCode | None = ReasonCode.NOT_CALIBRATED
    predicted_detail = "no measured busbw or declared link bandwidth"
    alpha_missing = busbw is not None and alpha_us is None
    if busbw is not None and not alpha_missing:
        steps = factor["steps"] * (world_size - 1)
        predicted_ns = (per_rank / (float(busbw) * 1e9) * 1e9
                        + steps * float(alpha_us) * NS_PER_US)
        predicted_reason = None
        predicted_detail = (
            "busbw_basis="
            + ("measured" if measured_busbw is not None else "declared_link"))
    elif alpha_missing:
        # Bus bandwidth alone prices only the transfer term.  A missing
        # per-step latency must not silently become a zero-cost launch.
        predicted_detail = "latency_not_calibrated:alpha_us_unavailable"
    threshold = _threshold(context, world_size)
    threshold_ns = None
    if threshold is not None:
        threshold_ns = per_rank / (threshold["threshold_gbps"] * 1e9) * 1e9

    # The bundled per-op statistics contain no communication rows.  The
    # measured lookup is retained for a future measured MCCL table.
    measured_ns, measured_reason = None, ReasonCode.INSUFFICIENT_EVIDENCE
    timing_value = TimingEstimate(
        measured_ns=measured_ns, measured_reason=measured_reason,
        ideal_ns=None, ideal_reason=ReasonCode.INSUFFICIENT_EVIDENCE,
        predicted_ns=predicted_ns, predicted_reason=predicted_reason,
        bound="link" if predicted_ns is not None else None,
        basis=("measured_calibrated" if measured_busbw is not None
               else "declared_link" if link_bw is not None else "not_calibrated"),
        qualified=predicted_ns is not None and measured_busbw is not None,
        components={
            "threshold_ns": threshold_ns,
            "alpha_us": alpha_us,
            "busbw_gbps": busbw,
            "missing_rates": [
                name for name, value in
                (("busbw", busbw), ("alpha_us", alpha_us))
                if value is None],
        },
        detail=predicted_detail,
    )
    details = {
        "collective": collective,
        "threshold": threshold,
        "threshold_ns": threshold_ns,
        "predicted_note": predicted_detail,
        "alpha_us": alpha_us,
        "measured_busbw_gbps": measured_busbw,
        "link_bw_gbps": link_bw,
        "deepep_modeled": False,
    }
    return prediction(
        context=context, request=request, family=FAMILY, work=work,
        timing_value=timing_value,
        sources=[entry.get("provenance"), config.get("provenance"),
                 threshold.get("source") if threshold else None],
        details=details,
    )
