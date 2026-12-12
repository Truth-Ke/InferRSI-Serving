"""Shared MACA operator-family mechanics.

[Role] Turn a Declared operator shape into physical work (FLOPs, HBM/link
  bytes) and three separated timings: measured lookup, ideal hardware lower
  bound and calibrated model prediction.
[Invariants] No SKU/name branch exists here; every rate comes from the loaded
  profile or from an exact measured row of the same SKU.  A missing value is
  ``None`` plus a reason code, never zero and never another SKU's constant.
  Ideal uses declared theoretical rates, prediction uses measured-calibrated
  rates, and the two are never mixed.
[Timeouts & Locks] Pure arithmetic over bounded profile/measurement records.
[Side-Effect Policy] No writes; returns fresh immutable records.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

from metax_mindie.contracts import (
    Provenance, ReasonCode, UnmodeledStructureHint,
)

from ..errors import UnmodeledCapabilityError
from ..schema.common import ModelingError, dtype_bytes

NS_PER_S = 1e9
NS_PER_US = 1e3


@dataclass(frozen=True)
class OperatorRequest:
    """One operator call to price; all geometry is explicit."""

    op: str
    sku: str = ""
    family: str = ""
    dtype: str = "bf16"
    params: Mapping[str, Any] = field(default_factory=dict)
    shape: str | None = None
    phase: str | None = None
    world_size: int = 1
    tensor_parallel: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or not self.op.strip():
            raise ModelingError("operator_request_op_required")
        object.__setattr__(self, "params", dict(self.params or {}))
        if self.world_size < 1 or self.tensor_parallel < 1:
            raise ModelingError("operator_request_parallel_invalid")

    def param(self, name: str, default: Any = None) -> Any:
        return self.params.get(name, default)

    def require(self, *names: str) -> tuple[Any, ...]:
        missing = [name for name in names if self.params.get(name) is None]
        if missing:
            raise ModelingError(
                f"operator_request_parameter_required:{self.op}:{','.join(missing)}")
        return tuple(self.params[name] for name in names)

    def int_param(self, name: str, default: int | None = None) -> int:
        value = self.params.get(name, default)
        if value is None or isinstance(value, bool):
            raise ModelingError(f"operator_request_parameter_required:{self.op}:{name}")
        try:
            result = int(value)
        except (TypeError, ValueError) as exc:
            raise ModelingError(
                f"operator_request_parameter_invalid:{self.op}:{name}") from exc
        if result < 0 or float(value) != float(result):
            raise ModelingError(
                f"operator_request_parameter_invalid:{self.op}:{name}")
        return result

    def float_param(self, name: str, default: float | None = None) -> float:
        value = self.params.get(name, default)
        if value is None or isinstance(value, bool):
            raise ModelingError(f"operator_request_parameter_required:{self.op}:{name}")
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise ModelingError(
                f"operator_request_parameter_invalid:{self.op}:{name}") from exc
        if not math.isfinite(result) or result < 0:
            raise ModelingError(
                f"operator_request_parameter_invalid:{self.op}:{name}")
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op, "sku": self.sku, "family": self.family,
            "dtype": self.dtype, "params": dict(self.params),
            "shape": self.shape, "phase": self.phase,
            "world_size": self.world_size,
            "tensor_parallel": self.tensor_parallel,
        }


@dataclass(frozen=True)
class WorkEstimate:
    """Algorithmic work, unit-bearing and free of timing.

    A shape-only measured fallback has no modeled geometry; its work fields are
    ``None`` with a reason rather than zeros, which would claim physical work
    that was never derived.
    """

    flops: float | None = 0.0
    hbm_bytes: float | None = 0.0
    read_bytes: float | None = 0.0
    write_bytes: float | None = 0.0
    vector_ops: float | None = 0.0
    link_bytes: float | None = 0.0
    link_scope: str = "d2d"
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def unavailable_reason(self) -> str | None:
        return self.details.get("work_unavailable_reason")

    def to_op_spec_fields(self) -> dict[str, Any]:
        return {
            "flops": self.flops,
            "hbm_bytes": self.hbm_bytes,
            "read_bytes": self.read_bytes,
            "write_bytes": self.write_bytes,
            "vector_ops": self.vector_ops,
            "link_bytes": self.link_bytes,
            "link_scope": self.link_scope,
        }


@dataclass(frozen=True)
class TimingEstimate:
    """Three separated values; a missing value always carries a reason."""

    measured_ns: float | None = None
    measured_reason: ReasonCode | None = None
    ideal_ns: float | None = None
    ideal_reason: ReasonCode | None = None
    predicted_ns: float | None = None
    predicted_reason: ReasonCode | None = None
    bound: str | None = None
    basis: str = ""
    qualified: bool = False
    components: Mapping[str, Any] = field(default_factory=dict)
    detail: str = ""
    #: A third, explicitly labelled roofline leg derived from sustained
    #: measured rates.  It is neither a theoretical peak nor the calibrated
    #: prediction: a profile without measured floor evidence stays ``None``
    #: with a reason.
    measured_floor_ns: float | None = None
    measured_floor_reason: ReasonCode | None = None
    measured_floor_basis: str = ""
    measured_floor_components: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("measured", "ideal", "predicted"):
            value = getattr(self, f"{name}_ns")
            reason = getattr(self, f"{name}_reason")
            if value is None and reason is None:
                raise ModelingError(f"timing_missing_requires_reason:{name}")
            if value is not None and reason is not None:
                raise ModelingError(f"timing_reason_only_for_missing:{name}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "measured_ns": self.measured_ns,
            "measured_reason": self.measured_reason.value if self.measured_reason else None,
            "ideal_ns": self.ideal_ns,
            "ideal_reason": self.ideal_reason.value if self.ideal_reason else None,
            "predicted_ns": self.predicted_ns,
            "predicted_reason": (
                self.predicted_reason.value if self.predicted_reason else None),
            "bound": self.bound,
            "basis": self.basis,
            "qualified": self.qualified,
            "components": dict(self.components),
            "detail": self.detail,
            "measured_floor_ns": self.measured_floor_ns,
            "measured_floor_reason": (
                self.measured_floor_reason.value
                if self.measured_floor_reason else None),
            "measured_floor_basis": self.measured_floor_basis,
            "measured_floor_components": dict(self.measured_floor_components),
        }


@dataclass(frozen=True)
class FamilyPrediction:
    family: str
    op: str
    sku: str
    dtype: str
    work: WorkEstimate
    timing: TimingEstimate
    provenance: tuple[Provenance, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)
    calibrated: bool = False

    def status(self) -> str:
        if self.calibrated:
            return "calibrated"
        if self.timing.measured_ns is not None:
            return "measured_only"
        if self.timing.ideal_ns is not None:
            return "ideal_only"
        return "not_calibrated"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "metax-sim.operator-prediction/1",
            "family": self.family,
            "op": self.op,
            "sku": self.sku,
            "dtype": self.dtype,
            "status": self.status(),
            "calibrated": self.calibrated,
            "work": dict(self.work.to_op_spec_fields()),
            "work_status": ("unavailable" if self.work.unavailable_reason
                            else "available"),
            "work_reason": self.work.unavailable_reason,
            "work_details": dict(self.work.details),
            "timing": self.timing.to_dict(),
            "details": dict(self.details),
            "provenance": [item.to_dict() for item in self.provenance],
        }


class FamilyContext:
    """Read-only view of one SKU profile plus its calibration rows."""

    def __init__(self, profile: Mapping[str, Any], document: Mapping[str, Any],
                 store: Any = None) -> None:
        self.profile = profile
        self.document = document
        self.store = store

    @property
    def sku(self) -> str:
        return str(self.profile.get("sku") or "")

    def family_catalog(self, family: str) -> Mapping[str, Any]:
        families = (self.document.get("catalog") or {}).get("families") or {}
        entry = families.get(family)
        if not isinstance(entry, Mapping):
            raise ModelingError(f"operator_family_not_declared:{family}")
        return entry

    def group_catalog(self, group: str) -> Mapping[str, Any]:
        groups = (self.document.get("catalog") or {}).get("groups") or {}
        entry = groups.get(group)
        if not isinstance(entry, Mapping):
            raise ModelingError(f"calibration_group_not_declared:{group}")
        return entry

    def family_for_op(self, op: str) -> str | None:
        for name, entry in ((self.document.get("catalog") or {}).get("families")
                            or {}).items():
            if op in (entry.get("ops") or ()):
                return str(name)
        return None

    def group_stats(self, group: str | None) -> Mapping[str, Any] | None:
        if not group:
            return None
        fit = ((self.profile.get("calibration") or {}).get("fit") or {})
        stats = (fit.get("groups") or {}).get(group)
        return stats if isinstance(stats, Mapping) else None

    def achieved_bw_bps(self, group: str | None) -> tuple[float | None, str | None]:
        stats = self.group_stats(group)
        value = stats.get("achieved_bw_gbps") if stats else None
        if value is None:
            value = (self.profile.get("hbm") or {}).get("measured_bw_gbps")
            if value is None:
                return None, "hbm_effective_bw_unavailable"
            return float(value) * 1e9, "hbm_envelope"
        return float(value) * 1e9, f"group:{group}"

    def hbm_bw_bps(self) -> tuple[float | None, str | None]:
        value = (self.profile.get("hbm") or {}).get("measured_bw_gbps")
        if value is None:
            return None, "hbm_effective_bw_unavailable"
        return float(value) * 1e9, "measured_hbm_envelope"

    def theoretical_hbm_bps(self) -> float | None:
        value = (self.profile.get("hbm") or {}).get("theoretical_bw_gbps")
        return None if value is None else float(value) * 1e9

    def compute_peak(self, dtype: str, *, calibrated: bool = False,
                     ) -> tuple[float | None, str | None,
                                tuple[Provenance, ...]]:
        section = (self.profile.get("compute") or {})
        key = _peak_key(dtype)
        table = section.get("calibrated_peaks_tflops" if calibrated
                            else "peaks_tflops") or {}
        entry = table.get(key) if isinstance(table, Mapping) else None
        if isinstance(entry, Mapping):
            value = entry.get("value")
            source = _provenances(entry.get("provenance"))
        else:
            value = entry
            source = ()
        fallback_reason = f"compute_peak_unavailable:{key}"
        if value is None and calibrated:
            # A measured compute floor is not a dense tensor peak merely
            # because it was measured.  Promote it only when this SKU
            # explicitly declares that the fit group is a dense peak group
            # (``compute.calibrated_peak_group``) and the policy lists that
            # group as dense.  Quantized inference floors stay separate.
            fit_compute = (((self.profile.get("calibration") or {})
                            .get("fit") or {}).get("compute") or {})
            declared_group = (section.get("calibrated_peak_group")
                              if isinstance(section, Mapping) else None)
            policy = (self.profile.get("calibration_policy")
                      or self.document.get("calibration_policy") or {})
            dense_groups = ((policy.get("fit") or {}).get(
                "dense_compute_groups") or ())
            fit_group = fit_compute.get("group")
            if not declared_group:
                fallback_reason = (
                    f"calibrated_peak_group_not_declared:{key}")
            elif declared_group not in {str(item) for item in dense_groups}:
                fallback_reason = (
                    f"calibrated_peak_group_not_dense:{declared_group}")
            elif fit_group != declared_group:
                fallback_reason = (
                    f"calibration_group_not_dense:{fit_group or 'none'}")
            else:
                floor = (fit_compute.get("by_dtype") or {}).get(key)
                if isinstance(floor, Mapping) and floor.get(
                        "measured_floor_tflops") is not None:
                    value = floor["measured_floor_tflops"]
                    source = _provenances(
                        floor.get("source") or fit_compute.get("source"))
        if value is None:
            reason = (section.get("gap") if isinstance(section, Mapping)
                      else None) or fallback_reason
            return None, str(reason), source
        return float(value) * 1e12, None, source

    def measured_floor_peak(self, dtype: str,
                            ) -> tuple[float | None, str | None,
                                       tuple[Provenance, ...]]:
        """Sustained measured dense-GEMM floor, never a theoretical peak.

        Only a fit group this SKU explicitly declares as dense is used.  The raw
        ``by_dtype`` floor is returned even when it was also promoted to a
        calibrated peak, so the comparison leg keeps its ``measured_floor``
        basis instead of inheriting the prediction's basis.
        """
        key = _peak_key(dtype)
        section = self.profile.get("compute") or {}
        fit_compute = (((self.profile.get("calibration") or {}).get("fit")
                        or {}).get("compute") or {})
        declared_group = (section.get("calibrated_peak_group")
                          if isinstance(section, Mapping) else None)
        policy = (self.profile.get("calibration_policy")
                  or self.document.get("calibration_policy") or {})
        dense_groups = {str(item) for item in
                        ((policy.get("fit") or {}).get(
                            "dense_compute_groups") or ())}
        fit_group = fit_compute.get("group")
        if not declared_group:
            return None, f"measured_floor_group_not_declared:{key}", ()
        if str(declared_group) not in dense_groups:
            return None, (
                f"measured_floor_group_not_dense:{declared_group}"), ()
        if fit_group != declared_group:
            return None, (
                f"measured_floor_group_mismatch:{fit_group or 'none'}"), ()
        floor = (fit_compute.get("by_dtype") or {}).get(key)
        if not isinstance(floor, Mapping) or floor.get(
                "measured_floor_tflops") is None:
            return None, f"measured_floor_dtype_unavailable:{key}", ()
        return (float(floor["measured_floor_tflops"]) * 1e12, None,
                _provenances(floor.get("source") or fit_compute.get("source")))

    def vector_peak(self) -> tuple[float | None, str | None]:
        table = (self.profile.get("compute") or {}).get("peaks_tflops") or {}
        entry = table.get("fp32") if isinstance(table, Mapping) else None
        value = entry.get("value") if isinstance(entry, Mapping) else entry
        if value is None:
            return None, "vector_peak_unavailable"
        return float(value) * 1e12, None

    def launch_ns(self) -> tuple[float | None, str | None]:
        launch = (self.profile.get("runtime") or {}).get("launch_us")
        value = launch.get("value") if isinstance(launch, Mapping) else launch
        if value is None:
            return None, "launch_floor_unavailable"
        return float(value) * NS_PER_US, None

    def capability(self, *path: str, default: Any = None) -> Any:
        node: Any = self.profile.get("capabilities") or {}
        for key in path:
            if not isinstance(node, Mapping) or key not in node:
                return default
            node = node[key]
        return node

    def measured(self, request: OperatorRequest,
                 *, partition: str = "train") -> Any:
        if self.store is None:
            return None
        if request.shape:
            return self.store.lookup(
                self.sku, request.op, shape=request.shape,
                dtype=request.dtype, partition=partition)
        for shape in candidate_shapes(request):
            found = self.store.lookup(
                self.sku, request.op, shape=shape, dtype=request.dtype,
                partition=partition)
            if found is not None:
                return found
        # A shape-less lookup is valid only when the op has one measured shape.
        return self.store.lookup(
            self.sku, request.op, dtype=request.dtype, partition=partition)

    def provenance(self, *sources: Any) -> tuple[Provenance, ...]:
        result: list[Provenance] = []
        seen: set[tuple[str, str, str]] = set()
        for source in sources:
            for item in _provenances(source):
                key = (item.repository, item.revision, item.relative_path)
                if key not in seen:
                    seen.add(key)
                    result.append(item)
        return tuple(result)


def candidate_shapes(request: OperatorRequest) -> tuple[str, ...]:
    """Canonical shape keys a measured row may use, from declared geometry."""
    params = request.params
    def number(name: str) -> int | None:
        value = params.get(name)
        if value is None or isinstance(value, bool):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    op = request.op
    if any(token in op for token in ("gemm", "linear", "scaled_mm")):
        m, n, k = number("M"), number("N"), number("K")
        if None not in (m, n, k):
            return (f"M={m} N={n} K={k}", f"({m} {n} {k})")
    if "rope" in op or "rotary" in op:
        tokens, heads = number("tokens"), number("heads")
        head_dim = number("head_dim") or number("D")
        if None not in (tokens, heads, head_dim):
            return (f"({tokens} {heads} {head_dim})",)
    if op in {"rms_norm", "fused_add_rms_norm", "fused_add_rmsnorm",
              "qk_rms_norm"}:
        tokens, hidden = number("tokens"), number("hidden")
        if None not in (tokens, hidden):
            return (f"({tokens} {hidden})",)
    if "attention" in op or op in {"gqa", "mha", "mla", "flash_mla"}:
        batch = number("B") or number("batch")
        heads = number("H") or number("heads")
        head_dim = number("D") or number("head_dim")
        if None not in (batch, heads, head_dim):
            return (f"({batch} {heads} {head_dim})",)
    if "moe" in op:
        tokens, experts = number("tokens"), number("experts")
        top_k, hidden = number("top_k"), number("hidden")
        shapes = []
        if None not in (tokens, experts):
            shapes.append(f"({tokens} {experts})")
        if None not in (tokens, top_k, hidden):
            shapes.append(f"({tokens} {top_k} {hidden})")
        return tuple(shapes)
    return ()


def is_fp8_dtype(dtype: Any) -> bool:
    """True for every FP8-family spelling, including block-scaled ``mxfp8``."""
    key = str(dtype or "").strip().lower().removeprefix("torch.")
    if not key:
        return False
    return (key in {"fp8", "fp8_e4m3", "fp8_e5m2", "mxfp8", "mx_fp8"}
            or key.startswith("fp8_")
            or key.startswith("float8")
            or key.startswith("mx_fp8"))


def _peak_key(dtype: str) -> str:
    key = str(dtype or "").strip().lower()
    aliases = {
        "float16": "fp16", "bfloat16": "bf16", "float32": "fp32",
        "float8_e4m3fn": "fp8", "float8_e5m2": "fp8",
    }
    return aliases.get(key, key)


def _provenances(source: Any) -> tuple[Provenance, ...]:
    if source is None:
        return ()
    if isinstance(source, Provenance):
        return (source,)
    if isinstance(source, Mapping):
        try:
            return (Provenance(
                repository=str(source["repository"]),
                revision=str(source["revision"]),
                relative_path=str(source["relative_path"]),
                source_sha256=source.get("source_sha256")),)
        except KeyError:
            return ()
    if isinstance(source, (list, tuple)):
        result: list[Provenance] = []
        for item in source:
            result.extend(_provenances(item))
        return tuple(result)
    return ()


def measurement_provenance(measurement: Any) -> Provenance | None:
    return None if measurement is None else measurement.source


def measured_timing(measurement: Any) -> tuple[float | None, ReasonCode | None, str]:
    if measurement is None:
        return None, ReasonCode.INSUFFICIENT_EVIDENCE, (
            "no exact train/shared measurement for op+shape+dtype")
    return float(measurement.gpu_time_s) * NS_PER_S, None, ""


def memory_ns(nbytes: float, bw_bps: float | None) -> float | None:
    if bw_bps is None or bw_bps <= 0:
        return None
    return float(nbytes) / float(bw_bps) * NS_PER_S


def compute_ns(flops: float, rate_flops: float | None) -> float | None:
    if rate_flops is None or rate_flops <= 0:
        return None
    return float(flops) / float(rate_flops) * NS_PER_S


def vector_ns(ops: float, rate_ops: float | None) -> float | None:
    if rate_ops is None or rate_ops <= 0:
        return None
    return float(ops) / float(rate_ops) * NS_PER_S


def timing(*, measured: tuple[float | None, ReasonCode | None, str],
           ideal_candidates: list[tuple[str, float | None]],
           predicted_candidates: list[tuple[str, float | None]],
           launch_ns: float | None, memory_dominant: bool,
           basis: str, detail: str = "",
           measured_floor_candidates: list[tuple[str, float | None]] | None = None,
           measured_floor_basis: str = "measured_floor") -> TimingEstimate:
    """Resolve the three values; never invent a missing candidate rate.

    ``measured_floor_candidates`` are the optional fourth, explicitly labelled
    roofline leg.  They are evaluated independently of ``ideal_candidates`` and
    ``predicted_candidates``: a floor value never replaces the theoretical
    ideal or the calibrated prediction, and it never receives a launch term.
    """
    measured_ns, measured_reason, measured_detail = measured
    ideal_valid = [(name, value) for name, value in ideal_candidates
                   if value is not None]
    if ideal_valid:
        bound, ideal_value = max(ideal_valid, key=lambda item: item[1])
        ideal_ns: float | None = ideal_value
        ideal_reason = None
    else:
        bound = None
        ideal_ns = None
        ideal_reason = ReasonCode.INSUFFICIENT_EVIDENCE

    predicted_valid = [(name, value) for name, value in predicted_candidates
                       if value is not None]
    missing = [name for name, value in predicted_candidates if value is None]
    rejected_predicted_ns: float | None = None
    if predicted_valid and (memory_dominant or not missing):
        pbound, predicted_value = max(predicted_valid, key=lambda item: item[1])
        predicted_ns: float | None = predicted_value
        if launch_ns is not None:
            predicted_ns += launch_ns
        predicted_reason = None
        # A calibrated prediction is an upper envelope of the declared ideal
        # hardware lower bound.  A faster prediction means the two rates were
        # mixed (for example a quantized floor used as a dense peak); refuse
        # the number instead of publishing an impossible result.
        if ideal_ns is not None and predicted_ns + 1e-9 < ideal_ns:
            rejected_predicted_ns = predicted_ns
            predicted_ns = None
            predicted_reason = ReasonCode.NOT_CALIBRATED
        if predicted_ns is not None and bound is None:
            bound = pbound
    else:
        predicted_ns = None
        predicted_reason = ReasonCode.NOT_CALIBRATED

    components = {
        "ideal": dict(ideal_valid),
        "predicted": dict(predicted_valid),
        "missing_rates": missing,
        "launch_ns": launch_ns,
        "launch_reason": (None if launch_ns is not None
                          else "launch_floor_unavailable"),
        "prediction_rejected": (None if rejected_predicted_ns is None
                                else "predicted_below_ideal"),
        "rejected_predicted_ns": rejected_predicted_ns,
    }
    if measured_floor_candidates is None:
        floor_ns = None
        floor_reason = ReasonCode.INSUFFICIENT_EVIDENCE
        floor_components: dict[str, Any] = {
            "candidates": {}, "missing_rates": [],
            "reason": "measured_floor_rates_not_supplied"}
    else:
        floor_valid = [(name, value) for name, value in measured_floor_candidates
                       if value is not None]
        floor_missing = [name for name, value in measured_floor_candidates
                         if value is None]
        if floor_valid:
            floor_bound, floor_ns = max(floor_valid, key=lambda item: item[1])
            floor_reason = None
            floor_components = {
                "candidates": dict(floor_valid), "bound": floor_bound,
                "missing_rates": floor_missing,
                "basis": measured_floor_basis,
                "note": ("sustained measured rate over declared work; a "
                         "comparison leg, not a theoretical peak and not the "
                         "calibrated prediction"),
            }
        else:
            floor_ns = None
            floor_reason = ReasonCode.INSUFFICIENT_EVIDENCE
            floor_components = {
                "candidates": {}, "missing_rates": floor_missing,
                "reason": "measured_floor_rates_unavailable"}
    resolved_basis = basis if predicted_ns is not None else "unavailable"
    return TimingEstimate(
        measured_ns=measured_ns, measured_reason=measured_reason,
        ideal_ns=ideal_ns, ideal_reason=ideal_reason,
        predicted_ns=predicted_ns, predicted_reason=predicted_reason,
        bound=bound, basis=resolved_basis,
        qualified=(predicted_ns is not None
                   and launch_ns is not None
                   and basis in {"calibrated", "calibrated_memory"}),
        components=components,
        detail="; ".join(part for part in (
            detail, measured_detail,
            ("predicted_below_ideal_refused"
             if rejected_predicted_ns is not None else "")) if part),
        measured_floor_ns=floor_ns,
        measured_floor_reason=floor_reason,
        measured_floor_basis=(measured_floor_basis if floor_ns is not None
                              else "unavailable"),
        measured_floor_components=floor_components)


def prediction(*, context: FamilyContext, request: OperatorRequest,
               family: str, work: WorkEstimate, timing_value: TimingEstimate,
               sources: list[Any], details: Mapping[str, Any] | None = None,
               ) -> FamilyPrediction:
    calibrated = timing_value.predicted_ns is not None
    return FamilyPrediction(
        family=family, op=request.op, sku=context.sku,
        dtype=request.dtype, work=work, timing=timing_value,
        provenance=context.provenance(*sources),
        details=dict(details or {}), calibrated=calibrated)


def require_declared_op(context: FamilyContext, family: str,
                        request: OperatorRequest) -> Mapping[str, Any]:
    entry = context.family_catalog(family)
    if request.op not in (entry.get("ops") or ()):
        raise UnmodeledCapabilityError(
            capability=f"maca_{family}_operator",
            entry=request.op,
            code=f"operator_not_modeled:{family}:{request.op}",
            message=(f"{request.op!r} is not a declared {family} operator in "
                     "the loaded MACA operator catalog"),
            hints=[UnmodeledStructureHint(
                observed_op_type=request.op,
                observed_abi_summary={
                    "requested_family": family,
                    "requested_dtype": request.dtype,
                    "requested_shape": request.shape,
                },
                inferred_subgraph_candidate=family,
                ssot_owner_repo="metax-mindie/sim",
                onboarding_targets=[
                    "sim/profiles/*.json: declare the operator in the catalog "
                    "family and group",
                    "sim/families/<family>.py: add the mechanistic work "
                    "formula",
                    "sim calibration source: provide measured rows for "
                    "op+dtype+shape",
                ],
                agent_directive=(
                    "declare the operator in profiles/*.json catalog, add its "
                    "mechanistic work formula to the MACA family, and provide "
                    "measured calibration rows before predicting"),
                status="onboarding_required",
            ).to_dict()],
            minimal_replay_input=request.to_dict(),
        )
    return entry


#: Storage-only weight-format aliases (two values per byte for 4-bit).
_WEIGHT_BYTES = {
    "w4a16": 0.5, "w4a16_int4": 0.5, "w4a8": 0.5, "int4": 0.5,
    "fp4": 0.5, "fp4_e2m1": 0.5, "mxfp4": 17.0 / 32.0,
    "mxfp8": 33.0 / 32.0, "w8a8": 1.0,
}


def weight_bytes_per_element(fmt: str) -> float:
    """Bytes per stored weight element for a declared weight format."""
    key = str(fmt or "").strip().lower()
    if key in _WEIGHT_BYTES:
        return _WEIGHT_BYTES[key]
    return dtype_bytes(key)


def op_setting(entry: Mapping[str, Any], op: str, key: str,
               default: Any = None) -> Any:
    """Per-op override from the data catalog, else the family default."""
    overrides = entry.get(f"op_{key}s") or {}
    if isinstance(overrides, Mapping) and op in overrides:
        return overrides[op]
    return entry.get(key, default)
