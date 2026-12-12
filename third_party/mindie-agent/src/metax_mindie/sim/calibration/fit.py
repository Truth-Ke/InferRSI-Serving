"""Calibrate a MACA SKU profile from measured operator statistics.

[Role] Derive the measured bandwidth envelope, per-group achieved bandwidth,
  launch floor and measured GEMM throughput floor from the SKU's declared
  per-op CSV, with train/heldout isolation and full provenance.
[Invariants] Only this SKU's rows feed its fit; a missing source is "not
  calibrated", never another SKU's numbers.  Heldout rows are scored but never
  enter the fitted values.  Percentiles, minimums and tolerances come from the
  profile document policy, not from this module.
[Timeouts & Locks] Bounded in-memory statistics over cached CSV rows.
[Side-Effect Policy] Pure; returns a new result mapping.
"""
from __future__ import annotations

from collections import defaultdict
import re
from typing import Any, Iterable, Mapping

from ..schema.common import ModelingError
from .store import CalibrationStore, Measurement, percentile

FIT_SCHEMA = "metax-sim.calibration-fit/1"


def _policy(document: Mapping[str, Any]) -> Mapping[str, Any]:
    return document.get("calibration_policy") or {}


def _quality(profile: Mapping[str, Any], document: Mapping[str, Any]
             ) -> Mapping[str, Any]:
    merged = dict(_policy(document).get("quality") or {})
    merged.update((profile.get("calibration") or {}).get("quality") or {})
    return merged


def _fit_policy(profile: Mapping[str, Any], document: Mapping[str, Any]
                ) -> Mapping[str, Any]:
    merged = dict(_policy(document).get("fit") or {})
    merged.update((profile.get("calibration") or {}).get("fit_policy") or {})
    return merged


def _catalog(document: Mapping[str, Any]) -> Mapping[str, Any]:
    return (document.get("catalog") or {})


def _required(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in mapping or mapping[key] is None:
        raise ModelingError(f"calibration_policy_missing:{context}.{key}")
    return mapping[key]


def _bw_ceiling_gbps(profile: Mapping[str, Any],
                     document: Mapping[str, Any]) -> float | None:
    declared = (profile.get("calibration") or {}).get("quality_bw_ceiling_gbps")
    if declared is not None:
        return float(declared)
    theoretical = (profile.get("hbm") or {}).get("theoretical_bw_gbps")
    if theoretical is not None:
        return float(theoretical)
    return None


def _usable(rows: list[Measurement], *, min_time_s: float,
            ceiling_gbps: float | None) -> list[Measurement]:
    usable = []
    ceiling_bps = None if ceiling_gbps is None else ceiling_gbps * 1e9
    for row in rows:
        if row.gpu_time_s < min_time_s:
            continue
        if row.global_mem_bw_bps is None or row.global_mem_bw_bps <= 0:
            continue
        if ceiling_bps is not None and row.global_mem_bw_bps > ceiling_bps:
            continue
        usable.append(row)
    return usable


def _bw_values(rows: list[Measurement], ops: set[str]) -> list[float]:
    return [float(row.global_mem_bw_bps) for row in rows
            if row.op_name in ops and row.global_mem_bw_bps is not None]


def _group_stats(rows: list[Measurement], group: str, ops: set[str],
                 envelope_bps: float | None, pct: float,
                 cap: float) -> dict[str, Any] | None:
    values = _bw_values(rows, ops)
    if not values:
        return None
    p95 = percentile(values, pct)
    efficiency = None
    if p95 is not None and envelope_bps:
        efficiency = min(p95 / envelope_bps, cap)
    return {
        "n": len(values),
        "p95_gbps": None if p95 is None else p95 / 1e9,
        "max_gbps": max(values) / 1e9,
        "achieved_bw_gbps": None if p95 is None else p95 / 1e9,
        "efficiency": efficiency,
        "percentile": pct,
    }


_GEMM_TUPLE = re.compile(
    r"^[\[(]?\s*(\d+)\s*(?:[,xX ]\s*)(\d+)\s*(?:[,xX ]\s*)(\d+)"
    r"\s*[\]\)]?$")


def parse_gemm_shape(shape: str) -> tuple[int, int, int] | None:
    """Parse the documented dense-GEMM shape forms, never a packed descriptor.

    Supported: ``M=<int> N=<int> K=<int>`` (any order, any surrounding text)
    and numeric tuples ``(M N K)``, ``[M, N, K]`` or ``(MxNxK)``.  Shapes with
    symbolic or packed fields (for example ``M1_K1024_N4096_G128_B4``) return
    ``None`` so a quantized descriptor is not misread as a dense GEMM.
    """
    text = str(shape or "").strip()
    m = re.search(r"\bM\s*[=: ]\s*(\d+)", text, re.I)
    n = re.search(r"\bN\s*[=: ]\s*(\d+)", text, re.I)
    k = re.search(r"\bK\s*[=: ]\s*(\d+)", text, re.I)
    if m and n and k:
        return int(m.group(1)), int(n.group(1)), int(k.group(1))
    match = _GEMM_TUPLE.fullmatch(text)
    if match:
        return int(match.group(1)), int(match.group(2)), int(match.group(3))
    return None


def _gemm_floor(rows: list[Measurement], ops: set[str], *,
                min_m: int, pct: float, group: str) -> dict[str, Any]:
    values: list[float] = []
    by_dtype: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.op_name not in ops:
            continue
        if not row.dtype or row.dtype == "unknown":
            # A compute floor is per precision; an unlabelled row cannot
            # calibrate a dtype rate.
            continue
        parsed = parse_gemm_shape(row.shape)
        if parsed is None:
            continue
        m_value, n_value, k_value = parsed
        if m_value < min_m:
            continue
        flops = 2.0 * m_value * n_value * k_value
        rate = flops / row.gpu_time_s / 1e12
        values.append(rate)
        by_dtype[row.dtype or "unknown"].append(rate)
    if not values:
        return {"status": "not_calibrated", "reason": "no_parseable_gemm_rows"}
    return {
        "status": "measured_floor",
        "measured_floor_tflops": percentile(values, pct),
        "max_tflops": max(values),
        "n": len(values),
        "min_m": min_m,
        "percentile": pct,
        "group": group,
        "by_dtype": {
            dtype: {
                "measured_floor_tflops": percentile(rates, pct),
                "max_tflops": max(rates),
                "n": len(rates),
            }
            for dtype, rates in sorted(by_dtype.items())
        },
        "shape_formats": ["M=<int> N=<int> K=<int>", "(M N K)",
                          "[M, N, K]", "(MxNxK)"],
        "method": "percentile_2MNK_over_measured_gpu_time",
        "note": ("a measured sustained lower bound over declared compute-floor "
                 "GEMM rows with M >= min_m; not a dense-precision peak and "
                 "not used as one"),
    }


def _holdout_validation(train_rows: list[Measurement],
                        heldout_rows: list[Measurement],
                        groups: Mapping[str, Any], pct: float,
                        min_samples: int
                        ) -> dict[str, Any]:
    if not heldout_rows:
        return {"status": "empty", "reason": "no_heldout_rows"}
    result: dict[str, Any] = {"status": "scored", "groups": {}}
    for name, entry in groups.items():
        train_values = _bw_values(train_rows, set(entry["ops"]))
        held_values = _bw_values(heldout_rows, set(entry["ops"]))
        if (not train_values or not held_values
                or len(held_values) < min_samples):
            result["groups"][name] = {
                "status": "insufficient_rows",
                "n_train": len(train_values),
                "n_heldout": len(held_values),
                "min_samples": min_samples,
            }
            continue
        train_p95 = percentile(train_values, pct)
        held_p95 = percentile(held_values, pct)
        rel = (None if not train_p95 else abs(held_p95 - train_p95) / train_p95)
        result["groups"][name] = {
            "status": "scored",
            "train_p95_gbps": train_p95 / 1e9,
            "heldout_p95_gbps": held_p95 / 1e9,
            "relative_delta": rel,
            "n_train": len(train_values),
            "n_heldout": len(held_values),
        }
    return result


def _holdout_verdict(holdout: Mapping[str, Any], tolerance: float,
                     verdict_groups: Iterable[str] | None = None) -> str:
    groups = holdout.get("groups") or {}
    selected = (({name: groups[name] for name in verdict_groups
                 if name in groups}) if verdict_groups else groups)
    deltas = [item.get("relative_delta") for item in selected.values()
              if item.get("relative_delta") is not None]
    if not deltas:
        return "unknown"
    return "within_tolerance" if max(deltas) <= tolerance else "drift"


def fit_profile(profile: Mapping[str, Any], store: CalibrationStore,
                document: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Fit one SKU profile; never consults another SKU."""
    document = document if document is not None else store.document
    sku = str(profile.get("sku") or "")
    if not sku:
        raise ModelingError("calibration_profile_sku_required")
    unavailable = store.unavailable_reason(sku)
    if unavailable is not None:
        return {
            "schema": FIT_SCHEMA, "sku": sku, "status": "not_calibrated",
            "reason": unavailable[0].value, "detail": unavailable[1],
            "groups": {}, "provenance": [],
        }
    records = store.records(sku)
    if not records:
        return {
            "schema": FIT_SCHEMA, "sku": sku, "status": "not_calibrated",
            "reason": "insufficient_evidence",
            "detail": store.error(sku) or "source has no usable rows",
            "groups": {}, "provenance": [],
        }
    quality = _quality(profile, document)
    policy = _fit_policy(profile, document)
    min_time_s = float(_required(quality, "min_gpu_time_s", "quality"))
    pct = float(_required(policy, "bandwidth_percentile", "fit"))
    launch_pct = float(_required(policy, "launch_percentile", "fit"))
    cap = float(_required(policy, "efficiency_cap", "fit"))
    tolerance = float(_required(
        policy, "holdout_tolerance_relative", "fit"))
    holdout_min = int(_required(policy, "holdout_min_samples", "fit"))
    verdict_groups = tuple(_required(
        policy, "holdout_verdict_groups", "fit"))
    envelope_groups = tuple(_required(policy, "envelope_groups", "fit"))
    floor_min_m = int(_required(policy, "compute_floor_min_m", "fit"))
    floor_pct = float(_required(policy, "compute_floor_percentile", "fit"))
    floor_group = str(policy.get("compute_floor_group", "gemm_quant"))
    floor_ops = policy.get("compute_floor_ops")
    ceiling_gbps = _bw_ceiling_gbps(profile, document)

    train_rows = [row for row in store.train_records(sku)]
    heldout_rows = [row for row in store.heldout_records(sku)]
    train_usable = _usable(train_rows, min_time_s=min_time_s,
                           ceiling_gbps=ceiling_gbps)
    held_usable = _usable(heldout_rows, min_time_s=min_time_s,
                          ceiling_gbps=ceiling_gbps)

    ceiling_bps = None if ceiling_gbps is None else ceiling_gbps * 1e9
    rejected_above_ceiling = (
        sum(1 for row in train_rows
            if ceiling_bps is not None and row.global_mem_bw_bps is not None
            and row.global_mem_bw_bps > ceiling_bps)
        if ceiling_bps is not None else 0)
    groups_catalog = (_catalog(document).get("groups") or {})
    envelope_values: list[float] = []
    for name in envelope_groups:
        entry = groups_catalog.get(name) or {}
        envelope_values.extend(_bw_values(train_usable, set(entry.get("ops") or ())))
    envelope_bps = percentile(envelope_values, pct) if envelope_values else None
    if envelope_bps is not None:
        # One group's ceiling is not the envelope.  Use the maximum group
        # percentile across the declared stream groups, matching the roofline
        # envelope semantics (a mix may not exceed the envelope).
        group_peaks = []
        for name in envelope_groups:
            entry = groups_catalog.get(name) or {}
            values = _bw_values(train_usable, set(entry.get("ops") or ()))
            value = percentile(values, pct) if values else None
            if value is not None:
                group_peaks.append(value)
        envelope_bps = max(group_peaks) if group_peaks else None

    groups: dict[str, Any] = {}
    for name, entry in groups_catalog.items():
        stats = _group_stats(train_usable, name, set(entry.get("ops") or ()),
                             envelope_bps, pct, cap)
        if stats is not None:
            stats["source"] = (records[0].source.to_dict()
                               if records[0].source else None)
            stats["partition"] = "train"
            stats["family"] = entry.get("family")
            groups[name] = stats

    train_times = [row.gpu_time_s for row in train_rows if row.gpu_time_s > 0]
    launch_floor = percentile(train_times, launch_pct) if train_times else None

    validation_groups = {
        name: {"ops": (groups_catalog.get(name) or {}).get("ops") or ()}
        for name in groups}
    validation = _holdout_validation(train_usable, held_usable,
                                     validation_groups, pct, holdout_min)
    source_record = records[0].source.to_dict() if records[0].source else None
    if floor_ops is not None:
        floor_ops_set = {str(op) for op in floor_ops}
        floor_group_label = str(policy.get("compute_floor_group") or "custom")
    else:
        floor_ops_set = set(
            (groups_catalog.get(floor_group) or {}).get("ops") or ())
        floor_group_label = floor_group
    compute_floor = _gemm_floor(
        train_usable, floor_ops_set, min_m=floor_min_m, pct=floor_pct,
        group=floor_group_label)
    # The same measured floor has different semantics by group.  A group the
    # policy declares dense may be promoted through an explicit per-SKU
    # ``compute.calibrated_peak_group``; a quantized inference group may not.
    dense_groups = {str(item) for item in
                    (policy.get("dense_compute_groups") or ())}
    if floor_group_label in dense_groups:
        compute_floor["note"] = (
            "a measured sustained dense-GEMM floor over declared "
            "compute-floor rows with M >= min_m; promoted as a calibrated "
            "dense peak only when compute.calibrated_peak_group selects this "
            "group")
    compute_floor["source"] = source_record
    fit = {
        "schema": FIT_SCHEMA,
        "sku": sku,
        "status": "ok" if groups else "not_calibrated",
        "source": source_record,
        "source_rows": len(records),
        "partition_counts": store.partition_counts(sku),
        "quality": {
            "min_gpu_time_s": min_time_s,
            "bw_ceiling_gbps": ceiling_gbps,
            "rows_above_ceiling_rejected": rejected_above_ceiling,
            "usable_rows": len(train_usable),
            "heldout_usable_rows": len(held_usable),
        },
        "hbm": {
            "measured_bw_gbps": (
                None if envelope_bps is None else envelope_bps / 1e9),
            "theoretical_bw_gbps": (
                (profile.get("hbm") or {}).get("theoretical_bw_gbps")),
            "calibration": (
                None if envelope_bps is None
                or not (profile.get("hbm") or {}).get("theoretical_bw_gbps")
                else (envelope_bps / 1e9) /
                float(profile["hbm"]["theoretical_bw_gbps"])),
            "method": (
                "max_over_declared_stream_groups_of_"
                f"p{pct:g}_measured_global_mem_bw"),
            "envelope_groups": list(envelope_groups),
            "label": str((profile.get("hbm") or {}).get(
                "measured_bw_label") or (
                    "capped_effective_envelope"
                    if ceiling_gbps is not None
                    else "measured_effective_envelope")),
            "ceiling_gbps": ceiling_gbps,
            "rows_above_ceiling_rejected": rejected_above_ceiling,
            "source": source_record,
        },
        "launch": {
            "floor_us": None if launch_floor is None else launch_floor * 1e6,
            "method": f"p{launch_pct:g}_of_measured_gpu_time",
            "n": len(train_times),
            "source": (records[0].source.to_dict()
                       if records[0].source else None),
        },
        "groups": groups,
        "compute": compute_floor,
        "holdout": {
            "status": "empty" if not held_usable else "scored",
            "tolerance_relative": tolerance,
            "min_samples": holdout_min,
            "verdict_groups": list(verdict_groups),
            "verdict": _holdout_verdict(validation, tolerance, verdict_groups),
            "groups": validation.get("groups", {}),
        },
    }
    if not groups:
        fit["status"] = "not_calibrated"
        fit["reason"] = "insufficient_evidence"
    return fit


def fit_document(document: Mapping[str, Any], store: CalibrationStore,
                 *, skus: Iterable[str] | None = None) -> dict[str, Any]:
    selected = list(skus) if skus else list((document.get("skus") or {}).keys())
    results = {}
    for sku in selected:
        profile = (document.get("skus") or {}).get(sku)
        if not isinstance(profile, Mapping):
            results[sku] = {
                "schema": FIT_SCHEMA, "sku": sku,
                "status": "not_calibrated", "reason": "unsupported_sku",
                "detail": f"sku_not_registered:{sku}", "groups": {},
                "provenance": [],
            }
            continue
        results[sku] = fit_profile(profile, store, document)
    return {
        "schema": "metax-sim.calibration-fit-report/1",
        "source_root": str(store.source_root),
        "skus": results,
    }
