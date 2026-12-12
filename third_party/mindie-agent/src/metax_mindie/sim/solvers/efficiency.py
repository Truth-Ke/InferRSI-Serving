"""Roofline, MFU/MBU, link utilization and effort attribution.

[Role] Compute nominal peak-relative efficiency from declared physical work and
  a real duration.  Work is what the model declares; duration is the measured
  or predicted span supplied by the caller.
[Invariants] Measured, ideal and predicted values stay separate.  A missing
  peak or a zero-span denominator yields ``None``, never an invented ratio.
  Activity sums are not wall-clock step time.  Signed cancellation cannot hide
  absolute residuals.
[Timeouts & Locks] Pure arithmetic over finite records.
[Side-Effect Policy] Pure functions; the SLA-gain helper mutates only the rows
  it is explicitly given.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

from ..schema.case import Case, parse_case

MS_PER_S = 1000.0
_DTYPE_ALIASES = {
    "bfloat16": "bf16", "float16": "fp16", "float32": "fp32",
    "fp8_e4m3": "fp8", "fp8_e5m2": "fp8",
}


def _resolve_cube_peak(peaks: Mapping[str, Any], dtype: str,
                       default_dtype: str = "bf16") -> float:
    target = str(dtype or default_dtype or "bf16").strip().lower()
    table = peaks.get("compute_peaks", {})
    canonical = _DTYPE_ALIASES.get(target, target)
    if canonical in table:
        return float(table[canonical])
    if target in table:
        return float(table[target])
    return math.nan


def extract_hardware_peaks(case: Case | Mapping[str, Any], *, stage: int = 0,
                           replica: int = 0) -> dict[str, Any]:
    """Conservative stage-level Cube, Vector, HBM and Link peaks in SI units.

    Device rates are declared per second.  Link capacity is declared per
    millisecond and is converted to per second here.
    """
    parsed = parse_case(case)
    parallel = parsed.runtime.parallel
    width = max(1, parallel.tp * parallel.pcp)
    start = (replica * parallel.pp + stage) * width
    dies = tuple(parsed.machine.dies[start:start + width]) or (parsed.machine.die,)
    common = set(dict(dies[0].compute_peaks))
    for device in dies[1:]:
        common &= set(dict(device.compute_peaks))
    compute_peaks = {dtype: min(device.peak(dtype) for device in dies)
                     for dtype in sorted(common)}
    rates = [dict(device.rates) for device in dies]
    vector_peak = min(float(row.get("vector", 0.0)) for row in rates)
    hbm_peak = min(float(row.get("hbm", 0.0)) for row in rates)
    read_peak = min(float(row.get("read", row.get("hbm", 0.0)))
                    for row in rates)
    write_peak = min(float(row.get("write", row.get("hbm", 0.0)))
                     for row in rates)
    links = parsed.machine.links
    active_width = max(parallel.tp, parallel.ep if parallel.ep > 1 else 1)
    ranks_per_node = max(1, parsed.machine.ranks_per_node)

    def spans_nodes(link) -> bool:
        members = link.members
        if not members:
            return False
        return (min(members) // ranks_per_node
                != max(members) // ranks_per_node)

    # An inter-node declaration is the only evidence for an inter-node peak.
    # Intra-node capacity is never borrowed for a wider placement and a
    # missing inter-node link leaves the inter-node peak N/A.
    declared_inter = [link for link in links
                      if "inter" in link.channel or spans_nodes(link)]
    intra_links = [link for link in links
                   if "inter" not in link.channel and not spans_nodes(link)]
    intra_bw = max((
        link.capacity_bytes_per_ms * MS_PER_S * (
            max(1, min(active_width, len(link.members)) - 1)
            if link.semantics == "per_pair" else 1.0)
        for link in intra_links), default=None)
    inter_bw = min((link.capacity_bytes_per_ms * MS_PER_S
                    for link in declared_inter), default=None)
    if active_width <= ranks_per_node:
        link_peak = intra_bw
        link_peak_reason = (
            None if intra_bw is not None
            else "no_intra_node_link_declared")
    else:
        link_peak = inter_bw
        link_peak_reason = (
            None if inter_bw is not None
            else "no_inter_node_link_declared")
    return {
        "die": dies[0], "dies": dies, "compute_peaks": compute_peaks,
        "default_dtype": parsed.model.compute_dtype or "bf16",
        "vector_peak_ops_per_s": vector_peak,
        "hbm_peak_bytes_per_s": hbm_peak,
        "read_peak_bytes_per_s": read_peak,
        "write_peak_bytes_per_s": write_peak,
        "link_peak_bytes_per_s": link_peak,
        "link_peak_reason": link_peak_reason,
        "intra_package_link_bytes_per_s": intra_bw,
        "inter_package_link_bytes_per_s": inter_bw,
        "inter_package_link_reason": (
            None if inter_bw is not None
            else "no_inter_node_link_declared"),
        "dies_per_package": parsed.machine.dies_per_package,
    }


def roofline_metrics(work: Mapping[str, Any], *, duration_ms: float,
                     peaks: Mapping[str, Any],
                     occurrences: int = 1) -> dict[str, Any]:
    """Ideal resource times and nominal efficiency for one work record.

    ``work`` fields are ``flops``, ``vector_ops``, ``hbm_bytes`` and
    ``link_bytes`` per occurrence.  ``duration_ms`` is the real span for those
    occurrences.
    """
    if not math.isfinite(duration_ms) or duration_ms <= 0:
        raise ValueError("duration_ms_must_be_positive_finite")
    if isinstance(occurrences, bool) or not isinstance(occurrences, int) \
            or occurrences < 1:
        raise ValueError("occurrences_must_be_positive_integer")
    flops = float(work.get("flops", 0.0))
    vector_ops = float(work.get("vector_ops", 0.0))
    hbm_bytes = float(work.get("hbm_bytes", 0.0))
    link_bytes = float(work.get("link_bytes", 0.0))
    for name, value in (("flops", flops), ("vector_ops", vector_ops),
                        ("hbm_bytes", hbm_bytes), ("link_bytes", link_bytes)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"efficiency_work_invalid:{name}")

    def ideal_ms(amount, peak):
        if peak is None:
            return None
        if not math.isfinite(peak) or peak <= 0:
            return None
        return amount / peak * MS_PER_S

    dtype = str(work.get("dtype") or peaks.get("default_dtype") or "bf16")
    matrix_flops = work.get("matrix_flops")
    if isinstance(matrix_flops, Mapping) and matrix_flops:
        terms = []
        for matrix_dtype, amount in matrix_flops.items():
            value = float(amount)
            if value < 0 or not math.isfinite(value):
                raise ValueError("efficiency_matrix_flops_invalid")
            terms.append(ideal_ms(value, _resolve_cube_peak(
                peaks, str(matrix_dtype))))
        cube_ms = None if any(term is None for term in terms) else sum(terms)
    else:
        cube_ms = ideal_ms(flops, _resolve_cube_peak(peaks, dtype))
    vec_ms = ideal_ms(vector_ops, peaks.get("vector_peak_ops_per_s"))
    hbm_ms = ideal_ms(hbm_bytes, peaks.get("hbm_peak_bytes_per_s"))
    link_ms = ideal_ms(link_bytes, peaks.get("link_peak_bytes_per_s"))
    ideals = {"cube": cube_ms, "vector": vec_ms, "hbm": hbm_ms, "link": link_ms}
    available = {name: value for name, value in ideals.items()
                 if value is not None}
    dominant = max(available, key=available.get) if available else None
    roofline_ms = max(available.values()) if available else None
    total = duration_ms * occurrences
    result = {
        "flops": flops, "vector_ops": vector_ops, "hbm_bytes": hbm_bytes,
        "link_bytes": link_bytes, "occurrences": occurrences,
        "t_cube_ideal_ms": cube_ms, "t_vec_ideal_ms": vec_ms,
        "t_hbm_ideal_ms": hbm_ms, "t_link_ideal_ms": link_ms,
        "roofline_ideal_ms": roofline_ms, "dominant_bound": dominant,
        "duration_ms": duration_ms, "total_ms": total,
    }
    for field, ideal in (("cube_mfu", cube_ms), ("vec_mfu", vec_ms),
                         ("mbu", hbm_ms), ("link_util", link_ms)):
        result[field] = (None if ideal is None else
                         ideal * occurrences / total)
    result["roofline_efficiency"] = (
        None if roofline_ms is None else roofline_ms * occurrences / total)
    return result


def network_efficiency(rows: Sequence[Mapping[str, Any]], *,
                       duration_ms: float,
                       peaks: Mapping[str, Any]) -> dict[str, Any]:
    """Aggregate analyzed operator rows into whole-network nominal efficiency."""
    if not math.isfinite(duration_ms) or duration_ms <= 0:
        raise ValueError("duration_ms_must_be_positive_finite")
    analyzed = []
    totals = dict.fromkeys(
        ("flops", "vector_ops", "hbm_bytes", "link_bytes", "cube_ms",
         "vec_ms", "hbm_ms", "link_ms", "roofline_ms"), 0.0)
    complete = {"cube": True, "vector": True, "hbm": True, "link": True}
    operator_sum_ms = 0.0
    for row in rows:
        work = row.get("work") or row
        occurrences = int(row.get("occurrences", 1))
        duration = row.get("duration_ms")
        if duration is None:
            raise ValueError("efficiency_row_requires_duration_ms")
        metrics = roofline_metrics(work, duration_ms=float(duration),
                                   peaks=peaks, occurrences=occurrences)
        metrics.update({
            "family": row.get("family", ""), "recipe": row.get("recipe", ""),
            "role": row.get("role", ""), "op_id": row.get("op_id", ""),
        })
        analyzed.append(metrics)
        operator_sum_ms += metrics["total_ms"]
        for key, value in (
                ("flops", metrics["flops"]),
                ("vector_ops", metrics["vector_ops"]),
                ("hbm_bytes", metrics["hbm_bytes"]),
                ("link_bytes", metrics["link_bytes"])):
            totals[key] += value * occurrences
        for key, value, resource in (
                ("cube_ms", metrics["t_cube_ideal_ms"], "cube"),
                ("vec_ms", metrics["t_vec_ideal_ms"], "vector"),
                ("hbm_ms", metrics["t_hbm_ideal_ms"], "hbm"),
                ("link_ms", metrics["t_link_ideal_ms"], "link"),
                ("roofline_ms", metrics["roofline_ideal_ms"], None)):
            if value is None:
                if resource is not None:
                    complete[resource] = False
            else:
                totals[key] += value * occurrences
    safe = max(duration_ms, 1e-12)
    nominal = {
        "cube_mfu": (totals["cube_ms"] / safe if complete["cube"] else None),
        "vec_mfu": (totals["vec_ms"] / safe if complete["vector"] else None),
        "mbu": (totals["hbm_ms"] / safe if complete["hbm"] else None),
        "link_util": (totals["link_ms"] / safe if complete["link"] else None),
        "roofline_efficiency": (totals["roofline_ms"] / safe
                               if all(complete.values()) else None),
        "denominator": "graph_span_ms",
        "semantics": "nominal_peak_relative_work_over_span",
    }
    by_family = defaultdict(list)
    by_role = defaultdict(list)
    for row in analyzed:
        by_family[(row["family"], row["recipe"])].append(row)
        by_role[row["role"] or "unattributed"].append(row)

    def aggregate(items):
        span = sum(item["total_ms"] for item in items)
        denom = max(span, 1e-12)
        flags = {
            "cube": all(item["t_cube_ideal_ms"] is not None for item in items),
            "vector": all(item["t_vec_ideal_ms"] is not None for item in items),
            "hbm": all(item["t_hbm_ideal_ms"] is not None for item in items),
            "link": all(item["t_link_ideal_ms"] is not None for item in items),
        }

        def ratio(field, flag):
            if not flags[flag]:
                return None
            return sum(item[field] * item["occurrences"]
                       for item in items) / denom

        return {
            "occurrences": sum(item["occurrences"] for item in items),
            "duration_ms": span, "share_of_step": span / safe,
            "share_of_operator_sum": span / max(operator_sum_ms, 1e-12),
            "mbu": ratio("t_hbm_ideal_ms", "hbm"),
            "cube_mfu": ratio("t_cube_ideal_ms", "cube"),
            "vec_mfu": ratio("t_vec_ideal_ms", "vector"),
            "link_util": ratio("t_link_ideal_ms", "link"),
        }

    return {
        "schema": "metax-sim.efficiency/1",
        "duration_ms": duration_ms, "operator_sum_ms": operator_sum_ms,
        "total_flops": totals["flops"], "total_vector_ops": totals["vector_ops"],
        "total_hbm_bytes": totals["hbm_bytes"],
        "total_link_bytes": totals["link_bytes"],
        "total_cube_ideal_ms": totals["cube_ms"],
        "total_vec_ideal_ms": totals["vec_ms"],
        "total_hbm_ideal_ms": totals["hbm_ms"],
        "total_link_ideal_ms": totals["link_ms"],
        "total_roofline_ideal_ms": totals["roofline_ms"],
        "network_cube_mfu": nominal["cube_mfu"],
        "network_vec_mfu": nominal["vec_mfu"],
        "network_mbu": nominal["mbu"],
        "network_link_util": nominal["link_util"],
        "network_roofline_efficiency": nominal["roofline_efficiency"],
        "nominal": nominal,
        "breakdown_by_family": sorted(
            [{"family": family, "recipe": recipe, **aggregate(items)}
             for (family, recipe), items in by_family.items()],
            key=lambda row: -row["duration_ms"]),
        "breakdown_by_role": {
            role: aggregate(items) for role, items in sorted(by_role.items())},
        "operators": analyzed,
        "interpretation": (
            "Nominal peak-relative work over the supplied span; activity sums "
            "and isolated costs are not additive wall-clock decompositions."),
    }


def select_jointly_feasible_candidate(
    records: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    """Highest-B candidate that passed both SLA and capacity in its evaluation."""
    feasible = [record for record in records
                if record and bool(record.get("feasible"))]
    return max(feasible, key=lambda record: int(record["b"])) if feasible else None


def apply_sla_baseline_gains(results: Sequence[dict[str, Any]],
                             base_r: Mapping[str, Any]) -> None:
    """Populate baseline-relative throughput/concurrency gains in place."""
    base_tps = (base_r["tps_at_sla"] if base_r["tps_at_sla"] > 0
                else base_r["tps_at_b1"])
    base_feas_tps = (base_r["tps_feasible"] if base_r["tps_feasible"] > 0
                     else base_r["tps_at_b1"])
    base_b = max(1, base_r["b_sla"])
    for row in results:
        eff_tps = (row["tps_at_sla"] if base_r["tps_at_sla"] > 0
                   else row["tps_at_b1"])
        eff_feas = (row["tps_feasible"] if base_r["tps_feasible"] > 0
                    else row["tps_at_b1"])
        row["tps_gain_vs_baseline"] = ((eff_tps / base_tps)
                                       if base_tps > 0 else 1.0)
        row["tps_feasible_gain_vs_baseline"] = (
            (eff_feas / base_feas_tps) if base_feas_tps > 0 else 1.0)
        row["concurrency_gain_vs_baseline"] = (
            (row["b_sla"] / base_b) if base_r["b_sla"] > 0
            else ((base_r["step_ms_at_b1"] / row["step_ms_at_b1"])
                  if row["step_ms_at_b1"] > 0.0 else 0.0))


__all__ = [
    "apply_sla_baseline_gains", "extract_hardware_peaks",
    "network_efficiency", "roofline_metrics",
    "select_jointly_feasible_candidate",
]
