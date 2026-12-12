"""Cross-run comparison of profile reports with per-metric comparability.

Source files (read-only port provenance):
  profiler/mindie_profiler/compare.py
  profiler/mindie_profiler/compare_metric.py
  profiler/mindie_profiler/compare_clock.py
  profiler/mindie_profiler/compare_evidence.py
  profiler/mindie_profiler/compare_diff_tables.py
  profiler/mindie_profiler/compare_acceptance.py
  profiler/mindie_profiler/compare_acceptance_helpers.py


Ported from ``mindie-agent-ref/profiler/mindie_profiler/compare.py`` plus the
cohesive submodules ``compare_metric.py``, ``compare_clock.py``,
``compare_evidence.py``, ``compare_diff_tables.py`` and the hardware-neutral
parts of ``compare_acceptance.py`` / ``compare_acceptance_helpers.py``.

Dropped as Ascend-specific: native operator ABI comparison
(``compare_acceptance_abi/contract/items/pairs``), C2 telemetry/thermal
acceptance (``thermal_guard``), and the run driver that re-analyzed msprof
captures.  What remains is pure in-memory evidence comparison.

[Role]
  Pure read-only A/B comparison of profile reports. Aligns
  ``window_accounting`` rows by ``(step, rank_id)`` across step, semantic-block,
  and hierarchy metrics without reading sources, contacting hosts, or
  re-running jobs.  Also exposes the matched-run binding check, operator
  sequence classification and median tables.

[Invariants]
  * Both inputs must declare ``schema``/``schema_version ==
    metax-profile-report/1``.
  * Duration distributions compare on homogeneous ranks even when
    ``clock_domain`` differs; ``clock_domain`` gates only cross-host timeline
    ordering, which requires sourced reference domains from ``by_rank``.
  * Partial windows re-aggregate strictly from common ``window_accounting``
    rows; declared p50s that disagree with aligned row medians mark
    ``not_comparable``.
  * Unmatched rows inside/outside the common boundary stay in
    ``unpaired_observations`` / ``excluded_observations``; missing values stay
    ``None`` and confidence intervals use only aligned ``(step, rank_id)``
    pairs.
  * Observed durations never select a comparison target and never enter a
    prediction.  Activity sums are not wall clock.
  * Layer alignment requires stable sequence shape plus ``layer_id + ordinal``
    identity (never display names or duration order).

[Timeouts & Locks]
  None: CPU-only in-memory comparison with zero locks, I/O, or sleeps.

[Side-Effect Policy]
  No filesystem, network, process, or global-state mutation; inputs stay
  read-only.
"""

from __future__ import annotations

import hashlib
import json
import math
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

from ..contracts import schema
from .accounting import DEFAULT_EVENT_BLOCKS

SUMMARY_SCHEMA = schema.PROFILE_REPORT
COMPARISON_SCHEMA = schema.PROFILE_COMPARISON

_ROW_METRICS = {
    "observed_event_span_ms_p50": "observed_event_span_ms",
    "device_busy_union_ms_p50": "device_busy_union_ms",
    "device_activity_sum_ms_p50": "device_activity_sum_ms",
    "exposed_comm_ms_p50": "exposed_comm_ms",
    "device_uncovered_ms_p50": "device_uncovered_ms",
    "total_cost_ms_p50": "total_cost_ms",
    # Deprecated aliases remain comparable for older reports.
    "wall_ms_p50": "wall_ms",
    "busy_union_ms_p50": "busy_union_ms",
    "kernel_sum_ms_p50": "kernel_sum_ms",
    "host_gap_ms_p50": "host_gap_ms",
}

_RATIO_METRICS = ("underfeed_bubble_ratio",)

# Deprecated aliases are compared only when at least one input actually carries
# them; otherwise every canonical report would be marked with a spurious
# "legacy field missing" limitation.
_LEGACY_ROW_METRICS = frozenset({
    "wall_ms_p50", "busy_union_ms_p50", "kernel_sum_ms_p50", "host_gap_ms_p50",
})

_BLOCK_ORDER_FALLBACK = (*DEFAULT_EVENT_BLOCKS, "Host_Gap")

_REQUIRED_SCENE = ("framework", "phase")

_OPTIONAL_SCENE = ("tp", "dp", "graph_mode")

_CLOCK_COVERAGE_FIELDS = (
    "mapped_event_count",
    "mapped_endpoint_count",
    "total_endpoint_count",
    "mapped_window_endpoint_count",
)

_P50_REL_TOL = 1e-6

_BINDING_FIELDS = ("runtime", "device", "model", "shape", "dtype")

_STRUCTURE_BASIS = "structure.operator_sequence"


# ---------------------------------------------------------------------------
# Metric comparison (compare_metric.py)
# ---------------------------------------------------------------------------
def _cdf(k: int, n: int) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(math.comb(n, i) for i in range(k + 1)) / (2**n)


def median_interval(values: list[float]) -> list[float] | None:
    if len(values) < 6:
        return None
    ordered = sorted(values)
    rank = 0
    for candidate in range(1, len(ordered) // 2 + 1):
        if _cdf(candidate - 1, len(ordered)) <= 0.025:
            rank = candidate
        else:
            break
    return [ordered[rank - 1], ordered[len(ordered) - rank]] if rank else None


def num(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return float(value)
    return None


def metric(
    unit: str,
    baseline: Any,
    candidate: Any,
    b_values: list[float] | None = None,
    c_values: list[float] | None = None,
) -> dict[str, Any]:
    """Compare one metric from two aligned measurements."""
    b_value, c_value = num(baseline), num(candidate)
    entry: dict[str, Any] = {
        "unit": unit,
        "status": "compared" if b_value is not None and c_value is not None else "not_comparable",
        "baseline_p50": b_value,
        "candidate_p50": c_value,
        "delta": None,
        "relative_delta_pct": None,
        "direction": None,
        "baseline_sample_count": len(b_values) if b_values else 0,
        "candidate_sample_count": len(c_values) if c_values else 0,
        "confidence_interval": None,
    }
    if unit == "ratio":
        entry["delta_pp"] = None
    if b_value is None or c_value is None:
        entry["reason"] = "baseline_or_candidate_value_missing"
        return entry
    delta = c_value - b_value
    entry["delta"] = delta
    entry["direction"] = "increase" if delta > 0 else "decrease" if delta < 0 else "unchanged"
    if unit == "ratio":
        entry["delta_pp"] = delta * 100.0
    if b_value != 0:
        entry["relative_delta_pct"] = delta / abs(b_value) * 100.0
    if b_values and c_values:
        b_interval, c_interval = median_interval(b_values), median_interval(c_values)
        if b_interval is not None and c_interval is not None:
            entry["confidence_interval"] = {
                "level": 0.95,
                "method": "distribution_free_median_order_statistics",
                "baseline": b_interval,
                "candidate": c_interval,
                "delta": None,
                "delta_reason": "per_sample_differences_are_not_paired_by_step",
            }
        else:
            entry["confidence_interval_reason"] = "fewer_than_6_per_sample_observations"
    else:
        entry["confidence_interval_reason"] = "per_sample_observations_unavailable"
    return entry


# ---------------------------------------------------------------------------
# Shared evidence helpers (compare_clock.py)
# ---------------------------------------------------------------------------
def _int(value: Any) -> int | None:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def _lim(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"code": code, "message": message, **{k: v for k, v in extra.items() if v is not None}}


def _dedupe(items: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for item in items:
        key = (item.get("code"), item.get("source"), item.get("field"), repr(item.get("details")))
        if key not in seen:
            seen.add(key)
            out.append(dict(item))
    return out


def _p50_provenance(declared: Any, values: list[float], *, basis: str) -> dict[str, Any]:
    """Retain both a declared p50 and the median of its own raw rows."""
    recomputed = round(float(median(values)), 6) if values else None
    declared_number = num(declared)
    declared_invalid = declared is not None and declared_number is None
    consistent: bool | None = None
    if declared_number is not None and recomputed is not None:
        allowed = max(
            _P50_REL_TOL,
            _P50_REL_TOL * max(abs(declared_number), abs(recomputed)),
        )
        consistent = abs(declared_number - recomputed) <= allowed
    return {
        "comparison_basis": basis,
        "declared_p50": declared_number,
        "declared_value": declared,
        "declared_numeric": declared_number is not None,
        "declared_invalid": declared_invalid,
        "recomputed_from_window_accounting": recomputed,
        "aligned_observation_count": len(values),
        "declared_used": basis == "declared_p50",
        "declared_consistent": consistent,
    }


def _declared_mismatch(provenance: Mapping[str, Any]) -> bool:
    return provenance.get("declared_used") is True and provenance.get("declared_consistent") is False


def _declared_invalid(provenance: Mapping[str, Any]) -> bool:
    return provenance.get("declared_used") is True and provenance.get("declared_invalid") is True


def _clear_derived(entry: dict[str, Any]) -> None:
    for name in ("delta", "delta_ms", "relative_delta_pct", "direction", "delta_pp"):
        if name in entry:
            entry[name] = None


def _clock_evidence(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Read sourced clock domains already retained in ``step_accounting.by_rank``."""
    accounting = summary.get("step_accounting")
    rows = accounting.get("by_rank") if isinstance(accounting, Mapping) else None
    domains: set[str] = set()
    references: set[str] = set()
    per_rank: list[dict[str, Any]] = []
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            row_domains = sorted(
                str(item) for item in row.get("clock_domains", ())
                if isinstance(item, str) and item
            ) if isinstance(row.get("clock_domains"), list) else []
            row_references = sorted(
                str(item) for item in row.get("clock_reference_domains", ())
                if isinstance(item, str) and item
            ) if isinstance(row.get("clock_reference_domains"), list) else []
            domains.update(row_domains)
            references.update(row_references)
            per_rank.append({
                "rank_id": row.get("rank_id"),
                "domains": row_domains,
                "reference_domains": row_references,
            })
    return {
        "available": bool(domains),
        "domains": sorted(domains),
        "reference_domains": sorted(references),
        "ranks": per_rank,
        "source": "step_accounting.by_rank clock_domains/clock_reference_domains",
    }


def _cross_rank_projection(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Pass through the cross-rank module's own union-span and attribution evidence."""
    accounting = summary.get("step_accounting")
    cross = accounting.get("cross_rank") if isinstance(accounting, Mapping) else None
    if not isinstance(cross, Mapping):
        return {"clock_union_span": None, "straggler_and_link_attribution": None}
    return {
        "clock_union_span": cross.get("clock_union_span"),
        "straggler_and_link_attribution": cross.get("straggler_and_link_attribution"),
    }


def _clock_coverage_evidence(
    rows: Mapping[tuple[int, str], Mapping[str, Any]],
    keys: Iterable[tuple[int, str]],
    label: str,
) -> dict[str, Any]:
    """Aggregate per-window endpoint coverage over fixed comparison keys."""
    records: list[dict[str, Any]] = []
    for key in keys:
        coverage = rows[key].get("clock_coverage")
        if not isinstance(coverage, Mapping):
            records.append({
                "step": key[0], "rank_id": key[1],
                "status": "clock_coverage_evidence_absent",
                "reason": "clock_coverage_evidence_absent",
                "event_count": 0,
                "comparable_event_count": 0,
                "mapped_event_count": None,
                "mapped_endpoint_count": None,
                "total_endpoint_count": None,
                "mapped_window_endpoint_count": None,
                "domains": [],
                "reference_domains": [],
                "gaps": [{
                    "code": "clock_coverage_evidence_absent",
                    "scope": "window",
                    "detail": "window_accounting row carries no clock_coverage object",
                }],
            })
            continue
        rows_cov = coverage.get("rows")
        sources = [item for item in rows_cov if isinstance(item, Mapping)] if isinstance(rows_cov, list) and rows_cov else [coverage]
        event_count = sum(_int(item.get("event_count")) or 0 for item in sources)
        comparable = sum(_int(item.get("comparable_event_count")) or 0 for item in sources)
        gaps: list[dict[str, Any]] = []
        domains: set[str] = set()
        refs: set[str] = set()
        known: dict[str, list[int | None]] = {field: [] for field in _CLOCK_COVERAGE_FIELDS}
        for index, item in enumerate(sources):
            for gap in (item.get("gaps") or ()):
                if isinstance(gap, Mapping):
                    gaps.append(dict(gap))
            raw_domains = item.get("domains")
            if isinstance(raw_domains, list):
                domains.update(str(domain) for domain in raw_domains if domain)
            raw_refs = item.get("reference_domains")
            if isinstance(raw_refs, list):
                refs.update(str(ref) for ref in raw_refs if ref)
            elif item.get("reference_domain"):
                refs.add(str(item["reference_domain"]))
            values = {field: _int(item.get(field)) for field in _CLOCK_COVERAGE_FIELDS}
            for field in _CLOCK_COVERAGE_FIELDS:
                known[field].append(values[field])
            missing = [field for field in _CLOCK_COVERAGE_FIELDS if values[field] is None]
            if missing:
                gaps.append({
                    "code": "clock_coverage_evidence_absent",
                    "scope": "row" if len(sources) > 1 else "window",
                    "row_index": index,
                    "missing_fields": missing,
                })
        complete = all(all(value is not None for value in known[field]) for field in _CLOCK_COVERAGE_FIELDS)
        if complete:
            mapped_events = sum(known["mapped_event_count"])  # type: ignore[arg-type]
            mapped_endpoints = sum(known["mapped_endpoint_count"])  # type: ignore[arg-type]
            total_endpoints = sum(known["total_endpoint_count"])  # type: ignore[arg-type]
            mapped_window = sum(known["mapped_window_endpoint_count"])  # type: ignore[arg-type]
        else:
            mapped_events = mapped_endpoints = total_endpoints = mapped_window = None
        status = str(coverage.get("status") or "")
        reason = coverage.get("reason")
        if not complete:
            status = "clock_coverage_evidence_absent"
            reason = "clock_coverage_evidence_absent"
        unique_gaps: list[dict[str, Any]] = []
        seen_gaps: set[str] = set()
        for gap in gaps:
            marker = json.dumps(gap, sort_keys=True, default=str)
            if marker not in seen_gaps:
                seen_gaps.add(marker)
                unique_gaps.append(gap)
        records.append({
            "step": key[0],
            "rank_id": key[1],
            "status": status,
            "reason": reason,
            "event_count": event_count,
            "comparable_event_count": comparable,
            "mapped_event_count": mapped_events,
            "mapped_endpoint_count": mapped_endpoints,
            "total_endpoint_count": total_endpoints,
            "mapped_window_endpoint_count": mapped_window,
            "domains": sorted(domains),
            "reference_domains": sorted(refs),
            "gaps": unique_gaps,
        })
    event_total = sum(item.get("event_count") or 0 for item in records)
    comparable_total = sum(item.get("comparable_event_count") or 0 for item in records)

    def _known_total(field: str) -> int | None:
        values = [item.get(field) for item in records]
        if any(value is None for value in values):
            return None
        return sum(int(value) for value in values)

    mapped_event_total = _known_total("mapped_event_count")
    mapped_endpoint_total = _known_total("mapped_endpoint_count")
    total_endpoint_total = _known_total("total_endpoint_count")
    mapped_window_total = _known_total("mapped_window_endpoint_count")
    all_refs = sorted({ref for item in records for ref in (item.get("reference_domains") or ())})
    all_domains = sorted({domain for item in records for domain in (item.get("domains") or ())})
    all_gaps = [gap for item in records for gap in (item.get("gaps") or ())]
    reason = ""
    if not records:
        reason = "no_aligned_window_rows"
    elif any(item.get("status") == "clock_coverage_evidence_absent" for item in records):
        reason = "clock_coverage_evidence_absent"
    elif event_total <= 0 or any((item.get("event_count") or 0) <= 0 for item in records):
        reason = "clock_coverage_no_events"
    elif (
        mapped_event_total is None
        or mapped_event_total != event_total
        or any(item.get("mapped_event_count") != (item.get("event_count") or 0) for item in records)
        or mapped_window_total != 2 * len(records)
        or (total_endpoint_total is not None and mapped_endpoint_total != total_endpoint_total)
    ):
        reason = "clock_coverage_incomplete"
    elif any(item.get("status") not in {"available"} for item in records):
        reason = "clock_coverage_incomplete"
    elif "unknown" in all_domains:
        reason = "clock_coverage_unknown_domain"
    elif len(all_refs) != 1:
        reason = "clock_reference_domain_missing_or_ambiguous"
    return {
        "label": label,
        "available": not reason,
        "reason": reason or None,
        "reference_domain": all_refs[0] if len(all_refs) == 1 and not reason else None,
        "event_count": event_total,
        "comparable_event_count": comparable_total,
        "mapped_event_count": mapped_event_total,
        "unmapped_event_count": (event_total - mapped_event_total if mapped_event_total is not None else None),
        "mapped_endpoint_count": mapped_endpoint_total,
        "total_endpoint_count": total_endpoint_total,
        "mapped_window_endpoint_count": mapped_window_total,
        "domains": all_domains,
        "reference_domains": all_refs,
        "gaps": all_gaps,
        "rows": records,
    }


def _canon(value: Any) -> str | None:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    except (TypeError, ValueError):
        return None


def _hash(value: Any) -> str | None:
    text = _canon(value)
    return hashlib.sha256(text.encode()).hexdigest() if text is not None else None


def _schema_bad(summary: Any, label: str) -> dict[str, Any] | None:
    if not isinstance(summary, Mapping):
        return _lim("summary_not_an_object", f"{label} summary is not an object", source=label)
    declared = summary.get("schema_version") or summary.get("schema")
    if declared != SUMMARY_SCHEMA:
        return _lim(
            "unsupported_schema_version",
            f"{label} schema is not {SUMMARY_SCHEMA}",
            source=label,
            field="schema",
            details={"expected": SUMMARY_SCHEMA, "actual": declared},
        )
    return None


def _scene(summary: Mapping[str, Any]) -> Mapping[str, Any]:
    value = summary.get("scene")
    return value if isinstance(value, Mapping) else {}


def _input_identity(summary: Mapping[str, Any]) -> Any:
    value = _scene(summary).get("input_signature")
    if value is None:
        return None
    if isinstance(value, str):
        return value if value.strip() and value.strip().lower() != "unknown" else None
    if isinstance(value, (Mapping, list, tuple, set)):
        return value if value else None
    return value


def _rank_scope(summary: Mapping[str, Any]) -> tuple[list[str] | None, dict[str, Any] | None]:
    accounting = summary.get("step_accounting")
    raw = accounting.get("rank_scope") if isinstance(accounting, Mapping) else None
    if not isinstance(raw, list) or not raw or any(not isinstance(item, str) or not item for item in raw):
        return None, _lim("rank_scope_unavailable", "step_accounting.rank_scope must be a non-empty string list")
    return sorted(set(raw)), None


def _steady_steps(summary: Mapping[str, Any]) -> tuple[list[int] | None, dict[str, Any] | None]:
    accounting = summary.get("step_accounting")
    raw = accounting.get("steady_steps") if isinstance(accounting, Mapping) else None
    if not isinstance(raw, list) or not raw or any(_int(item) is None for item in raw):
        return None, _lim("steady_steps_unavailable", "step_accounting.steady_steps must be a non-empty integer list")
    return sorted(set(_int(item) for item in raw)), None


def _window_rows(summary: Mapping[str, Any]) -> tuple[dict[tuple[int, str], Mapping[str, Any]] | None, list[dict[str, Any]]]:
    raw = summary.get("window_accounting")
    if not isinstance(raw, list):
        return None, [_lim("window_accounting_missing", "window_accounting must be a list")]
    rows: dict[tuple[int, str], Mapping[str, Any]] = {}
    limits: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            limits.append(_lim("window_row_invalid", "window_accounting contains a non-object row"))
            continue
        step = _int(item.get("step"))
        rank_id = item.get("rank_id")
        if step is None:
            continue
        if not isinstance(rank_id, str) or not rank_id:
            limits.append(_lim("window_row_rank_invalid", "window row has no rank_id"))
            continue
        key = (step, rank_id)
        if key in rows:
            limits.append(_lim("window_row_duplicate", f"duplicate window row {key!r}",
                               details={"step": step, "rank_id": rank_id}))
            continue
        rows[key] = item
    return rows, limits


def _block_declared(summary: Mapping[str, Any]) -> tuple[dict[str, Mapping[str, Any]], list[dict[str, Any]]]:
    raw = summary.get("semantic_block_breakdown")
    if not isinstance(raw, list):
        return {}, [_lim("semantic_block_breakdown_missing", "semantic_block_breakdown is not a list")]
    result: dict[str, Mapping[str, Any]] = {}
    limits: list[dict[str, Any]] = []
    for item in raw:
        name = item.get("block") if isinstance(item, Mapping) else None
        if not isinstance(name, str) or not name:
            limits.append(_lim("semantic_block_name_missing", "semantic block has no name"))
        elif name in result:
            limits.append(_lim("semantic_block_duplicate", f"{name} appears twice"))
        else:
            result[name] = item
    return result, limits


def _source_content(summary: Mapping[str, Any]) -> dict[str, Any] | None:
    identity = summary.get("source_identity")
    if not isinstance(identity, Mapping):
        return None
    content: dict[str, Any] = {}
    for key in ("db_files_sha256", "csv_files_sha256"):
        value = identity.get(key)
        if isinstance(value, Mapping) and value:
            content[key] = dict(value)
    sources = identity.get("sources")
    if isinstance(sources, list):
        hashes = {
            item["rank_id"]: item["sha256"]
            for item in sources
            if isinstance(item, Mapping)
            and isinstance(item.get("rank_id"), str)
            and isinstance(item.get("sha256"), str)
        }
        if hashes:
            content["sources_sha256"] = hashes
    fingerprints = identity.get("source_fingerprints")
    if isinstance(fingerprints, Mapping) and fingerprints:
        content["source_fingerprints"] = dict(fingerprints)
    return content or None


def _structure_parts(summary: Mapping[str, Any]) -> tuple[Any, list[Mapping[str, Any]] | None]:
    container = summary.get("structure")
    if not isinstance(container, Mapping):
        return None, None
    shape = container.get("event_sequence_shape")
    raw_layers = container.get("layers")
    layers = [item for item in raw_layers if isinstance(item, Mapping)] if isinstance(raw_layers, list) else None
    return shape, layers


def _layer_identity(layer: Mapping[str, Any]) -> tuple[str | None, int | None, str | None]:
    layer_id = layer.get("layer_id")
    ordinal = _int(layer.get("ordinal"))
    name = layer.get("name") if isinstance(layer.get("name"), str) else None
    return (layer_id if isinstance(layer_id, str) and layer_id else None, ordinal, name)


def _layer_ids(layers: list[Mapping[str, Any]]) -> tuple[list[tuple[str, int]] | None, list[str]]:
    ids: list[tuple[str, int]] = []
    names: list[str] = []
    for layer in layers:
        layer_id, ordinal, name = _layer_identity(layer)
        if layer_id is None or ordinal is None:
            names.append(name or "<unnamed>")
            continue
        ids.append((layer_id, ordinal))
        names.append(name or layer_id)
    if len(ids) != len(layers):
        return None, names
    return ids, names


def _structural_reuse(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    b_shape, b_layers = _structure_parts(baseline)
    c_shape, c_layers = _structure_parts(candidate)
    result: dict[str, Any] = {
        "status": "not_available",
        "allowed": False,
        "reason_codes": [],
        "baseline_source_content": _source_content(baseline),
        "candidate_source_content": _source_content(candidate),
        "event_sequence_shape": {
            "baseline_sha256": _hash(b_shape) if b_shape is not None else None,
            "candidate_sha256": _hash(c_shape) if c_shape is not None else None,
        },
    }
    b_ids = _layer_ids(b_layers)[0] if b_layers is not None else None
    c_ids = _layer_ids(c_layers)[0] if c_layers is not None else None
    if b_shape is None and c_shape is None and b_ids is None and c_ids is None:
        result["reason_codes"] = ["structure_evidence_unavailable"]
        return result
    reasons: list[str] = []
    if b_shape is None or c_shape is None:
        reasons.append("event_sequence_shape_unavailable")
    elif _hash(b_shape) != _hash(c_shape):
        reasons.append("event_sequence_shape_mismatch")
    if b_ids is None or c_ids is None or not b_ids or not c_ids:
        reasons.append("layer_identity_unavailable")
    elif sorted(b_ids) != sorted(c_ids):
        reasons.append("layer_identity_mismatch")
    result["reason_codes"] = reasons
    result["status"] = "rejected" if reasons else "verified"
    result["allowed"] = not reasons
    return result


_COMPARISON_FIELD_ALIASES = {
    "wall_ms": "comparison_observed_event_span_ms",
    "busy_union_ms": "comparison_device_busy_union_ms",
    "kernel_sum_ms": "comparison_device_activity_sum_ms",
    "host_gap_ms": "comparison_device_uncovered_ms",
}


def _comparison_field(field: str) -> str:
    return _COMPARISON_FIELD_ALIASES.get(field, f"comparison_{field}")


def _row_comparison_value(row: Mapping[str, Any], field: str) -> float | None:
    projected = _comparison_field(field)
    if row.get("comparison_complete") is True and projected in row:
        return num(row.get(projected))
    return None


def _row_value(row: Mapping[str, Any], field: str) -> float | None:
    projected = _row_comparison_value(row, field)
    return projected if projected is not None else num(row.get(field))


def _row_map(row: Mapping[str, Any], field: str) -> Mapping[str, Any] | None:
    projected = _comparison_field(field)
    if row.get("comparison_complete") is True and isinstance(row.get(projected), Mapping):
        return row.get(projected)
    value = row.get(field)
    return value if isinstance(value, Mapping) else None


def _column_values(
    rows: Mapping[tuple[int, str], Mapping[str, Any]],
    keys: Iterable[tuple[int, str]],
    field: str,
) -> tuple[list[float], list[tuple[int, str]]]:
    values: list[float] = []
    missing: list[tuple[int, str]] = []
    for key in keys:
        value = _row_value(rows[key], field)
        if value is None:
            missing.append(key)
        else:
            values.append(value)
    return values, missing


def _row_field_present(
    rows: Mapping[tuple[int, str], Mapping[str, Any]], field: str
) -> bool:
    projected = _comparison_field(field)
    return any(field in row or projected in row for row in rows.values())


def _ordered_block_names(names: Iterable[str]) -> tuple[str, ...]:
    """Deterministic order: inherited vocabulary first, then declared extras."""
    declared = {str(name) for name in names if name and name != "Host_Gap"}
    ordered = [name for name in DEFAULT_EVENT_BLOCKS if name in declared]
    for name in sorted(declared):
        if name not in ordered:
            ordered.append(name)
    return tuple(ordered)


def _row_block_names(row: Mapping[str, Any]) -> list[str]:
    block_map = _row_map(row, "block_union_ms")
    if not isinstance(block_map, Mapping):
        return []
    return [str(name) for name in block_map if name != "Host_Gap"]


def _declared_block_names(summary: Mapping[str, Any]) -> list[str]:
    """Block names declared by a report's breakdown or window rows."""
    names: list[str] = []
    breakdown = summary.get("semantic_block_breakdown")
    if isinstance(breakdown, list):
        for item in breakdown:
            name = item.get("block") if isinstance(item, Mapping) else None
            if isinstance(name, str) and name and name != "Host_Gap":
                names.append(name)
    rows = summary.get("window_accounting")
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, Mapping):
                names.extend(_row_block_names(row))
    return names


def _block_row_evidence(
    row: Mapping[str, Any], blocks: Sequence[str] | None = None
) -> dict[str, Any]:
    """One row's complete attributed-block union and share evidence.

    Every declared block must be present and numeric.  An explicit zero is a
    value; a missing or non-numeric component is a named gap and never becomes
    zero.  The denominator is the sum of all attributed block unions.
    """
    block_map = _row_map(row, "block_union_ms")
    declared = (
        [str(name) for name in blocks]
        if blocks is not None
        else _row_block_names(row) or list(DEFAULT_EVENT_BLOCKS)
    )
    values: dict[str, float] = {}
    missing: list[str] = []
    invalid: list[str] = []
    for block in declared:
        if block == "Host_Gap":
            continue
        if not isinstance(block_map, Mapping) or block not in block_map:
            missing.append(block)
            continue
        value = num(block_map.get(block))
        if value is None:
            invalid.append(block)
        else:
            values[block] = value
    complete = not missing and not invalid
    denominator = sum(values.values()) if complete else None
    shares = (
        {block: (value / denominator * 100.0 if denominator not in (None, 0) else None)
         for block, value in values.items()}
        if complete else {}
    )
    recorded_map = _row_map(row, "block_share_pct")
    recorded: dict[str, float | None] = {}
    if isinstance(recorded_map, Mapping):
        for block in declared:
            if block != "Host_Gap":
                recorded[block] = num(recorded_map.get(block))
    return {
        "complete": complete,
        "missing_blocks": missing,
        "invalid_blocks": invalid,
        "denominator": denominator,
        "shares": shares,
        "recorded_shares": recorded,
        "values": values,
        "blocks": list(declared),
    }


# ---------------------------------------------------------------------------
# Evidence projection (compare_evidence.py)
# ---------------------------------------------------------------------------
def _block_share_evidence(
    rows: Mapping[tuple[int, str], Mapping[str, Any]],
    keys: Iterable[tuple[int, str]],
) -> dict[str, Any]:
    key_list = list(keys)
    declared: list[str] = []
    for key in key_list:
        declared.extend(_row_block_names(rows[key]))
    blocks = _ordered_block_names(declared) or DEFAULT_EVENT_BLOCKS
    records: list[dict[str, Any]] = []
    denominators: list[float] = []
    shares: dict[str, list[float]] = {block: [] for block in blocks}
    recorded: dict[str, list[float]] = {block: [] for block in blocks}
    missing: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    for key in key_list:
        evidence = _block_row_evidence(rows[key], blocks)
        records.append({"step": key[0], "rank_id": key[1], **evidence})
        if not evidence["complete"]:
            if evidence["missing_blocks"]:
                missing.append({"step": key[0], "rank_id": key[1], "blocks": list(evidence["missing_blocks"])})
            if evidence["invalid_blocks"]:
                invalid.append({"step": key[0], "rank_id": key[1], "blocks": list(evidence["invalid_blocks"])})
            continue
        if evidence["denominator"] is not None:
            denominators.append(evidence["denominator"])
        for block in blocks:
            value = evidence["shares"].get(block)
            if value is not None:
                shares[block].append(value)
            observed = evidence["recorded_shares"].get(block)
            if observed is not None:
                recorded[block].append(observed)
                recomputed = evidence["shares"].get(block)
                if recomputed is not None:
                    allowed = max(_P50_REL_TOL, _P50_REL_TOL * max(abs(observed), abs(recomputed)))
                    if abs(observed - recomputed) > allowed:
                        conflicts.append({
                            "step": key[0], "rank_id": key[1], "block": block,
                            "recorded": observed, "recomputed": recomputed,
                        })
    return {
        "complete": not missing and not invalid,
        "records": records,
        "denominators": denominators,
        "shares": shares,
        "recorded_shares": recorded,
        "missing": missing,
        "invalid": invalid,
        "row_conflicts": conflicts,
        "blocks": list(blocks),
    }


def _block_values(
    rows: Mapping[tuple[int, str], Mapping[str, Any]],
    keys: Iterable[tuple[int, str]],
    block: str,
    field: str,
) -> tuple[list[float], list[tuple[int, str]]]:
    values: list[float] = []
    missing: list[tuple[int, str]] = []
    for key in keys:
        mapping = _row_map(rows[key], field)
        value = num(mapping.get(block)) if isinstance(mapping, Mapping) else None
        if value is None:
            missing.append(key)
        else:
            values.append(value)
    return values, missing


def _local_step_accounting(summary: Mapping[str, Any]) -> dict[str, Any] | None:
    accounting = summary.get("step_accounting")
    if not isinstance(accounting, Mapping):
        return None
    keys = (
        "steady_steps", "observed_steps", "rank_scope", "observed_event_span_ms_p50",
        "device_busy_union_ms_p50", "device_activity_sum_ms_p50", "exposed_comm_ms_p50",
        "device_uncovered_ms_p50", "total_cost_ms_p50", "underfeed_bubble_ratio",
        "coverage_ratio_p50",
    )
    return {"status": "local_only", **{key: accounting.get(key) for key in keys}}


def _local_semantic_blocks(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = summary.get("semantic_block_breakdown")
    if not isinstance(raw, list):
        return []
    keys = (
        "block", "busy_union_ms_p50", "share_of_busy_pct", "share_denominator",
        "share_denominator_ms_p50", "event_count", "mapping_rule", "basis",
    )
    return [{key: row.get(key) for key in keys} for row in raw if isinstance(row, Mapping)]


def _observation_draft(
    b_rows: Mapping[tuple[int, str], Mapping[str, Any]] | None,
    c_rows: Mapping[tuple[int, str], Mapping[str, Any]] | None,
    common_steps: Iterable[int],
    common_ranks: Iterable[str],
    missing: Iterable[tuple[int, str]],
    hard_reasons: Sequence[str],
) -> list[dict[str, Any]]:
    """Mark every readable row before any comparison qualification return."""
    step_set, rank_set = set(common_steps), set(common_ranks)
    expected = {(step, rank) for step in step_set for rank in rank_set}
    missing_set = set(missing)
    records: list[dict[str, Any]] = []
    for side, rows, peer in (("baseline", b_rows, c_rows), ("candidate", c_rows, b_rows)):
        if not isinstance(rows, Mapping):
            continue
        for (step, rank), row in sorted(rows.items()):
            key = (step, rank)
            if step not in step_set:
                status, reason = "outside_scope", "step_outside_common_boundary"
            elif rank not in rank_set:
                status, reason = "outside_scope", "rank_outside_common_scope"
            elif key in expected:
                if not isinstance(peer, Mapping):
                    status, reason = "one_sided", "peer_window_accounting_unavailable"
                elif key not in peer:
                    status, reason = "one_sided", "missing_in_peer"
                elif hard_reasons:
                    status, reason = "excluded", hard_reasons[0]
                elif key in missing_set:
                    status, reason = "one_sided", "missing_in_peer"
                else:
                    status, reason = "paired", None
            else:
                status, reason = "outside_scope", "outside_common_step_rank_boundary"
            records.append({
                "side": side,
                "step": step,
                "rank_id": rank,
                "status": status,
                "reason": reason,
                "source": row.get("source"),
                "row": dict(row),
            })
    return records


def _excluded_observations(
    b_rows: Mapping[tuple[int, str], Mapping[str, Any]],
    c_rows: Mapping[tuple[int, str], Mapping[str, Any]],
    common_steps: Iterable[int],
    common_ranks: Iterable[str],
) -> list[dict[str, Any]]:
    step_set, rank_set = set(common_steps), set(common_ranks)
    records: list[dict[str, Any]] = []
    for side, rows in (("baseline", b_rows), ("candidate", c_rows)):
        for (step, rank), row in sorted(rows.items()):
            if step in step_set and rank in rank_set:
                continue
            if step not in step_set:
                reason = "step_outside_common_boundary"
            elif rank not in rank_set:
                reason = "rank_outside_common_scope"
            else:
                reason = "outside_common_step_rank_boundary"
            records.append({
                "side": side,
                "step": step,
                "rank_id": rank,
                "reason": reason,
                "source": row.get("source"),
                "row": dict(row),
            })
    return records


def _semantic_blocks_payload(block_results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "status": "comparable" if block_results and all(
            entry["status"] == "compared" and entry.get("share_integrity") != "failed"
            for entry in block_results
        ) else "comparable_with_limitations" if block_results else "not_comparable",
        "blocks": block_results,
    }


def _not_comparable(
    matching: Mapping[str, Any],
    applicability: Mapping[str, Any],
    reasons: list[dict[str, Any]],
    limitations: list[dict[str, Any]],
    reuse: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema": COMPARISON_SCHEMA,
        "status": "not_comparable",
        "comparable": False,
        "partial": False,
        "reasons": reasons,
        "limitations": _dedupe([*limitations, *reasons]),
        "matching": dict(matching),
        "applicability": dict(applicability),
        "structural_reuse": dict(reuse) if reuse is not None else None,
        "step_accounting": None,
        "semantic_blocks": None,
        "hierarchy": None,
        "unpaired_observations": [],
        "excluded_observations": [],
        "observation_rows": [],
        "local_step_accounting": None,
        "local_semantic_blocks": None,
    }


def _hierarchy(baseline: Mapping[str, Any], candidate: Mapping[str, Any], reuse: Mapping[str, Any]) -> dict[str, Any]:
    if not reuse.get("allowed"):
        status = "not_available" if reuse.get("status") == "not_available" else "not_comparable"
        return {
            "status": status,
            "layers": [],
            "baseline_source_content": reuse.get("baseline_source_content"),
            "candidate_source_content": reuse.get("candidate_source_content"),
            "limitations": [_lim(
                "structure_evidence_unavailable" if status == "not_available" else "structure_reuse_not_established",
                "no layer conclusion is possible without verified event-shape and layer identity evidence",
                details={"reason_codes": list(reuse.get("reason_codes", []))},
            )],
        }
    _, b_layers = _structure_parts(baseline)
    _, c_layers = _structure_parts(candidate)
    assert b_layers is not None and c_layers is not None
    b_map = {(layer_id, ordinal): layer for layer in b_layers
             for layer_id, ordinal, _ in [_layer_identity(layer)] if layer_id is not None and ordinal is not None}
    c_map = {(layer_id, ordinal): layer for layer in c_layers
             for layer_id, ordinal, _ in [_layer_identity(layer)] if layer_id is not None and ordinal is not None}
    results: list[dict[str, Any]] = []
    limits: list[dict[str, Any]] = []
    for key in sorted(b_map):
        b_layer, c_layer = b_map[key], c_map.get(key)
        name = _layer_identity(b_layer)[2] or key[0]
        if c_layer is None:
            limits.append(_lim("layer_missing_in_candidate", f"layer {key!r} has no counterpart",
                               details={"layer_id": key[0], "ordinal": key[1]}))
            results.append({"layer": name, "layer_id": key[0], "ordinal": key[1],
                            "status": "not_comparable", "reason": "layer_missing_in_candidate"})
            continue
        b_metrics = b_layer.get("metrics") if isinstance(b_layer.get("metrics"), Mapping) else b_layer
        c_metrics = c_layer.get("metrics") if isinstance(c_layer.get("metrics"), Mapping) else c_layer
        metric_results = {
            name_: metric("ms", b_metrics.get(name_), c_metrics.get(name_))
            for name_ in ("busy_union_ms_p50", "observed_event_span_ms_p50", "device_uncovered_ms_p50")
        }
        compared = all(item["status"] == "compared" for item in metric_results.values())
        results.append({
            "layer": name,
            "layer_id": key[0],
            "ordinal": key[1],
            "status": "compared" if compared else "not_comparable",
            "match_basis": "event_sequence_shape+layer_id+ordinal",
            "metrics": metric_results,
        })
        if not compared:
            limits.append(_lim("layer_metric_missing", f"layer {key!r} has a missing metric"))
    return {
        "status": "comparable" if results and all(item["status"] == "compared" for item in results)
        and not limits else "comparable_with_limitations" if any(
            item["status"] == "compared" for item in results
        ) else "not_comparable",
        "layers": results,
        "baseline_source_content": reuse.get("baseline_source_content"),
        "candidate_source_content": reuse.get("candidate_source_content"),
        "limitations": limits,
    }


# ---------------------------------------------------------------------------
# Matched-run binding / sequence / median tables (compare_acceptance_helpers.py)
# ---------------------------------------------------------------------------
def _binding_present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip()) and value.strip().lower() not in {"unknown", "none", "null"}
    if isinstance(value, (Mapping, list, tuple, set)):
        return bool(value)
    return True


def compare_run_binding(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    required: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare explicit runtime/device/model/shape/dtype facts."""
    b_scene, c_scene = _scene(baseline), _scene(candidate)
    entry: dict[str, Any] = {"required": required, "fields": {}, "status": "match"}
    hard: list[dict[str, Any]] = []
    limits: list[dict[str, Any]] = []
    for field in _BINDING_FIELDS:
        b_value, c_value = b_scene.get(field), c_scene.get(field)
        field_entry = {
            "baseline_sha256": _hash(b_value) if b_value is not None else None,
            "candidate_sha256": _hash(c_value) if c_value is not None else None,
            "status": "match",
        }
        if not _binding_present(b_value) or not _binding_present(c_value):
            field_entry["status"] = "unavailable"
            message = f"scene.{field} is missing from at least one report"
            if required:
                hard.append(_lim("run_binding_field_unavailable", message, field=f"scene.{field}"))
            else:
                limits.append(_lim("run_binding_field_unavailable", message, field=f"scene.{field}"))
        elif field_entry["baseline_sha256"] is None or field_entry["candidate_sha256"] is None:
            hard.append(_lim("run_binding_field_unhashable", f"scene.{field} cannot be canonicalized",
                             field=f"scene.{field}"))
        elif field_entry["baseline_sha256"] != field_entry["candidate_sha256"]:
            field_entry["status"] = "mismatch"
            hard.append(_lim("run_binding_field_mismatch", f"scene.{field} differs", field=f"scene.{field}"))
        entry["fields"][field] = field_entry
    if any(item["status"] != "match" for item in entry["fields"].values()):
        entry["status"] = "incomplete" if not hard else "not_comparable"
    return entry, hard, limits


def _structure_container(summary: Mapping[str, Any]) -> Mapping[str, Any] | None:
    value = summary.get("structure")
    return value if isinstance(value, Mapping) else None


def _explicit_sequence(summary: Mapping[str, Any]) -> list[str] | None:
    container = _structure_container(summary)
    raw = container.get("operator_sequence") if container else None
    if not isinstance(raw, list) or not raw:
        return None
    if not all(isinstance(item, str) and item for item in raw):
        return None
    return list(raw)


def _metric_row(name: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "unit": entry.get("unit"),
        "status": entry.get("status"),
        "baseline_p50": entry.get("baseline_p50"),
        "candidate_p50": entry.get("candidate_p50"),
        "delta": entry.get("delta"),
        "delta_pp": entry.get("delta_pp"),
        "relative_delta_pct": entry.get("relative_delta_pct"),
        "confidence_interval": entry.get("confidence_interval"),
    }


def build_median_tables(
    metrics: Mapping[str, Any],
    blocks: Sequence[Mapping[str, Any]],
    hierarchy: Mapping[str, Any],
) -> dict[str, Any]:
    """Build Layer / semantic-block / bubble median tables."""
    semantic = [
        {
            "block": entry.get("block"),
            "status": entry.get("status"),
            "baseline_busy_union_ms_p50": entry.get("baseline_busy_union_ms_p50"),
            "candidate_busy_union_ms_p50": entry.get("candidate_busy_union_ms_p50"),
            "delta_ms": entry.get("delta_ms"),
            "relative_delta_pct": entry.get("relative_delta_pct"),
            "baseline_share_of_busy_pct": entry.get("baseline_share_of_busy_pct"),
            "candidate_share_of_busy_pct": entry.get("candidate_share_of_busy_pct"),
            "share_delta_pp": entry.get("share_delta_pp"),
        }
        for entry in blocks
    ]
    bubble_names = (
        "host_gap_ms_p50", "underfeed_bubble_ratio", "exposed_comm_ms_p50",
    )
    bubble = [_metric_row(name, metrics[name]) for name in bubble_names if name in metrics]
    layers = [
        {
            "layer": layer.get("layer"),
            "layer_id": layer.get("layer_id"),
            "ordinal": layer.get("ordinal"),
            "status": layer.get("status"),
            "match_basis": layer.get("match_basis"),
            "metrics": {
                name: _metric_row(name, entry)
                for name, entry in (layer.get("metrics") or {}).items()
            },
        }
        for layer in hierarchy.get("layers", [])
    ]
    return {"layers": layers, "semantic_blocks": semantic, "bubble": bubble}


def _edit_distance(left: Sequence[str], right: Sequence[str]) -> int:
    previous = list(range(len(right) + 1))
    for i, left_item in enumerate(left, start=1):
        current = [i]
        for j, right_item in enumerate(right, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (0 if left_item == right_item else 1),
            ))
        previous = current
    return previous[-1]


def classify_operator_sequence(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    small_fraction: float = 0.10,
    medium_fraction: float = 0.35,
) -> dict[str, Any]:
    """Classify operator-sequence change as identical/small/medium/large.

    ``small_fraction``/``medium_fraction`` are caller-configurable; they are
    not vendor calibration constants.
    """
    b_sequence, c_sequence = _explicit_sequence(baseline), _explicit_sequence(candidate)
    if b_sequence is None or c_sequence is None:
        return {
            "status": "not_available",
            "basis": None,
            "classification": "unknown",
            "reuse_recommendation": "not_available",
            "limitations": [_lim(
                "operator_sequence_unavailable",
                "both reports need an actual event-order structure.operator_sequence; "
                "ranked hotspots are not execution structure",
            )],
        }
    longest = max(len(b_sequence), len(c_sequence))
    if b_sequence == c_sequence:
        distance = 0
        prefix, suffix = len(b_sequence), 0
        b_middle_len = c_middle_len = 0
    else:
        prefix = 0
        while prefix < min(len(b_sequence), len(c_sequence)) and b_sequence[prefix] == c_sequence[prefix]:
            prefix += 1
        suffix = 0
        while (
            suffix < min(len(b_sequence), len(c_sequence)) - prefix
            and b_sequence[-1 - suffix] == c_sequence[-1 - suffix]
        ):
            suffix += 1
        b_middle = b_sequence[prefix:len(b_sequence) - suffix]
        c_middle = c_sequence[prefix:len(c_sequence) - suffix]
        b_middle_len, c_middle_len = len(b_middle), len(c_middle)
        distance = _edit_distance(b_middle, c_middle)
    similarity = 1.0 - distance / longest if longest else 1.0
    if b_sequence == c_sequence:
        classification = "identical"
        recommendation = "full_structure_reuse"
    elif distance <= max(1, int(small_fraction * longest)):
        classification = "small"
        recommendation = "layer_identity_reuse_with_event_shape"
    elif distance <= max(2, int(medium_fraction * longest)):
        classification = "medium"
        recommendation = "block_level_only"
    else:
        classification = "large"
        recommendation = "none"
    return {
        "status": "classified",
        "basis": _STRUCTURE_BASIS,
        "classification": classification,
        "reuse_recommendation": recommendation,
        "baseline_count": len(b_sequence),
        "candidate_count": len(c_sequence),
        "edit_distance": distance,
        "similarity": round(similarity, 6),
        "common_prefix": prefix,
        "common_suffix": suffix,
        "middle_length_baseline": b_middle_len,
        "middle_length_candidate": c_middle_len,
        "baseline_sha256": _hash(b_sequence),
        "candidate_sha256": _hash(c_sequence),
        "limitations": [],
    }


# ---------------------------------------------------------------------------
# Comparable diff assembly (compare_diff_tables.py)
# ---------------------------------------------------------------------------
def _assemble_comparable_diff(
    *,
    aligned,
    applicability,
    b_rows,
    baseline,
    c_rows,
    candidate,
    clock_entry,
    exact,
    excluded_observations,
    hard,
    limits,
    matching,
    observation_rows,
    step_entry,
    unpaired_observations,
) -> dict[str, Any]:
    accounting_b = baseline["step_accounting"]
    accounting_c = candidate["step_accounting"]
    assert isinstance(accounting_b, Mapping) and isinstance(accounting_c, Mapping)
    metrics: dict[str, Any] = {}
    partial = not exact
    report_integrity = "consistent" if exact else "not_checked"

    def add_step_metric(key: str, field: str, unit: str) -> None:
        nonlocal partial, report_integrity
        b_values, b_missing = _column_values(b_rows, aligned, field)
        c_values, c_missing = _column_values(c_rows, aligned, field)
        if b_missing or c_missing:
            metrics[key] = metric(unit, None, None, b_values, c_values)
            metrics[key]["reason"] = "incomplete_observation_coverage"
            metrics[key]["missing_observations"] = {
                "baseline": [{"step": step, "rank_id": rank} for step, rank in b_missing],
                "candidate": [{"step": step, "rank_id": rank} for step, rank in c_missing],
            }
            limits.append(_lim("metric_incomplete_observation_coverage",
                               f"{key} is null for at least one aligned observation",
                               field=f"step_accounting.{key}"))
            partial = True
            return
        b_declared, c_declared = accounting_b.get(key), accounting_c.get(key)
        b_value = b_declared if exact else median(b_values)
        c_value = c_declared if exact else median(c_values)
        entry = metric(unit, b_value, c_value, b_values, c_values)
        provenance = {
            "baseline": _p50_provenance(b_declared, b_values, basis=step_entry["basis"]),
            "candidate": _p50_provenance(c_declared, c_values, basis=step_entry["basis"]),
        }
        entry["p50_provenance"] = provenance
        invalid_sides = [side for side, prov in provenance.items() if _declared_invalid(prov)]
        mismatch_sides = [side for side, prov in provenance.items() if _declared_mismatch(prov)]
        if exact and (invalid_sides or mismatch_sides):
            entry["status"] = "not_comparable"
            entry["reason"] = (
                "declared_p50_not_numeric" if invalid_sides
                else "declared_p50_inconsistent_with_window_accounting"
            )
            _clear_derived(entry)
            report_integrity = "failed"
            for side, prov in provenance.items():
                if _declared_invalid(prov):
                    limits.append(_lim(
                        "declared_p50_not_numeric",
                        f"{key} {side} declared p50 is not a finite number",
                        field=f"step_accounting.{key}",
                        details={"side": side, "declared_value": prov["declared_value"]},
                    ))
                elif _declared_mismatch(prov):
                    limits.append(_lim(
                        "declared_p50_inconsistent_with_window_accounting",
                        f"{key} {side} declared p50 disagrees with its own window_accounting rows",
                        field=f"step_accounting.{key}",
                        details={
                            "side": side,
                            "declared": prov["declared_p50"],
                            "recomputed": prov["recomputed_from_window_accounting"],
                        },
                    ))
            partial = True
        metrics[key] = entry
        if entry["status"] != "compared":
            partial = True
            if entry.get("reason") not in {
                "declared_p50_inconsistent_with_window_accounting",
                "declared_p50_not_numeric",
            }:
                limits.append(_lim("metric_value_missing", f"{key} is missing from a report p50",
                                   field=f"step_accounting.{key}"))

    for key, field in _ROW_METRICS.items():
        if key in _LEGACY_ROW_METRICS and not (
            isinstance(accounting_b, Mapping) and key in accounting_b
            or isinstance(accounting_c, Mapping) and key in accounting_c
            or _row_field_present(b_rows, field)
            or _row_field_present(c_rows, field)
        ):
            continue
        add_step_metric(key, field, "ms")
    for key in _RATIO_METRICS:
        add_step_metric(key, key, "ratio")

    b_blocks, b_block_limits = _block_declared(baseline)
    c_blocks, c_block_limits = _block_declared(candidate)
    limits.extend(b_block_limits)
    limits.extend(c_block_limits)
    declared_names: list[str] = [
        *_declared_block_names(baseline),
        *_declared_block_names(candidate),
    ]
    for key in aligned:
        declared_names.extend(_row_block_names(b_rows[key]))
        declared_names.extend(_row_block_names(c_rows[key]))
    block_order = (*_ordered_block_names(declared_names), "Host_Gap")
    if len(block_order) == 1:
        block_order = _BLOCK_ORDER_FALLBACK
    block_names = sorted(
        set(b_blocks) | set(c_blocks) | set(block_order),
        key=lambda name: (block_order.index(name) if name in block_order else len(block_order), name),
    )
    block_results: list[dict[str, Any]] = []
    b_share_evidence = _block_share_evidence(b_rows, aligned)
    c_share_evidence = _block_share_evidence(c_rows, aligned)
    for name in block_names:
        b_block, c_block = b_blocks.get(name), c_blocks.get(name)
        b_values, b_missing = _block_values(b_rows, aligned, name, "block_union_ms")
        c_values, c_missing = _block_values(c_rows, aligned, name, "block_union_ms")
        entry = {
            "block": name, "status": "not_comparable",
            "baseline_busy_union_ms_p50": None, "candidate_busy_union_ms_p50": None,
            "delta_ms": None, "relative_delta_pct": None,
            "baseline_share_of_busy_pct": None, "candidate_share_of_busy_pct": None,
            "share_delta_pp": None, "confidence_interval": None,
            "confidence_interval_reason": "per_sample_observations_unavailable",
            "share_denominator": "sum_of_attributed_block_unions",
            "baseline_share_denominator_ms_p50": None,
            "candidate_share_denominator_ms_p50": None,
            "share_integrity": None,
        }
        if b_missing or c_missing:
            entry["reason"] = "incomplete_block_observation_coverage"
            entry["missing_observations"] = {
                "baseline": [{"step": step, "rank_id": rank} for step, rank in b_missing],
                "candidate": [{"step": step, "rank_id": rank} for step, rank in c_missing],
            }
            limits.append(_lim("block_incomplete_observation_coverage",
                               f"{name} block union is null for at least one aligned observation",
                               details={"block": name}))
            partial = True
            block_results.append(entry)
            continue
        b_raw_declared = b_block.get("busy_union_ms_p50") if b_block is not None else None
        c_raw_declared = c_block.get("busy_union_ms_p50") if c_block is not None else None
        b_declared = num(b_raw_declared)
        c_declared = num(c_raw_declared)
        b_value = b_declared if exact else median(b_values)
        c_value = c_declared if exact else median(c_values)
        p50_provenance = {
            "baseline": _p50_provenance(b_raw_declared, b_values, basis=step_entry["basis"]),
            "candidate": _p50_provenance(c_raw_declared, c_values, basis=step_entry["basis"]),
        }
        entry["p50_provenance"] = p50_provenance
        union_invalid = exact and any(_declared_invalid(prov) for prov in p50_provenance.values())
        union_mismatch = exact and any(_declared_mismatch(prov) for prov in p50_provenance.values())
        if exact and (union_invalid or union_mismatch):
            entry["status"] = "not_comparable"
            entry["reason"] = (
                "declared_block_p50_not_numeric" if union_invalid
                else "declared_block_p50_inconsistent_with_window_accounting"
            )
            entry["baseline_busy_union_ms_p50"] = b_declared
            entry["candidate_busy_union_ms_p50"] = c_declared
            entry["baseline_recomputed_busy_union_ms_p50"] = (
                round(float(median(b_values)), 6) if b_values else None
            )
            entry["candidate_recomputed_busy_union_ms_p50"] = (
                round(float(median(c_values)), 6) if c_values else None
            )
            _clear_derived(entry)
            entry["confidence_interval"] = None
            entry["confidence_interval_reason"] = "declared_p50_invalid"
            report_integrity = "failed"
            for side, prov in p50_provenance.items():
                if _declared_invalid(prov):
                    limits.append(_lim(
                        "declared_block_p50_not_numeric",
                        f"{name} {side} declared busy_union_ms_p50 is not a finite number",
                        details={"block": name, "side": side, "declared_value": prov["declared_value"]},
                    ))
                elif _declared_mismatch(prov):
                    limits.append(_lim(
                        "declared_block_p50_inconsistent_with_window_accounting",
                        f"{name} {side} declared busy_union_ms_p50 disagrees with its own rows",
                        details={
                            "block": name, "side": side,
                            "declared": prov["declared_p50"],
                            "recomputed": prov["recomputed_from_window_accounting"],
                        },
                    ))
            partial = True
        elif b_value is None or c_value is None:
            entry["reason"] = "semantic_block_value_missing"
            limits.append(_lim("semantic_block_value_missing", f"{name} has no declared busy_union_ms_p50",
                               details={"block": name}))
            partial = True
            block_results.append(entry)
            continue
        else:
            entry["baseline_busy_union_ms_p50"] = b_value
            entry["candidate_busy_union_ms_p50"] = c_value
            entry["delta_ms"] = c_value - b_value
            entry["status"] = "compared"
            if b_value != 0:
                entry["relative_delta_pct"] = (c_value - b_value) / abs(b_value) * 100.0
            metric_entry = metric("ms", b_value, c_value, b_values, c_values)
            entry["confidence_interval"] = metric_entry["confidence_interval"]
            if metric_entry.get("confidence_interval_reason"):
                entry["confidence_interval_reason"] = metric_entry["confidence_interval_reason"]

        if name == "Host_Gap":
            entry["share_delta_pp"] = None
            entry["share_integrity"] = None
            entry["baseline_share_of_busy_pct"] = None
            entry["candidate_share_of_busy_pct"] = None
            block_results.append(entry)
            continue

        b_share_values = b_share_evidence["shares"].get(name, [])
        c_share_values = c_share_evidence["shares"].get(name, [])
        b_share_recomputed = round(float(median(b_share_values)), 6) if b_share_values else None
        c_share_recomputed = round(float(median(c_share_values)), 6) if c_share_values else None
        b_share_raw = b_block.get("share_of_busy_pct") if b_block is not None else None
        c_share_raw = c_block.get("share_of_busy_pct") if c_block is not None else None
        b_share_declared = num(b_share_raw)
        c_share_declared = num(c_share_raw)
        b_share = b_share_recomputed if b_share_recomputed is not None else b_share_declared
        c_share = c_share_recomputed if c_share_recomputed is not None else c_share_declared
        share_provenance = {
            "baseline": _p50_provenance(b_share_raw, b_share_values, basis=step_entry["basis"]),
            "candidate": _p50_provenance(c_share_raw, c_share_values, basis=step_entry["basis"]),
        }
        if exact and b_share_declared is None and b_share_values and not _declared_invalid(share_provenance["baseline"]):
            share_provenance["baseline"]["comparison_basis"] = "recomputed_missing_declaration"
        if exact and c_share_declared is None and c_share_values and not _declared_invalid(share_provenance["candidate"]):
            share_provenance["candidate"]["comparison_basis"] = "recomputed_missing_declaration"

        b_denominator_values = b_share_evidence["denominators"]
        c_denominator_values = c_share_evidence["denominators"]
        b_denominator_raw = b_block.get("share_denominator_ms_p50") if b_block is not None else None
        c_denominator_raw = c_block.get("share_denominator_ms_p50") if c_block is not None else None
        b_denominator_declared = num(b_denominator_raw)
        c_denominator_declared = num(c_denominator_raw)
        denominator_provenance = {
            "baseline": _p50_provenance(b_denominator_raw, b_denominator_values, basis=step_entry["basis"]),
            "candidate": _p50_provenance(c_denominator_raw, c_denominator_values, basis=step_entry["basis"]),
        }
        expected_denominator = "sum_of_attributed_block_unions"
        b_den_definition = str(b_block.get("share_denominator") or "") if b_block is not None else ""
        c_den_definition = str(c_block.get("share_denominator") or "") if c_block is not None else ""
        definition_ok = (
            (not b_den_definition or b_den_definition == expected_denominator)
            and (not c_den_definition or c_den_definition == expected_denominator)
            and (not b_den_definition or not c_den_definition or b_den_definition == c_den_definition)
        )
        b_zero = [row for row in b_share_evidence["records"] if row["complete"] and row["denominator"] in (None, 0)]
        c_zero = [row for row in c_share_evidence["records"] if row["complete"] and row["denominator"] in (None, 0)]
        b_complete = (
            b_share_evidence["complete"] and len(b_denominator_values) == len(aligned)
            and not b_zero and len(b_share_values) == len(aligned)
        )
        c_complete = (
            c_share_evidence["complete"] and len(c_denominator_values) == len(aligned)
            and not c_zero and len(c_share_values) == len(aligned)
        )
        evidence_complete = b_complete and c_complete
        b_missing_evidence = [*b_share_evidence["missing"], *b_share_evidence["invalid"]]
        c_missing_evidence = [*c_share_evidence["missing"], *c_share_evidence["invalid"]]
        entry["share_evidence"] = {
            "baseline": {"complete": b_complete, "missing": b_missing_evidence, "zero_denominator": b_zero},
            "candidate": {"complete": c_complete, "missing": c_missing_evidence, "zero_denominator": c_zero},
        }
        entry["share_p50_provenance"] = share_provenance
        entry["share_denominator_provenance"] = denominator_provenance
        entry["share_denominator"] = expected_denominator
        entry["baseline_declared_share_of_busy_pct"] = b_share_declared
        entry["candidate_declared_share_of_busy_pct"] = c_share_declared
        entry["baseline_share_of_busy_pct"] = b_share
        entry["candidate_share_of_busy_pct"] = c_share

        if not evidence_complete:
            entry["share_delta_pp"] = None
            entry["share_integrity"] = "not_verifiable"
            if report_integrity == "consistent":
                report_integrity = "incomplete"
            limits.append(_lim(
                "share_evidence_incomplete",
                f"{name} share denominator/share cannot be verified from complete block evidence",
                details={
                    "block": name,
                    "baseline_missing": b_missing_evidence,
                    "candidate_missing": c_missing_evidence,
                    "baseline_zero_denominator": b_zero,
                    "candidate_zero_denominator": c_zero,
                },
            ))
            entry["share_denominator_status"] = {
                "baseline": "not_verifiable_missing_blocks" if not b_complete else "consistent",
                "candidate": "not_verifiable_missing_blocks" if not c_complete else "consistent",
                "definition": "sum_of_attributed_block_unions" if definition_ok else "unknown_or_mismatched_definition",
            }
            entry["baseline_share_denominator_ms_p50"] = None
            entry["candidate_share_denominator_ms_p50"] = None
            partial = True
        else:
            b_den_value = b_denominator_declared if exact and b_denominator_declared is not None else round(float(median(b_denominator_values)), 6)
            c_den_value = c_denominator_declared if exact and c_denominator_declared is not None else round(float(median(c_denominator_values)), 6)
            if exact:
                if _declared_invalid(denominator_provenance["baseline"]):
                    b_den_status = "not_numeric"
                elif _declared_mismatch(denominator_provenance["baseline"]):
                    b_den_status = "inconsistent"
                    b_den_value = round(float(median(b_denominator_values)), 6)
                elif b_denominator_declared is None:
                    b_den_status = "recomputed_missing_declaration"
                else:
                    b_den_status = "consistent"
                if _declared_invalid(denominator_provenance["candidate"]):
                    c_den_status = "not_numeric"
                elif _declared_mismatch(denominator_provenance["candidate"]):
                    c_den_status = "inconsistent"
                    c_den_value = round(float(median(c_denominator_values)), 6)
                elif c_denominator_declared is None:
                    c_den_status = "recomputed_missing_declaration"
                else:
                    c_den_status = "consistent"
            else:
                b_den_status = c_den_status = "recomputed_from_common_rows"
                b_den_value = round(float(median(b_denominator_values)), 6)
                c_den_value = round(float(median(c_denominator_values)), 6)
            entry["baseline_share_denominator_ms_p50"] = b_den_value
            entry["candidate_share_denominator_ms_p50"] = c_den_value
            entry["share_denominator_status"] = {
                "baseline": b_den_status,
                "candidate": c_den_status,
                "definition": "sum_of_attributed_block_unions" if definition_ok else "unknown_or_mismatched_definition",
            }

            denominator_conflict = False
            if not definition_ok:
                denominator_conflict = True
            elif exact and (
                b_den_status in {"not_numeric", "inconsistent"}
                or c_den_status in {"not_numeric", "inconsistent"}
            ):
                denominator_conflict = True
            share_declared_conflict = exact and (
                _declared_invalid(share_provenance["baseline"])
                or _declared_invalid(share_provenance["candidate"])
                or _declared_mismatch(share_provenance["baseline"])
                or _declared_mismatch(share_provenance["candidate"])
            )
            row_conflict = bool(b_share_evidence["row_conflicts"] or c_share_evidence["row_conflicts"])
            if denominator_conflict or share_declared_conflict or row_conflict:
                entry["share_delta_pp"] = None
                entry["share_integrity"] = "failed"
                report_integrity = "failed"
                if denominator_conflict:
                    if "not_numeric" in {b_den_status, c_den_status}:
                        code = "declared_block_share_denominator_not_numeric"
                    elif "inconsistent" in {b_den_status, c_den_status}:
                        code = "declared_block_share_denominator_inconsistent_with_window_accounting"
                    elif not definition_ok:
                        code = "share_denominator_definition_mismatch"
                    else:
                        code = "share_denominator_unverified"
                    limits.append(_lim(
                        code,
                        f"{name} share denominator is not the declared/verified complete attributed block sum",
                        details={
                            "block": name,
                            "baseline": {"status": b_den_status,
                                         "declared_value": denominator_provenance["baseline"]["declared_value"]},
                            "candidate": {"status": c_den_status,
                                          "declared_value": denominator_provenance["candidate"]["declared_value"]},
                            "definition_ok": definition_ok,
                        },
                    ))
                if share_declared_conflict:
                    for side, prov in share_provenance.items():
                        if _declared_invalid(prov):
                            limits.append(_lim(
                                "declared_block_share_not_numeric",
                                f"{name} {side} declared share_of_busy_pct is not a finite number",
                                details={"block": name, "side": side, "declared_value": prov["declared_value"]},
                            ))
                        elif _declared_mismatch(prov):
                            limits.append(_lim(
                                "declared_block_share_inconsistent_with_window_accounting",
                                f"{name} {side} declared share_of_busy_pct disagrees with complete unions",
                                details={
                                    "block": name, "side": side,
                                    "declared": prov["declared_p50"],
                                    "recomputed": prov["recomputed_from_window_accounting"],
                                },
                            ))
                if row_conflict:
                    limits.append(_lim(
                        "block_share_column_conflicts_with_complete_unions",
                        f"{name} recorded block_share_pct disagrees with complete block unions",
                        details={
                            "block": name,
                            "conflicts": [*b_share_evidence["row_conflicts"], *c_share_evidence["row_conflicts"]],
                        },
                    ))
                partial = True
            elif b_share is not None and c_share is not None:
                entry["share_delta_pp"] = c_share - b_share
                entry["share_integrity"] = "consistent" if exact else "recomputed"
            elif name != "Host_Gap" or (b_share is not None) != (c_share is not None):
                limits.append(_lim("semantic_block_share_missing", f"{name} has no comparable share",
                                   details={"block": name}))
        block_results.append(entry)

    reuse = _structural_reuse(baseline, candidate)
    hierarchy = _hierarchy(baseline, candidate, reuse)
    limits.extend(hierarchy.get("limitations", []))
    operator_sequence = classify_operator_sequence(baseline, candidate)
    if operator_sequence.get("status") == "classified" and hierarchy.get("status") != "comparable":
        operator_sequence["reuse_recommendation"] = "unavailable_without_explicit_layers"
    limits.extend(operator_sequence.get("limitations", []))
    applicability["report_integrity"] = report_integrity
    applicability["declared_p50_consistency"] = (
        "checked_against_window_accounting" if exact
        else "not_applicable_recomputed_from_common_rows"
    )
    applicability["clock_timeline_alignment"] = clock_entry["timeline_alignment_available"]
    if not any(entry["status"] == "compared" for entry in metrics.values()):
        hard.append(_lim("no_comparable_step_metrics", "no step metric could be compared"))
        result = _not_comparable(matching, applicability, hard, limits, reuse)
        result["step_accounting"] = {"status": "not_comparable", "metrics": metrics}
        result["observation_rows"] = observation_rows
        result["semantic_blocks"] = _semantic_blocks_payload(block_results)
        result["hierarchy"] = hierarchy
        result["operator_sequence"] = operator_sequence
        result["tables"] = build_median_tables(metrics, block_results, hierarchy)
        result["unpaired_observations"] = unpaired_observations
        result["excluded_observations"] = excluded_observations
        result["local_semantic_blocks"] = {
            "baseline": _local_semantic_blocks(baseline),
            "candidate": _local_semantic_blocks(candidate),
        }
        return result

    if any(entry["status"] != "compared" for entry in metrics.values()):
        partial = True
    if hierarchy.get("status") != "comparable":
        partial = True
    applicability["confidence_intervals"] = (
        "computed_from_aligned_window_observations"
        if any(entry.get("confidence_interval") for entry in metrics.values())
        else "unavailable_fewer_than_6_aligned_observations"
    )
    status = "comparable_with_limitations" if partial or limits else "comparable"
    tables = build_median_tables(metrics, block_results, hierarchy)
    return {
        "schema": COMPARISON_SCHEMA,
        "status": status,
        "comparable": True,
        "partial": partial,
        "reasons": [],
        "limitations": _dedupe(limits),
        "matching": matching,
        "applicability": applicability,
        "observation_rows": observation_rows,
        "unpaired_observations": unpaired_observations,
        "excluded_observations": excluded_observations,
        "structural_reuse": reuse,
        "step_accounting": {
            "status": "comparable" if all(
                entry["status"] == "compared" for entry in metrics.values()
            ) else "comparable_with_limitations",
            "metrics": metrics,
        },
        "semantic_blocks": _semantic_blocks_payload(block_results),
        "hierarchy": hierarchy,
        "operator_sequence": operator_sequence,
        "tables": tables,
    }


# ---------------------------------------------------------------------------
# Public comparison entry point (compare.py)
# ---------------------------------------------------------------------------
def compare_profiles(
    baseline: Any,
    candidate: Any,
    *,
    require_binding: bool = False,
    require_input_identity: bool = False,
) -> dict[str, Any]:
    """Compare two profile reports; CLI callers may require full identity."""
    hard: list[dict[str, Any]] = []
    limits: list[dict[str, Any]] = []
    matching: dict[str, Any] = {}
    applicability: dict[str, Any] = {}
    for label, summary in (("baseline", baseline), ("candidate", candidate)):
        problem = _schema_bad(summary, label)
        if problem:
            hard.append(problem)
    if hard:
        return _not_comparable(matching, applicability, hard, limits)
    assert isinstance(baseline, Mapping) and isinstance(candidate, Mapping)

    scene = _scene(baseline)
    other_scene = _scene(candidate)
    scene_source = scene.get("scene_source")
    if scene_source != "provided" or other_scene.get("scene_source") != "provided":
        hard.append(_lim(
            "scene_not_provided",
            "scene facts were not provided; no scene match is assumed",
            details={
                "baseline_scene_source": scene_source,
                "candidate_scene_source": other_scene.get("scene_source"),
            },
        ))
    matching["scene"] = {}
    for field in (*_REQUIRED_SCENE, *_OPTIONAL_SCENE):
        b_value, c_value = scene.get(field), other_scene.get(field)
        entry = {"baseline": b_value, "candidate": c_value, "status": "match"}
        if b_value is None or c_value is None:
            entry["status"] = "unavailable"
            limits.append(_lim("scene_field_unavailable", f"scene.{field} is missing from at least one report",
                               field=f"scene.{field}"))
            if field in _REQUIRED_SCENE:
                hard.append(_lim(f"scene_{field}_unavailable", f"scene.{field} is required for comparison"))
        elif b_value != c_value:
            entry["status"] = "mismatch"
            hard.append(_lim(f"scene_{field}_mismatch", f"scene.{field} differs",
                             field=f"scene.{field}", details={"baseline": b_value, "candidate": c_value}))
        matching["scene"][field] = entry

    b_clock, c_clock = scene.get("clock_domain"), other_scene.get("clock_domain")
    b_clock_names, c_clock_names = _clock_evidence(baseline), _clock_evidence(candidate)
    clock_entry = {
        "baseline": b_clock,
        "candidate": c_clock,
        "status": "match",
        "gates": ["cross_machine_timeline_alignment"],
        "duration_distribution_gate": False,
        "timeline_alignment_available": False,
        "timeline_alignment_basis": None,
        "timeline_alignment_reason": None,
        "legacy_rank_clock_names": {"baseline": b_clock_names, "candidate": c_clock_names},
        "metric_policy": {
            "duration_distributions": "compared_by_metric_without_clock_domain",
            "absolute_timeline_alignment": "requires_equal_known_scene_clock_and_sourced_shared_reference",
            "event_ordering": "requires_equal_known_scene_clock_and_sourced_shared_reference",
            "source_clock_mapping": (
                "scene.clock_domain alone is not a source mapping; "
                "window_accounting.clock_coverage must cover every aligned event "
                "with one shared sourced reference domain"
            ),
        },
        "basis": "local durations remain valid without cross-domain mapping; "
                 "absolute cross-machine timelines/ordering require sourced alignment",
        "cross_rank_evidence": {
            "baseline": _cross_rank_projection(baseline),
            "candidate": _cross_rank_projection(candidate),
        },
    }

    def known_clock(value: Any) -> bool:
        return value not in (None, "", "unknown")

    if not known_clock(b_clock) or not known_clock(c_clock):
        clock_entry["status"] = "unknown"
        clock_entry["timeline_alignment_reason"] = "scene_clock_domain_unknown"
        limits.append(_lim(
            "clock_domain_unknown",
            "clock_domain is unknown; duration distributions remain comparable, "
            "but cross-machine timeline alignment is unavailable",
            field="scene.clock_domain",
        ))
    elif b_clock != c_clock:
        clock_entry["status"] = "mismatch"
        clock_entry["timeline_alignment_reason"] = "scene_clock_domain_mismatch"
        limits.append(_lim(
            "clock_domain_mismatch",
            "clock_domain differs; duration distributions remain comparable, "
            "but cross-machine timeline alignment is unavailable",
            field="scene.clock_domain",
            details={"baseline": b_clock, "candidate": c_clock},
        ))
    else:
        clock_entry["status"] = "match"
    matching["clock_domain"] = clock_entry

    b_input, c_input = _input_identity(baseline), _input_identity(candidate)
    input_entry = {
        "baseline_sha256": _hash(b_input) if b_input is not None else None,
        "candidate_sha256": _hash(c_input) if c_input is not None else None,
        "status": "unavailable",
    }
    input_issues = hard if require_input_identity else limits
    if b_input is None and c_input is None:
        input_issues.append(_lim("input_identity_unavailable",
                                 "reports do not carry an input signature; workload equality is unverified"))
    elif b_input is None or c_input is None:
        input_issues.append(_lim("input_identity_incomplete",
                                 "only one report declares scene.input_signature"))
    elif input_entry["baseline_sha256"] is None or input_entry["candidate_sha256"] is None:
        input_issues.append(_lim("input_identity_unhashable",
                                 "scene.input_signature cannot be canonicalized for exact comparison"))
    elif input_entry["baseline_sha256"] != input_entry["candidate_sha256"]:
        input_entry["status"] = "mismatch"
        hard.append(_lim("input_identity_mismatch", "input signatures differ"))
    else:
        input_entry["status"] = "match"
    matching["input"] = input_entry

    binding_entry, binding_hard, binding_limits = compare_run_binding(
        baseline, candidate, required=require_binding
    )
    matching["run_binding"] = binding_entry
    hard.extend(binding_hard)
    limits.extend(binding_limits)

    b_ranks, b_rank_problem = _rank_scope(baseline)
    c_ranks, c_rank_problem = _rank_scope(candidate)
    rank_entry = {"baseline": b_ranks, "candidate": c_ranks, "common": None, "status": "unknown"}
    matching["rank_scope"] = rank_entry
    if b_rank_problem or c_rank_problem:
        hard.extend(item for item in (b_rank_problem, c_rank_problem) if item)
    else:
        assert b_ranks is not None and c_ranks is not None
        common_ranks = sorted(set(b_ranks) & set(c_ranks))
        rank_entry["common"] = common_ranks
        if not common_ranks:
            rank_entry["status"] = "disjoint"
            hard.append(_lim("rank_scope_disjoint", "the reports share no rank_id"))
        elif b_ranks == c_ranks:
            rank_entry["status"] = "match"
        else:
            rank_entry["status"] = "partial_overlap"
            limits.append(_lim("rank_scope_partial_overlap",
                               "rank scopes differ; only the common rank_id set is compared",
                               details={"baseline": b_ranks, "candidate": c_ranks}))

    b_accounting, c_accounting = baseline.get("step_accounting"), candidate.get("step_accounting")
    b_slow = b_accounting.get("slowest_rank") if isinstance(b_accounting, Mapping) else None
    c_slow = c_accounting.get("slowest_rank") if isinstance(c_accounting, Mapping) else None
    slowest = {
        "baseline": b_slow.get("rank_id") if isinstance(b_slow, Mapping) else None,
        "candidate": c_slow.get("rank_id") if isinstance(c_slow, Mapping) else None,
        "status": "unavailable",
    }
    if slowest["baseline"] is not None and slowest["candidate"] is not None:
        slowest["status"] = "match" if slowest["baseline"] == slowest["candidate"] else "changed"
    matching["slowest_rank"] = slowest

    b_steps, b_step_problem = _steady_steps(baseline)
    c_steps, c_step_problem = _steady_steps(candidate)
    step_entry: dict[str, Any] = {
        "baseline": b_steps, "candidate": c_steps, "common": None, "missing": [],
        "alignment": None, "basis": None, "status": "unknown",
    }
    matching["steps"] = step_entry
    if b_step_problem or c_step_problem:
        hard.extend(item for item in (b_step_problem, c_step_problem) if item)

    common_steps = sorted(set(b_steps or []) & set(c_steps or []))
    common_ranks = sorted(set(b_ranks or []) & set(c_ranks or []))
    step_entry["common"] = common_steps
    if set(b_steps or []) == set(c_steps or []) and common_steps:
        step_entry["status"] = "same_steps"
    elif common_steps:
        step_entry["status"] = "partial_overlap"
        limits.append(_lim("partial_step_overlap",
                           "steady steps differ; only common steps are compared",
                           details={"baseline": b_steps, "candidate": c_steps}))
    else:
        step_entry["status"] = "disjoint"
        hard.append(_lim("steady_step_windows_disjoint", "the reports share no steady step"))
    if not common_steps or not common_ranks:
        step_entry["alignment"] = "not_comparable"
        step_entry["basis"] = "not_comparable"

    b_rows, b_row_limits = _window_rows(baseline)
    c_rows, c_row_limits = _window_rows(candidate)
    limits.extend(b_row_limits)
    limits.extend(c_row_limits)
    if b_rows is None or c_rows is None:
        hard.append(_lim("window_accounting_unavailable", "both reports need window_accounting rows"))
        hard_codes = [str(item.get("code")) for item in hard if item.get("code")]
        observation_rows = _observation_draft(
            b_rows, c_rows, common_steps, common_ranks, [], hard_codes
        )
        result = _not_comparable(matching, applicability, hard, limits)
        result["observation_rows"] = observation_rows
        result["local_step_accounting"] = {
            "baseline": _local_step_accounting(baseline),
            "candidate": _local_step_accounting(candidate),
        }
        result["local_semantic_blocks"] = {
            "baseline": _local_semantic_blocks(baseline),
            "candidate": _local_semantic_blocks(candidate),
        }
        return result

    expected_keys = [(step, rank) for step in common_steps for rank in common_ranks]
    missing = [key for key in expected_keys if key not in b_rows or key not in c_rows]
    aligned = [key for key in expected_keys if key in b_rows and key in c_rows]
    step_entry["missing"] = [{"step": step, "rank_id": rank} for step, rank in missing]
    unpaired_observations: list[dict[str, Any]] = []
    for step, rank in missing:
        b_row, c_row = b_rows.get((step, rank)), c_rows.get((step, rank))
        present_rows = {
            side: dict(row)
            for side, row in (("baseline", b_row), ("candidate", c_row))
            if row is not None
        }
        unpaired_observations.append({
            "step": step,
            "rank_id": rank,
            "present_in": [side for side in ("baseline", "candidate") if side in present_rows],
            "absent_from": [side for side in ("baseline", "candidate") if side not in present_rows],
            "present_rows": present_rows,
        })
    excluded_observations = _excluded_observations(b_rows, c_rows, common_steps, common_ranks)
    hard_codes = [str(item.get("code")) for item in hard if item.get("code")]
    observation_rows = _observation_draft(
        b_rows, c_rows, common_steps, common_ranks, missing, hard_codes
    )
    if missing:
        limits.append(_lim("incomplete_common_observations",
                           "some common step/rank observations are absent; they are excluded, not imputed",
                           details={"missing": step_entry["missing"]}))
    applicability.update({
        "scope": "common steady steps and common rank_id set",
        "baseline_steps": b_steps,
        "candidate_steps": c_steps,
        "compared_steps": common_steps,
        "baseline_ranks": b_ranks,
        "candidate_ranks": c_ranks,
        "compared_ranks": common_ranks,
        "aligned_observation_count": len(aligned),
        "missing_observation_count": len(missing),
        "unpaired_observation_count": len(unpaired_observations),
        "excluded_observation_count": len(excluded_observations),
        "step_basis": step_entry.get("basis"),
        "input_identity": input_entry["status"],
        "notes": [],
    })
    if hard:
        result = _not_comparable(matching, applicability, hard, limits)
        result["observation_rows"] = observation_rows
        result["unpaired_observations"] = unpaired_observations
        result["excluded_observations"] = excluded_observations
        result["local_step_accounting"] = {
            "baseline": _local_step_accounting(baseline),
            "candidate": _local_step_accounting(candidate),
        }
        result["local_semantic_blocks"] = {
            "baseline": _local_semantic_blocks(baseline),
            "candidate": _local_semantic_blocks(candidate),
        }
        return result
    assert b_steps is not None and c_steps is not None
    assert b_ranks is not None and c_ranks is not None
    step_entry["alignment"] = "complete" if not missing else "incomplete"
    if not aligned:
        applicability["aligned_observation_count"] = 0
        hard.append(_lim("no_aligned_window_observations",
                         "no common step/rank observation exists in both reports"))
        result = _not_comparable(matching, applicability, hard, limits)
        result["observation_rows"] = observation_rows
        result["unpaired_observations"] = unpaired_observations
        result["excluded_observations"] = excluded_observations
        result["local_step_accounting"] = {
            "baseline": _local_step_accounting(baseline),
            "candidate": _local_step_accounting(candidate),
        }
        result["local_semantic_blocks"] = {
            "baseline": _local_semantic_blocks(baseline),
            "candidate": _local_semantic_blocks(candidate),
        }
        return result
    b_clock_coverage = _clock_coverage_evidence(b_rows, aligned, "baseline")
    c_clock_coverage = _clock_coverage_evidence(c_rows, aligned, "candidate")
    clock_entry["source_clock_evidence"] = {
        "basis": "window_accounting.clock_coverage",
        "scope": "all_aligned_window_rows",
        "baseline": b_clock_coverage,
        "candidate": c_clock_coverage,
        "union_span": {
            name: (evidence.get("clock_union_span")
                   if (evidence := clock_entry["cross_rank_evidence"].get(name)) else None)
            for name in ("baseline", "candidate")
        },
    }
    if clock_entry.get("status") == "match":
        coverage_reason = ""
        unavailable_reasons = [
            str(item.get("reason") or "clock_coverage_incomplete")
            for item in (b_clock_coverage, c_clock_coverage)
            if not item.get("available")
        ]
        if "clock_coverage_evidence_absent" in unavailable_reasons:
            coverage_reason = "clock_coverage_evidence_absent"
        elif unavailable_reasons:
            coverage_reason = unavailable_reasons[0]
        elif b_clock_coverage.get("reference_domain") != c_clock_coverage.get("reference_domain"):
            coverage_reason = "clock_reference_domain_mismatch"
        if coverage_reason:
            clock_entry["timeline_alignment_available"] = False
            clock_entry["timeline_alignment_reason"] = coverage_reason
        else:
            clock_entry["timeline_alignment_available"] = True
            clock_entry["timeline_alignment_basis"] = (
                "all_aligned_window_rows_shared_reference_domain:"
                + str(b_clock_coverage["reference_domain"])
            )
    exact = (set(b_steps) == set(c_steps) and set(b_ranks) == set(c_ranks) and not missing)
    step_entry["basis"] = "declared_p50" if exact else "recomputed_from_window_accounting"
    applicability.update({
        "scope": "common steady steps and common rank_id set",
        "baseline_steps": b_steps,
        "candidate_steps": c_steps,
        "compared_steps": common_steps,
        "baseline_ranks": b_ranks,
        "candidate_ranks": c_ranks,
        "compared_ranks": common_ranks,
        "aligned_observation_count": len(aligned),
        "missing_observation_count": len(missing),
        "unpaired_observation_count": len(unpaired_observations),
        "excluded_observation_count": len(excluded_observations),
        "step_basis": step_entry["basis"],
        "input_identity": input_entry["status"],
        "notes": [],
    })
    if not exact:
        applicability["notes"].append(
            "medians are re-aggregated from aligned window_accounting observations"
        )
    if input_entry["status"] != "match":
        applicability["notes"].append("workload identity is unverified")

    return _assemble_comparable_diff(
        aligned=aligned,
        applicability=applicability,
        b_rows=b_rows,
        baseline=baseline,
        c_rows=c_rows,
        candidate=candidate,
        clock_entry=clock_entry,
        exact=exact,
        excluded_observations=excluded_observations,
        hard=hard,
        limits=limits,
        matching=matching,
        observation_rows=observation_rows,
        step_entry=step_entry,
        unpaired_observations=unpaired_observations,
    )


def compare_reports(
    before_path: Any,
    after_path: Any,
    *,
    min_delta_pct: float | None = 0.0,
    top: int | None = 50,
) -> dict[str, Any]:
    """Single report-comparison entry point used by the CLI.

    ``compare_profiles()`` is the authority for per-metric comparability; the
    report-layer adapter adds the analysis-envelope gates and the compact
    display rows. Keeping the implementation behind this one function means a
    fix to the comparison engine reaches the CLI.
    """
    from .analyze import compare_reports as _report_compare

    return _report_compare(
        before_path, after_path, min_delta_pct=min_delta_pct, top=top
    )


__all__ = [
    "COMPARISON_SCHEMA",
    "SUMMARY_SCHEMA",
    "build_median_tables",
    "classify_operator_sequence",
    "compare_profiles",
    "compare_reports",
    "compare_run_binding",
    "median_interval",
    "metric",
]
