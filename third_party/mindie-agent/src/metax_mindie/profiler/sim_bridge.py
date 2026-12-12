"""Bridge measured profiler data into schema-valid ``metax-mindie`` Cases.

Source files (read-only port provenance):
  profiler/mindie_profiler/sim_bridge.py
  profiler/mindie_profiler/sim_bridge_catalog.py
  profiler/mindie_profiler/sim_bridge_observed.py


Ported from ``mindie-agent-ref/profiler/mindie_profiler/sim_bridge.py``,
``sim_bridge_catalog.py`` and ``sim_bridge_observed.py``.  The Ascend capture
catalog (msprof reports, CANN/HCCL SKU resolution, native operator ABI
expansion, sim compose import) was dropped.  This port keeps the two
load-bearing, hardware-neutral rules:

  * the five-key Case shape is ``machine/model/workload/runtime/slo``;
  * observed timings live ONLY inside ``runtime.observed_profile`` and never
    enter a prediction request.

The bridge consumes the real ``metax-profile-report/1`` produced by
``profiler analyze``: top-level ``observations`` and the ``window`` /
``aggregates`` blocks.  There is no second accounting shape.

[Role]
  Normalize an explicit profiler report into a ``Case`` with post-simulation
  observed metadata, and produce timing-free prediction requests from declared
  facts.

[Invariants]
  * Top-level keys are ``machine``, ``model``, ``workload``, ``runtime`` and
    ``slo``; generated JSON is validated by ``Case.validate``.
  * Observed timings stay in ``runtime.observed_profile`` as measured
    ``Observation`` documents.  Missing values are ``None`` plus a
    ``ReasonCode``; they are never 0.
  * ``device_activity_sum_ms`` is not derived from, and does not replace,
    wall-clock/span values.  Activity sum != wall clock.
  * A measured/model-predicted observation payload is rejected anywhere a
    prediction request or a Case is assembled outside
    ``runtime.observed_profile``, including nested ``config``/``extra``.
  * Model/workload/runtime declared facts are copied, never guessed from a
    kernel name or a timing value.

[Timeouts & Locks]
  Pure in-memory transforms over bounded report rows; no locks.

[Side-Effect Policy]
  Read-only transform.  Writes only when the caller passes an explicit
  ``output`` path.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..contracts import (
    CLOCK_OPERATORS,
    KV_LENGTH_CONTRACTS,
    Case,
    EvidenceKind,
    Machine,
    Model,
    Observation,
    ObservedProfile,
    ReasonCode,
    Runtime,
    Slo,
    Workload,
    schema,
    validate_observed_profile,
)
from .events import ProfilerUsageError
from .segment import RankSource, discover_rank_sources, resolve_ranks

OBSERVED_PROFILE_SCHEMA = schema.OBSERVED_PROFILE

#: Measured duration names recognized by the bridge.  The list is semantic
#: (what the value means), not tied to any profiler or chip.
OBSERVED_METRICS: tuple[str, ...] = (
    "request_wall_ms",
    "step_time_ms",
    "observed_event_span_ms",
    "device_busy_union_ms",
    "device_activity_sum_ms",
    "exposed_comm_ms",
    "device_uncovered_ms",
    "total_cost_ms",
)

_TIMING_KEYS = {
    "observed_ms", "measured_ms", "target_ms", "actual_ms", "duration_ms",
    "duration_ns", "duration_us", "start_ns", "end_ns", "start_us", "end_us",
    "latency_ms", "latency_us", "elapsed_ms", "step_ms", "observed_profile",
    "wall_ms", "busy_union_ms", "kernel_sum_ms", "host_gap_ms",
}
_TIMING_PREFIXES = ("observed_", "measured_", "latency_", "duration_")
_OBSERVATION_KINDS = {EvidenceKind.MEASURED.value, EvidenceKind.PREDICTED.value}
_FORBIDDEN_KEYS = _TIMING_KEYS | set(OBSERVED_METRICS)

#: Report observation-name suffixes per semantic metric.  Exact names and
#: ``<scope>.<suffix>`` names both match; a ``_pct`` sibling never matches.
_METRIC_OBSERVATION_SUFFIXES: dict[str, tuple[str, ...]] = {
    "request_wall_ms": ("request_wall_ms", "wall_ms"),
    "step_time_ms": ("step_time_ms", "step_ms"),
    "observed_event_span_ms": ("observed_event_span_ms", "event_span_ms"),
    "device_busy_union_ms": ("gpu_busy", "busy_union_ms",
                             "device_busy_union_ms"),
    "device_activity_sum_ms": ("kernel_total", "activity_sum_ms",
                               "device_activity_sum_ms"),
    "exposed_comm_ms": ("exposed_comm_ms", "category.communication.gpu_time"),
    "device_uncovered_ms": ("gpu_idle", "uncovered_ms",
                            "device_uncovered_ms"),
    "total_cost_ms": ("total_cost_ms",),
}
_AGGREGATE_ONLY_METRICS = frozenset({"observed_event_span_ms", "total_cost_ms"})

#: Explicit clock semantics for the metrics whose meaning depends on it.
_CLOCK_OPERATORS: dict[str, str] = {
    "observed_event_span_ms": "elapsed_span",
    "device_busy_union_ms": "busy_union",
    "device_uncovered_ms": "elapsed_span",
    "total_cost_ms": "elapsed_span",
}

_TIME_TO_MS = {
    "s": 1000.0, "sec": 1000.0, "second": 1000.0,
    "ms": 1.0, "millisecond": 1.0,
    "us": 1e-3, "µs": 1e-3, "microsecond": 1e-3,
    "ns": 1e-6, "nanosecond": 1e-6,
}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _numeric(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if number == number and abs(number) != float("inf"):
            return number
    return None


def _to_ms(value: Any, unit: Any) -> float | None:
    number = _numeric(value)
    if number is None:
        return None
    factor = _TIME_TO_MS.get(str(unit or "").strip().lower())
    if factor is None:
        return None
    return number * factor


def _observation_rows(report: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Top-level observations; fall back to per-source observations."""
    top_level = report.get("observations")
    if isinstance(top_level, list):
        return [row for row in top_level if isinstance(row, Mapping)]
    rows: list[Mapping[str, Any]] = []
    for source in report.get("sources") or ():
        if not isinstance(source, Mapping):
            continue
        nested = source.get("observations")
        if isinstance(nested, list):
            rows.extend(row for row in nested if isinstance(row, Mapping))
    return rows


def _name_matches(name: str, suffix: str) -> bool:
    return name == suffix or name.endswith("." + suffix)


def _select_observation(
    rows: Sequence[Mapping[str, Any]], suffixes: Sequence[str],
) -> Mapping[str, Any] | None:
    """Prefer a qualified observation; otherwise the first declared one."""
    matched: list[Mapping[str, Any]] = []
    for row in rows:
        name = str(row.get("name") or "")
        if any(_name_matches(name, suffix) for suffix in suffixes):
            matched.append(row)
    for row in matched:
        if bool(row.get("qualified", False)):
            return row
    return matched[0] if matched else None


def _coerce_reason(value: Any) -> ReasonCode | None:
    if value is None:
        return None
    try:
        return ReasonCode(value)
    except ValueError:
        return ReasonCode.INSUFFICIENT_EVIDENCE


def _observation_metric(
    rows: Sequence[Mapping[str, Any]], name: str,
) -> tuple[float | None, bool, ReasonCode | None]:
    row = _select_observation(rows, _METRIC_OBSERVATION_SUFFIXES[name])
    if row is None:
        return None, False, None
    value = _to_ms(row.get("value"), row.get("unit"))
    reason = _coerce_reason(row.get("reason"))
    if value is None and reason is None:
        # The report observation exists but its unit/value is unusable.
        reason = ReasonCode.INSUFFICIENT_EVIDENCE
    return value, bool(row.get("qualified", False)), reason


def _window_traces(report: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    traces: list[Mapping[str, Any]] = []
    window = report.get("window")
    if not isinstance(window, Mapping):
        return traces
    for source in window.get("sources") or ():
        if not isinstance(source, Mapping):
            continue
        for trace in source.get("traces") or ():
            if isinstance(trace, Mapping) and not trace.get("empty", False):
                traces.append(trace)
    return traces


def _trace_aggregates(
    report: Mapping[str, Any],
) -> tuple[float | None, bool, float | None, float | None]:
    """(span_ms, qualified, activity_sum_ms, exposed_comm_ms) from window/aggregates."""
    traces = _window_traces(report)
    span = None
    if traces:
        span = _numeric(traces[0].get("span_ms"))
    categories = (
        ((report.get("aggregates") or {}).get("trace") or {}).get("categories")
        if isinstance(report.get("aggregates"), Mapping) else None
    )
    activity = None
    exposed = None
    if isinstance(categories, list):
        total = 0.0
        for row in categories:
            if not isinstance(row, Mapping):
                continue
            value = _to_ms(row.get("gpu_time"), row.get("gpu_time_unit"))
            if value is None:
                continue
            total += value
            if "comm" in str(row.get("category") or "").lower():
                exposed = (exposed or 0.0) + value
        if total:
            activity = round(total, 9)
    return span, bool(traces), activity, exposed


def observed_profile_from_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Extract measured metrics into a shared ``metax-observed-profile/1``.

    Values come from the report's own ``metax-bench-observation/2`` rows first
    (qualified rows preferred), then from the measured ``window`` /
    ``aggregates.trace`` blocks.  A metric with no producer value stays
    ``None`` with a reason code; nothing is derived from a kernel name or a
    prediction.
    """
    declared_schema = report.get("schema", report.get("schema_version"))
    if declared_schema is not None and declared_schema != schema.PROFILE_REPORT:
        raise ProfilerUsageError(
            f"observed profile needs a {schema.PROFILE_REPORT} report, got {declared_schema!r}"
        )
    declared_kind = report.get("kind")
    if declared_kind is not None and declared_kind != "analysis":
        raise ProfilerUsageError(
            f"observed profile needs an analysis report, got kind={declared_kind!r}"
        )
    rows = _observation_rows(report)
    span, span_qualified, activity, exposed = _trace_aggregates(report)
    used_observations = False
    used_aggregates = False
    observations: list[Observation] = []
    for name in OBSERVED_METRICS:
        value, qualified, reason = _observation_metric(rows, name)
        if value is not None:
            used_observations = True
        elif reason is None and name == "observed_event_span_ms" and span is not None:
            value, qualified = span, span_qualified
            used_aggregates = True
        elif reason is None and name == "total_cost_ms" and span is not None:
            value, qualified = span, span_qualified
            used_aggregates = True
        elif reason is None and name == "device_activity_sum_ms" and activity is not None:
            value, qualified = activity, span_qualified
            used_aggregates = True
        elif reason is None and name == "exposed_comm_ms" and exposed is not None:
            value, qualified = exposed, span_qualified
            used_aggregates = True
        if value is None and reason is None:
            if not rows and not traces_with_data(report):
                reason = ReasonCode.OPTIONAL_TABLE_MISSING
            else:
                reason = ReasonCode.INSUFFICIENT_EVIDENCE
        selected = _select_observation(rows, _METRIC_OBSERVATION_SUFFIXES[name])
        declared_clock = selected.get("clock_operator") if selected else None
        clock_operator = (
            declared_clock
            if declared_clock in CLOCK_OPERATORS
            else _CLOCK_OPERATORS.get(name)
        )
        declared_kv = selected.get("kv_len_contract") if selected else None
        kv_len_contract = (
            declared_kv if declared_kv in KV_LENGTH_CONTRACTS else None
        )
        training_manifest_sha256 = (
            selected.get("training_manifest_sha256") if selected else None
        )
        observations.append(
            Observation(
                name=name,
                kind=EvidenceKind.MEASURED,
                unit="ms",
                value=value,
                reason=reason,
                qualified=qualified,
                clock_operator=clock_operator,
                kv_len_contract=kv_len_contract,
                training_manifest_sha256=(
                    str(training_manifest_sha256)
                    if training_manifest_sha256 is not None
                    else None
                ),
            )
        )
    basis = (
        "report_observations" if used_observations
        else "report_aggregates" if used_aggregates
        else "unavailable"
    )
    profile = ObservedProfile(
        observations=observations,
        basis=basis,
        invariants={
            "activity_sum_is_not_wall_clock": True,
            "missing_is_none_with_reason": True,
            "observed_timings_not_for_prediction": True,
        },
    )
    problems = profile.validate()
    if problems:
        raise ProfilerUsageError("invalid observed profile: " + "; ".join(problems))
    payload = profile.to_dict()
    for row in payload["observations"]:
        if row.get("clock_operator") is None:
            row.setdefault("field_reasons", {})["clock_operator"] = (
                "clock_operator_not_applicable"
            )
        if row.get("kv_len_contract") is None:
            row.setdefault("field_reasons", {})["kv_len_contract"] = (
                "kv_len_contract_not_declared"
            )
        if row.get("training_manifest_sha256") is None:
            row.setdefault("field_reasons", {})["training_manifest_sha256"] = (
                "no_training_manifest"
            )
        if row.get("qualified") is False:
            row.setdefault("qualification_reason", "bridge_metric_not_qualified")
    return payload


def traces_with_data(report: Mapping[str, Any]) -> bool:
    """True when the report carries at least one non-empty selected trace."""
    return bool(_window_traces(report))


def _as_machine(value: Machine | Mapping[str, Any]) -> Machine:
    return value if isinstance(value, Machine) else Machine(**dict(value))


def _as_model(value: Model | Mapping[str, Any]) -> Model:
    return value if isinstance(value, Model) else Model(**dict(value))


def _as_workload(value: Workload | Mapping[str, Any] | None) -> Workload:
    if value is None:
        return Workload()
    return value if isinstance(value, Workload) else Workload(**dict(value))


def _as_runtime(value: Runtime | Mapping[str, Any] | None) -> Runtime:
    if value is None:
        return Runtime()
    return value if isinstance(value, Runtime) else Runtime(**dict(value))


def _as_slo(value: Slo | Mapping[str, Any] | None) -> Slo:
    if value is None:
        return Slo()
    return value if isinstance(value, Slo) else Slo(**dict(value))


def _observations_outside_profile(payload: Any, path: str = "") -> str | None:
    """Locate a measured/predicted Observation payload anywhere in ``payload``."""
    if isinstance(payload, Mapping):
        kind = payload.get("kind")
        if kind in _OBSERVATION_KINDS and "value" in payload:
            return path or "<root>"
        for key, item in payload.items():
            child = f"{path}.{key}" if path else str(key)
            found = _observations_outside_profile(item, child)
            if found:
                return found
    elif isinstance(payload, (list, tuple)):
        for index, item in enumerate(payload):
            found = _observations_outside_profile(item, f"{path}[{index}]")
            if found:
                return found
    return None


def build_case(
    report: Mapping[str, Any],
    *,
    machine: Machine | Mapping[str, Any],
    model: Model | Mapping[str, Any],
    workload: Workload | Mapping[str, Any] | None = None,
    runtime: Runtime | Mapping[str, Any] | None = None,
    slo: Slo | Mapping[str, Any] | None = None,
    observed: Mapping[str, Any] | None = None,
) -> Case:
    """Build one five-key Case; observed timings only in runtime.observed_profile."""
    runtime_value = _as_runtime(runtime)
    if runtime_value.observed_profile is not None:
        raise ProfilerUsageError(
            "runtime.observed_profile is owned by the bridge; pass observed=..."
        )
    observed_doc = (
        dict(observed) if observed is not None
        else observed_profile_from_report(report)
    )
    if observed_doc.get("schema") == OBSERVED_PROFILE_SCHEMA:
        problems = validate_observed_profile(observed_doc)
        if problems:
            raise ProfilerUsageError(
                "invalid observed profile: " + "; ".join(problems))
    runtime_value = replace(runtime_value, observed_profile=observed_doc)
    case = Case(
        machine=_as_machine(machine),
        model=_as_model(model),
        workload=_as_workload(workload),
        runtime=runtime_value,
        slo=_as_slo(slo),
    )
    problems = case.validate()
    if problems:
        raise ProfilerUsageError("invalid simulation case: " + "; ".join(problems))
    # Scan the whole Case for timing outside the one allowed carrier.  This
    # catches caller-supplied runtime.extra/config/metadata and an embedded
    # Observation payload that a key-name-only scan would miss.
    payload = case.to_dict()
    payload["runtime"].pop("observed_profile", None)
    leak = _timing_path(payload)
    if leak is not None:
        raise ProfilerUsageError(
            f"case carries measured timing outside runtime.observed_profile: {leak}"
        )
    leak = _observations_outside_profile(payload)
    if leak is not None:
        raise ProfilerUsageError(
            f"case embeds a measured/predicted observation outside "
            f"runtime.observed_profile: {leak}"
        )
    return case


def export_sim_case(
    report: Mapping[str, Any],
    *,
    machine: Machine | Mapping[str, Any],
    model: Model | Mapping[str, Any],
    workload: Workload | Mapping[str, Any] | None = None,
    runtime: Runtime | Mapping[str, Any] | None = None,
    slo: Slo | Mapping[str, Any] | None = None,
    observed: Mapping[str, Any] | None = None,
    output: str | Path | None = None,
) -> dict[str, Any]:
    """Return the Case as JSON-ready data; write only when ``output`` is given."""
    case = build_case(
        report,
        machine=machine,
        model=model,
        workload=workload,
        runtime=runtime,
        slo=slo,
        observed=observed,
    )
    payload = case.to_dict()
    if output is not None:
        Path(output).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    return payload


def _timing_path(value: Any, path: str = "") -> str | None:
    """Locate a field that would leak a duration into a prediction request.

    Declared hardware topology (``machine.topology``) carries device launch and
    link latency as hardware facts, not measurements; it is exempt.
    """
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            if child == "machine.topology" or child.startswith("machine.topology."):
                continue
            low = str(key).lower()
            if low in _FORBIDDEN_KEYS or low.startswith(_TIMING_PREFIXES):
                return child
            found = _timing_path(item, child)
            if found:
                return found
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found = _timing_path(item, f"{path}[{index}]")
            if found:
                return found
    return None


def strip_timings(value: Any) -> Any:
    """Return a copy with measured/predicted duration fields removed."""
    if isinstance(value, Mapping):
        if value.get("kind") in _OBSERVATION_KINDS and "value" in value:
            return None
        return {
            str(key): strip_timings(item)
            for key, item in value.items()
            if str(key).lower() not in _FORBIDDEN_KEYS
            and not str(key).lower().startswith(_TIMING_PREFIXES)
        }
    if isinstance(value, list):
        stripped = [strip_timings(item) for item in value]
        return [item for item in stripped if item is not None]
    if isinstance(value, tuple):
        stripped = (strip_timings(item) for item in value)
        return tuple(item for item in stripped if item is not None)
    return value


def select_case_rank(root: str | Path, rank: str | int = "auto") -> tuple[RankSource, dict[str, Any]]:
    """Select one Case measurement rank without changing discovery strictness."""
    sources = discover_rank_sources(root, source="auto")
    if not sources:
        raise ProfilerUsageError("export-sim-case: no profiling rank sources")
    ordered = sorted(
        sources,
        key=lambda item: (
            item.rank_index is None,
            item.rank_index if item.rank_index is not None else 0,
            item.rank_id,
        ),
    )
    selected = ordered[0] if str(rank) == "auto" else resolve_ranks(sources, [rank])[0]
    return selected, {
        "selected_rank": selected.rank_id,
        "available_ranks": [item.rank_id for item in ordered],
        "selection_basis": "auto_lowest_numeric_rank" if str(rank) == "auto" else "explicit",
    }


__all__ = [
    "OBSERVED_METRICS",
    "OBSERVED_PROFILE_SCHEMA",
    "build_case",
    "export_sim_case",
    "observed_profile_from_report",
    "select_case_rank",
    "strip_timings",
    "traces_with_data",
]
