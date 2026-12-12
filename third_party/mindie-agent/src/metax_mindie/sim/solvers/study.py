"""Candidate/probe study over the physical evaluator.

[Role] Evaluate explicit candidate cases and named geometry probes, retain
  every failure and rank modeled rows within equal declared work.
[Invariants] A ranking is a predicted order, not measured accuracy or a global
  optimum.  Each row is produced by the same evaluator contract.  Failures stay
  visible; missing values stay ``None``.  Serving uses the case's actual
  requests separately from synthetic probes.
[Timeouts & Locks] Finite evaluation budget; no threads.
[Side-Effect Policy] Calls the supplied evaluators; no I/O.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from hashlib import sha256
import json

from ..schema.case import Case, parse_case
from ..unmodeled import assert_timing_supported

SCHEMA = "metax-sim.study/1"


def case_fingerprint(value) -> str:
    """Content identity of one declared Case (timing-free inputs only)."""
    return "sha256:" + sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()


def _merge(base: Mapping, updates: Mapping) -> dict:
    result = deepcopy(dict(base))
    for key, value in updates.items():
        if (isinstance(value, Mapping) and isinstance(result.get(key), Mapping)):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def case_with_overrides(raw: Mapping, updates: Mapping) -> dict:
    """Apply study candidate overrides exactly as the solver will."""
    return _merge(raw, updates)


def _total(row: Mapping) -> float | None:
    for key in ("duration_ms", "total_ms", "operator_sum_ms", "step_ms"):
        value = row.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _normalize_row(row: Mapping) -> dict:
    result = deepcopy(dict(row))
    result.setdefault("status", "modeled" if _total(result) is not None
                      else "unavailable")
    if result["status"] == "modeled" and _total(result) is None:
        result["status"] = "unavailable"
        result.setdefault("unavailable_reasons",
                          ["evaluator_returned_no_duration"])
    return result


def _families(row: Mapping, top: int) -> list[dict]:
    rows = row.get("families") or row.get("breakdown_by_family") or ()
    normalized = []
    for item in rows:
        if not isinstance(item, Mapping):
            continue
        duration = _total(item)
        if duration is None:
            continue
        normalized.append({
            "name": str(item.get("name") or item.get("family")
                        or item.get("recipe") or "unattributed"),
            "duration_ms": duration,
            "occurrences": item.get("occurrences"),
        })
    normalized.sort(key=lambda item: (-item["duration_ms"], item["name"]))
    return normalized[:top]


def _rankings(evaluations: Sequence[Mapping]) -> list[dict]:
    by_probe: dict[str, list[Mapping]] = {}
    for row in evaluations:
        if row.get("status") == "modeled":
            by_probe.setdefault(str(row.get("probe")), []).append(row)
    rankings = []
    for probe, rows in sorted(by_probe.items()):
        ordered = sorted(
            rows, key=lambda row: (_total(row) if _total(row) is not None
                                   else float("inf"),
                                   str(row.get("candidate"))))
        rankings.append({
            "probe": probe,
            "metric": "predicted_duration_ms_lower_is_better",
            "order": [row.get("candidate") for row in ordered],
            "rows": [{"candidate": row.get("candidate"),
                      "duration_ms": _total(row)} for row in ordered],
            "interpretation": ("predicted_order_within_equal_declared_work_"
                              "not_measured_accuracy_or_global_optimum"),
        })
    return rankings


def study(
    candidates: Sequence[Mapping],
    probes: Sequence[Mapping],
    evaluate: Callable[[Case, Mapping], Mapping],
    *,
    serving: bool = False,
    serve: Callable[[Case], Mapping] | None = None,
    top_families: int = 12,
    max_evaluations: int = 64,
) -> dict:
    """Evaluate explicit candidate cases and named geometry probes."""
    if not candidates or not probes or top_families < 1:
        raise ValueError(
            "study_requires_candidates_probes_and_positive_family_limit")
    if serving and serve is None:
        raise ValueError("study_serving_requires_serve_evaluator")
    if len(candidates) * (len(probes) + int(serving)) > max_evaluations:
        raise ValueError("study_evaluation_budget_exceeded")
    for items, kind in ((candidates, "candidate"), (probes, "probe")):
        if any(not isinstance(item.get("id"), str) or not item["id"]
               for item in items):
            raise ValueError(f"study_{kind}_requires_nonempty_id")
        if len({item["id"] for item in items}) != len(items):
            raise ValueError(f"duplicate_study_{kind}_id")
    evaluations: list[dict] = []
    candidate_rows: list[dict] = []
    for candidate in candidates:
        name = candidate["id"]
        try:
            unknown = set(candidate) - {"id", "case", "overrides"}
            if unknown:
                raise ValueError(
                    "unknown_study_candidate_fields:"
                    + ",".join(sorted(unknown)))
            if "case" not in candidate:
                raise ValueError("study_candidate_requires_case")
            raw = candidate["case"]
            if candidate.get("overrides"):
                if not isinstance(raw, Mapping):
                    raise ValueError(
                        "study_overrides_require_mapping_case")
                raw = case_with_overrides(raw, candidate["overrides"])
            case = parse_case(raw)
            assert_timing_supported(case, entry="study")
        except (ValueError, TypeError) as exc:
            candidate_rows.append({"id": name, "status": "failed",
                                   "error": str(exc)})
            evaluations.extend({
                "candidate": name, "probe": probe["id"], "status": "failed",
                "error": str(exc), "stage": "case"} for probe in probes)
            continue
        entry = {
            "id": name, "status": "modeled",
            "case_key": case_fingerprint(case.to_dict()),
            "parallel": case.runtime.parallel.to_dict(),
            "model": {"name": case.model.name,
                      "layers": case.model.layers,
                      "attention": case.model.attention,
                      "ffn": case.model.ffn},
        }
        for probe in probes:
            try:
                row = evaluate(case, probe)
                if not isinstance(row, Mapping):
                    raise ValueError(
                        "study_evaluator_must_return_mapping")
            except ValueError as exc:
                row = {"status": "failed", "stage": "probe",
                       "error": str(exc)}
            row = _normalize_row(row)
            if row.get("status") != "modeled":
                entry["status"] = "partial"
            evaluations.append({
                "candidate": name, "probe": probe["id"], **row,
                "families": _families(row, top_families)})
        if serving:
            try:
                result = serve(case)
                if not isinstance(result, Mapping):
                    raise ValueError(
                        "study_serve_must_return_mapping")
                entry["serving"] = deepcopy(dict(result))
                if entry["serving"].get("status") not in (None, "modeled",
                                                          "served"):
                    entry["status"] = "partial"
            except ValueError as exc:
                entry["status"] = "partial"
                entry["serving"] = {"status": "failed", "error": str(exc)}
        candidate_rows.append(entry)
    succeeded = sum(row["status"] == "modeled" for row in evaluations)
    failures = any(row["status"] != "modeled" for row in candidate_rows)
    return {
        "schema": SCHEMA,
        "status": ("partial" if succeeded else "failed") if failures else "completed",
        "level": "operators",
        "evaluations": evaluations,
        "candidates": candidate_rows,
        "evaluation_boundary": {
            "plan_selection": "reselected_case_per_candidate",
            "comparison": "one_complete_candidate_evaluation_per_row",
            "serving": "actual_case_requests_separate_from_probe_geometry",
        },
        "rankings": _rankings(evaluations),
        "summary": {"modeled": succeeded,
                    "failed": len(evaluations) - succeeded,
                    "candidate_count": len(candidates),
                    "probe_count": len(probes)},
        "invalid_evaluations": sum(row.get("status") == "invalid"
                                   for row in evaluations),
        "interpretation": {
            "rankings": ("predicted_order_within_equal_declared_work_not_"
                         "measured_accuracy_or_global_optimum"),
            "validation": "independent_accuracy_report_no_measurement_admission_gate",
        },
    }


__all__ = ["SCHEMA", "case_fingerprint", "case_with_overrides", "study"]
