"""Descriptive model comparisons with explicit workload/timing boundaries.

[Role] Assemble measured step spans, independent predictions and cost leaders.
[Invariants] Capture spans and activity sums never become step latency. Unknown
  conditions remain unknown. Signed cancellation cannot hide absolute residual.
  No fitting occurs.
[Timeouts & Locks] Finite, already aggregated records; no waits or locks.
[Side-Effect Policy] Pure report construction; no devices, files or calibration.
"""
from __future__ import annotations

from copy import deepcopy
import math

SCHEMA = "metax-sim.model-scoreboard/1"
CONDITION_FIELDS = (
    "model", "hardware", "parallel", "phase", "tokens", "context", "sequences",
    "precision", "branch",
)


def gap(predicted, observed):
    """Keep signed and absolute errors, with the observed value as denominator."""
    if not all(math.isfinite(value) and value >= 0
               for value in (predicted, observed)):
        raise ValueError("scoreboard_times_must_be_finite_nonnegative")
    delta = predicted - observed
    return {
        "signed_gap_ms": delta, "absolute_gap_ms": abs(delta),
        "signed_gap_percent": 100 * delta / observed if observed else None,
        "absolute_gap_percent": 100 * abs(delta) / observed if observed else None,
    }


def _differences(observed, predicted, path=""):
    if isinstance(observed, dict) and isinstance(predicted, dict):
        return [
            item
            for key in sorted(observed.keys() | predicted.keys())
            for item in _differences(observed.get(key), predicted.get(key),
                                     f"{path}.{key}" if path else key)
        ]
    return [] if observed == predicted else [{
        "field": path, "observed": observed, "predicted": predicted,
    }]


def _unknowns(value, path):
    if value is None or value == {} or value == []:
        return [path]
    if isinstance(value, dict):
        return [item for key, nested in value.items()
                for item in _unknowns(nested, f"{path}.{key}")]
    if isinstance(value, (list, tuple)):
        return [item for index, nested in enumerate(value)
                for item in _unknowns(nested, f"{path}[{index}]")]
    return []


def step_comparison(entry):
    """Compare one observed step with one independent prediction.

    A comparison is ``conditional`` only when conditions, boundary and
    comparison scope match exactly.  Otherwise it is explicitly
    ``incomparable`` or ``unavailable``; no error is filled with zero.
    """
    observed, predicted = entry["observed"], entry.get("predicted", {})
    measured, simulated = observed.get("step"), predicted.get("step")
    result = {
        "status": "unavailable",
        "observed_ms": measured.get("duration_ms") if measured else None,
        "predicted_ms": simulated.get("duration_ms") if simulated else None,
        "observed_boundary": measured.get("boundary") if measured else None,
        "predicted_boundary": simulated.get("boundary") if simulated else None,
        "signed_gap_ms": None, "absolute_gap_ms": None,
        "signed_gap_percent": None, "absolute_gap_percent": None,
        "formal_accuracy": "not_assessed",
    }
    if result["observed_ms"] is None or result["predicted_ms"] is None:
        result["reasons"] = (
            ([] if result["observed_ms"] is not None else
             observed.get("unavailable_reasons", ["measured_step_not_identified"]))
            + ([] if result["predicted_ms"] is not None else
               predicted.get("unavailable_reasons",
                             ["matching_prediction_not_available"])))
        return result
    if predicted.get("identity_issues"):
        return {**result, "status": "incomparable",
                "reasons": predicted["identity_issues"]}
    left, right = observed.get("conditions", {}), predicted.get("conditions", {})
    unknown = sorted({item for key in CONDITION_FIELDS
                      for side in (left, right)
                      for item in _unknowns(side.get(key), key)})
    differences = [item for key in CONDITION_FIELDS
                   for item in _differences(left.get(key), right.get(key), key)]
    if unknown or differences:
        return {**result, "status": "incomparable",
                "reasons": [f"unknown_condition:{key}" for key in unknown]
                           + [f"condition_mismatch:{item['field']}"
                              for item in differences],
                "condition_differences": differences}
    if (not measured.get("comparison_scope")
            or measured["comparison_scope"] != simulated.get("comparison_scope")):
        return {**result, "status": "incomparable",
                "reasons": ["step_comparison_scope_mismatch"]}
    assumptions = list(entry.get("assumptions", ())) \
        + list(predicted.get("assumptions", ()))
    if measured["boundary"] != simulated["boundary"]:
        relation = entry.get("boundary_relation", {})
        if (relation.get("observed") != measured["boundary"]
                or relation.get("predicted") != simulated["boundary"]
                or not relation.get("assumptions")):
            return {**result, "status": "incomparable",
                    "reasons": ["timing_boundary_relation_not_declared"]}
        assumptions.extend(relation["assumptions"])
    return {
        **result, "status": "conditional", "reasons": [],
        "comparison_scope": measured["comparison_scope"],
        "assumptions": assumptions,
        **gap(result["predicted_ms"], result["observed_ms"]),
    }


def _leaders(rows, top):
    ordered = sorted(rows, key=lambda row: (-row["duration_ms"], row["name"]))
    return deepcopy(ordered[:top])


def model_scoreboard(entries, *, top=5):
    """Report actual coverage; never rank models or fill missing error with zero."""
    if top < 1:
        raise ValueError("scoreboard_top_must_be_positive")
    models, references = [], []
    for entry in entries:
        comparison = step_comparison(entry)
        destination = references if entry.get("role") == "reference" else models
        destination.append({
            "id": entry["id"], "label": entry.get("label", entry["id"]),
            "role": entry.get("role", "requested_model"),
            "observed": deepcopy(entry["observed"]),
            "predicted": deepcopy(entry.get("predicted", {})),
            "step_comparison": comparison,
            "observed_top": _leaders(entry["observed"].get("groups", ()), top),
            "predicted_top": _leaders(
                entry.get("predicted", {}).get("groups", ()), top),
            "sources": deepcopy(entry.get("sources", [])),
            "limitations": list(entry.get("limitations", [])),
        })
    compared = [row["step_comparison"] for row in models
                if row["step_comparison"]["status"] == "conditional"]
    return {
        "schema": SCHEMA,
        "accuracy_policy": (
            "descriptive_conditioned_comparison_not_heldout_validation; "
            "unknown_conditions_are_incomparable; missing_is_not_zero_error"),
        "models": models, "references": references,
        "coverage": {
            "models": len(models),
            "conditional_step_comparisons": len(compared),
            "unavailable_or_incomparable": len(models) - len(compared),
        },
        "descriptive_residuals": {
            "scope": "single_value_step_comparisons_only_not_model_ranking",
            "signed_gap_ms": (math.fsum(row["signed_gap_ms"] for row in compared)
                              if compared else None),
            "absolute_gap_ms": (math.fsum(row["absolute_gap_ms"] for row in compared)
                                if compared else None),
        },
        "interpretation": {
            "accuracy": ("descriptive_conditioned_comparison_not_heldout_validation"),
            "cost_leaders": ("activity_and_isolated_costs_are_not_additive_"
                             "wall_span_components"),
            "missing": "unavailable_is_not_zero_error_and_never_blocks_simulation",
        },
    }


def prediction_from_probe(probe, *, conditions, comparison_scope):
    """Adapt a prediction probe's actual graph and isolated ledger."""
    if probe.get("status") != "modeled":
        return {"status": probe.get("status", "unknown"),
                "conditions": conditions, "failure": deepcopy(probe),
                "unavailable_reasons": [
                    probe.get("error", probe.get("reason",
                                                 "prediction_not_modeled"))]}
    graph, identity = probe.get("graph"), probe.get("execution_identity", {})
    actual = identity.get("conditions", {})
    issues = []
    if not identity:
        issues.append("prediction_execution_identity_not_retained")
    else:
        if identity.get("effective_case_key") != probe["effective_case_key"]:
            issues.append("prediction_execution_case_key_mismatch")
        if actual.get("parallel") != probe.get("parallel"):
            issues.append("prediction_execution_parallel_mismatch")
        issues.extend(f"prediction_label_mismatch:{item['field']}"
                      for item in _differences(conditions, actual))
    return {
        "status": "modeled", "conditions": deepcopy(actual),
        "claimed_conditions": deepcopy(conditions),
        "execution_identity": deepcopy(identity), "identity_issues": issues,
        "runtime": deepcopy(probe["runtime"]),
        "runtime_integrity": deepcopy(probe.get("runtime_integrity")),
        "case_key": probe["effective_case_key"],
        "step": ({"duration_ms": graph["duration_ms"],
                  "boundary": graph["boundary"],
                  "comparison_scope": comparison_scope,
                  "statistic": "deterministic_prediction"}
                 if graph else None),
        "isolated_sum_ms": probe["costs"]["operator_sum_ms"],
        "groups": [
            {"name": row["recipe"], "family": row["family"],
             "duration_ms": row["isolated_ms"],
             "occurrences": row["occurrences"],
             "boundary": "sum_of_isolated_device_programs",
             "statistic": "sum", "aggregation": "sum",
             "scope": "declared_model_probe"}
            for row in probe["costs"]["families"]
        ],
        "execution": ({key: graph[key] for key in ("live_tasks", "live_programs")}
                      if graph else {}),
        "unavailable_reasons": [] if graph else ["prediction_has_no_graph_span"],
    }


def _number(value):
    return "unavailable" if value is None else f"{value:.6f}"


def render_markdown(report):
    lines = [
        "# Model timing scoreboard", "",
        "Descriptive comparisons only. Activity sums and isolated costs are not "
        "additive decompositions of a step span.", "",
        "| Model | Observed step ms | Predicted graph ms | Signed gap ms | "
        "Absolute gap ms | Status |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in report["models"] + report.get("references", []):
        pair = row["step_comparison"]
        lines.append(
            f"| {row['label']} | {_number(pair['observed_ms'])} | "
            f"{_number(pair['predicted_ms'])} | {_number(pair['signed_gap_ms'])} | "
            f"{_number(pair['absolute_gap_ms'])} | {pair['status']} |")
        for reason in pair.get("reasons", ()):
            lines.append(f"- {row['label']}: {reason}")
    return "\n".join(lines) + "\n"


__all__ = [
    "CONDITION_FIELDS", "SCHEMA", "gap", "model_scoreboard",
    "prediction_from_probe", "render_markdown", "step_comparison",
]
