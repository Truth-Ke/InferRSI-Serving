"""Compare profiler cohort aggregates with a declared Sim structure.

[Role] Consume the published ``metax-profile-cohort/1`` aggregates and the
  profiler's ``metax-profile-structure-mapping-report/1`` cohort details, verify
  tensor and physical identity against an optional timing-free Sim structure,
  and emit the shared ``metax-sim.cohort-comparison/1`` envelope.
[Invariants] Observed durations are comparison payload, never a prediction or a
  target-selection key.  A cohort is not priced unless tensor identity and
  physical identity both match.  When the full-model evaluator is absent the
  row stays unpriced with an explicit reason; no number is invented.
[Timeouts & Locks] Bounded JSON reads; no device, Engine or lock.
[Side-Effect Policy] Read-only.  The caller owns output writing.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

from metax_mindie.contracts import (
    MODEL_STRUCTURE, PROFILE_COHORT, PROFILE_REPORT,
    PROFILE_STRUCTURE_MAPPING_REPORT, SIM_COHORT_COMPARISON,
    validate_cohort_comparison,
)

from .providers import read_document

MAPPING_REPORT_SCHEMA = PROFILE_STRUCTURE_MAPPING_REPORT
PRICING_DEFERRED = "full_model_evaluator_deferred"
_IDENTITY_MISSING = "cohort_identity_details_missing"


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False, default=str)


def _read_source(source: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    if isinstance(source, (str, Path)):
        payload, digest = read_document(source)
        origin = {"kind": "cohort_source_file", "sha256": digest,
                  "path": str(Path(source))}
    elif isinstance(source, Mapping):
        payload = dict(source)
        origin = {"kind": "in_memory", "label": "cohort_source"}
    else:
        raise ValueError("cohort_comparison_source_required")
    if not isinstance(payload, Mapping):
        raise ValueError("cohort_comparison_source_requires_object")
    return dict(payload), origin


def _extract_mapping(payload: Mapping[str, Any],
                     origin: dict[str, Any]) -> tuple[dict[str, Any],
                                                       dict[str, Any]]:
    """Return the structure-mapping block plus a source descriptor."""
    schema = payload.get("schema", payload.get("schema_version"))
    if schema == MAPPING_REPORT_SCHEMA:
        return dict(payload), {**origin, "kind": "structure_mapping_report"}
    if schema == PROFILE_REPORT:
        mapping = payload.get("structure_mapping")
        if isinstance(mapping, Mapping):
            return dict(mapping), {
                **origin, "kind": "profile_report_structure_mapping"}
        return {
            "cohorts": list(payload.get("cohorts") or ()),
            "windows": [],
            "graph_id": None,
        }, {**origin, "kind": "profile_report_cohorts_only"}
    if "cohorts" in payload or "windows" in payload:
        return dict(payload), {**origin, "kind": "cohort_document"}
    raise ValueError(
        "cohort_comparison_requires_profile_report_or_structure_mapping")


def _cohorts(mapping: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    declared = list(mapping.get("cohorts") or ())
    if declared:
        return [row for row in declared if isinstance(row, Mapping)]
    rows = []
    for window in mapping.get("windows") or ():
        if not isinstance(window, Mapping):
            continue
        rows.extend(row for row in window.get("cohorts") or ()
                    if isinstance(row, Mapping))
    return rows


def _details(mapping: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    details: dict[str, Mapping[str, Any]] = {}
    for window in mapping.get("windows") or ():
        if not isinstance(window, Mapping):
            continue
        for row in window.get("cohort_details") or ():
            if not isinstance(row, Mapping):
                continue
            cohort_id = row.get("cohort_id")
            if isinstance(cohort_id, str):
                details[cohort_id] = row
    return details


def _cohort_record(row: Mapping[str, Any]) -> dict[str, Any]:
    schema = row.get("schema", row.get("schema_version"))
    if schema != PROFILE_COHORT:
        raise ValueError(
            f"cohort_schema_invalid:{schema!r}:expected:{PROFILE_COHORT}")
    cohort_id = row.get("id", row.get("cohort_id"))
    node_ids = row.get("node_ids", row.get("target_ids"))
    call_count = row.get("call_count")
    if not isinstance(cohort_id, str) or not cohort_id:
        raise ValueError("cohort_id_required")
    if not isinstance(node_ids, (list, tuple)) or not node_ids:
        raise ValueError(f"cohort_node_ids_required:{cohort_id}")
    if isinstance(call_count, bool) or not isinstance(call_count, int) \
            or call_count < 0:
        raise ValueError(f"cohort_call_count_invalid:{cohort_id}")
    return {
        "id": cohort_id,
        "cohort_id": cohort_id,
        "node_ids": [str(item) for item in node_ids],
        "call_count": call_count,
        "mean_ns": row.get("mean_ns"),
        "p50_ns": row.get("p50_ns"),
        "activity_sum_ns": row.get("activity_sum_ns"),
        "busy_union_ns": row.get("busy_union_ns"),
    }


def _structure_nodes(structure: Mapping[str, Any]) -> tuple[
        str | None, dict[str, Mapping[str, Any]]]:
    schema = structure.get("schema")
    if schema not in (None, MODEL_STRUCTURE):
        raise ValueError(
            f"cohort_structure_schema_invalid:{schema!r}")
    nodes = structure.get("nodes")
    if not isinstance(nodes, (list, tuple)):
        raise ValueError("cohort_structure_nodes_required")
    by_id = {}
    for node in nodes:
        if not isinstance(node, Mapping):
            continue
        node_id = node.get("node_id", node.get("id"))
        if isinstance(node_id, str):
            by_id[node_id] = node
    return structure.get("graph_id"), by_id


def _node_tensor_key(node: Mapping[str, Any]) -> Any:
    """The profiler's tensor-contract key for one declared node.

    The profiler keys a cohort by ``[[input shapes, dtypes, layouts],
    [output shapes, dtypes, layouts]]``.  Sim declares the same values on the
    node's ``inputs``/``outputs``; its semantic ``contract`` is a different
    record and is not substituted for tensor identity.
    """
    inputs = node.get("inputs")
    outputs = node.get("outputs")
    if not isinstance(inputs, (list, tuple)) or not isinstance(
            outputs, (list, tuple)):
        return node.get("contract")
    def side(rows):
        return [
            [item.get("shape") for item in rows],
            [item.get("dtype") for item in rows],
            [item.get("layout") for item in rows],
        ]
    return [side(inputs), side(outputs)]


def _identity(row: Mapping[str, Any], detail: Mapping[str, Any] | None,
              *, graph_id: str | None, structure_graph_id: str | None,
              nodes: Mapping[str, Mapping[str, Any]] | None,
              graph_matches: bool | None) -> tuple[str, list[str], str]:
    """Return (identity_status, problems, predicted_reason)."""
    if nodes is None:
        return "not_checked", [], "structure_declaration_required"
    if graph_matches is False:
        return "mismatched", ["cohort_graph_id_mismatch"], PRICING_DEFERRED
    if detail is None:
        return "not_checked", [], _IDENTITY_MISSING
    tensor = detail.get("contract")
    physical = detail.get("physical_signature")
    expected_work = detail.get("physical_work_per_instance")
    problems: list[str] = []
    for node_id in row["node_ids"]:
        node = nodes.get(node_id)
        if node is None:
            problems.append(f"cohort_target_not_declared:{node_id}")
            continue
        if physical is not None and node.get("physical_signature") != physical:
            problems.append(f"cohort_physical_signature_mismatch:{node_id}")
        if expected_work is not None and _canonical(
                node.get("physical_work")) != _canonical(expected_work):
            problems.append(f"cohort_physical_work_mismatch:{node_id}")
        if tensor is not None and _canonical(
                _node_tensor_key(node)) != _canonical(tensor):
            problems.append(f"cohort_tensor_contract_mismatch:{node_id}")
    if problems:
        return "mismatched", problems, PRICING_DEFERRED
    return "matched", [], PRICING_DEFERRED


def compare_cohorts(source: Any, *, structure: Any = None) -> dict[str, Any]:
    """Emit the shared ``metax-sim.cohort-comparison/1`` document."""
    payload, origin = _read_source(source)
    mapping, source_info = _extract_mapping(payload, origin)
    if structure is None:
        structure_payload = None
    elif isinstance(structure, Mapping):
        structure_payload = dict(structure)
    else:
        structure_payload, structure_digest = read_document(structure)
        if not isinstance(structure_payload, Mapping):
            raise ValueError("cohort_structure_requires_object")
        structure_payload = dict(structure_payload)
        source_info["structure_sha256"] = structure_digest
    declared_graph_id = mapping.get("graph_id")
    if structure_payload is not None:
        structure_graph_id, nodes = _structure_nodes(structure_payload)
        graph_matches = (
            None if declared_graph_id is None or structure_graph_id is None
            else declared_graph_id == structure_graph_id)
    else:
        structure_graph_id, nodes = None, None
        graph_matches = None
    details = _details(mapping)
    rows = []
    counts: dict[str, int] = {}
    for raw in _cohorts(mapping):
        cohort = _cohort_record(raw)
        detail = details.get(cohort["id"])
        status, problems, predicted_reason = _identity(
            cohort, detail, graph_id=declared_graph_id,
            structure_graph_id=structure_graph_id, nodes=nodes,
            graph_matches=graph_matches)
        counts[status] = counts.get(status, 0) + 1
        rows.append({
            **cohort,
            "observed": {
                "mean_ns": cohort["mean_ns"],
                "p50_ns": cohort["p50_ns"],
                "activity_sum_ns": cohort["activity_sum_ns"],
                "busy_union_ns": cohort["busy_union_ns"],
                "activity_sum_is_not_wall_clock": True,
            },
            "tensor_identity": (None if detail is None
                                else detail.get("contract")),
            "physical_identity": (None if detail is None
                                  else detail.get("physical_signature")),
            "physical_work_per_instance": (
                None if detail is None
                else detail.get("physical_work_per_instance")),
            "identity_status": status,
            "identity_problems": problems,
            "predicted_ns": None,
            "predicted_reason": predicted_reason,
            "pricing_status": "deferred",
            "pricing_reason": PRICING_DEFERRED,
        })
    document = {
        "schema": SIM_COHORT_COMPARISON,
        "status": ("incomparable" if counts.get("mismatched")
                   else "descriptive_only"),
        "graph_id": declared_graph_id,
        "structure": {
            "declared": structure_payload is not None,
            "graph_id": structure_graph_id,
            "graph_id_matches": graph_matches,
            "identity_checked": nodes is not None,
        },
        "source": source_info,
        "cohorts": rows,
        "pricing": {
            "status": "deferred",
            "reason": PRICING_DEFERRED,
            "detail": (
                "Sim verifies tensor and physical identity and reports observed "
                "cohort statistics; a full-model evaluator that would price a "
                "cohort is not delivered, so predicted_ns stays null with a "
                "reason. Observed durations never enter prediction."),
        },
        "semantics": {
            "identity": "tensor_and_physical_identity_must_match_to_price",
            "observed": "activity_sum_ns_is_not_wall_clock",
            "multiplicity": "window_counts_are_not_step_counts",
            "pricing": "explicitly_deferred_not_fabricated",
        },
    }
    problems = validate_cohort_comparison(document)
    if problems:
        raise ValueError(
            "cohort_comparison_document_invalid:" + "; ".join(problems))
    return document


__all__ = [
    "MAPPING_REPORT_SCHEMA", "PRICING_DEFERRED", "compare_cohorts",
]
