"""Typed field authorities for shared documents whose payload is a mapping.

Only documents that cross a module boundary live here.  Each entry is the one
place that defines the required field set and the producer/consumer validation
used by the parity gate and tests.  Producers either construct the dataclass or
call the validator at their boundary; consumers do the same.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping, Optional

from . import schema
from .observation import Observation

#: ``metax-profile-report/1`` is an envelope: ``kind`` selects the required
#: payload.  A consumer may dispatch on ``schema`` + ``kind`` alone.
PROFILE_REPORT_FIELDS: dict[str, tuple[str, ...]] = {
    "analysis": (
        "generated_at", "root", "unit", "case", "env", "window", "revision",
        "provenance", "gaps", "options", "sources", "observations",
        "aggregates", "groups", "scene", "step_accounting",
        "window_accounting", "semantic_block_breakdown", "structure_mapping",
        "cohorts", "records_artifact", "summary", "warnings",
    ),
    "inventory": (
        "generated_at", "root", "source_filter", "options",
        "category_patterns", "sources", "summary", "warnings",
    ),
    "compare": (
        "generated_at", "status", "before", "after", "options",
        "comparability", "comparison", "groups", "summary", "warnings",
    ),
}
PROFILE_REPORT_KINDS = tuple(PROFILE_REPORT_FIELDS)


def _problems(doc: Any, expected_schema: str, required: Iterable[str]) -> list[str]:
    if not isinstance(doc, Mapping):
        return [f"expected a mapping for {expected_schema}, got {type(doc).__name__}"]
    problems: list[str] = []
    declared = doc.get("schema", doc.get("schema_version"))
    if declared != expected_schema:
        problems.append(f"expected schema {expected_schema!r}, got {declared!r}")
    missing = sorted(set(required) - set(doc))
    if missing:
        problems.append(f"missing required fields: {', '.join(missing)}")
    return problems


def validate_profile_report(doc: Any) -> list[str]:
    """Validate the report envelope and every embedded observation."""
    problems = _problems(doc, schema.PROFILE_REPORT, ("kind",))
    if problems:
        return problems
    kind = doc.get("kind")
    if kind not in PROFILE_REPORT_FIELDS:
        return [
            f"unknown report kind {kind!r}; expected one of {PROFILE_REPORT_KINDS}"
        ]
    problems.extend(_problems(doc, schema.PROFILE_REPORT, PROFILE_REPORT_FIELDS[kind]))
    for index, row in enumerate(doc.get("observations") or ()):
        try:
            Observation.from_dict(dict(row))
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"observations[{index}] invalid: {exc}")
    return problems


class ProfileReport:
    """Constructor/validator for the shared report envelope."""

    SCHEMA = schema.PROFILE_REPORT
    KINDS = PROFILE_REPORT_KINDS

    @classmethod
    def create(cls, kind: str, **fields: Any) -> dict[str, Any]:
        if kind not in PROFILE_REPORT_FIELDS:
            raise ValueError(f"unknown report kind {kind!r}")
        document = {"schema": cls.SCHEMA, "kind": kind, **fields}
        problems = validate_profile_report(document)
        if problems:
            raise ValueError("invalid profile report: " + "; ".join(problems))
        return document

    @classmethod
    def validate(cls, doc: Any) -> list[str]:
        return validate_profile_report(doc)


@dataclass
class ObservedProfile:
    """Shared ``metax-observed-profile/1`` wrapper around measured observations."""

    observations: list[Observation] = field(default_factory=list)
    basis: str = "unavailable"
    invariants: dict[str, Any] = field(default_factory=dict)
    schema: str = schema.OBSERVED_PROFILE

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ObservedProfile":
        return cls(
            observations=[
                item if isinstance(item, Observation) else Observation.from_dict(dict(item))
                for item in data.get("observations", ()) or ()
            ],
            basis=str(data.get("basis", "unavailable")),
            invariants=dict(data.get("invariants") or {}),
            schema=data.get("schema", schema.OBSERVED_PROFILE),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "basis": self.basis,
            "observations": [item.to_dict() for item in self.observations],
            "invariants": dict(self.invariants),
        }

    def validate(self) -> list[str]:
        problems: list[str] = []
        if self.schema != schema.OBSERVED_PROFILE:
            problems.append(f"unexpected schema {self.schema!r}")
        if self.basis not in {"report_observations", "report_aggregates", "unavailable"}:
            problems.append(f"unexpected basis {self.basis!r}")
        if not self.observations:
            problems.append("observed profile carries no observations")
        return problems


def validate_observed_profile(doc: Any) -> list[str]:
    if not isinstance(doc, Mapping):
        return ["observed profile must be a mapping"]
    try:
        return ObservedProfile.from_dict(doc).validate()
    except (KeyError, TypeError, ValueError) as exc:
        return [f"observed profile invalid: {exc}"]


def validate_observation(doc: Any) -> list[str]:
    """Validate one ``metax-bench-observation/2`` document at a boundary.

    The optional ``clock_operator``, ``kv_len_contract`` and
    ``training_manifest_sha256`` fields are validated when present; a producer
    that has no evidence yet leaves them ``None`` (the dataclass default), so
    the field is visibly absent rather than guessed.
    """
    if not isinstance(doc, Mapping):
        return [f"expected an observation mapping, got {type(doc).__name__}"]
    problems: list[str] = []
    declared = doc.get("schema", doc.get("schema_version"))
    if declared != schema.BENCH_OBSERVATION:
        problems.append(
            f"expected schema {schema.BENCH_OBSERVATION!r}, got {declared!r}"
        )
    try:
        observation = Observation.from_dict(dict(doc))
    except (KeyError, TypeError, ValueError) as exc:
        problems.append(f"invalid observation: {exc}")
        return problems
    if observation.qualified is False and not observation.qualification_reason:
        problems.append(
            "unqualified observation requires a non-empty qualification_reason"
        )
    return problems


#: ``metax-sim.cohort-comparison/1`` is an envelope over cohort comparison
#: rows.  It may carry one flat ``cohorts`` list or group rows per window.
COHORT_COMPARISON_FIELDS: tuple[str, ...] = ("schema",)
COHORT_COMPARISON_ROW_CARRIERS: tuple[str, ...] = ("cohorts", "windows")
#: Canonical row identity keys.  The validator also accepts the producer
#: aliases cohort_id/target_ids and event_count.
COHORT_COMPARISON_ROW_FIELDS: tuple[str, ...] = ("id", "node_ids", "call_count")


def _cohort_row_problems(row: Any, path: str) -> list[str]:
    if not isinstance(row, Mapping):
        return [f"{path} must be an object"]
    problems: list[str] = []
    identity = row.get("id", row.get("cohort_id"))
    if not isinstance(identity, str) or not identity:
        problems.append(f"{path} missing cohort id")
    members = row.get("node_ids", row.get("target_ids"))
    if not isinstance(members, (list, tuple)) or not members:
        problems.append(f"{path} missing node_ids")
    observed = row.get("observed")
    call_count = row.get("call_count", row.get("event_count"))
    if call_count is None and isinstance(observed, Mapping):
        call_count = observed.get("event_count")
    if isinstance(call_count, bool) or not isinstance(call_count, int) or call_count < 0:
        problems.append(f"{path} missing a non-negative call_count")
    predicted = row.get("predicted_ns")
    if predicted is not None:
        if isinstance(predicted, bool) or not isinstance(predicted, (int, float)):
            problems.append(f"{path} predicted_ns must be numeric")
        # Plan §6: a cohort is priced only when tensor and physical identity
        # both agree.  The aliases cover the shared Cohort style
        # (tensor_identity/physical_identity) and a Sim declaration style
        # (contract/physical_signature).
        tensor = row.get("tensor_identity", row.get("contract"))
        physical = row.get("physical_identity", row.get("physical_signature"))
        if tensor in (None, "", {}) or physical in (None, "", {}):
            problems.append(
                f"{path} is priced without matching tensor and physical identity"
            )
    elif "predicted_ns" in row and not row.get("predicted_reason"):
        problems.append(f"{path} has predicted_ns=null without predicted_reason")
    return problems


def validate_cohort_comparison(doc: Any) -> list[str]:
    """Validate a ``metax-sim.cohort-comparison/1`` document.

    Required: ``schema`` plus at least one row carrier.  Rows may be flat
    ``cohorts`` or per-window ``windows[].cohorts``.  A row keeps the observed
    cohort identity (``id``/``cohort_id``, ``node_ids``/``target_ids``,
    call count) and may add pricing fields; a priced row must declare both
    identities, and an absent price must carry a reason.
    """
    problems = _problems(doc, schema.SIM_COHORT_COMPARISON, ())
    if problems:
        return problems
    carriers = [key for key in COHORT_COMPARISON_ROW_CARRIERS if key in doc]
    if not carriers:
        return [
            "missing required field: one of "
            + ", ".join(COHORT_COMPARISON_ROW_CARRIERS)
        ]
    for carrier in carriers:
        value = doc.get(carrier)
        if not isinstance(value, (list, tuple)):
            problems.append(f"{carrier} must be a list")
            continue
        if carrier == "cohorts":
            rows = [(f"cohorts[{index}]", row) for index, row in enumerate(value)]
        else:
            rows = []
            for window_index, window in enumerate(value):
                path = f"windows[{window_index}]"
                if not isinstance(window, Mapping):
                    problems.append(f"{path} must be an object")
                    continue
                window_rows = window.get("cohorts")
                if not isinstance(window_rows, (list, tuple)):
                    problems.append(f"{path}.cohorts must be a list")
                    continue
                rows.extend(
                    (f"{path}.cohorts[{index}]", row)
                    for index, row in enumerate(window_rows)
                )
        for path, row in rows:
            problems.extend(_cohort_row_problems(row, path))
    return problems


#: Required top-level fields of ``metax-profile-comparison/1``, taken from the
#: real producer (``profiler.compare.compare_profiles``).
PROFILE_COMPARISON_FIELDS: tuple[str, ...] = (
    "schema", "status", "comparable", "partial", "reasons", "limitations",
    "matching", "applicability", "observation_rows", "unpaired_observations",
    "excluded_observations", "structural_reuse", "step_accounting",
    "semantic_blocks", "hierarchy", "operator_sequence", "tables",
)


def validate_profile_comparison(doc: Any) -> list[str]:
    return _problems(doc, schema.PROFILE_COMPARISON, PROFILE_COMPARISON_FIELDS)


@dataclass
class UnmodeledStructureHint:
    """Shared ``metax-unmodeled-structure-hint/1`` document.

    The fields are the producer's actual onboarding payload; a consumer never
    needs a second, documented-only shape.
    """

    observed_kernel_name: Optional[str] = None
    observed_op_type: Optional[str] = None
    observed_abi_summary: Optional[dict[str, Any]] = None
    inferred_subgraph_candidate: Optional[str] = None
    ssot_owner_repo: str = "metax-mindie/sim"
    onboarding_targets: list[str] = field(default_factory=list)
    agent_directive: str = ""
    status: str = "onboarding_required"
    schema: str = schema.UNMODELED_HINT

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "UnmodeledStructureHint":
        return cls(
            observed_kernel_name=data.get("observed_kernel_name"),
            observed_op_type=data.get("observed_op_type"),
            observed_abi_summary=data.get("observed_abi_summary"),
            inferred_subgraph_candidate=data.get("inferred_subgraph_candidate"),
            ssot_owner_repo=str(data.get("ssot_owner_repo", "metax-mindie/sim")),
            onboarding_targets=[str(item) for item in data.get("onboarding_targets", ()) or ()],
            agent_directive=str(data.get("agent_directive", "")),
            status=str(data.get("status", "onboarding_required")),
            schema=data.get("schema", schema.UNMODELED_HINT),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> list[str]:
        problems: list[str] = []
        if self.schema != schema.UNMODELED_HINT:
            problems.append(f"unexpected schema {self.schema!r}")
        if self.status != "onboarding_required":
            problems.append(f"unexpected status {self.status!r}")
        if not self.ssot_owner_repo:
            problems.append("ssot_owner_repo is required")
        if not self.onboarding_targets:
            problems.append("onboarding_targets is required")
        if not self.agent_directive:
            problems.append("agent_directive is required")
        return problems


def validate_unmodeled_hint(doc: Any) -> list[str]:
    if not isinstance(doc, Mapping):
        return ["unmodeled hint must be a mapping"]
    try:
        return UnmodeledStructureHint.from_dict(doc).validate()
    except (TypeError, ValueError) as exc:
        return [f"unmodeled hint invalid: {exc}"]


#: Required top-level fields of the Debugger triage report, taken from the
#: producer (`debugger.cli` / `debugger.triage.engine`).
DEBUG_TRIAGE_REPORT_FIELDS: tuple[str, ...] = (
    "schema", "status", "stack", "sources", "findings", "count",
)
DEBUG_TRIAGE_FINDING_FIELDS: tuple[str, ...] = (
    "code", "title", "domain", "subsystem", "severity", "confidence",
    "source", "line", "excerpt", "matched_pattern", "workarounds",
    "provenance",
)


def validate_debug_triage_report(doc: Any) -> list[str]:
    problems = _problems(doc, schema.DEBUG_TRIAGE_REPORT, DEBUG_TRIAGE_REPORT_FIELDS)
    if problems:
        return problems
    findings = doc.get("findings")
    if not isinstance(findings, list):
        return ["findings must be a list"]
    for index, finding in enumerate(findings):
        if not isinstance(finding, Mapping):
            problems.append(f"findings[{index}] must be an object")
            continue
        missing = sorted(set(DEBUG_TRIAGE_FINDING_FIELDS) - set(finding))
        if missing:
            problems.append(
                f"findings[{index}] missing required fields: {', '.join(missing)}"
            )
    if doc.get("count") != len(findings):
        problems.append("count does not match findings length")
    return problems


#: Required top-level fields of the canonical Debugger capsule document.
DEBUG_CAPSULE_FIELDS: tuple[str, ...] = (
    "schema", "format_version", "capture", "provenance", "metadata", "inputs",
    "env", "execution", "expected", "observed", "replayable", "pre", "post",
)


def validate_debug_capsule(doc: Any) -> list[str]:
    problems = _problems(doc, schema.DEBUG_CAPSULE, DEBUG_CAPSULE_FIELDS)
    if problems:
        return problems
    expected = doc.get("expected")
    if not isinstance(expected, Mapping) or expected.get("status") != "not_recorded":
        problems.append("expected.status must be 'not_recorded' at capture time")
    observed = doc.get("observed")
    if not isinstance(observed, Mapping) or observed.get("status") not in {
        "outputs_captured", "no_outputs"
    }:
        problems.append("observed.status must be outputs_captured/no_outputs")
    if not isinstance(doc.get("replayable"), bool):
        problems.append("replayable must be a boolean")
    return problems


#: Debugger documents shared with agents.  The production sites are
#: ``debugger.cli`` (decode-code), ``debugger.graph.mxmaca`` (graph/guard) and
#: the shipped triage tables (table input).
DEBUG_TRIAGE_CODE_FIELDS: tuple[str, ...] = ("schema", "entries", "unknown")
DEBUG_TRIAGE_TABLE_FIELDS: tuple[str, ...] = ("schema", "domain", "entries")
DEBUG_GRAPH_FIELDS: tuple[str, ...] = (
    "schema", "status", "reason_code", "detail", "runtime_lib",
    "capabilities", "symbols", "provenance",
)
DEBUG_GRAPH_GUARD_FIELDS: tuple[str, ...] = (
    "schema", "verdict", "require_capture", "availability",
)


def validate_debug_triage_code(doc: Any) -> list[str]:
    return _problems(doc, schema.DEBUG_TRIAGE_CODE, DEBUG_TRIAGE_CODE_FIELDS)


def validate_debug_triage_table(doc: Any) -> list[str]:
    problems = _problems(doc, schema.DEBUG_TRIAGE_TABLE, DEBUG_TRIAGE_TABLE_FIELDS)
    if not problems and not isinstance(doc.get("entries"), list):
        problems.append("entries must be a list")
    return problems


def validate_debug_graph(doc: Any) -> list[str]:
    return _problems(doc, schema.DEBUG_GRAPH, DEBUG_GRAPH_FIELDS)


def validate_debug_graph_guard(doc: Any) -> list[str]:
    problems = _problems(
        doc, schema.DEBUG_GRAPH_GUARD, DEBUG_GRAPH_GUARD_FIELDS)
    if problems:
        return problems
    availability = doc.get("availability")
    if not isinstance(availability, Mapping):
        problems.append("availability must be a graph document")
    else:
        problems.extend(validate_debug_graph(availability))
    return problems


__all__ = [
    "COHORT_COMPARISON_FIELDS",
    "COHORT_COMPARISON_ROW_CARRIERS",
    "COHORT_COMPARISON_ROW_FIELDS",
    "DEBUG_CAPSULE_FIELDS",
    "DEBUG_GRAPH_FIELDS",
    "DEBUG_GRAPH_GUARD_FIELDS",
    "DEBUG_TRIAGE_CODE_FIELDS",
    "DEBUG_TRIAGE_FINDING_FIELDS",
    "DEBUG_TRIAGE_REPORT_FIELDS",
    "DEBUG_TRIAGE_TABLE_FIELDS",
    "ObservedProfile",
    "PROFILE_COMPARISON_FIELDS",
    "PROFILE_REPORT_FIELDS",
    "PROFILE_REPORT_KINDS",
    "ProfileReport",
    "UnmodeledStructureHint",
    "validate_cohort_comparison",
    "validate_debug_capsule",
    "validate_debug_graph",
    "validate_debug_graph_guard",
    "validate_debug_triage_code",
    "validate_debug_triage_report",
    "validate_debug_triage_table",
    "validate_observation",
    "validate_observed_profile",
    "validate_profile_comparison",
    "validate_profile_report",
    "validate_unmodeled_hint",
]
