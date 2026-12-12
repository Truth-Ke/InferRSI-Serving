"""Structure <-> observation mapping: three states + evidence grades + cohorts.

Invariants:
- tensor equality is only a *candidate*, never proof; only explicit occurrence
  evidence or an unambiguous host connection binds.
- observed durations never influence structure identity.

Two schema names are deliberate: ``metax-profile-structure-mapping/1`` is one
attribution row; ``metax-profile-structure-mapping-report/1`` is the aggregate
document produced for a report window set.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional

from . import schema


class MappingState(str, Enum):
    MATCHED = "matched"
    UNMATCHED_OBSERVED = "unmatched_observed"
    UNOBSERVED_DECLARED = "unobserved_declared"


class EvidenceGrade(str, Enum):
    CANDIDATE = "candidate"
    AMBIGUOUS = "ambiguous"
    BOUND = "bound"


@dataclass
class StructureMapping:
    observed_id: str
    node_id: Optional[str]
    state: MappingState
    grade: EvidenceGrade = EvidenceGrade.CANDIDATE
    evidence: list[str] = field(default_factory=list)
    schema: str = schema.PROFILE_STRUCTURE_MAPPING

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StructureMapping":
        return cls(
            observed_id=str(data["observed_id"]),
            node_id=data.get("node_id"),
            state=MappingState(data["state"]),
            grade=EvidenceGrade(data.get("grade", EvidenceGrade.CANDIDATE.value)),
            evidence=[str(item) for item in data.get("evidence", ()) or ()],
            schema=data.get("schema", schema.PROFILE_STRUCTURE_MAPPING),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["state"] = self.state.value
        d["grade"] = self.grade.value
        return d


@dataclass
class Cohort:
    id: str
    node_ids: list[str]
    call_count: int
    mean_ns: Optional[int] = None
    p50_ns: Optional[int] = None
    activity_sum_ns: Optional[int] = None
    busy_union_ns: Optional[int] = None
    schema: str = schema.PROFILE_COHORT

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Cohort":
        return cls(
            id=str(data["id"]),
            node_ids=[str(item) for item in data.get("node_ids", ()) or ()],
            call_count=int(data["call_count"]),
            mean_ns=data.get("mean_ns"),
            p50_ns=data.get("p50_ns"),
            activity_sum_ns=data.get("activity_sum_ns"),
            busy_union_ns=data.get("busy_union_ns"),
            schema=data.get("schema", schema.PROFILE_COHORT),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CohortMapping:
    cohorts: list[Cohort] = field(default_factory=list)
    schema: str = schema.SIM_COHORT_COMPARISON

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "cohorts": [c.to_dict() for c in self.cohorts]}


@dataclass
class StructureMappingReport:
    """Aggregate ``metax-profile-structure-mapping-report/1`` document.

    Rows (``mappings`` / ``unobserved_declared``) remain
    ``metax-profile-structure-mapping/1`` documents; the aggregate name is
    distinct so a consumer can dispatch on ``schema`` alone.
    """

    graph_id: Optional[str] = None
    structure_source: Optional[dict[str, Any]] = None
    observed_phase: Optional[str] = None
    status: str = "unresolved"
    #: How the aggregate status was derived (for example
    #: ``bound+candidate; ambiguous_excluded``); set by the report producer.
    status_basis: Optional[str] = None
    event_window_count: int = 0
    status_counts: dict[str, int] = field(default_factory=dict)
    reason_counts: dict[str, int] = field(default_factory=dict)
    windows: list[dict[str, Any]] = field(default_factory=list)
    mappings: list[dict[str, Any]] = field(default_factory=list)
    unobserved_declared: list[dict[str, Any]] = field(default_factory=list)
    cohorts: list[dict[str, Any]] = field(default_factory=list)
    cohort_event_window_count: int = 0
    event_mappings: list[dict[str, Any]] = field(default_factory=list)
    retained_event_mappings: int = 0
    event_mappings_truncated: bool = False
    unused_explicit_event_ids: list[str] = field(default_factory=list)
    semantics: dict[str, Any] = field(default_factory=dict)
    schema: str = schema.PROFILE_STRUCTURE_MAPPING_REPORT

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StructureMappingReport":
        known = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{key: data[key] for key in data if key in known})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> list[str]:
        problems: list[str] = []
        if self.schema != schema.PROFILE_STRUCTURE_MAPPING_REPORT:
            problems.append(f"unexpected schema {self.schema!r}")
        if self.status not in {"mapped", "partial", "unresolved"}:
            problems.append(f"invalid status {self.status!r}")
        for row in self.mappings:
            try:
                StructureMapping.from_dict(row)
            except (KeyError, ValueError) as exc:
                problems.append(f"invalid mapping row: {exc}")
        for row in self.unobserved_declared:
            try:
                mapping = StructureMapping.from_dict(row)
            except (KeyError, ValueError) as exc:
                problems.append(f"invalid unobserved row: {exc}")
            else:
                if mapping.state is not MappingState.UNOBSERVED_DECLARED:
                    problems.append(
                        f"unobserved row {mapping.observed_id!r} has state {mapping.state.value!r}"
                    )
        for row in self.cohorts:
            try:
                Cohort.from_dict(row)
            except (KeyError, ValueError) as exc:
                problems.append(f"invalid cohort row: {exc}")
        return problems


def bind_grade(evidence: list[str]) -> EvidenceGrade:
    """Derive an evidence grade from explicit evidence strings.

    ``occurrence:<id>`` or ``host:<id>`` are binding; anything else is a
    candidate. Multiple conflicting bindings are ambiguous.
    """
    binding = [e for e in evidence if e.startswith(("occurrence:", "host:"))]
    if len({e.split(":", 1)[1] for e in binding}) > 1:
        return EvidenceGrade.AMBIGUOUS
    if binding:
        return EvidenceGrade.BOUND
    return EvidenceGrade.CANDIDATE
