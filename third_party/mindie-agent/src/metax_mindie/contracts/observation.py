"""Observation contract: measured / ideal / predicted are distinct.

A missing value is ``None`` and MUST carry a reason code; it is never 0.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
import re
from typing import Any, Optional

from . import schema

_SHA256_RE = re.compile(r"^(?:sha256:)?[0-9a-fA-F]{64}$")


class EvidenceKind(str, Enum):
    MEASURED = "measured"
    IDEAL = "ideal_hardware_lower_bound"
    PREDICTED = "model_predicted"


class ReasonCode(str, Enum):
    EMPTY_WINDOW = "empty_window"
    OPTIONAL_TABLE_MISSING = "optional_table_missing"
    NOT_CALIBRATED = "not_calibrated"
    TOOL_UNAVAILABLE = "tool_unavailable"
    UNSUPPORTED_SKU = "unsupported_sku"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    INVALID_INPUT = "invalid_input"
    CAPABILITY_GAP = "capability_gap"


#: Clock operators are part of the observation contract, not a metric-name guess.
CLOCK_OPERATORS: tuple[str, ...] = ("busy_union", "elapsed_span")
KV_LENGTH_CONTRACTS: tuple[str, ...] = ("per_sequence", "per_batch", "ragged")


def reason_code(value: Any) -> ReasonCode:
    """Coerce a reason code, rejecting free-form strings at a boundary."""
    if isinstance(value, ReasonCode):
        return value
    try:
        return ReasonCode(value)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in ReasonCode)
        raise ValueError(f"unknown reason code {value!r}; allowed: {allowed}") from exc


@dataclass
class Provenance:
    repository: str
    revision: str
    relative_path: str
    source_sha256: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Provenance":
        return cls(
            repository=str(data.get("repository", "")),
            revision=str(data.get("revision", "")),
            relative_path=str(data.get("relative_path", "")),
            source_sha256=data.get("source_sha256"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Observation:
    name: str
    kind: EvidenceKind
    unit: str
    value: Optional[float] = None
    reason: Optional[ReasonCode] = None
    qualified: bool = False
    #: Why a value is unqualified (``qualified=False``); required at the
    #: boundary, omitted when the value is qualified.
    qualification_reason: Optional[str] = None
    #: Why an optional field is absent (field name -> reason).  This is the
    #: machine-readable half of the "None + reason" rule.
    field_reasons: dict[str, str] = field(default_factory=dict)
    provenance: list[Provenance] = field(default_factory=list)
    #: How KV length is scoped for this measurement (``per_sequence`` etc.).
    kv_len_contract: Optional[str] = None
    #: Explicit clock operator; a consumer never infers it from the metric name.
    clock_operator: Optional[str] = None
    #: Held-out isolation: digest of the training manifest, when applicable.
    training_manifest_sha256: Optional[str] = None
    schema: str = schema.BENCH_OBSERVATION

    def __post_init__(self) -> None:
        if self.reason is not None and not isinstance(self.reason, ReasonCode):
            object.__setattr__(self, "reason", reason_code(self.reason))
        if self.value is None and self.reason is None:
            raise ValueError(f"observation {self.name!r}: missing value requires a reason code")
        if self.value is not None and self.reason is not None:
            raise ValueError(f"observation {self.name!r}: reason only applies to missing values")
        if self.qualification_reason is not None:
            if not isinstance(self.qualification_reason, str) \
                    or not self.qualification_reason.strip():
                raise ValueError(
                    f"observation {self.name!r}: qualification_reason must be "
                    "a non-empty string or None"
                )
        if not isinstance(self.field_reasons, Mapping):
            raise ValueError(
                f"observation {self.name!r}: field_reasons must be a mapping")
        reasons: dict[str, str] = {}
        for key, reason in self.field_reasons.items():
            if not isinstance(key, str) or not key:
                raise ValueError(
                    f"observation {self.name!r}: field_reasons keys must be "
                    "non-empty strings")
            if not isinstance(reason, str) or not reason:
                raise ValueError(
                    f"observation {self.name!r}: field_reasons[{key!r}] must "
                    "be a non-empty string")
            reasons[key] = reason
        object.__setattr__(self, "field_reasons", reasons)
        if self.clock_operator is not None and self.clock_operator not in CLOCK_OPERATORS:
            raise ValueError(
                f"observation {self.name!r}: clock_operator {self.clock_operator!r} "
                f"must be one of {CLOCK_OPERATORS} or None"
            )
        if self.kv_len_contract is not None and self.kv_len_contract not in KV_LENGTH_CONTRACTS:
            raise ValueError(
                f"observation {self.name!r}: kv_len_contract {self.kv_len_contract!r} "
                f"must be one of {KV_LENGTH_CONTRACTS} or None"
            )
        if self.training_manifest_sha256 is not None:
            if not isinstance(self.training_manifest_sha256, str) \
                    or not _SHA256_RE.match(self.training_manifest_sha256):
                raise ValueError(
                    f"observation {self.name!r}: training_manifest_sha256 must be "
                    "a 64-character hex SHA-256 (optionally prefixed "
                    "'sha256:') or None"
                )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Observation":
        """Parse a producer's ``metax-bench-observation/2`` document.

        Enum strings are coerced, so a JSON round-trip is a real round-trip
        rather than a constructor that only accepts Python enums.
        """
        provenance = [
            item if isinstance(item, Provenance) else Provenance.from_dict(dict(item))
            for item in data.get("provenance", ()) or ()
        ]
        return cls(
            name=str(data["name"]),
            kind=EvidenceKind(data["kind"]),
            unit=str(data["unit"]),
            value=data.get("value"),
            reason=(reason_code(data["reason"]) if data.get("reason") is not None else None),
            qualified=bool(data.get("qualified", False)),
            qualification_reason=data.get("qualification_reason"),
            field_reasons=dict(data.get("field_reasons") or {}),
            provenance=provenance,
            kv_len_contract=data.get("kv_len_contract"),
            clock_operator=data.get("clock_operator"),
            training_manifest_sha256=data.get("training_manifest_sha256"),
            schema=data.get("schema", schema.BENCH_OBSERVATION),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        d["reason"] = self.reason.value if self.reason else None
        # Optional reason carriers are omitted when absent so a producer's
        # ``setdefault`` enrichment (Profiler bridge) still applies and a
        # qualified observation does not carry a null reason.
        if self.qualification_reason is None:
            d.pop("qualification_reason", None)
        if not self.field_reasons:
            d.pop("field_reasons", None)
        return d


def measured(name: str, unit: str, value: Optional[float], **kw: Any) -> Observation:
    return Observation(name=name, kind=EvidenceKind.MEASURED, unit=unit, value=value, **kw)


def ideal(name: str, unit: str, value: Optional[float], **kw: Any) -> Observation:
    return Observation(name=name, kind=EvidenceKind.IDEAL, unit=unit, value=value, **kw)


def predicted(name: str, unit: str, value: Optional[float], **kw: Any) -> Observation:
    return Observation(name=name, kind=EvidenceKind.PREDICTED, unit=unit, value=value, **kw)
