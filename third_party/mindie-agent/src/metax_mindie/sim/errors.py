"""Structured capability-gap and unmodeled-structure failures.

[Role] Report a missing physical model as an actionable, replayable gap instead
  of a bare string or a silently substituted number.
[Invariants] The exception remains a ``ModelingError``; ``result_available`` is
  always False for an unmodeled capability; every refusal carries a
  ``metax-unmodeled-structure-hint/1`` payload.
[Timeouts & Locks] Pure values.
[Side-Effect Policy] No side effects.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from metax_mindie.contracts import UNMODELED_HINT, UnmodeledStructureHint

from .schema.common import ModelingError

GAP_SCHEMA = "metax-sim.gap/1"
GAP_KINDS = frozenset({
    "unmodeled_capability", "insufficient_fields", "infeasible",
    "invalid_input",
})


class ExtensionError(ModelingError):
    """A declared extension source or selected provider is unusable."""


class CapabilityGap(ExtensionError):
    """What is missing, what it affects, and how to replay it."""

    def __init__(self, *, capability: str, entry: str, kind: str, code: str,
                 message: str, affected_results: Any = (),
                 minimal_replay_input: Any = None,
                 fallback: str = "not_attempted",
                 cause: BaseException | None = None) -> None:
        if kind not in GAP_KINDS:
            raise ValueError("capability_gap_kind_invalid:" + str(kind))
        self.capability = str(capability)
        self.entry = str(entry)
        self.kind = str(kind)
        self.code = str(code)
        self.message = str(message)
        self.affected_results = tuple(str(item) for item in affected_results)
        self.minimal_replay_input = minimal_replay_input
        self.fallback = str(fallback)
        # A gap is never a produced result; expose the same honest flag the
        # JSON payload carries so callers need not parse the mapping.
        self.result_available = False
        self.gap: dict[str, Any] = {
            "schema": GAP_SCHEMA,
            "status": "gap",
            "capability": self.capability,
            "entry": self.entry,
            "kind": self.kind,
            "code": self.code,
            "message": self.message,
            "affected_results": list(self.affected_results),
            "minimal_replay_input": minimal_replay_input,
            "fallback": self.fallback,
            "result_available": False,
            "replayable": isinstance(minimal_replay_input, Mapping)
            and bool(minimal_replay_input),
        }
        super().__init__(self.code + ": " + self.message)
        if cause is not None:
            self.__cause__ = cause

    def to_dict(self) -> dict[str, Any]:
        return dict(self.gap)

    def __repr__(self) -> str:
        return ("CapabilityGap(capability=%r, kind=%r, code=%r)"
                % (self.capability, self.kind, self.code))


class UnmodeledCapabilityError(CapabilityGap):
    """A timing entry refused to fabricate work for an unmodeled core.

    Carries the structured ``metax-unmodeled-structure-hint/1`` payload an
    agent needs to implement the missing physical model.  ``result_available``
    is always false: no latency, throughput or efficiency number was produced.
    """

    KIND = "unmodeled_capability"
    RESULT_AVAILABLE = False
    FALLBACK = "timing_rejected"

    def __init__(self, *, capability: str, entry: str, code: str, message: str,
                 blockers: Any = (), hints: Any = (),
                 affected_results: Any = (), minimal_replay_input: Any = None,
                 cause: BaseException | None = None) -> None:
        hint_list = tuple(dict(hint) for hint in hints)
        if not hint_list:
            # Every refusal must remain actionable.  Capability gaps often know
            # their blocker but not a full structure hint, so build the shared
            # contract's minimum instead of an empty payload.
            hint = UnmodeledStructureHint(
                observed_op_type=str(entry),
                observed_abi_summary={"capability": str(capability)},
                ssot_owner_repo="metax-mindie/sim",
                onboarding_targets=[
                    "sim/families: physical work model",
                    "profiles: capability and calibration declaration",
                ],
                agent_directive=(
                    "declare the capability and its measured calibration rows "
                    "in the loaded MACA profile, then add the physical work "
                    "model to the Sim operator family before predicting"),
                status="onboarding_required",
            ).to_dict()
            hint.update({
                "capability": str(capability),
                "result_available": False,
                "affected_results": [str(item) for item in affected_results],
            })
            hint_list = (hint,)
        super().__init__(
            capability=capability, entry=entry, kind=self.KIND, code=code,
            message=message, affected_results=affected_results,
            minimal_replay_input=minimal_replay_input,
            fallback=self.FALLBACK, cause=cause)
        self.blockers = tuple(dict(item) for item in blockers)
        self.result_available = self.RESULT_AVAILABLE
        self.onboarding_hint = (dict(hint_list[0]) if hint_list else {})
        self.unmodeled_structure_onboarding_hints = hint_list
        self.gap.update({
            "result_available": self.result_available,
            "onboarding_hint": self.onboarding_hint,
            "unmodeled_structure_onboarding_hints": list(hint_list),
            "blockers": list(self.blockers),
        })

    def to_dict(self) -> dict[str, Any]:
        payload = dict(self.gap)
        payload["unmodeled_structure_onboarding_hints"] = [
            dict(hint) for hint in self.unmodeled_structure_onboarding_hints]
        return payload

    def __repr__(self) -> str:
        return ("UnmodeledCapabilityError(capability=%r, entry=%r, code=%r)"
                % (self.capability, self.entry, self.code))


# The public contract owns the hint schema name; alias it here so callers can
# import the constant from either the gate or the shared contracts module.
ONBOARDING_SCHEMA = UNMODELED_HINT

__all__ = [
    "CapabilityGap", "ExtensionError", "GAP_KINDS", "GAP_SCHEMA",
    "ONBOARDING_SCHEMA", "UnmodeledCapabilityError",
]
