"""Measured multiplicities for physically identical declared candidate sets.

Source files (read-only port provenance):
  profiler/mindie_profiler/structure_cohorts.py


Ported from ``mindie-agent-ref/profiler/mindie_profiler/structure_cohorts.py``.
The reference accepted its own ``StructureTargets`` registry and Ascend-native
boundary metadata; this port operates directly on the shared
``contracts.ModelStructure`` nodes and ``contracts.Cohort`` document.

[Role] Reconcile repeated operators/subgraphs without inventing layer
  instances.  A cohort aggregates measured events whose declared target set
  has one tensor contract, one physical signature/work description, and one
  placement boundary.
[Invariants] Timing never chooses a candidate.  Conflicting evidence,
  overlapping target boundaries and unknown multi-launch stages cannot form a
  cohort.  Window counts are not step counts, and activity sums are not
  elapsed time.  A missing value stays ``None``; it is never fabricated as 0.
[Timeouts & Locks] Bounded by the mapper's event budget; no I/O or locks.
[Side-Effect Policy] Window-local counters and measured intervals only.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import re
from typing import Any, Mapping, Sequence

from ..contracts import Cohort, Node, schema
from .accounting import merge_intervals

_BASES = {
    "tensor_contract_only",
    "repeated_tensor_contract",
    "host_scope_has_multiple_nodes",
    "module_scope_has_multiple_nodes",
    "explicit_evidence",
    "host_connection_and_tensor",
    "synchronized_module_and_tensor",
}

_TIMING_MARKERS = ("dur", "time", "latency")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def _median(counts: Mapping[int, int]) -> float | None:
    total = sum(counts.values())
    if not total:
        return None
    positions = ((total - 1) // 2, total // 2)
    selected: list[int] = []
    seen = 0
    for value, count in sorted(counts.items()):
        for position in positions:
            if seen <= position < seen + count:
                selected.append(value)
        seen += count
        if len(selected) == 2:
            return (selected[0] + selected[1]) / 2
    return None


def _normalize_token(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"-?\d+", text):
            return int(text)
        if re.fullmatch(r"-?\d+\.\d+", text):
            number = float(text)
            return int(number) if number.is_integer() else number
        return text
    return str(value)


def shape_tuple(value: Any) -> tuple[Any, ...] | None:
    """Normalize a declared shape or an observed shape string to a tuple.

    A declared ``TensorContract.shape`` is a list; an observed event carries a
    compact ``"[[M,K]]"``-style string.  Both reduce to the same token tuple so
    tensor equality can be evaluated as a *candidate* signal.
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().strip("'\"")
        if not text:
            return None
        tokens = [
            token.strip().strip("[]()")
            for token in text.replace(";", ",").split(",")
            if token.strip().strip("[]()")
        ]
        return tuple(_normalize_token(token) for token in tokens) if tokens else None
    if isinstance(value, (list, tuple)):
        return tuple(_normalize_token(item) for item in value)
    return (_normalize_token(value),)


def _split_token(value: Any) -> tuple[Any, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        return tuple(
            _normalize_token(item.strip())
            for item in text.replace(";", ",").split(",")
            if item.strip()
        )
    if isinstance(value, (list, tuple)):
        return tuple(_normalize_token(item) for item in value)
    return (_normalize_token(value),)


def shape_sequence(value: Any) -> tuple[tuple[Any, ...], ...] | None:
    """Normalize a multi-tensor shape spelling to a tuple of shape tuples.

    Declared contracts carry one shape list per tensor; observed events carry a
    compact string such as ``"[[1,8],[8,8]]"`` or ``"1,8;8,8"``.  Both forms
    reduce to the same ordered tuple, which is then compared only as a
    *candidate* signal.
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().strip("'\"")
        if not text:
            return None
        bracketed = re.findall(r"\[([^\[\]]*)\]", text)
        if bracketed:
            return tuple(
                tuple(_normalize_token(token.strip()) for token in group.split(",") if token.strip())
                for group in bracketed
            )
        groups = [item for item in text.split(";") if item.strip()]
        return tuple(
            tuple(_normalize_token(token.strip()) for token in group.split(",") if token.strip())
            for group in groups
        )
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(item, (list, tuple)) for item in value):
            return tuple(shape_tuple(item) or () for item in value)
        single = shape_tuple(value)
        return (single,) if single is not None else None
    single = shape_tuple(value)
    return (single,) if single is not None else None


def tensor_contract_key(node: Node) -> tuple[Any, ...]:
    """Return a duration-free tensor signature for a declared node."""
    inputs = (
        tuple(shape_tuple(contract.shape) for contract in node.inputs),
        tuple(contract.dtype for contract in node.inputs),
        tuple(contract.layout for contract in node.inputs),
    )
    outputs = (
        tuple(shape_tuple(contract.shape) for contract in node.outputs),
        tuple(contract.dtype for contract in node.outputs),
        tuple(contract.layout for contract in node.outputs),
    )
    return inputs, outputs


def _align_shape_arity(
    shapes: tuple[tuple[Any, ...], ...] | None,
    *token_columns: tuple[Any, ...] | None,
) -> tuple[tuple[Any, ...], ...] | None:
    """Align a collapsed unknown shape placeholder with the declared tensor count.

    A source adapters may preserve per-tensor unknown slots as ``[None] * N``
    while collapsing the shape column to one placeholder.  Keeping the arity
    equal to the dtype/layout columns avoids a false candidate mismatch caused
    solely by a missing shape.
    """
    if shapes is None:
        return None
    counts = {len(column) for column in token_columns if column}
    if len(counts) != 1:
        return shapes
    count = next(iter(counts))
    if (
        count > 1
        and len(shapes) == 1
        and shapes[0]
        and all(_normalize_token(token) is None for token in shapes[0])
    ):
        return tuple((None,) for _ in range(count))
    return shapes


def _per_tensor_none(column: tuple[Any, ...] | None, count: int) -> tuple[Any, ...] | None:
    """Use per-tensor ``None`` placeholders when dtype/layout is undeclared.

    This mirrors :func:`tensor_contract_key`, which always emits one slot per
    declared tensor.  Without it, a node with two inputs and an event with two
    shapes but no dtype/layout would compare ``(None, None)`` with ``None``.
    """
    if column is None and count > 0:
        return (None,) * count
    return column


def event_contract_key(event: Any) -> tuple[Any, ...] | None:
    """Return the observed tensor signature, or ``None`` when undeclared."""
    input_dtypes = _split_token(getattr(event, "input_dtypes", None))
    input_layouts = _split_token(getattr(event, "input_formats", None))
    output_dtypes = _split_token(getattr(event, "output_dtypes", None))
    output_layouts = _split_token(getattr(event, "output_formats", None))
    input_shapes = _align_shape_arity(
        shape_sequence(getattr(event, "input_shapes", None)),
        input_dtypes,
        input_layouts,
    )
    output_shapes = _align_shape_arity(
        shape_sequence(getattr(event, "output_shapes", None)),
        output_dtypes,
        output_layouts,
    )
    input_count = max(
        len(input_shapes or ()),
        len(input_dtypes or ()),
        len(input_layouts or ()),
    )
    output_count = max(
        len(output_shapes or ()),
        len(output_dtypes or ()),
        len(output_layouts or ()),
    )
    input_dtypes = _per_tensor_none(input_dtypes, input_count)
    input_layouts = _per_tensor_none(input_layouts, input_count)
    output_dtypes = _per_tensor_none(output_dtypes, output_count)
    output_layouts = _per_tensor_none(output_layouts, output_count)
    inputs = (input_shapes, input_dtypes, input_layouts)
    outputs = (output_shapes, output_dtypes, output_layouts)
    if input_shapes is None and output_shapes is None:
        return None
    return inputs, outputs


def _carries_timing(value: Any) -> bool:
    if isinstance(value, Mapping):
        for key, item in value.items():
            text = str(key).lower()
            if any(marker in text for marker in _TIMING_MARKERS):
                return True
            if _carries_timing(item):
                return True
    elif isinstance(value, (list, tuple)):
        return any(_carries_timing(item) for item in value)
    return False


class CohortAccumulator:
    """Accumulate window-local cohorts over a declared node registry."""

    def __init__(
        self,
        graph_id: str,
        nodes: Mapping[str, Node],
        *,
        rank_id: str,
        window_start_ns: int,
        window_end_ns: int,
        execution: Mapping[str, Any] | None = None,
    ) -> None:
        self.graph_id = graph_id
        self.nodes = dict(nodes)
        self.rank_id = rank_id
        self.window_start_ns = int(window_start_ns)
        self.window_end_ns = int(window_end_ns)
        self.execution = dict(execution or {})
        self.groups: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.eligibility: dict[tuple[str, ...], tuple[dict[str, Any] | None, str | None]] = {}
        self.excluded: Counter[str] = Counter()
        self._finished: list[dict[str, Any]] | None = None

    def _placement(self, key: Sequence[str], rows: Sequence[Node]) -> dict[str, Any] | None:
        boundaries = {node.subgraph for node in rows}
        roles = {node.role for node in rows}
        if len(boundaries) != 1 or len(roles) != 1:
            return None
        if any(node.physical_signature is None or node.physical_work is None for node in rows):
            return None
        if any(_carries_timing(node.physical_work) for node in rows):
            return None
        return {
            "basis": "single_declared_boundary",
            "subgraph": next(iter(boundaries)),
            "role": next(iter(roles)),
            "replica_binding_implied": False,
        }

    def _cohort(self, ids: Sequence[str]) -> tuple[dict[str, Any] | None, str | None]:
        key = tuple(sorted(ids))
        if key in self.eligibility:
            return self.eligibility[key]
        rows = [self.nodes[item] for item in key]
        reason: str | None = None
        if any(not node.physical_signature or not node.physical_work for node in rows):
            reason = "physical_work_not_declared"
        elif (
            len({node.physical_signature for node in rows}) != 1
            or len({_canonical(node.physical_work) for node in rows}) != 1
        ):
            reason = "candidate_physical_work_differs"
        elif len({_canonical(tensor_contract_key(node)) for node in rows}) != 1:
            reason = "candidate_contracts_differ"
        elif self._placement(key, rows) is None:
            reason = "candidate_placement_differs"
        else:
            seen: set[str] = set()
            for node in rows:
                if node.id in seen:
                    reason = "candidate_boundaries_overlap"
                    break
                seen.add(node.id)
        result: tuple[dict[str, Any] | None, str | None] = (None, reason)
        if reason is None:
            first = rows[0]
            placement = self._placement(key, rows)
            assert placement is not None
            layers = {
                (node.layer, node.block)
                for node in rows
                if node.layer is not None or node.block is not None
            }
            result = (
                {
                    "graph_id": self.graph_id,
                    "target_ids": list(key),
                    "target_kind": "node",
                    "declared_candidate_instance_count": len(key),
                    "declared_instance_count": len(key),
                    "declared_layer_count": len(layers),
                    "placement": placement,
                    "physical_signature": first.physical_signature,
                    "physical_work_per_instance": first.physical_work,
                    "contract": tensor_contract_key(first),
                    "replica": None,
                    "stage": None,
                    "phase": self.execution.get("phase"),
                },
                None,
            )
        self.eligibility[key] = result
        return result

    def add(
        self,
        event: Any,
        interval: tuple[int, int],
        *,
        status: str,
        ids: Sequence[str],
        candidates: Sequence[str],
        basis: str,
        contract: Any,
        refinement: Any = None,
    ) -> str | None:
        """Add one clipped event; return an exclusion reason or ``None``."""
        if not candidates or contract is None:
            self.excluded["no_tensor_candidates"] += 1
            return "no_tensor_candidates"
        if basis not in _BASES:
            self.excluded["conflicting_or_incomplete_occurrence_evidence"] += 1
            return "conflicting_or_incomplete_occurrence_evidence"
        if status == "bound" and (len(ids) != 1 or not set(ids) <= set(candidates)):
            self.excluded["explicit_fusion_not_one_declared_target"] += 1
            return "explicit_fusion_not_one_declared_target"
        declaration, reason = self._cohort(ids if status == "bound" else candidates)
        if reason:
            self.excluded[reason] += 1
            return reason
        assert declaration is not None
        is_bound = status == "bound"
        target_key = (event.op_type, event.device_id, tuple(declaration["target_ids"]))
        key = (event.op_type, event.device_id, is_bound, tuple(declaration["target_ids"]))
        if key not in self.groups:
            identity_key = target_key if is_bound else (*target_key, "candidate")
            identity = _canonical(
                (
                    self.graph_id,
                    self.rank_id,
                    self.window_start_ns,
                    self.window_end_ns,
                    identity_key,
                )
            )
            self.groups[key] = {
                "schema": schema.PROFILE_COHORT,
                "cohort_id": "cohort:" + sha256(identity.encode()).hexdigest()[:24],
                **declaration,
                "native_operator_type": event.op_type,
                "rank_id": self.rank_id,
                "device_id": event.device_id,
                "window": {
                    "start_ns": self.window_start_ns,
                    "end_ns": self.window_end_ns,
                },
                "event_count": 0,
                "complete_event_count": 0,
                "clipped_event_count": 0,
                "activity_sum_ns": 0,
                "complete_activity_sum_ns": 0,
                "status_counts": Counter(),
                "complete_status_counts": Counter(),
                "_durations": Counter(),
                "_intervals": [],
                "_complete_intervals": [],
                "_refinements": {},
                "occurrence_binding_implied": False,
            }
        group = self.groups[key]
        group["event_count"] += 1
        group["status_counts"][status] += 1
        group["activity_sum_ns"] += interval[1] - interval[0]
        group["_intervals"].append(interval)
        if refinement is not None:
            refined_key = _canonical(refinement)
            refined = group["_refinements"].setdefault(
                refined_key, {**refinement, "event_count": 0}
            )
            refined["event_count"] += 1
        if event.complete_in(self.window_start_ns, self.window_end_ns):
            duration = event.end_ns - event.start_ns
            group["complete_event_count"] += 1
            group["complete_status_counts"][status] += 1
            group["complete_activity_sum_ns"] += duration
            group["_durations"][duration] += 1
            group["_complete_intervals"].append(interval)
        else:
            group["clipped_event_count"] += 1
        return None

    def finish_details(self) -> list[dict[str, Any]]:
        """Return rich cohort records (contract fields plus multiplicity evidence)."""
        if self._finished is not None:
            return self._finished
        records: list[dict[str, Any]] = []
        for group in self.groups.values():
            durations = group.pop("_durations")
            intervals = group.pop("_intervals")
            complete_intervals = group.pop("_complete_intervals")
            count = group["complete_event_count"]
            group["status_counts"] = dict(group["status_counts"])
            group["complete_status_counts"] = dict(group["complete_status_counts"])
            group["candidate_refinements"] = list(group.pop("_refinements").values())
            group["busy_union_ns"] = (
                sum(end - start for start, end in merge_intervals(complete_intervals))
                if complete_intervals
                else None
            )
            group["all_event_busy_union_ns"] = sum(
                end - start for start, end in merge_intervals(intervals)
            )
            group["busy_union_basis"] = "complete_events_only"
            group["duration_ns"] = {
                "mean": group["complete_activity_sum_ns"] / count if count else None,
                "p50": _median(durations),
                "min": min(durations) if durations else None,
                "max": max(durations) if durations else None,
                "basis": "complete_events_only",
            }
            group["multiplicity"] = {
                "observed_calls": group["event_count"],
                "declared_instances": group["declared_instance_count"],
                "declared_candidate_instances": group["declared_candidate_instance_count"],
                "calls_per_declared_instance": (
                    group["event_count"] / group["declared_instance_count"]
                    if group["declared_instance_count"]
                    else None
                ),
                "steps_in_window": None,
                "basis": "window_counts_not_layer_binding; step_label_is_not_completeness_evidence",
                "instance_scope": "single_declared_boundary",
            }
            group["attribution"] = "candidate_set_aggregate; no_per_layer_allocation"
            records.append(group)
        self._finished = records
        return records

    def finish(self) -> list[Cohort]:
        """Return the shared-contract cohort documents for this window."""
        cohorts: list[Cohort] = []
        for record in self.finish_details():
            mean = record["duration_ns"]["mean"]
            p50 = record["duration_ns"]["p50"]
            cohorts.append(
                Cohort(
                    id=record["cohort_id"],
                    node_ids=list(record["target_ids"]),
                    call_count=int(record["event_count"]),
                    mean_ns=(int(round(mean)) if mean is not None else None),
                    p50_ns=(int(round(p50)) if p50 is not None else None),
                    activity_sum_ns=int(record["activity_sum_ns"]),
                    busy_union_ns=(
                        None
                        if record["busy_union_ns"] is None
                        else int(record["busy_union_ns"])
                    ),
                )
            )
        return cohorts


__all__ = [
    "CohortAccumulator",
    "event_contract_key",
    "shape_tuple",
    "tensor_contract_key",
]
