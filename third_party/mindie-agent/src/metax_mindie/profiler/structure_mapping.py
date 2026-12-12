"""Associate measured occurrences with a shared, declared model structure.

Source files (read-only port provenance):
  profiler/mindie_profiler/structure_mapping.py


Ported from ``mindie-agent-ref/profiler/mindie_profiler/structure_mapping.py``.
The reference implementation depended on Ascend-native call tracking, observed
operator-contract registries, module traces and a private ``StructureTargets``
index.  This port keeps the hardware-neutral attribution core and expresses it
entirely with the shared ``metax_mindie.contracts`` documents
(``ModelStructure``/``Node``/``StructureMapping``/``MappingState``/
``EvidenceGrade``).

[Role] Consume a sim-exported structure document and attach independently
  measured events, producing ``metax-profile-structure-mapping/1`` documents
  plus ``metax-profile-cohort/1`` aggregates.

[Invariants]
  * Tensor-contract equality is a *candidate*, never proof of layer identity.
    Explicit occurrence evidence (or an unambiguous caller-declared host
    connection) is required for ``bound``.
  * No prediction or measured duration selects a structural node.  Timing is
    recorded only after attribution and never participates in matching.
  * Fused events remain inclusive and are counted once in the window union.
  * Declared nodes without an observed occurrence are emitted as
    ``unobserved_declared``; absence of a measured event does not prove
    nonexecution.
  * A structure document is timing-free; a node whose ``physical_work`` carries
    a timing field is rejected by ``ModelStructure.validate``.

[Timeouts & Locks] Bounded metadata files and an explicit event budget; no
  locks.

[Side-Effect Policy] Reads caller-selected JSON only; performs no writes.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

from ..contracts import (
    EvidenceGrade,
    MappingState,
    ModelStructure,
    Node,
    StructureMapping,
    StructureMappingReport,
    bind_grade,
    schema,
)
from .accounting import merge_intervals
from .events import ProfilerUsageError
from .structure_cohorts import (
    CohortAccumulator,
    event_contract_key,
    shape_tuple,
    tensor_contract_key,
)

SCHEMA = schema.PROFILE_STRUCTURE_MAPPING_REPORT
ROW_SCHEMA = schema.PROFILE_STRUCTURE_MAPPING
MAX_METADATA_BYTES = 32 * 1024 * 1024

_BINDING_RELATIONS = {"direct", "fusion"}

#: Normalization is only used to decide *candidate* compatibility.  A missing
#: layout/dtype/shape on either side is a wildcard, never proof.
_LAYOUT_ALIASES = {"nd": "contiguous", "strided": "contiguous"}
_DTYPE_ALIASES = {
    "c10::bfloat16": "bf16", "bfloat16": "bf16", "torch.bfloat16": "bf16",
    "c10::half": "fp16", "float16": "fp16", "torch.float16": "fp16",
    "c10::float": "fp32", "float32": "fp32", "torch.float32": "fp32",
}


def _normalize_dtype_token(value: Any) -> Any:
    if value is None:
        return None
    text = str(value).strip().lower()
    return _DTYPE_ALIASES.get(text, text)


def _normalize_layout_token(value: Any) -> Any:
    if value is None:
        return None
    text = str(value).strip().lower()
    return _LAYOUT_ALIASES.get(text, text)


def _side_count(side: tuple[Any, ...]) -> int:
    return max(len(column or ()) for column in side)


def _side_compatible(declared: tuple[Any, ...],
                     observed: tuple[Any, ...]) -> bool:
    declared_count = _side_count(declared)
    observed_count = _side_count(observed)
    if declared_count == 0 or observed_count == 0:
        return True  # an undeclared/absent side cannot falsify a candidate
    if declared_count != observed_count:
        return False
    d_shapes, d_dtypes, d_layouts = declared
    o_shapes, o_dtypes, o_layouts = observed
    for index in range(declared_count):
        d_shape = shape_tuple(d_shapes[index]) if d_shapes and index < len(d_shapes) else None
        o_shape = shape_tuple(o_shapes[index]) if o_shapes and index < len(o_shapes) else None
        if d_shape is not None and o_shape is not None and d_shape != o_shape:
            return False
        d_dtype = d_dtypes[index] if d_dtypes and index < len(d_dtypes) else None
        o_dtype = o_dtypes[index] if o_dtypes and index < len(o_dtypes) else None
        if (d_dtype is not None and o_dtype is not None
                and _normalize_dtype_token(d_dtype) != _normalize_dtype_token(o_dtype)):
            return False
        d_layout = d_layouts[index] if d_layouts and index < len(d_layouts) else None
        o_layout = o_layouts[index] if o_layouts and index < len(o_layouts) else None
        if (d_layout is not None and o_layout is not None
                and _normalize_layout_token(d_layout) != _normalize_layout_token(o_layout)):
            return False
    return True


def contract_is_compatible(node: Node, observed: tuple[Any, ...]) -> bool:
    """Whether a declared node is a tensor *candidate* for the observation.

    Layout/dtype/shape equality is required only where both sides declare a
    value; absence is a wildcard.  This still never binds a node: callers turn
    a compatible set into ``candidate``/``ambiguous`` only.
    """
    declared = tensor_contract_key(node)
    return (
        _side_compatible(declared[0], observed[0])
        and _side_compatible(declared[1], observed[1])
    )


def _read_raw(value: Any, schema_name: str, *, max_bytes: int = MAX_METADATA_BYTES) -> Mapping[str, Any]:
    if isinstance(value, (str, Path)):
        path = Path(value)
        if path.stat().st_size > max_bytes:
            raise ProfilerUsageError(
                f"{path}: structure metadata exceeds {max_bytes} bytes"
            )
        try:
            with path.open(encoding="utf-8") as stream:
                value = json.load(stream)
        except (ValueError, UnicodeError) as exc:
            raise ProfilerUsageError(f"{path}: invalid structure metadata: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ProfilerUsageError(f"expected {schema_name} metadata")
    return value


def read_metadata(value: Any, schema_name: str, *, max_bytes: int = MAX_METADATA_BYTES) -> Mapping[str, Any]:
    """Read a metadata document and verify its declared schema.

    Both the shared-contract ``schema`` spelling and the legacy
    ``schema_version`` spelling are accepted so adapters can migrate without a
    parallel contract.
    """
    payload = _read_raw(value, schema_name, max_bytes=max_bytes)
    declared = payload.get("schema") or payload.get("schema_version")
    if declared != schema_name:
        raise ProfilerUsageError(f"expected {schema_name} metadata, got {declared!r}")
    return payload


def _union_ns(intervals: Sequence[tuple[int, int]]) -> int:
    return sum(right - left for left, right in merge_intervals(intervals))


def derive_graph_id(structure: ModelStructure) -> str:
    """Resolve the structure identity from the shared contract.

    The producer's top-level ``graph_id`` wins; otherwise an agreed
    ``Node.graph_id`` is used; only when neither exists is a content hash
    derived.  Sim and Profiler therefore compute the same identity.
    """
    return structure.resolved_graph_id()


def _structure_from(value: Any, *, max_bytes: int) -> tuple[ModelStructure, str]:
    if isinstance(value, ModelStructure):
        problems = value.validate()
        if problems:
            raise ProfilerUsageError("invalid model structure: " + "; ".join(problems))
        return value, value.resolved_graph_id()
    raw = _read_raw(value, schema.MODEL_STRUCTURE, max_bytes=max_bytes)
    declared = raw.get("schema") or raw.get("schema_version")
    if declared != schema.MODEL_STRUCTURE:
        raise ProfilerUsageError(
            f"expected {schema.MODEL_STRUCTURE} metadata, got {declared!r}"
        )
    # One shared parser: the rich Sim export (node_id/operator/node_ids) and
    # the shared projection (id/op/nodes) collapse to the same document.
    structure = ModelStructure.from_dict(dict(raw))
    problems = structure.validate()
    if problems:
        raise ProfilerUsageError("invalid model structure: " + "; ".join(problems))
    graph_id = raw.get("graph_id") or structure.resolved_graph_id()
    return structure, str(graph_id)


class StructureMapper:
    """Map observed events onto one declared structure document."""

    def __init__(
        self,
        structure: Any,
        *,
        bindings: Any = None,
        host_scopes: Any = None,
        correlations: Any = None,
        mapping_limit: int = 200,
        max_events: int = 100_000,
        phase: str | None = None,
        max_metadata_bytes: int = MAX_METADATA_BYTES,
    ) -> None:
        self.structure, self.graph_id = _structure_from(
            structure, max_bytes=max_metadata_bytes
        )
        # The declared execution block is part of the shared structure contract;
        # its phase is carried into cohort/mapping context instead of being
        # silently dropped.  A caller-supplied phase still wins.
        self.execution = dict(self.structure.execution or {})
        self.phase = phase or self.structure.declared_phase()
        self.nodes: dict[str, Node] = {node.id: node for node in self.structure.nodes}
        if not self.nodes:
            raise ProfilerUsageError("structure has no nodes")
        self.subgraphs = {subgraph.id: subgraph for subgraph in self.structure.subgraphs}
        if mapping_limit < 0 or max_events <= 0:
            raise ProfilerUsageError(
                "mapping_limit must be nonnegative and max_mapping_events positive"
            )
        self.mapping_limit = int(mapping_limit)
        self.max_events = int(max_events)
        self.examined = 0
        self.sample: list[dict[str, Any]] = []
        self.mapping_documents: list[dict[str, Any]] = []
        self.statuses: Counter[str] = Counter()
        self.reasons: Counter[str] = Counter()
        self.explicit: dict[str, dict[str, Any]] = {}
        self.host_scopes: dict[str, tuple[str, ...]] = {}
        self.correlations: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.covered_nodes: set[str] = set()
        self.used_bindings: set[str] = set()

        if bindings is not None:
            self._load_bindings(read_metadata(bindings, schema.PROFILE_BINDINGS, max_bytes=max_metadata_bytes))
        if host_scopes is not None:
            self._load_host_scopes(host_scopes)
        if correlations is not None:
            self._load_correlations(correlations)

    # -- declarations -----------------------------------------------------
    def _load_bindings(self, value: Mapping[str, Any]) -> None:
        bound_graph = value.get("graph_id")
        if bound_graph is not None and str(bound_graph) != self.graph_id:
            raise ProfilerUsageError("binding graph_id does not match structure")
        for row in value.get("events", ()):
            if not isinstance(row, Mapping):
                raise ProfilerUsageError("event bindings must be objects")
            event_id = row.get("event_id")
            subgraph_ids = row.get("subgraph_ids")
            if subgraph_ids is not None:
                if row.get("node_ids") or not isinstance(subgraph_ids, list) or len(subgraph_ids) != 1:
                    raise ProfilerUsageError(
                        "explicit subgraph binding requires exactly one declared subgraph"
                    )
                subgraph_id = str(subgraph_ids[0])
                if subgraph_id not in self.subgraphs:
                    raise ProfilerUsageError(f"binding references unknown structure subgraph: {subgraph_id}")
                node_ids = list(self.subgraphs[subgraph_id].nodes)
                relation = "fusion"
            else:
                node_ids = row.get("node_ids")
                relation = row.get("relation", "direct")
            if not isinstance(node_ids, list) or not node_ids or len(set(node_ids)) != len(node_ids):
                raise ProfilerUsageError("binding node_ids must be a nonempty unique list")
            if any(node not in self.nodes for node in node_ids):
                raise ProfilerUsageError(f"binding references unknown structure node: {node_ids}")
            if not event_id or event_id in self.explicit:
                raise ProfilerUsageError("explicit bindings require unique event_id")
            evidence = row.get("evidence")
            if not isinstance(evidence, Mapping) or not evidence.get("source"):
                raise ProfilerUsageError("explicit event binding requires evidence.source")
            if relation not in _BINDING_RELATIONS:
                raise ProfilerUsageError(f"unknown binding relation: {relation}")
            if len(node_ids) > 1 and relation != "fusion":
                raise ProfilerUsageError("multiple semantic nodes require relation=fusion")
            self.explicit[str(event_id)] = {**dict(row), "_target_ids": [str(item) for item in node_ids]}

    def _load_host_scopes(self, value: Any) -> None:
        records = value.items() if isinstance(value, Mapping) else value
        for row in records:
            if isinstance(value, Mapping):
                name, node_ids = row
            else:
                if not isinstance(row, Mapping) or not row.get("name"):
                    raise ProfilerUsageError("host scope requires an exact frame name")
                name, node_ids = row["name"], row.get("node_ids")
            if not isinstance(node_ids, (list, tuple)) or not node_ids:
                raise ProfilerUsageError("host scope requires node_ids")
            if any(node not in self.nodes for node in node_ids):
                raise ProfilerUsageError(f"host scope references unknown node: {node_ids}")
            self.host_scopes[str(name)] = tuple(str(item) for item in node_ids)

    def _load_correlations(self, value: Any) -> None:
        records = value.items() if isinstance(value, Mapping) else (
            (row.get("event_id"), row) for row in value if isinstance(row, Mapping)
        )
        for event_id, record in records:
            items = record if isinstance(record, list) else [record]
            for item in items:
                if not isinstance(item, Mapping):
                    raise ProfilerUsageError("correlation records must be objects")
                node_ids = item.get("node_ids")
                if node_ids is not None:
                    if not isinstance(node_ids, (list, tuple)) or any(
                        node not in self.nodes for node in node_ids
                    ):
                        raise ProfilerUsageError("correlation references unknown node")
                self.correlations[str(event_id)].append(dict(item))

    # -- matching ---------------------------------------------------------
    def _host_candidates(
        self, event_id: str, candidates: Sequence[str]
    ) -> tuple[list[str], list[str], list[dict[str, Any]]] | None:
        """Return (intersection, full declared scope, evidence) for host evidence."""
        matched: set[str] = set()
        declared_scope: set[str] = set()
        evidence: list[dict[str, Any]] = []
        for record in self.correlations.get(str(event_id), ()):
            if record.get("unambiguous") is not True:
                continue
            frame = record.get("frame")
            scoped = (
                self.host_scopes.get(str(frame))
                if frame is not None
                else tuple(record.get("node_ids") or ())
            )
            if not scoped:
                continue
            declared_scope.update(scoped)
            overlap = set(candidates) & set(scoped)
            if overlap:
                matched.update(overlap)
            evidence.append(
                {
                    "basis": "host_connection_and_tensor",
                    "frame": frame,
                    "node_ids": sorted(scoped),
                    "tensor_compatible_node_ids": sorted(overlap),
                }
            )
        if not declared_scope:
            return None
        return sorted(matched), sorted(declared_scope), evidence

    def _candidates(self, contract: tuple[Any, ...] | None) -> list[str]:
        """Tensor-compatible declared nodes; a wildcard match stays a candidate."""
        if contract is None:
            return []
        return [
            node_id for node_id, node in self.nodes.items()
            if contract_is_compatible(node, contract)
        ]

    def _match(self, event: Any) -> dict[str, Any]:
        contract = event_contract_key(event)
        candidates = self._candidates(contract)
        explicit = self.explicit.get(event.event_id)
        if explicit is not None:
            ids = explicit["_target_ids"]
            if explicit.get("relation", "direct") == "direct" and len(ids) == 1:
                if contract is not None and not contract_is_compatible(self.nodes[ids[0]], contract):
                    raise ProfilerUsageError(
                        f"explicit binding tensor contract mismatch for {event.event_id}"
                    )
            self.used_bindings.add(event.event_id)
            evidence = ["occurrence:" + ",".join(ids)]
            source = str((explicit.get("evidence") or {}).get("source"))
            if source:
                evidence.append("evidence:" + source)
            return {
                "status": "bound",
                "state": MappingState.MATCHED,
                "grade": EvidenceGrade.BOUND,
                "node_ids": list(ids),
                "candidates": candidates,
                "evidence": evidence,
                "basis": "explicit_evidence",
                "contract": contract,
            }
        host = self._host_candidates(event.event_id, candidates)
        if host is not None:
            matched, declared_scope, evidence = host
            if not matched:
                # A declared, unambiguous host connection that contradicts the
                # tensor contract is conflicting evidence, not a tensor guess.
                return {
                    "status": "unmapped",
                    "state": MappingState.UNMATCHED_OBSERVED,
                    "grade": EvidenceGrade.CANDIDATE,
                    "node_ids": [],
                    "candidates": candidates,
                    "evidence": [*(f"host:{node}" for node in declared_scope)],
                    "basis": "host_tensor_contract_mismatch",
                    "contract": contract,
                }
            # One host:-prefixed token per node: two distinct nodes must be
            # ambiguous, not collapsed into one binding string.
            evidence_strings = [
                *(f"host:{node}" for node in matched),
                *[entry["basis"] for entry in evidence],
            ]
            return {
                "status": "bound" if len(matched) == 1 else "ambiguous",
                "state": (
                    MappingState.MATCHED if len(matched) == 1
                    else MappingState.UNMATCHED_OBSERVED
                ),
                "grade": bind_grade(evidence_strings),
                "node_ids": matched if len(matched) == 1 else [],
                "candidates": matched,
                "evidence": evidence_strings,
                "basis": "host_connection_and_tensor",
                "contract": contract,
            }
        if len(candidates) == 1:
            return {
                "status": "candidate",
                "state": MappingState.MATCHED,
                "grade": EvidenceGrade.CANDIDATE,
                "node_ids": candidates,
                "candidates": candidates,
                "evidence": ["tensor_contract_only"],
                "basis": "tensor_contract_only",
                "contract": contract,
            }
        if candidates:
            return {
                "status": "ambiguous",
                "state": MappingState.UNMATCHED_OBSERVED,
                "grade": EvidenceGrade.AMBIGUOUS,
                "node_ids": [],
                "candidates": candidates,
                "evidence": ["repeated_tensor_contract"],
                "basis": "repeated_tensor_contract",
                "contract": contract,
            }
        return {
            "status": "unmapped",
            "state": MappingState.UNMATCHED_OBSERVED,
            "grade": EvidenceGrade.CANDIDATE,
            "node_ids": [],
            "candidates": [],
            "evidence": [] if contract is not None else ["tensor_contract_not_declared"],
            "basis": "no_tensor_contract_match" if contract is not None else "tensor_contract_not_declared",
            "contract": contract,
        }

    # -- window mapping ---------------------------------------------------
    def map_window(self, observation: Any, *, events: Sequence[Any] | None = None) -> dict[str, Any]:
        """Map one explicit window over its already-selected events."""
        window = observation.window
        cohorts = CohortAccumulator(
            self.graph_id,
            self.nodes,
            rank_id=observation.rank_id,
            window_start_ns=window.start_ns,
            window_end_ns=window.end_ns,
            execution={"phase": self.phase},
        )
        counts: Counter[str] = Counter()
        reasons: Counter[str] = Counter()
        node_records: dict[str, dict[str, Any]] = {}
        subgraph_records: dict[str, dict[str, Any]] = {}
        observed_intervals: list[tuple[int, int]] = []
        bound_intervals: list[tuple[int, int]] = []
        operator_counts: Counter[str] = Counter()
        selected = observation.events if events is None else events
        for event in selected:
            interval = event.clipped(window.start_ns, window.end_ns)
            if interval is None:
                continue
            self.examined += 1
            if self.examined > self.max_events:
                raise ProfilerUsageError(
                    f"structure mapping exceeds {self.max_events} event-window occurrences; "
                    "select fewer ranks/windows or raise the event budget"
                )
            match = self._match(event)
            status = match["status"]
            counts[status] += 1
            self.statuses[status] += 1
            reasons[match["basis"]] += 1
            self.reasons[match["basis"]] += 1
            operator_counts[event.op_type] += 1
            cohorts.add(
                event,
                interval,
                status=status,
                ids=match["node_ids"],
                candidates=match["candidates"],
                basis=match["basis"],
                contract=match["contract"],
            )
            observed_intervals.append(interval)
            if status == "bound":
                bound_intervals.append(interval)
            for node_id in match["node_ids"]:
                node = self.nodes[node_id]
                record = node_records.setdefault(
                    node_id,
                    {
                        "node_id": node_id,
                        "op": node.op,
                        "role": node.role,
                        "layer": node.layer,
                        "block": node.block,
                        "subgraph": node.subgraph,
                        "event_count": 0,
                        "_intervals": [],
                        "activity_sum_ns": 0,
                        "grade_counts": Counter(),
                    },
                )
                record["event_count"] += 1
                record["_intervals"].append(interval)
                record["activity_sum_ns"] += interval[1] - interval[0]
                record["grade_counts"][match["grade"].value] += 1
                self.covered_nodes.add(node_id)
                if node.subgraph is not None:
                    sub = subgraph_records.setdefault(
                        node.subgraph,
                        {"subgraph_id": node.subgraph, "node_ids": [], "event_count": 0,
                         "_intervals": [], "activity_sum_ns": 0},
                    )
                    if node_id not in sub["node_ids"]:
                        sub["node_ids"].append(node_id)
                    sub["event_count"] += 1
                    sub["_intervals"].append(interval)
                    sub["activity_sum_ns"] += interval[1] - interval[0]
            mapping = StructureMapping(
                observed_id=event.event_id,
                node_id=(match["node_ids"][0] if len(match["node_ids"]) == 1 else None),
                state=match["state"],
                grade=match["grade"],
                evidence=list(match["evidence"]),
            )
            self.mapping_documents.append(mapping.to_dict())
            if len(self.sample) < self.mapping_limit:
                self.sample.append(
                    {
                        "event_id": event.event_id,
                        "rank_id": observation.rank_id,
                        "step": window.step,
                        "window": window.label,
                        "kernel_name": event.name,
                        "operator_type": event.op_type,
                        "start_ns": event.start_ns,
                        "end_ns": event.end_ns,
                        "clipped_start_ns": interval[0],
                        "clipped_end_ns": interval[1],
                        "status": status,
                        "state": match["state"].value,
                        "grade": match["grade"].value,
                        "node_ids": list(match["node_ids"]),
                        "candidate_node_ids": list(match["candidates"])[:64],
                        "candidate_count": len(match["candidates"]),
                        "basis": match["basis"],
                        "evidence": list(match["evidence"]),
                        "observed_contract": match["contract"],
                    }
                )
        for record in node_records.values():
            record["grade_counts"] = dict(record["grade_counts"])
            record["busy_union_ns"] = _union_ns(record.pop("_intervals"))
            record["attribution"] = "inclusive_nonadditive"
        for record in subgraph_records.values():
            record["busy_union_ns"] = _union_ns(record.pop("_intervals"))
            record["attribution"] = "inclusive_nonadditive"
        total = sum(counts.values())
        observed_ns = _union_ns(observed_intervals) if total else None
        bound_ns = _union_ns(bound_intervals) if total else None
        return {
            "rank_id": observation.rank_id,
            "step": window.step,
            "window": {
                "start_ns": window.start_ns,
                "end_ns": window.end_ns,
                "label": window.label,
            },
            "event_count": total,
            "status_counts": dict(counts),
            "reason_counts": dict(reasons),
            "operator_counts": dict(operator_counts),
            "bound_event_fraction": counts["bound"] / total if total else None,
            "observed_busy_union_ns": observed_ns,
            "bound_busy_union_ns": bound_ns,
            "bound_busy_fraction": bound_ns / observed_ns if observed_ns else None,
            "nodes": list(node_records.values()),
            "subgraphs": list(subgraph_records.values()),
            "cohorts": [cohort.to_dict() for cohort in cohorts.finish()],
            "cohort_details": cohorts.finish_details(),
            "cohort_excluded_event_counts": dict(cohorts.excluded),
        }

    def finish(self, windows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        unused = sorted(set(self.explicit) - self.used_bindings)
        unobserved = [
            StructureMapping(
                observed_id=f"declared:{node_id}",
                node_id=node_id,
                state=MappingState.UNOBSERVED_DECLARED,
                grade=EvidenceGrade.CANDIDATE,
                evidence=["declared:no_observed_occurrence"],
            ).to_dict()
            for node_id in sorted(set(self.nodes) - self.covered_nodes)
        ]
        bound_count = self.statuses["bound"]
        # Ambiguity is *unmatched_observed*: it must never be counted as a
        # matched attribution.  The matched rows are bound + candidate.
        matched_count = self.statuses["bound"] + self.statuses["candidate"]
        status = (
            "mapped" if self.examined and bound_count == self.examined
            else "partial" if matched_count
            else "unresolved"
        )
        report = StructureMappingReport(
            graph_id=self.graph_id,
            structure_source=self.structure.source,
            observed_phase=self.phase,
            status=status,
            event_window_count=self.examined,
            status_counts=dict(self.statuses),
            reason_counts=dict(self.reasons),
            windows=list(windows),
            mappings=list(self.mapping_documents),
            unobserved_declared=unobserved,
            cohorts=[cohort for window in windows for cohort in window.get("cohorts", ())],
            cohort_event_window_count=sum(
                sum(cohort.get("call_count") or 0 for cohort in window.get("cohorts", ()))
                for window in windows
            ),
            event_mappings=self.sample,
            retained_event_mappings=len(self.sample),
            event_mappings_truncated=self.examined > len(self.sample),
            unused_explicit_event_ids=unused,
            semantics={
                "structure": "declared; absence of a measured event does not prove nonexecution",
                "candidate": "tensor contract match; not a verified layer assignment",
                "bound": "explicit occurrence evidence or an unambiguous host connection plus tensor contract",
                "timing": "measured clipped intervals only; no predicted costs or duration-based matching",
                "aggregation": "independent windows; node/layer/subgraph unions are inclusive and not additive",
                "cohorts": (
                    "identical declared contract and physical work on one placement; measured "
                    "multiplicity and complete-event duration statistics without per-layer "
                    "allocation; window counts do not establish step counts"
                ),
                "cohorts_window_scope": (
                    "cohorts are accumulated per window; the top-level list is a concatenation "
                    "and is never merged across windows"
                ),
                "ambiguity": "multiple tensor-compatible candidates stay unmatched_observed with grade ambiguous",
            },
        )
        problems = report.validate()
        if problems:
            raise ProfilerUsageError("invalid structure mapping report: " + "; ".join(problems))
        return report.to_dict()


def map_structure(
    observations: Sequence[Any],
    structure: Any,
    *,
    bindings: Any = None,
    host_scopes: Any = None,
    correlations: Any = None,
    mapping_limit: int = 200,
    max_events: int = 100_000,
    phase: str | None = None,
) -> dict[str, Any]:
    mapper = StructureMapper(
        structure,
        bindings=bindings,
        host_scopes=host_scopes,
        correlations=correlations,
        mapping_limit=mapping_limit,
        max_events=max_events,
        phase=phase,
    )
    return mapper.finish([mapper.map_window(observation) for observation in observations])


__all__ = [
    "MAX_METADATA_BYTES",
    "SCHEMA",
    "StructureMapper",
    "derive_graph_id",
    "map_structure",
    "read_metadata",
]
