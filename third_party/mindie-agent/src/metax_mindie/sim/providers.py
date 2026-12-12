"""Data-driven providers for declared model structures and sweep metrics.

[Role] Turn a *declared* ``metax-model-structure/1`` document (rich Sim export
  or shared projection) into the ``OpSpec`` DAG consumed by
  :func:`metax_mindie.sim.structure.export_structure`, and expose a declared
  sweep-metric table for :func:`sweep_topologies`.
[Invariants] No catalog, no hf-config inference and no fabricated model list:
  a provider produces a graph only from an explicit declaration.  A missing
  declaration raises ``structure_provider_required`` (through the caller);
  it never becomes an empty graph.  Declared structures are timing-free.  A
  phase/token mismatch between the declaration and the requested execution is
  refused instead of relabelled.  Sweep metric rows are inputs declared by the
  caller and are labelled ``evaluation_basis=declared``; they are not
  predictions and not measurements.
[Timeouts & Locks] Bounded local file reads and pure parsing; no device,
  network, locks or Engine run.
[Side-Effect Policy] Reads caller-selected JSON/YAML files only; returns new
  dictionaries and never mutates the declaration.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any

from metax_mindie.contracts import MODEL_STRUCTURE, find_timing_keys

from .schema.case import Case
from .schema.common import ModelingError
from .schema.operators import OpSpec
from .solvers.sweep import compute_sweep_candidate_id

SWEEP_EVALUATIONS_SCHEMA = "metax-sim.sweep-evaluations/1"

_RANK_NODE = re.compile(r"^rank:(\d+)/(.+)$")
_RANK_SUBGRAPH = re.compile(r"^rank:(\d+)/subgraph:(.+)$")
_PARALLEL_FIELDS = ("dp", "tp", "ep", "pp", "cp", "pcp")
_EMPTY_BLOCKS = frozenset({"embedding", "logits", "lm_head"})


def read_document(path: str | Path) -> tuple[Any, str]:
    """Read a JSON/YAML declaration and return ``(payload, sha256)``.

    The digest is over the exact file bytes, so a caller can pin the
    declaration it used without embedding an absolute path.
    """
    source_path = Path(path)
    try:
        content = source_path.read_bytes()
    except OSError as exc:
        raise ModelingError(
            f"declaration_file_unreadable:{source_path.name}:{exc.strerror}"
        ) from exc
    suffix = source_path.suffix.lower()
    try:
        if suffix == ".json":
            payload = json.loads(content.decode("utf-8-sig"))
        elif suffix in {".yaml", ".yml"}:
            import yaml

            payload = yaml.safe_load(content.decode("utf-8-sig"))
        else:
            text = content.decode("utf-8-sig")
            try:
                payload = json.loads(text)
            except ValueError:
                import yaml

                payload = yaml.safe_load(text)
    except (ValueError, UnicodeError) as exc:
        raise ModelingError(
            f"declaration_file_invalid:{source_path.name}:{exc}"
        ) from exc
    return payload, sha256(content).hexdigest()


def parallel_key(parallel: Any) -> str:
    """Canonical, readable key for one declared parallel topology."""
    return ",".join(
        f"{name}={int(getattr(parallel, name))}" for name in _PARALLEL_FIELDS)


def _int_field(value: Any, *, default: int) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ModelingError(f"structure_integer_field_invalid:{value!r}") from exc


def _shape(value: Any, *, field: str) -> tuple[int, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ModelingError(f"structure_shape_invalid:{field}")
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ModelingError(f"structure_shape_invalid:{field}")
        if isinstance(item, float) and not item.is_integer():
            raise ModelingError(f"structure_shape_invalid:{field}")
        result.append(int(item))
    return tuple(result)


def _tensor_entries(value: Any, *, field: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ModelingError(f"structure_tensor_contract_invalid:{field}")
    entries = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ModelingError(f"structure_tensor_contract_invalid:{field}")
        entries.append(dict(item))
    return entries


def _string_sequence(value: Any, *, field: str,
                     default: Sequence[str] = ()) -> tuple[str, ...]:
    if value is None:
        value = default
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ModelingError(f"structure_{field}_invalid")
    return tuple(str(item) for item in value)


def _node_identity(node: Mapping[str, Any]) -> tuple[int, str]:
    raw = node.get("node_id", node.get("id"))
    if not isinstance(raw, str) or not raw.strip():
        raise ModelingError("structure_node_id_required")
    match = _RANK_NODE.match(raw)
    if match:
        return int(match.group(1)), match.group(2)
    return 0, raw


def _subgraph_identity(record: Mapping[str, Any]) -> tuple[int | None, str]:
    raw = record.get("subgraph_id", record.get("id"))
    if not isinstance(raw, str) or not raw.strip():
        raise ModelingError("structure_subgraph_id_required")
    match = _RANK_SUBGRAPH.match(raw)
    if match:
        return int(match.group(1)), match.group(2)
    return None, raw


def _phase(value: Any) -> str | None:
    return str(value) if value in {"prefill", "decode"} else None


class DeclaredStructureProvider:
    """A :class:`StructureProvider` backed only by a declared structure.

    ``document`` is a ``metax-model-structure/1`` rich export or shared
    projection.  Nodes carry the declared DAG; top-level subgraphs carry
    ownership.  The provider reconstructs ``OpSpec`` records without a catalog
    or a test-local stub and never invokes the Engine.
    """

    def __init__(self, document: Mapping[str, Any], *,
                 source: Mapping[str, Any] | None = None) -> None:
        if not isinstance(document, Mapping):
            raise ModelingError("structure_document_mapping_required")
        declared_schema = document.get("schema")
        if declared_schema is not None and declared_schema != MODEL_STRUCTURE:
            raise ModelingError(
                f"structure_document_schema_invalid:{declared_schema!r}")
        found = find_timing_keys(document)
        if found:
            raise ValueError(f"structure_carries_timing:{found[0]}")
        nodes = document.get("nodes")
        if not isinstance(nodes, Sequence) or isinstance(nodes, (str, bytes)) \
                or not nodes:
            raise ModelingError("structure_document_has_no_nodes")
        for node in nodes:
            if not isinstance(node, Mapping):
                raise ModelingError("structure_node_mapping_required")
        self.document = deepcopy(dict(document))
        self.source = {str(key): str(value)
                       for key, value in dict(source or {}).items()} or None
        execution = self.document.get("execution")
        self.execution: dict[str, Any] = (
            dict(execution) if isinstance(execution, Mapping) else {})
        raw_phase = self.execution.get("phase")
        if raw_phase is not None and _phase(raw_phase) is None:
            raise ModelingError(
                f"structure_execution_phase_invalid:{raw_phase!r}")
        self.declared_phase = _phase(raw_phase)
        self.declared_tokens = self._optional_int("tokens")
        self.declared_context = self._optional_int("context")
        self.declared_sequences = self._optional_int("sequences")
        declared_scope = self.execution.get("scope")
        if declared_scope is not None and declared_scope not in {"body", "model"}:
            raise ModelingError(
                f"structure_execution_scope_invalid:{declared_scope!r}")
        self.declared_scope = declared_scope

    def _optional_int(self, name: str) -> int | None:
        value = self.execution.get(name)
        if value is None or isinstance(value, bool):
            return None
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ModelingError(
                f"structure_execution_{name}_invalid:{value!r}") from exc

    @classmethod
    def from_file(cls, path: str | Path) -> "DeclaredStructureProvider":
        payload, digest = read_document(path)
        if not isinstance(payload, Mapping):
            raise ModelingError("structure_document_mapping_required")
        declared_source = payload.get("source")
        source: dict[str, str] = {}
        if isinstance(declared_source, Mapping):
            source.update({str(key): str(value)
                           for key, value in declared_source.items()})
        source.setdefault("kind", "declared_structure")
        source["structure_sha256"] = digest
        return cls(payload, source=source)

    # -- protocol ---------------------------------------------------------
    def build_ops(self, case: Case, *, phase: str, tokens: int,
                  context: int, sequences: int,
                  scope: str) -> Mapping[int, Sequence[OpSpec]]:
        """Return the declared DAG per replica for one execution request."""
        self._check_case(case)
        return self._graphs(phase=phase, tokens=tokens, context=context,
                            sequences=sequences, scope=scope)

    # -- direct export (no Case-binding) ---------------------------------
    def export(self, *, phase: str | None = None, tokens: int | None = None,
               context: int | None = None, sequences: int | None = None,
               scope: str | None = None) -> dict[str, Any]:
        """Export the declaration without a Case, using declared defaults."""
        from .structure import export_op_structure

        resolved_phase = phase or self.declared_phase or "decode"
        if resolved_phase not in {"prefill", "decode"}:
            raise ValueError(f"structure_phase_invalid:{resolved_phase}")
        resolved_tokens = (
            tokens if tokens is not None
            else (self.declared_tokens if self.declared_tokens is not None
                  else 1))
        resolved_context = (
            context if context is not None
            else (self.declared_context if self.declared_context is not None
                  else 0))
        resolved_sequences = (
            sequences if sequences is not None
            else (self.declared_sequences
                  if self.declared_sequences is not None else 1))
        resolved_scope = scope or self.declared_scope or "model"
        graphs = self._graphs(
            phase=resolved_phase, tokens=resolved_tokens,
            context=resolved_context, sequences=resolved_sequences,
            scope=resolved_scope)
        execution = dict(self.execution)
        execution.update({
            "phase": resolved_phase, "tokens": resolved_tokens,
            "context": resolved_context, "sequences": resolved_sequences,
            "scope": resolved_scope,
        })
        model = self.document.get("model")
        return export_op_structure(
            graphs, model=dict(model) if isinstance(model, Mapping) else {},
            execution=execution, source=self.source)

    # -- declaration parsing ---------------------------------------------
    def _check_case(self, case: Case) -> None:
        if not isinstance(case, Case):
            raise ModelingError("structure_provider_requires_case")
        model = self.document.get("model")
        if not isinstance(model, Mapping):
            return
        for field, actual in (("layers", case.model.layers),
                              ("hidden_size", case.model.hidden_size)):
            declared = model.get(field)
            if isinstance(declared, int) and not isinstance(declared, bool) \
                    and declared != actual:
                raise ModelingError(
                    f"structure_model_{field}_mismatch:{declared}!={actual}")

    def _graphs(self, *, phase: str, tokens: int, context: int,
                sequences: int, scope: str) -> dict[int, tuple[OpSpec, ...]]:
        if phase not in {"prefill", "decode"}:
            raise ValueError(f"structure_phase_invalid:{phase}")
        if scope not in {"body", "model"}:
            raise ValueError(f"structure_scope_invalid:{scope}")
        if self.declared_phase is not None and self.declared_phase != phase:
            raise ModelingError(
                f"structure_phase_mismatch:{self.declared_phase}:{phase}")
        for name, declared, requested in (
                ("tokens", self.declared_tokens, tokens),
                ("context", self.declared_context, context),
                ("sequences", self.declared_sequences, sequences)):
            if declared is not None and declared != requested:
                raise ModelingError(
                    f"structure_{name}_mismatch:{declared}!={requested}")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
            raise ValueError(f"structure_tokens_invalid:{tokens}")

        nodes = self.document["nodes"]
        nodes_by_id = {str(node.get("node_id", node.get("id"))): node
                       for node in nodes}
        if len(nodes_by_id) != len(nodes):
            raise ModelingError("structure_duplicate_node_id")
        memberships, declarations, composite = self._subgraph_memberships(
            nodes_by_id)
        by_replica: dict[int, list[OpSpec]] = {}
        seen: set[tuple[int, str]] = set()
        for node in nodes:
            replica, op_id = _node_identity(node)
            if (replica, op_id) in seen:
                raise ModelingError(f"structure_duplicate_node:{replica}:{op_id}")
            seen.add((replica, op_id))
            operator = node.get("operator")
            operator = operator if isinstance(operator, Mapping) else {}
            metadata = dict(operator.get("metadata") or {})
            block = node.get("block")
            family = (node.get("family") or operator.get("family")
                      or node.get("op")
                      or (node.get("contract") or {}).get("family"))
            if not family:
                raise ModelingError(f"structure_node_family_required:{op_id}")
            if scope == "body" and (
                    str(block or "") in _EMPTY_BLOCKS
                    or str(family) in _EMPTY_BLOCKS):
                continue
            key = (replica, op_id)
            if memberships.get(key):
                metadata["structure_subgraph_memberships"] = tuple(
                    memberships[key])
            if composite.get(key):
                metadata["composite_shared_subgraphs"] = tuple(composite[key])
            if declarations.get(key):
                metadata["structure_subgraphs"] = tuple(declarations[key])
            op = self._op_spec(node, replica=replica, op_id=op_id,
                               phase=phase, metadata=metadata)
            by_replica.setdefault(replica, []).append(op)
        if not by_replica:
            raise ModelingError("structure_declaration_selects_no_nodes")
        return {replica: tuple(ops)
                for replica, ops in sorted(by_replica.items())}

    def _subgraph_memberships(self, nodes_by_id: Mapping[str, Mapping]):
        """Build membership, first-member declarations and shared ownership."""
        memberships: dict[tuple[int, str], list[str]] = {}
        declarations: dict[tuple[int, str], list[dict[str, Any]]] = {}
        composite: dict[tuple[int, str], list[str]] = {}
        declared_groups: dict[tuple[int, str], dict[str, Any]] = {}

        def add(group_key: tuple[int, str], node_key: tuple[int, str]) -> None:
            keys = memberships.setdefault(node_key, [])
            if group_key[1] not in keys:
                keys.append(group_key[1])

        for record in self.document.get("subgraphs", ()) or ():
            if not isinstance(record, Mapping):
                raise ModelingError("structure_subgraph_mapping_required")
            replica, key = _subgraph_identity(record)
            member_ids = record.get("node_ids", record.get("nodes"))
            if not isinstance(member_ids, Sequence) \
                    or isinstance(member_ids, (str, bytes)):
                raise ModelingError("structure_subgraph_members_required")
            resolved = []
            for member_id in member_ids:
                node = nodes_by_id.get(str(member_id))
                if node is None:
                    raise ModelingError(
                        f"structure_subgraph_member_missing:{member_id}")
                resolved.append(_node_identity(node))
            if not resolved:
                continue
            if replica is None:
                replica = resolved[0][0]
            if any(item[0] != replica for item in resolved):
                raise ModelingError(
                    f"structure_subgraph_cross_replica:{key}")
            group_key = (replica, key)
            declaration = {
                "key": key, "role": str(record.get("role") or ""),
                "absorbed_source_ops": tuple(
                    str(item) for item in
                    record.get("absorbed_source_ops", ()) or ()),
            }
            if record.get("family"):
                declaration["family"] = str(record["family"])
            previous = declared_groups.get(group_key)
            if previous is not None and previous != declaration:
                raise ModelingError(
                    f"structure_subgraph_conflicting_declaration:{replica}:{key}")
            declared_groups[group_key] = declaration
            for node_key in resolved:
                add(group_key, node_key)
            if previous is None:
                declarations.setdefault(resolved[0], []).append(declaration)
            if record.get("composite_shared"):
                for node_key in resolved:
                    composite.setdefault(node_key, []).append(key)
        # A node-level ``subgraph`` reference is also a declaration.
        for node in nodes_by_id.values():
            reference = node.get("subgraph")
            if not isinstance(reference, str) or not reference:
                continue
            replica, op_id = _node_identity(node)
            match = _RANK_SUBGRAPH.match(reference)
            if match:
                group_replica, key = int(match.group(1)), match.group(2)
                if group_replica != replica:
                    raise ModelingError(
                        f"structure_node_cross_replica_subgraph:{op_id}")
            else:
                key = reference
            add((replica, key), (replica, op_id))
        # Multiple ownership is legal only for an explicitly shared member.
        for node_key, keys in memberships.items():
            if len(keys) > 1:
                composite[node_key] = list(dict.fromkeys(keys))
        for node_key, keys in composite.items():
            composite[node_key] = list(dict.fromkeys(keys))
        return memberships, declarations, composite

    def _op_spec(self, node: Mapping[str, Any], *, replica: int, op_id: str,
                 phase: str, metadata: dict[str, Any]) -> OpSpec:
        operator = node.get("operator")
        operator = operator if isinstance(operator, Mapping) else {}
        contract = node.get("contract")
        contract = contract if isinstance(contract, Mapping) else {}
        inputs = _tensor_entries(node.get("inputs"), field="inputs")
        outputs = _tensor_entries(node.get("outputs"), field="outputs")
        if inputs:
            metadata.setdefault("structure_tensor_inputs", tuple(inputs))
        if outputs:
            metadata.setdefault("structure_tensor_outputs", tuple(outputs))
        if node.get("role"):
            metadata.setdefault("structure_role", str(node["role"]))
        block = node.get("block")
        if block:
            metadata.setdefault("structure_block", str(block))
        declared_phase = node.get("phase") or contract.get("phase") \
            or operator.get("phase")
        if declared_phase is not None and str(declared_phase) != phase:
            raise ModelingError(
                f"structure_phase_mismatch:{op_id}:{declared_phase}:{phase}")
        work_declared = isinstance(node.get("physical_work"), Mapping)
        work = node.get("physical_work") if work_declared else {}
        if not work_declared:
            # Missing physical work stays unavailable; defaulting it to zeros
            # would claim zero FLOPs/bytes to subgraph math and roofline.
            metadata = dict(metadata)
            metadata.setdefault(
                "work_unavailable_reason", "physical_work_not_declared")
        contract_shape = _shape(contract.get("shape"), field="contract.shape")
        input_shape = (_shape(inputs[0].get("shape"), field="inputs.shape")
                       if inputs else ())
        output_shape = (_shape(outputs[0].get("shape"), field="outputs.shape")
                        if outputs else ())
        semantic = _shape(operator.get("semantic_shape"),
                          field="semantic_shape") \
            or contract_shape or input_shape or (1,)
        launch = _shape(operator.get("launch_shape"), field="launch_shape") \
            or output_shape or semantic
        local = _shape(operator.get("local_shape"), field="local_shape") \
            or semantic
        padded = _shape(operator.get("padded_shape"), field="padded_shape") \
            or semantic
        family = str(node.get("family") or operator.get("family")
                     or node.get("op") or contract.get("family"))
        dtype = str(contract.get("dtype") or operator.get("dtype")
                    or (inputs[0].get("dtype") if inputs else "")
                    or (outputs[0].get("dtype") if outputs else "") or "")
        layout = contract.get("layout")
        if layout is None:
            layout = operator.get("layout", "")
        matrix_flops = work.get("matrix_flops") or operator.get("matrix_flops")
        if matrix_flops is not None and not isinstance(matrix_flops, Mapping):
            raise ModelingError(
                f"structure_matrix_flops_invalid:{op_id}")
        return OpSpec(
            op_id=op_id, family=family, phase=phase,
            stage=_int_field(node.get("stage", contract.get("stage", 0)),
                             default=0),
            layer=_int_field(node.get("layer", contract.get("layer", 0)),
                             default=0),
            requests=_string_sequence(
                operator.get("requests"), field="requests", default=("r0",)),
            semantic_shape=semantic, local_shape=local, padded_shape=padded,
            launch_shape=launch,
            flops=float(work.get("flops", operator.get("flops", 0.0)) or 0.0),
            hbm_bytes=float(work.get("hbm_bytes",
                                     operator.get("hbm_bytes", 0.0)) or 0.0),
            read_bytes=float(work.get("read_bytes",
                                      operator.get("read_bytes", 0.0)) or 0.0),
            write_bytes=float(work.get("write_bytes",
                                       operator.get("write_bytes", 0.0)) or 0.0),
            vector_ops=float(work.get("vector_ops",
                                      operator.get("vector_ops", 0.0)) or 0.0),
            link_bytes=float(work.get("link_bytes",
                                      operator.get("link_bytes", 0.0)) or 0.0),
            link_scope=str(work.get("link_scope",
                                    operator.get("link_scope", "d2d"))),
            deps=self._deps(node, replica=replica),
            recipe=str(operator.get("recipe") or ""),
            coverage=str(operator.get("coverage") or "decomposed"),
            metadata=tuple(sorted(metadata.items())),
            notes=_string_sequence(operator.get("notes"), field="notes"),
            dtype=dtype, layout=str(layout or ""),
            returns=_string_sequence(operator.get("returns"),
                                     field="returns"),
            stream=str(operator.get("stream") or ""),
            matrix_flops=tuple(
                (str(dtype_name), float(value))
                for dtype_name, value in (matrix_flops or {}).items()),
            source_boundary=str(operator.get("source_boundary") or ""),
        )

    @staticmethod
    def _deps(node: Mapping[str, Any], *, replica: int) -> tuple[str, ...]:
        raw = node.get("deps")
        if raw is None and isinstance(node.get("operator"), Mapping):
            raw = node["operator"].get("deps")
        if raw is not None and (
                not isinstance(raw, Sequence)
                or isinstance(raw, (str, bytes))):
            raise ModelingError("structure_deps_invalid")
        deps = []
        for item in raw or ():
            text = str(item)
            match = _RANK_NODE.match(text)
            if match:
                if int(match.group(1)) != replica:
                    raise ModelingError(
                        f"structure_cross_replica_dependency:{text}")
                text = match.group(2)
            deps.append(text)
        return tuple(deps)


class DeclaredSweepEvaluator:
    """A ``CaseEvaluator`` that joins a declared metric table by topology.

    The library sweep owns legality screening, Pareto marking and ranking; this
    provider only supplies the metric row the caller declared for a candidate.
    A missing row returns an explicit ``unavailable_reasons`` entry so the
    sweep records a rejection instead of inventing a duration.
    """

    def __init__(self, document: Mapping[str, Any], *,
                 source: Mapping[str, Any] | None = None) -> None:
        if not isinstance(document, Mapping):
            raise ModelingError("sweep_evaluations_mapping_required")
        declared = document.get("schema")
        if declared is not None and declared != SWEEP_EVALUATIONS_SCHEMA:
            raise ModelingError(
                f"sweep_evaluations_schema_invalid:{declared!r}")
        for key in ("by_candidate", "by_parallel"):
            value = document.get(key)
            if value is not None and not isinstance(value, Mapping):
                raise ModelingError(f"sweep_evaluations_{key}_invalid")
        default = document.get("default")
        if default is not None and not isinstance(default, Mapping):
            raise ModelingError("sweep_evaluations_default_invalid")
        self.by_candidate = dict(document.get("by_candidate") or {})
        self.by_parallel = dict(document.get("by_parallel") or {})
        self.default = dict(default) if isinstance(default, Mapping) else None
        self.source = dict(source or {}) or {"kind": "declared_metrics"}

    @classmethod
    def from_file(cls, path: str | Path) -> "DeclaredSweepEvaluator":
        payload, digest = read_document(path)
        if not isinstance(payload, Mapping):
            raise ModelingError("sweep_evaluations_mapping_required")
        return cls(payload, source={
            "kind": "declared_metrics", "schema": SWEEP_EVALUATIONS_SCHEMA,
            "evaluations_sha256": digest,
        })

    def __call__(self, case: Case, devices: int) -> Mapping[str, Any]:
        parallel = case.runtime.parallel
        candidate_id = compute_sweep_candidate_id(parallel, int(devices))
        key = parallel_key(parallel)
        row = (self.by_candidate.get(candidate_id)
               or self.by_parallel.get(f"{key}|devices={int(devices)}")
               or self.by_parallel.get(key)
               or self.default)
        if not isinstance(row, Mapping):
            return {"unavailable_reasons": ["no_declared_evaluation"]}
        result = deepcopy(dict(row))
        result.setdefault("evaluation_basis", "declared")
        return result


SLA_EVALUATIONS_SCHEMA = "metax-sim.sla-evaluations/1"
STUDY_EVALUATIONS_SCHEMA = "metax-sim.study-evaluations/1"


class DeclaredBatchEvaluator:
    """A ``BatchEvaluator`` backed by caller-declared batch rows.

    The SLA solver owns the monotone bisection; this provider only returns the
    declared decode-step row for one batch.  A missing row is an explicit
    ``Unavailable`` record, never a fabricated step time.
    """

    def __init__(self, document: Mapping[str, Any], *,
                 source: Mapping[str, Any] | None = None) -> None:
        if not isinstance(document, Mapping):
            raise ModelingError("sla_evaluations_mapping_required")
        declared = document.get("schema")
        if declared is not None and declared != SLA_EVALUATIONS_SCHEMA:
            raise ModelingError(
                f"sla_evaluations_schema_invalid:{declared!r}")
        raw = document.get("evaluations", document.get("rows"))
        rows: dict[int, Mapping[str, Any]] = {}
        if isinstance(raw, Mapping):
            items = list(raw.items())
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            items = [(row.get("batch"), row) for row in raw
                     if isinstance(row, Mapping)]
        else:
            raise ModelingError("sla_evaluations_rows_required")
        for key, value in items:
            if isinstance(key, bool) or not isinstance(value, Mapping):
                raise ModelingError("sla_evaluations_row_invalid")
            try:
                batch = int(key)
            except (TypeError, ValueError) as exc:
                raise ModelingError(
                    f"sla_evaluations_batch_invalid:{key!r}") from exc
            if batch < 1:
                raise ModelingError(
                    f"sla_evaluations_batch_invalid:{batch}")
            rows[batch] = deepcopy(dict(value))
        self.rows = rows
        self.max_b_vram = document.get("max_b_vram")
        self.source = dict(source or {}) or {"kind": "declared_sla_rows"}

    @classmethod
    def from_file(cls, path: str | Path) -> "DeclaredBatchEvaluator":
        payload, digest = read_document(path)
        if not isinstance(payload, Mapping):
            raise ModelingError("sla_evaluations_mapping_required")
        return cls(payload, source={
            "kind": "declared_sla_rows", "schema": SLA_EVALUATIONS_SCHEMA,
            "evaluations_sha256": digest,
        })

    def __call__(self, batch: int) -> Mapping[str, Any]:
        row = self.rows.get(int(batch))
        if row is None:
            return {
                "step_ms": None,
                "unavailable_reasons": ["no_declared_evaluation_row"],
                "evaluation_basis": "declared",
            }
        result = deepcopy(row)
        result.setdefault("evaluation_basis", "declared")
        return result


class DeclaredStudyEvaluator:
    """A ``study`` evaluator backed by declared (case, probe) rows.

    ``rows`` is keyed by ``(case_fingerprint, probe_id)``.  The CLI derives the
    fingerprint from each candidate Case before calling the solver, so the same
    declared row is used only for the exact declared case geometry.
    """

    def __init__(self, rows: Mapping[tuple[str, str], Mapping[str, Any]], *,
                 source: Mapping[str, Any] | None = None) -> None:
        self.rows = {key: deepcopy(dict(value))
                     for key, value in dict(rows).items()}
        self.source = dict(source or {}) or {"kind": "declared_study_rows"}

    def __call__(self, case: Case, probe: Mapping[str, Any]) -> Mapping[str, Any]:
        from .solvers.study import case_fingerprint

        key = (case_fingerprint(case.to_dict()), str(probe.get("id")))
        row = self.rows.get(key)
        if row is None:
            return {
                "status": "unavailable",
                "unavailable_reasons": ["no_declared_evaluation_row"],
                "evaluation_basis": "declared",
            }
        result = deepcopy(row)
        result.setdefault("evaluation_basis", "declared")
        return result


__all__ = [
    "DeclaredBatchEvaluator", "DeclaredStructureProvider",
    "DeclaredStudyEvaluator", "DeclaredSweepEvaluator",
    "SLA_EVALUATIONS_SCHEMA", "STUDY_EVALUATIONS_SCHEMA",
    "SWEEP_EVALUATIONS_SCHEMA", "parallel_key", "read_document",
]
