"""Timing-free model/operator structure export.

[Role] Turn a declared OpSpec DAG into the shared
  ``metax-model-structure/1`` document: nodes, single-ownership subgraphs,
  physical work, a content-addressed ``graph_id`` and subgraph math summaries.
[Invariants] A structure document carries NO duration.  Timing lives in
  observations/profile reports.  Fusion never changes algebraic work.  A node
  has one owning subgraph unless it explicitly declares composite-shared
  membership.  Unmodeled cores keep structure available and travel as
  onboarding hints inside the hashed payload; timing entries raise through
  ``unmodeled.assert_timing_supported``.
[Timeouts & Locks] Pure in-memory graph arithmetic; no Engine run, device,
  waits or locks.
[Side-Effect Policy] Returns new dictionaries; caller inputs are not mutated.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from hashlib import sha256
import json
import math
from typing import Any, Protocol

from metax_mindie.contracts import (
    MODEL_STRUCTURE, SIM_CASE, ModelStructure, Node, Subgraph, TensorContract,
    find_timing_keys, source_digest,
)

from .schema.case import Case, parse_case
from .schema.common import ModelingError
from .schema.model import LayerPlan, ModelSpec
from .schema.operators import OpSpec
from .subgraph_math import attach_subgraph_math
from .unmodeled import HINT_KEYS, structure_hints

SCHEMA_VERSION = MODEL_STRUCTURE

_FAMILY_BLOCKS = {
    "qkv_projection": "attention", "attention": "attention",
    "rotary": "attention", "cache_store": "attention",
    "kv_cache_write": "attention", "kv_compress_epilog": "attention",
    "gate_up_projection": "ffn", "down_projection": "ffn", "swiglu": "ffn",
    "grouped_gemm": "ffn", "embedding": "embedding", "logits": "logits",
    "norm": "norm", "rmsnorm": "norm", "quant": "quant",
}


class StructureProvider(Protocol):
    """Adapter implemented by the MACA model-family/catalog layer.

    ``build_ops`` returns the declared operator DAG per replica.  It must not
    consult measured time, a device or a profile; physical work is a model
    declaration derived from case geometry.
    """

    def build_ops(self, case: Case, *, phase: str, tokens: int,
                  context: int, sequences: int,
                  scope: str) -> Mapping[int, Sequence[OpSpec]]: ...


def normalize_model(model: ModelSpec) -> ModelSpec:
    """Ensure a ModelSpec has one explicit LayerPlan per declared layer.

    Derivation is pure geometry from the model's own fields.  It never selects
    a catalog entry, a kernel or a latency.
    """
    if not isinstance(model, ModelSpec):
        raise ModelingError("normalize_model_requires_modelspec")
    if model.layer_plans:
        if len(model.layer_plans) != model.layers:
            raise ModelingError("layer_plan_count_differs_from_layers")
        return model
    attention = "mla" if model.attention == "mla" else "gqa"
    dimensions: dict[str, Any] = {
        "num_heads": model.num_heads,
        "num_kv_heads": model.num_kv_heads or model.num_heads,
        "head_dim": model.head_dim,
        "intermediate_size": model.intermediate_size,
        "num_experts": model.num_experts,
        "top_k": model.top_k,
        "moe_intermediate_size": model.moe_intermediate_size,
        "num_shared_experts": model.num_shared_experts,
    }
    if model.mla is not None:
        dimensions.update({
            name: getattr(model.mla, name) for name in (
                "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim",
                "qk_rope_head_dim", "v_head_dim", "o_lora_rank", "o_groups",
                "index_topk", "index_head_dim", "index_n_heads",
                "compress_ratio", "sliding_window", "mla_use_nope")
        })
        dimensions.update(
            mla_variant="latent_mla",
            index_heads=model.mla.index_n_heads,
            index_dim=model.mla.index_head_dim,
            index_topk=model.mla.index_topk,
            indexer=bool(model.mla.index_topk),
            owns_index_k=bool(model.mla.index_topk),
            index_query_per_layer=bool(model.mla.index_topk),
            compress_ratio=model.mla.compress_ratio,
            window=model.mla.sliding_window,
            cache_kind=("window_compressed" if model.mla.compress_ratio
                        else "dense"),
            compressor_kind=("weighted_pool" if model.mla.compress_ratio
                             else "none"),
            compressor_state_rows=model.mla.compress_ratio,
        )
    plans = tuple(
        LayerPlan(index=index, attention=attention, ffn=model.ffn,
                  architecture=attention, kv_owner_layer_id=index,
                  index_k_owner_layer_id=index, owns_long_kv=True,
                  **dimensions)
        for index in range(model.layers))
    return replace(model, layer_plans=plans)


def stage_map(model: ModelSpec, runtime) -> tuple[int, ...]:
    """PP stage index per layer from the declared partition."""
    partition = getattr(runtime, "pp_layer_partition", ()) or ()
    if partition:
        if len(partition) != runtime.parallel.pp:
            raise ModelingError("pp_layer_partition_count_mismatch")
        if sum(partition) != model.layers:
            raise ModelingError("pp_layer_partition_layers_mismatch")
        stages = []
        for stage, count in enumerate(partition):
            stages.extend([stage] * count)
        return tuple(stages)
    pp = max(1, int(runtime.parallel.pp))
    if model.layers % pp != 0:
        raise ModelingError(f"layers_not_divisible_by_pp:{model.layers}%{pp}")
    width = model.layers // pp
    return tuple(layer // width for layer in range(model.layers))


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("out_of_range_float_not_json_compliant")
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if hasattr(value, "to_dict"):
        return _json_value(value.to_dict())
    raise ModelingError(f"structure_value_not_json:{type(value).__name__}")


def _canonical(value: Any) -> bytes:
    return json.dumps(_json_value(value), sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _metadata(op: OpSpec) -> dict:
    return dict(op.metadata)


def _node_id(replica: int, op_id: str) -> str:
    return f"rank:{replica}/{op_id}"


def _block(op: OpSpec) -> str | None:
    return _metadata(op).get("structure_block") or _FAMILY_BLOCKS.get(op.family)


def _semantic_refs(op: OpSpec, replica: int, *, parent=None, block=None):
    meta = _metadata(op)
    refs = []
    if op.layer is not None and op.layer >= 0:
        refs.append({"kind": "layer", "name": str(op.layer),
                     "role": block or "layer"})
    for group in meta.get("structure_subgraph_memberships", ()):
        refs.append({"kind": "subgraph",
                     "name": f"rank:{replica}/subgraph:{group}",
                     "role": "member"})
    if parent is not None:
        refs.append({"kind": "operator", "name": parent, "role": "source_call"})
    unique = []
    for ref in refs:
        if ref not in unique:
            unique.append(ref)
    return unique


def _physical_work(op: OpSpec) -> dict[str, Any] | None:
    if _metadata(op).get("work_unavailable_reason"):
        # A declaration that omitted physical work stays N/A; zero work would
        # be a claim the caller never made.
        return None
    work = {
        "hbm_bytes": float(op.hbm_bytes),
        "flops": float(op.flops),
        "vector_ops": float(op.vector_ops),
        "link_bytes": float(op.link_bytes),
        "read_bytes": float(op.read_bytes),
        "write_bytes": float(op.write_bytes),
        "link_scope": op.link_scope,
    }
    work["matrix_flops"] = {
        str(dtype): float(value)
        for dtype, value in op.matrix_flops if value > 0}
    return work


def _physical_signature(op: OpSpec,
                        work: Mapping[str, Any] | None) -> str:
    """Stable physical identity: work, precision, layout and recipe."""
    payload = {
        "family": op.family, "recipe": op.recipe, "dtype": op.dtype,
        "layout": op.layout, "work": None if work is None else dict(work),
        "semantic_shape": list(op.semantic_shape),
        "launch_shape": list(op.launch_shape),
    }
    return "sha256:" + sha256(_canonical(payload)).hexdigest()


def _declared_tensor(entry: Any) -> dict[str, Any]:
    """One adapter-declared tensor contract in the shared rich-export shape."""
    if not isinstance(entry, Mapping):
        raise ValueError("structure_tensor_contract_invalid")
    shape = entry.get("shape")
    return {
        "name": str(entry.get("name") or "tensor"),
        "dtype": entry.get("dtype"),
        "shape": list(shape) if isinstance(shape, (list, tuple)) else shape,
        "layout": entry.get("layout"),
        "optional": bool(entry.get("optional", False)),
    }


def _tensor_contracts(op: OpSpec) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Export real input/output tensor contracts from a declared OpSpec.

    An adapter that knows per-value shapes/dtypes can declare them in
    ``metadata["structure_tensor_inputs"]`` /
    ``metadata["structure_tensor_outputs"]``.  Otherwise the declared semantic
    shape is exported as the single input view and the launch shape as the
    single output view.  Layout stays ``None`` when the declaration does not
    state one: an absent layout is a wildcard for candidate matching, never
    proof of identity.
    """
    meta = _metadata(op)
    raw_inputs = meta.get("structure_tensor_inputs")
    raw_outputs = meta.get("structure_tensor_outputs")
    if raw_inputs is not None:
        inputs = [_declared_tensor(item) for item in raw_inputs]
    else:
        inputs = [{
            "name": "input", "dtype": op.dtype or None,
            "shape": list(op.semantic_shape),
            "layout": op.layout or None, "optional": False,
        }]
    if raw_outputs is not None:
        outputs = [_declared_tensor(item) for item in raw_outputs]
    else:
        outputs = [{
            "name": "output", "dtype": op.dtype or None,
            "shape": list(op.launch_shape),
            "layout": op.layout or None, "optional": False,
        }]
        outputs.extend({
            "name": str(name), "dtype": op.dtype or None,
            "shape": list(op.launch_shape),
            "layout": op.layout or None, "optional": False,
        } for name in op.returns)
    return inputs, outputs


def _node_record(op: OpSpec, replica: int, *, phase: str, source_call=None,
                 role=None) -> dict[str, Any]:
    operator = op.to_dict(include_work=False)
    work = _physical_work(op)
    node_id = _node_id(replica, op.op_id)
    block = _block(op)
    inputs, outputs = _tensor_contracts(op)
    return {
        "node_id": node_id,
        "id": node_id,
        "operator": operator,
        "op": op.family,
        "role": role or _metadata(op).get("structure_role") or block or op.family,
        "family": op.family,
        "recipe": op.recipe,
        "phase": op.phase,
        "stage": int(op.stage),
        "layer": int(op.layer),
        "block": block,
        "replica": int(replica),
        "deps": [f"rank:{replica}/{dep}" for dep in op.deps],
        "source_call": source_call,
        "semantic_refs": _semantic_refs(op, replica, parent=source_call,
                                        block=block),
        "contract": {
            "family": op.family, "phase": op.phase, "stage": int(op.stage),
            "layer": int(op.layer), "dtype": op.dtype, "layout": op.layout,
            "shape": list(op.semantic_shape),
        },
        "inputs": inputs,
        "outputs": outputs,
        "physical_work": work,
        "physical_signature": _physical_signature(op, work),
        "event_matchable": True,
    }


def _subgraph_declarations(operators: Sequence[OpSpec], replica: int):
    declarations: dict[str, dict] = {}
    memberships: dict[str, set[str]] = defaultdict(set)
    entry_dependencies: dict[str, set[str]] = defaultdict(set)
    composite_shared: set[tuple[str, str]] = set()
    for op in operators:
        meta = _metadata(op)
        node_id = _node_id(replica, op.op_id)
        for declaration in meta.get("structure_subgraphs", ()):
            if not isinstance(declaration, Mapping) or not declaration.get("key"):
                raise ValueError("structure_subgraph_declaration_invalid")
            key = str(declaration["key"])
            record = {"key": key, "role": str(declaration.get("role") or ""),
                      "family": str(declaration.get("family") or ""),
                      "absorbed_source_ops": tuple(
                          str(item) for item in declaration.get(
                              "absorbed_source_ops", ()))}
            if key in declarations and declarations[key] != record:
                raise ValueError(
                    f"structure_subgraph_conflicting_declaration:{replica}:{key}")
            declarations[key] = record
        for key in meta.get("structure_subgraph_memberships", ()):
            memberships[str(key)].add(node_id)
        for key in meta.get("structure_subgraph_entries", ()):
            entry_dependencies[str(key)].update(
                f"rank:{replica}/{dep}" for dep in op.deps)
        for key in meta.get("composite_shared_subgraphs", ()):
            composite_shared.add((node_id, str(key)))
    return declarations, memberships, entry_dependencies, composite_shared


def _export_subgraphs(operators, replica: int, node_by_id: Mapping[str, dict]):
    declarations, memberships, entry_dependencies, composite_shared = \
        _subgraph_declarations(operators, replica)
    groups = []
    for key in sorted(set(declarations) | set(memberships)):
        declaration = declarations.get(key, {"key": key, "role": "",
                                             "family": "",
                                             "absorbed_source_ops": ()})
        member_ids = sorted(memberships.get(key, set()))
        if not member_ids:
            continue
        external_outputs = set()
        member_set = set(member_ids)
        internal_consumers = {
            member: any(member in node_by_id[consumer].get("deps", ())
                        for consumer in member_ids)
            for member in member_ids
        }
        for other_id, other in node_by_id.items():
            for dep in other.get("deps", ()):
                if dep in member_set and other_id not in member_set:
                    external_outputs.add(dep)
        for member in member_ids:
            # A terminal member is an output; a source with an internal
            # consumer is not.
            if not internal_consumers[member]:
                external_outputs.add(member)
        groups.append({
            "subgraph_id": f"rank:{replica}/subgraph:{key}",
            "id": f"rank:{replica}/subgraph:{key}",
            "key": key,
            "node_ids": member_ids,
            "nodes": member_ids,
            "role": declaration["role"] or key,
            "family": declaration["family"] or None,
            "replica": replica,
            "stage": node_by_id[member_ids[0]]["stage"],
            "phase": node_by_id[member_ids[0]]["phase"],
            "external_outputs": sorted(external_outputs),
            "entry_dependencies": sorted(entry_dependencies.get(key, set())),
            "absorbed_source_ops": list(declaration["absorbed_source_ops"]),
            "composite_shared": False,
        })
    ownership: dict[str, str] = {}
    for group in groups:
        for node_id in group["node_ids"]:
            previous = ownership.get(node_id)
            allowed = (node_id, group["key"]) in composite_shared
            if previous is not None and previous != group["subgraph_id"] and not allowed:
                raise ValueError(
                    "structure_node_multiple_subgraph_ownership:"
                    f"{node_id}:{previous}:{group['subgraph_id']}")
            ownership.setdefault(node_id, group["subgraph_id"])
    for group in groups:
        group["composite_shared"] = any(
            (node_id, group["key"]) in composite_shared
            for node_id in group["node_ids"])
    return groups



def _assert_timing_free(value: Any, path: str = "") -> None:
    """Reject a caller-injected duration before it can enter the graph hash.

    Uses the one detector defined by the shared contract
    (``contracts.find_timing_keys``): a module-specific key list would let
    ``startup_time_ms`` / ``latency_us`` through and change the graph id.
    """
    found = find_timing_keys(value)
    if found:
        raise ValueError(f"structure_carries_timing:{found[0]}")


def export_op_structure(
    ops: Mapping[int, Sequence[OpSpec]] | Sequence[OpSpec], *,
    model: Any, execution: Mapping[str, Any], source: Mapping[str, Any] | None = None,
    replicas: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Export a declared OpSpec DAG without a Case or timing execution.

    ``ops`` is a mapping ``replica -> DAG`` or a sequence for replica 0.
    ``model`` and ``execution`` contain structural declarations only.  The
    returned document is JSON-safe, timing-free and content-addressed.
    """
    graphs = ops if isinstance(ops, Mapping) else {0: ops}
    graphs = {int(replica): tuple(operators)
              for replica, operators in graphs.items()}
    if replicas is not None:
        selected = tuple(int(replica) for replica in replicas)
        graphs = {replica: graphs[replica] for replica in selected
                  if replica in graphs}
    phase = str(execution.get("phase", ""))
    if phase not in {"prefill", "decode"}:
        raise ValueError(f"structure_execution_phase_invalid:{phase}")
    draft_prepare = bool(execution.get("draft_prepare", False))
    allowed_phases = {phase}
    if phase == "decode":
        allowed_phases.add("draft")
    elif draft_prepare:
        allowed_phases.update({"draft", "draft_prefill"})
    nodes: list[dict] = []
    source_calls: list[dict] = []
    external: set[str] = set()
    for replica, operators in sorted(graphs.items()):
        for op in operators:
            if not isinstance(op, OpSpec):
                raise ValueError("structure_requires_opspec")
            if op.phase not in allowed_phases:
                raise ValueError(
                    f"structure_phase_mismatch:{op.op_id}:{op.phase}:{phase}")
            parent = (_node_id(replica, op.op_id)
                      if op.source_boundary == "call" else None)
            if parent is not None:
                source_calls.append({
                    "node_id": parent,
                    "operator": op.to_dict(include_work=False),
                    "children": [],
                })
            nodes.append(_node_record(op, replica, phase=op.phase,
                                      source_call=parent))
    ids = {node["node_id"] for node in nodes}
    if len(ids) != len(nodes):
        raise ValueError("structure_duplicate_node_id")
    for node in nodes:
        external.update(dep for dep in node["deps"] if dep not in ids)
    by_id = {node["node_id"]: node for node in nodes}
    subgraphs = []
    for replica, operators in sorted(graphs.items()):
        subgraphs.extend(_export_subgraphs(operators, replica, by_id))
    for group in subgraphs:
        group["semantic_refs"] = [
            {"kind": "operator", "name": key,
             "role": by_id[key]["family"]}
            for key in group["node_ids"]]
        group.setdefault("representation_gaps", [])
        for key in group["node_ids"]:
            by_id[key]["subgraph"] = group["subgraph_id"]
    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "model": _json_value(model),
        "execution": _json_value({
            **dict(execution), "replicas": sorted(graphs)}),
        "nodes": nodes,
        "source_calls": source_calls,
        "subgraphs": subgraphs,
        "resource_operators": [],
        "external_inputs": sorted(external),
    }
    # The invariant is enforced, not merely documented: a duration cannot
    # enter the structure document (or its graph_id).
    _assert_timing_free(payload)
    # Structural math is part of the hashed structure, not a timing result.
    attach_subgraph_math(payload)
    all_ops = tuple(op for operators in graphs.values() for op in operators)
    hints = structure_hints(all_ops, {"model": model})
    if hints:
        payload[HINT_KEYS] = [dict(hint) for hint in hints]
    encoded = _canonical(payload)
    graph_id = "sha256:" + sha256(encoded).hexdigest()
    report = {
        **payload,
        "graph_id": graph_id,
        "source": _json_value(source) if source is not None else None,
    }
    for node in report["nodes"]:
        node["graph_id"] = graph_id
    for group in report["subgraphs"]:
        group["graph_id"] = graph_id
    return report


def export_structure(
    case: Case | Mapping[str, Any], *, phase: str, tokens: int,
    context: int = 0, sequences: int = 1, scope: str = "model",
    source: Mapping[str, Any] | None = None,
    provider: StructureProvider | None = None,
    replicas: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Export the declared structure through the model-family adapter.

    This function runs no Engine and reads no timing.  ``provider`` is the MACA
    model-family/catalog seam; a missing provider is an explicit error rather
    than a silently empty graph.
    """
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
        raise ValueError(f"structure_tokens_invalid:{tokens}")
    if isinstance(context, bool) or not isinstance(context, int) or context < 0:
        raise ValueError(f"structure_context_invalid:{context}")
    if isinstance(sequences, bool) or not isinstance(sequences, int) or sequences < 1:
        raise ValueError(f"structure_sequences_invalid:{sequences}")
    if phase not in {"prefill", "decode"}:
        raise ValueError(f"structure_phase_invalid:{phase}")
    if scope not in {"body", "model"}:
        raise ValueError(f"structure_scope_invalid:{scope}")
    parsed = parse_case_document(case)
    if provider is None:
        raise ModelingError("structure_provider_required")
    graphs = provider.build_ops(parsed, phase=phase, tokens=tokens,
                                context=context, sequences=sequences,
                                scope=scope)
    execution = {
        "phase": phase, "tokens": int(tokens), "context": int(context),
        "sequences": int(sequences), "scope": scope,
    }
    return export_op_structure(
        graphs, model=parsed.model.to_dict(), execution=execution,
        source=source, replicas=replicas)


def model_structure_of(report: Mapping[str, Any]) -> ModelStructure:
    """Project a rich export onto the shared ``ModelStructure`` contract."""
    nodes = []
    by_id = {node["node_id"]: node for node in report.get("nodes", ())}
    for record in report.get("nodes", ()):
        contract = record.get("contract") or {}
        outputs = [TensorContract(
            name=str(item.get("name", "output")),
            dtype=item.get("dtype"), shape=item.get("shape"),
            layout=item.get("layout"), optional=bool(item.get("optional", False)))
            for item in record.get("outputs", ())]
        inputs = [TensorContract(
            name=str(item.get("name", "input")),
            dtype=item.get("dtype"), shape=item.get("shape"),
            layout=item.get("layout"), optional=bool(item.get("optional", False)))
            for item in record.get("inputs", ())]
        nodes.append(Node(
            id=record["node_id"], op=record.get("op", contract.get("family", "")),
            role=record.get("role"), layer=record.get("layer"),
            block=record.get("block"), inputs=inputs, outputs=outputs,
            physical_work=record.get("physical_work"),
            physical_signature=record.get("physical_signature"),
            subgraph=record.get("subgraph"),
            graph_id=report.get("graph_id"),
        ))
    subgraphs = [Subgraph(
        id=group["subgraph_id"], nodes=list(group.get("node_ids", ())),
        role=group.get("role"),
        absorbed_source_ops=list(group.get("absorbed_source_ops", ())))
        for group in report.get("subgraphs", ())]
    execution = report.get("execution")
    return ModelStructure(
        nodes=nodes, subgraphs=subgraphs, source=report.get("source"),
        execution=(dict(execution) if isinstance(execution, Mapping) else None),
        graph_id=report.get("graph_id"),
    )


def structure_from_case(
    case: Case | Mapping[str, Any], *, phase: str | None = None,
    tokens: int | None = None, source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a ``metax-sim.case/1`` declaration into a real structure document.

    This is the documented Sim->Profiler path for ``profiler analyze
    --sim-case``.  It reads only declared Case geometry (layer plans and model
    dimensions), never a timing value, and emits a coarse per-layer declaration:
    attention and FFN nodes with tensor contracts, no physical work or timing.
    A provider-backed graph remains available through :func:`export_structure`.
    """
    parsed = parse_case_document(case)
    selected_phase = phase or getattr(parsed.model, "phase", None) or "decode"
    if selected_phase not in {"prefill", "decode"}:
        raise ValueError(f"structure_phase_invalid:{selected_phase}")
    first = parsed.workload.requests[0] if parsed.workload.requests else None
    selected_tokens = int(tokens if tokens is not None else (
        first.prompt_tokens if first is not None else 1))
    if selected_tokens < 1:
        raise ValueError(f"structure_tokens_invalid:{selected_tokens}")
    model = normalize_model(parsed.model)
    dtype = model.compute_dtype or None
    hidden = model.hidden_size
    nodes: list[dict[str, Any]] = []
    subgraphs: list[dict[str, Any]] = []
    node_by_id: dict[str, dict[str, Any]] = {}
    for plan in model.layer_plans:
        layer = int(plan.index)
        attention_id = f"rank:0/layer:{layer}/attention"
        output_contract = [{
            "name": "output", "dtype": dtype,
            "shape": [selected_tokens, hidden], "layout": None,
            "optional": False,
        }]
        node = {
            "node_id": attention_id,
            "id": attention_id,
            "op": str(plan.attention or "attention"),
            "family": str(plan.attention or "attention"),
            "role": "attention",
            "layer": layer,
            "block": "attention",
            "deps": [],
            "inputs": [{
                "name": "input", "dtype": dtype,
                "shape": [selected_tokens, hidden], "layout": None,
                "optional": False,
            }],
            "outputs": output_contract,
            "contract": {
                "family": str(plan.attention or "attention"),
                "phase": selected_phase, "stage": 0, "layer": layer,
                "dtype": dtype, "layout": None,
                "shape": [selected_tokens, hidden],
            },
            "event_matchable": True,
        }
        nodes.append(node)
        node_by_id[attention_id] = node
        members = [attention_id]
        ffn = str(getattr(plan, "ffn", "") or "")
        if ffn and ffn != "none":
            ffn_id = f"rank:0/layer:{layer}/ffn"
            ffn_node = {
                "node_id": ffn_id,
                "id": ffn_id,
                "op": ffn,
                "family": ffn,
                "role": "ffn",
                "layer": layer,
                "block": "ffn",
                "deps": [attention_id],
                "inputs": [{
                    "name": "input", "dtype": dtype,
                    "shape": [selected_tokens, hidden], "layout": None,
                    "optional": False,
                }],
                "outputs": [{
                    "name": "output", "dtype": dtype,
                    "shape": [selected_tokens, hidden], "layout": None,
                    "optional": False,
                }],
                "contract": {
                    "family": ffn, "phase": selected_phase, "stage": 0,
                    "layer": layer, "dtype": dtype, "layout": None,
                    "shape": [selected_tokens, hidden],
                },
                "event_matchable": True,
            }
            nodes.append(ffn_node)
            node_by_id[ffn_id] = ffn_node
            members.append(ffn_id)
        group_id = f"rank:0/subgraph:layer:{layer}"
        for node_id in members:
            node_by_id[node_id]["subgraph"] = group_id
        subgraphs.append({
            "subgraph_id": group_id,
            "id": group_id,
            "key": f"layer:{layer}",
            "node_ids": members,
            "nodes": members,
            "role": "layer",
            "external_outputs": [],
            "entry_dependencies": [],
            "absorbed_source_ops": [],
            "composite_shared": False,
        })
    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "model": _json_value(model.to_dict()),
        "execution": _json_value({
            "phase": selected_phase, "tokens": selected_tokens,
            "context": int(getattr(first, "prefix_tokens", 0) or 0)
            if first is not None else 0,
            "sequences": 1, "scope": "model", "replicas": [0],
        }),
        "nodes": nodes,
        "source_calls": [],
        "subgraphs": subgraphs,
        "resource_operators": [],
        "external_inputs": [],
        "declaration": "case_layer_plans",
    }
    _assert_timing_free(payload)
    encoded = _canonical(payload)
    graph_id = "sha256:" + sha256(encoded).hexdigest()
    report = {
        **payload,
        "graph_id": graph_id,
        "source": _json_value(source) if source is not None else None,
    }
    for node in report["nodes"]:
        node["graph_id"] = graph_id
    for group in report["subgraphs"]:
        group["graph_id"] = graph_id
    return report


#: ``Case.to_dict()`` bookkeeping that is not Case geometry.  Only these
#: documented fields are removed before parsing; a misspelt or unknown field
#: still raises instead of silently changing the declared model.
_DOCUMENT_ONLY_MODEL_FIELDS = (
    "expert_routing_source", "state_bytes_per_request",
    "catalog_facts", "body_layers",
)


def _structure_case_mapping(document: Mapping[str, Any]) -> Mapping[str, Any]:
    """Drop the documented document-only fields from a Case mapping.

    ``Case.to_dict()`` round-trips provenance/document fields
    (``expert_routing_source``, ``state_bytes_per_request``,
    ``catalog_facts``, ``body_layers``) plus an empty ``layer_plans`` list; the
    sim parser does not consume those.  Nothing else is removed: an unknown
    field must keep raising so a malformed Case cannot silently change the
    structure (for example a misspelt ``num_kv_heads`` defaulting to MHA).
    """
    data = {
        key: (dict(value) if isinstance(value, Mapping) else value)
        for key, value in document.items()
    }
    model = data.get("model")
    if isinstance(model, Mapping):
        model = dict(model)
        if not model.get("layer_plans"):
            model.pop("layer_plans", None)
        for key in _DOCUMENT_ONLY_MODEL_FIELDS:
            model.pop(key, None)
        data["model"] = model
    return data


def parse_case_document(value: Any) -> Case:
    """Parse a Case object, a plain mapping, or a document-shaped mapping.

    ``Case.to_dict()`` round-trips provenance/document-only fields and an empty
    ``layer_plans`` list; the sim-case parser rejects those.  This is the one
    public parser used by file-driven CLI paths, so a composed Case file can be
    fed back to structure/sweep/validate without a private import.
    """
    if isinstance(value, Case):
        return value
    if not isinstance(value, Mapping):
        # The shared five-key contract lives in ``contracts``; ``parse_case``
        # already knows how to convert it (or raises its normal error).
        return parse_case(value)
    return parse_case(_structure_case_mapping(value))


def structure_from_case_file(
    path: str | Any, *, phase: str | None = None, tokens: int | None = None,
) -> dict[str, Any]:
    """Read a JSON ``metax-sim.case/1`` document and convert it."""
    with open(path, "r", encoding="utf-8-sig") as stream:
        document = json.load(stream)
    declared = document.get("schema") if isinstance(document, Mapping) else None
    if declared not in (None, SIM_CASE):
        raise ValueError(
            f"expected {SIM_CASE}, got {declared!r}"
        )
    return structure_from_case(parse_case_document(document),
                               phase=phase, tokens=tokens)


def validate_structure(report: Mapping[str, Any]) -> list[str]:
    """Validate the shared contract projection (including timing-freedom)."""
    return model_structure_of(report).validate()


def structure_source(path_content: bytes) -> dict[str, str]:
    """Redacted provenance for a caller-supplied case file."""
    return source_digest(path_content)


__all__ = [
    "SCHEMA_VERSION", "StructureProvider", "export_op_structure",
    "export_structure", "model_structure_of", "normalize_model", "stage_map",
    "parse_case_document", "structure_from_case", "structure_from_case_file",
    "structure_source", "validate_structure",
]
