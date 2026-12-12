"""Model/operator structure exported by Sim and consumed by Profiler.

Invariant: a structure document carries NO durations. Timing lives in profile
reports / observations. Source references are redacted to a case-file hash.

The rich Sim export and the shared projection use the same schema
(``metax-model-structure/1``) and the same ``graph_id``.  ``from_dict`` accepts
either the rich export (``node_id``/``operator``/``node_ids``) or the shared
projection (``id``/``op``/``nodes``); extra producer fields are ignored, never
re-interpreted.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from . import schema

#: One shared timing detector.  Both Sim's export guard and the contract
#: validator use it, so no module can fork its own key list.
TIMING_MARKERS: tuple[str, ...] = ("dur", "time", "latency")


def is_timing_key(key: Any) -> bool:
    """True when a mapping key denotes a duration by the shared rule."""
    text = str(key).lower()
    return any(marker in text for marker in TIMING_MARKERS)


def find_timing_keys(obj: Any, prefix: str = "") -> list[str]:
    """Recursively find keys that look like durations; structures must be timing-free."""
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}{k}"
            if is_timing_key(k):
                found.append(key)
            found.extend(find_timing_keys(v, key + "."))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            found.extend(find_timing_keys(v, f"{prefix}[{i}]."))
    return found


def _timing_keys(obj: Any, prefix: str = "") -> list[str]:
    """Backward-compatible alias for the shared detector."""
    return find_timing_keys(obj, prefix)


@dataclass
class TensorContract:
    name: str
    dtype: Optional[str] = None
    shape: Optional[list[Any]] = None
    layout: Optional[str] = None
    optional: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TensorContract":
        return cls(
            name=str(data.get("name", "tensor")),
            dtype=data.get("dtype"),
            shape=list(data["shape"]) if isinstance(data.get("shape"), (list, tuple)) else data.get("shape"),
            layout=data.get("layout"),
            optional=bool(data.get("optional", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Node:
    id: str
    op: str
    role: Optional[str] = None  # layer / block / attention / moe / norm / ...
    layer: Optional[int] = None
    block: Optional[int] = None
    inputs: list[TensorContract] = field(default_factory=list)
    outputs: list[TensorContract] = field(default_factory=list)
    physical_work: Optional[dict[str, Any]] = None
    physical_signature: Optional[str] = None
    subgraph: Optional[str] = None
    graph_id: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Node":
        """Accept the shared projection or Sim's rich node record."""
        operator = data.get("operator") if isinstance(data.get("operator"), dict) else {}
        contract = data.get("contract") if isinstance(data.get("contract"), dict) else {}
        node_id = data.get("id", data.get("node_id"))
        if node_id is None:
            raise ValueError("model structure node is missing both 'id' and 'node_id'")
        op = data.get("op") or operator.get("family") or contract.get("family") or ""
        return cls(
            id=str(node_id),
            op=str(op),
            role=data.get("role"),
            layer=data.get("layer"),
            block=data.get("block"),
            inputs=[
                item if isinstance(item, TensorContract) else TensorContract.from_dict(dict(item))
                for item in data.get("inputs", ()) or ()
            ],
            outputs=[
                item if isinstance(item, TensorContract) else TensorContract.from_dict(dict(item))
                for item in data.get("outputs", ()) or ()
            ],
            physical_work=data.get("physical_work"),
            physical_signature=data.get("physical_signature"),
            subgraph=data.get("subgraph"),
            graph_id=data.get("graph_id"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Subgraph:
    id: str
    nodes: list[str] = field(default_factory=list)
    role: Optional[str] = None
    absorbed_source_ops: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Subgraph":
        subgraph_id = data.get("id", data.get("subgraph_id"))
        if subgraph_id is None:
            raise ValueError("model structure subgraph is missing both 'id' and 'subgraph_id'")
        members = data.get("nodes", data.get("node_ids", ()))
        return cls(
            id=str(subgraph_id),
            nodes=[str(item) for item in members or ()],
            role=data.get("role"),
            absorbed_source_ops=[
                str(item) for item in data.get("absorbed_source_ops", ()) or ()
            ],
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelStructure:
    nodes: list[Node] = field(default_factory=list)
    subgraphs: list[Subgraph] = field(default_factory=list)
    source: Optional[dict[str, str]] = None  # {"kind": "case_file", "sha256": ...}
    execution: Optional[dict[str, Any]] = None  # {"phase": "prefill"|"decode", ...}
    graph_id: Optional[str] = None
    schema: str = schema.MODEL_STRUCTURE

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "nodes": [n.to_dict() for n in self.nodes],
            "subgraphs": [s.to_dict() for s in self.subgraphs],
            "source": self.source,
            "execution": self.execution,
            "graph_id": self.graph_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelStructure":
        return cls(
            nodes=[Node.from_dict(dict(n)) for n in data.get("nodes", ()) or ()],
            subgraphs=[Subgraph.from_dict(dict(s)) for s in data.get("subgraphs", ()) or ()],
            source=data.get("source"),
            execution=data.get("execution"),
            graph_id=data.get("graph_id"),
            schema=data.get("schema", schema.MODEL_STRUCTURE),
        )

    def declared_phase(self) -> Optional[str]:
        """The phase declared by the producer, if any."""
        if isinstance(self.execution, dict):
            phase = self.execution.get("phase")
            return str(phase) if phase is not None else None
        return None

    def node_graph_ids(self) -> set[str]:
        return {n.graph_id for n in self.nodes if n.graph_id}

    def content_graph_id(self) -> str:
        """Content-addressed identity used when no producer graph_id exists."""
        payload = {
            "nodes": [n.to_dict() for n in self.nodes],
            "subgraphs": [s.to_dict() for s in self.subgraphs],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                               default=str)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
        return f"graph:{digest}"

    def resolved_graph_id(self) -> str:
        """Top-level id, else the agreed node id, else the content hash."""
        if self.graph_id:
            return str(self.graph_id)
        node_ids = self.node_graph_ids()
        if len(node_ids) == 1:
            return next(iter(node_ids))
        return self.content_graph_id()

    def validate(self) -> list[str]:
        problems: list[str] = []
        ids = {n.id for n in self.nodes}
        if len(ids) != len(self.nodes):
            problems.append("duplicate node ids")
        for s in self.subgraphs:
            missing = [n for n in s.nodes if n not in ids]
            if missing:
                problems.append(f"subgraph {s.id} references missing nodes: {missing[:3]}")
        for n in self.nodes:
            for key in _timing_keys(n.to_dict()):
                problems.append(
                    f"node {n.id} carries timing field {key!r}; structures must be timing-free"
                )
        node_graph_ids = self.node_graph_ids()
        if self.graph_id and node_graph_ids and self.graph_id not in node_graph_ids:
            problems.append(
                f"top-level graph_id {self.graph_id!r} disagrees with node graph ids"
            )
        if not self.graph_id and len(node_graph_ids) > 1:
            problems.append("nodes carry conflicting graph ids")
        return problems


def source_digest(path_content: bytes) -> dict[str, str]:
    return {"kind": "case_file", "sha256": hashlib.sha256(path_content).hexdigest()}


def dump_structure(structure: ModelStructure) -> str:
    return json.dumps(structure.to_dict(), ensure_ascii=False, sort_keys=True)
