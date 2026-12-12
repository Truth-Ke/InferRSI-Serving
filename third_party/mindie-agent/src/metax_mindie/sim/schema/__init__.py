"""[Role] Immutable simulation input and operator contracts.

[Invariants] No hardware vendor branch; precision and units are explicit.
[Side-Effect Policy] Import only.
"""
from __future__ import annotations

from .case import Case, GRAPH_CAPTURE_MODES, Software, parse_case
from .common import (
    ModelingError, align_up, dtype_bytes, dtype_peak_scale,
)
from .hardware import (
    Device, Hardware, Link, NATIVE_WORK_UNITS, apply_network_overrides,
    parse_hardware,
)
from .model import (
    ACCOUNTING_SCOPES, DEFAULT_NORM_EPS, INDEXER_TYPES, LayerPlan, MlaSpec,
    ModelSpec, RequestSpec, SloSpec, WorkloadSpec,
)
from .operators import (
    AllocationEffect, FieldDisposition, IterationWork, OpSpec, ProgramFragment,
    ResourcePolicy, RoutingStats, SemanticAttr, SemanticRef, StateEffect,
    WorkItem, WorkSet,
)
from .parallel import (
    PARALLEL_AXIS_ALIASES, PARALLEL_SWITCHES, ParallelSpec, local_kv_heads,
    local_query_heads,
)
from .quant import QuantSpec, parse_quant, quant_preset
from .subgraphs import EventPortSpec, PortSet, StatePortSpec, TensorPortSpec
from .tensors import TensorLayout, TensorValue
from .workload import IterationPlan, RequestView

__all__ = [
    "ACCOUNTING_SCOPES", "AllocationEffect", "Case", "DEFAULT_NORM_EPS",
    "Device", "EventPortSpec", "FieldDisposition", "GRAPH_CAPTURE_MODES",
    "Hardware", "INDEXER_TYPES", "IterationPlan", "IterationWork", "LayerPlan",
    "Link", "MlaSpec", "ModelSpec", "ModelingError", "NATIVE_WORK_UNITS",
    "OpSpec", "PARALLEL_AXIS_ALIASES", "PARALLEL_SWITCHES", "ParallelSpec",
    "PortSet", "ProgramFragment", "QuantSpec", "RequestSpec", "RequestView",
    "ResourcePolicy", "RoutingStats", "SemanticAttr", "SemanticRef", "SloSpec",
    "Software", "StateEffect", "StatePortSpec", "TensorLayout",
    "TensorPortSpec", "TensorValue", "WorkItem", "WorkloadSpec", "WorkSet",
    "align_up", "apply_network_overrides",
    "dtype_bytes", "dtype_peak_scale", "local_kv_heads", "local_query_heads",
    "parse_case", "parse_hardware", "parse_quant", "quant_preset",
]
