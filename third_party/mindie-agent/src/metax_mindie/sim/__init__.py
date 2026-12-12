"""MetaX MindIE simulation: one causal engine, timing-free structure, solvers.

[Role] Hardware-neutral prediction core.  Vendor names select input adapters
  (``backends/maca.py``); they never branch inside the engine or solvers.
[Invariants] One Engine; no second runtime or fallback; no model-id latency
  multiplier, serving floor or residual backfill.  Unmodeled structure raises
  with ``metax-unmodeled-structure-hint/1``.  Measured / ideal / predicted
  values stay separate and missing values stay ``None``.
[Timeouts & Locks] Import performs no I/O, simulation or device access.
[Side-Effect Policy] Import only.
"""
from __future__ import annotations

from .compose import HardwareMaterializer, compose_case
from .engine import (
    Engine, Event, ExecutionError, Resource, build_accel, make_backend,
)
from .errors import CapabilityGap, UnmodeledCapabilityError
from .observations import (
    NormalizedResourceService, ObservationIndex, accuracy_report,
    apply_resource_profile, bind_operator_resource_service,
    export_resource_profile, gap, load_resource_profile, model_scoreboard,
    normalize_resource_service, prediction_from_probe, render_markdown,
    resolve_nominal_rate, resource_service_binding,
    select_resource_service_candidate, service_conditions_match,
    step_comparison,
)
from .schema import (
    Case, Device, Hardware, LayerPlan, Link, MlaSpec, ModelSpec, ModelingError,
    OpSpec, ParallelSpec, QuantSpec, RequestSpec, SloSpec, Software,
    WorkloadSpec, parse_case, parse_hardware,
)
from .solvers import (
    apply_sla_baseline_gains, compute_pareto_frontier,
    compute_sweep_candidate_id, enumerate_parallel_candidates,
    extract_hardware_peaks, network_efficiency, roofline_metrics,
    select_jointly_feasible_candidate, solve_sla_sizing, study,
    sweep_topologies,
)
from .structure import (
    StructureProvider, export_op_structure, export_structure,
    model_structure_of, normalize_model, stage_map, validate_structure,
)
from .unmodeled import (
    assert_timing_supported, collect_blockers, op_blocks_timing,
    structure_hints,
)

__version__ = "0.1.0"

__all__ = [
    "CapabilityGap", "Case", "Device", "Engine", "Event", "ExecutionError",
    "Hardware", "HardwareMaterializer", "LayerPlan", "Link", "MlaSpec",
    "ModelSpec", "ModelingError", "NormalizedResourceService",
    "ObservationIndex", "OpSpec", "ParallelSpec", "QuantSpec", "RequestSpec",
    "Resource", "SloSpec", "Software", "StructureProvider",
    "UnmodeledCapabilityError", "WorkloadSpec", "__version__",
    "accuracy_report", "apply_resource_profile", "apply_sla_baseline_gains",
    "assert_timing_supported", "bind_operator_resource_service",
    "build_accel", "collect_blockers", "compose_case",
    "compute_pareto_frontier", "compute_sweep_candidate_id",
    "enumerate_parallel_candidates", "export_op_structure",
    "export_resource_profile", "export_structure", "extract_hardware_peaks",
    "gap", "load_resource_profile", "make_backend", "model_scoreboard",
    "model_structure_of", "network_efficiency", "normalize_model",
    "normalize_resource_service", "op_blocks_timing", "parse_case",
    "parse_hardware", "prediction_from_probe", "render_markdown",
    "resolve_nominal_rate", "resource_service_binding", "roofline_metrics",
    "select_jointly_feasible_candidate", "select_resource_service_candidate",
    "service_conditions_match", "solve_sla_sizing", "stage_map",
    "step_comparison", "structure_hints", "study", "sweep_topologies",
    "validate_structure",
]
