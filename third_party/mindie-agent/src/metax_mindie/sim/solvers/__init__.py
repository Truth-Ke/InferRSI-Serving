"""Solvers: efficiency, SLA sizing, topology sweep and study.

[Role] Compose the hardware-neutral analysis layer over an injected physical
  evaluator.  No solver reads a profile, a device or a raw trace itself.
[Invariants] Missing metrics stay ``None``; heavy PD/topology solvers are
  optional/deferred per §11.4-B7.
"""
from __future__ import annotations

from .efficiency import (
    apply_sla_baseline_gains, extract_hardware_peaks, network_efficiency,
    roofline_metrics, select_jointly_feasible_candidate,
)
from .sla import BatchEvaluator, solve_sla_sizing
from .study import case_fingerprint, case_with_overrides, study
from .sweep import (
    CaseEvaluator, compute_pareto_frontier, compute_sweep_candidate_id,
    enumerate_parallel_candidates, sweep_topologies,
)

__all__ = [
    "BatchEvaluator", "CaseEvaluator", "apply_sla_baseline_gains",
    "compute_pareto_frontier", "compute_sweep_candidate_id",
    "enumerate_parallel_candidates", "extract_hardware_peaks",
    "network_efficiency", "roofline_metrics",
    "case_fingerprint", "case_with_overrides",
    "select_jointly_feasible_candidate", "solve_sla_sizing", "study",
    "sweep_topologies",
]
