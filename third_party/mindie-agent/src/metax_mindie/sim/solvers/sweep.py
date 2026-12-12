"""Topology sweep: enumerate declared parallel candidates and rank them.

[Role] Generate legal parallel decompositions for a fixed device grid, call the
  supplied physical evaluator once per candidate, retain every rejection reason
  and mark exact multi-objective dominance.
[Invariants] Candidates are legal declarations, not heuristic guesses.  Every
  candidate is evaluated with the same evaluator contract.  Missing metrics stay
  ``None``; an infeasible candidate never enters the Pareto set.  The heavy
  topology/PD full-Pareto solver is deferred; this core keeps the exact Pareto
  screen over the evaluated rows.
[Timeouts & Locks] Finite candidate grids; no threads.
[Side-Effect Policy] Calls the evaluator and returns new rows.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from typing import Any, Protocol

from ..schema.case import Case, parse_case
from ..schema.common import ModelingError
from ..schema.model import ModelSpec
from ..schema.parallel import ParallelSpec
from ..unmodeled import assert_timing_supported
from .sla import solve_sla_sizing

SCHEMA = "metax-sim.sweep/1"
PARETO_EPS = 1e-9
CANDIDATE_ID_KEY = "candidate_id"


class CaseEvaluator(Protocol):
    """Physical evaluator supplied by the prediction layer.

    ``__call__(case, devices)`` returns at least ``step_ms_at_b1`` and
    ``tps_at_b1``.  Optional keys: ``step_ms_feasible``, ``tps_feasible``,
    ``b_feasible``, ``feasible``, ``memory``, ``vram_ok``, ``reason``,
    ``batch_evaluator`` (a callable taking a batch size, used for SLA sizing).
    """

    def __call__(self, case: Case, devices: int) -> Mapping[str, Any]: ...


def _divisors(value: int) -> list[int]:
    value = max(1, int(value))
    return [item for item in range(1, value + 1) if value % item == 0]


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def compute_sweep_candidate_id(parallel: ParallelSpec, devices: int) -> str:
    """Stable identity of one declared placement."""
    payload = {"parallel": parallel.to_dict(), "num_devices": int(devices)}
    return "sha256:" + sha256(_canonical(payload).encode("utf-8")).hexdigest()


def parallel_report(spec: ParallelSpec) -> dict[str, Any]:
    return spec.to_dict()


def _partition(layers: int, pp: int) -> tuple[int, ...]:
    base, extra = divmod(int(layers), int(pp))
    if base < 1:
        raise ModelingError(f"pp_exceeds_layers:{pp}>{layers}")
    return tuple(base + (1 if index < extra else 0) for index in range(pp))


def enumerate_parallel_candidates(
    model: ModelSpec, *, num_devices: int,
    allow_dp: bool = True, allow_ep: bool = True, allow_pp: bool = True,
    allow_pcp: bool = False,
    candidate_tps: Sequence[int] | None = None,
    ep_candidates: Sequence[int] | None = None,
    pp_candidates: Sequence[int] | None = None,
    pcp_candidates: Sequence[int] | None = None,
    base: ParallelSpec | None = None,
) -> list[ParallelSpec]:
    """Enumerate legal ``(dp, tp, ep, pp, pcp)`` candidates for a device grid."""
    if isinstance(num_devices, bool) or not isinstance(num_devices, int) \
            or num_devices < 1:
        raise ValueError(f"num_devices_must_be_positive_int:{num_devices}")
    base = base or ParallelSpec()
    tps = sorted(set(int(item) for item in (
        candidate_tps or _divisors(num_devices)))) if candidate_tps \
        else _divisors(num_devices)
    pps = sorted(set(int(item) for item in (
        pp_candidates or _divisors(num_devices)))) if pp_candidates \
        else ([1] if not allow_pp else _divisors(num_devices))
    pcps = sorted(set(int(item) for item in (pcp_candidates or [1]))) \
        if allow_pcp else [1]
    candidates: list[ParallelSpec] = []
    seen = set()
    for tp in tps:
        if tp < 1 or model.num_heads % tp != 0:
            continue
        for pcp in pcps:
            if pcp < 1:
                continue
            for pp in pps:
                width = tp * pp * pcp
                if width < 1 or num_devices % width != 0:
                    continue
                plane = num_devices // width
                dp_options = _divisors(plane) if allow_dp else [plane]
                for dp in dp_options:
                    if dp < 1:
                        continue
                    ep_options = [1]
                    if allow_ep and model.num_experts:
                        if ep_candidates is not None:
                            ep_options = sorted(set(
                                int(item) for item in ep_candidates))
                        else:
                            ep_options = [
                                item for item in _divisors(dp * tp)
                                if item <= dp * tp]
                    for ep in ep_options:
                        if ep < 1:
                            continue
                        try:
                            spec = ParallelSpec(
                                dp=dp, tp=tp, ep=ep, pp=pp, pcp=pcp,
                                cp_plan=base.cp_plan, cp=base.cp,
                                o_proj_tp=min(base.o_proj_tp, tp),
                                linear_proj_tp=min(base.linear_proj_tp, tp),
                                lm_head_tp=min(base.lm_head_tp, tp),
                            )
                            if spec.world_size != num_devices:
                                continue
                            spec.validate(
                                model, layer_partition=_partition(model.layers, pp))
                        except ModelingError:
                            continue
                        key = _canonical(spec.to_dict())
                        if key in seen:
                            continue
                        seen.add(key)
                        candidates.append(spec)
    candidates.sort(key=lambda item: (
        item.dp, item.tp, item.ep, item.pp, item.cp, item.pcp))
    return candidates


def _pareto_step(row: Mapping[str, Any]) -> float | None:
    value = row.get("step_ms_at_b1")
    if value is None:
        value = row.get("step_ms_at_retained_b")
    return None if value is None else float(value)


def compute_pareto_frontier(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark exact dominance on (tps_per_die, concurrency, -step)."""
    feasible = [row for row in rows
                if row.get("feasible") and _pareto_step(row) is not None
                and row.get("tps_per_die") is not None
                and row.get("total_feasible_concurrency") is not None]
    for row in rows:
        step = _pareto_step(row)
        if (not row.get("feasible") or step is None
                or row.get("tps_per_die") is None
                or row.get("total_feasible_concurrency") is None):
            row["pareto_optimal"] = False
            continue
        dominated = False
        for other in feasible:
            if other is row:
                continue
            other_step = _pareto_step(other)
            ge_all = (
                float(other["tps_per_die"]) >= float(row["tps_per_die"]) - PARETO_EPS
                and int(other["total_feasible_concurrency"])
                >= int(row["total_feasible_concurrency"])
                and other_step <= step + PARETO_EPS)
            strict = (
                float(other["tps_per_die"]) > float(row["tps_per_die"]) + PARETO_EPS
                or int(other["total_feasible_concurrency"])
                > int(row["total_feasible_concurrency"])
                or other_step < step - PARETO_EPS)
            if ge_all and strict:
                dominated = True
                break
        row["pareto_optimal"] = not dominated
    return [row for row in rows if row.get("pareto_optimal")]


def _static_candidate_case(parsed: Case, spec: ParallelSpec) -> Case:
    partition = _partition(parsed.model.layers, spec.pp)
    runtime = replace(parsed.runtime, parallel=spec,
                      pp_layer_partition=partition)
    return replace(parsed, runtime=runtime)


def _row_common(candidate_id: str, spec: ParallelSpec, devices: int) -> dict:
    return {
        CANDIDATE_ID_KEY: candidate_id,
        "parallel": {key: getattr(spec, key) for key in
                     ("dp", "tp", "ep", "pp", "cp", "pcp")},
        "parallel_spec": parallel_report(spec),
        "num_devices": int(devices),
        "ranks_per_node": None,
    }


def _rejected(common: Mapping[str, Any], *, reason: str) -> dict:
    return {
        **dict(common), "status": "rejected", "feasible": False,
        "evaluation_stage": "static_rejection", "reason": reason,
        "rejection_reason": reason,
        "b_sla": 0, "b_vram_max": 0, "b_feasible": 0,
        "total_feasible_concurrency": 0,
        "step_ms_at_b1": None, "step_ms_feasible": None,
        "tps_at_b1": None, "tps_feasible": None, "tps_per_die": None,
    }


def sweep_topologies(
    case: Case | Mapping[str, Any],
    evaluate: CaseEvaluator,
    *,
    num_devices: int | None = None,
    candidates: Sequence[ParallelSpec | Mapping[str, Any]] | None = None,
    allow_dp: bool = True, allow_ep: bool = True, allow_pp: bool = True,
    allow_pcp: bool = False,
    candidate_tps: Sequence[int] | None = None,
    ep_candidates: Sequence[int] | None = None,
    pp_candidates: Sequence[int] | None = None,
    pcp_candidates: Sequence[int] | None = None,
    ranks_per_node: int | None = None,
    sla_ms: float | None = None,
    max_sequences: int = 256,
    max_candidates: int = 512,
) -> dict[str, Any]:
    """Evaluate a finite candidate grid; rank and Pareto-screen the rows."""
    assert_timing_supported(case, entry="sweep_topologies")
    parsed = parse_case(case)
    devices = int(num_devices if num_devices is not None
                  else len(parsed.machine.dies))
    if devices < 1:
        raise ValueError("sweep_requires_at_least_one_device")
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) \
            or max_candidates < 1:
        raise ValueError("max_candidates_must_be_positive_int")
    if candidates is None:
        specs = enumerate_parallel_candidates(
            parsed.model, num_devices=devices, allow_dp=allow_dp,
            allow_ep=allow_ep, allow_pp=allow_pp, allow_pcp=allow_pcp,
            candidate_tps=candidate_tps, ep_candidates=ep_candidates,
            pp_candidates=pp_candidates, pcp_candidates=pcp_candidates,
            base=parsed.runtime.parallel)
    else:
        specs = []
        for item in candidates:
            spec = item if isinstance(item, ParallelSpec) \
                else ParallelSpec.from_mapping(item)
            try:
                spec.validate(parsed.model)
            except ModelingError:
                specs.append(spec)
                continue
            specs.append(spec)
    specs = specs[:max_candidates]
    rows: list[dict[str, Any]] = []
    for spec in specs:
        candidate_id = compute_sweep_candidate_id(spec, devices)
        common = _row_common(candidate_id, spec, devices)
        common["ranks_per_node"] = ranks_per_node
        if spec.world_size > devices:
            rows.append(_rejected(
                common, reason=(f"world_size_exceeds_devices:"
                                f"{spec.world_size}>{devices}")))
            continue
        try:
            partition = _partition(parsed.model.layers, spec.pp)
            spec.validate(parsed.model, layer_partition=partition)
            candidate_case = _static_candidate_case(parsed, spec)
        except ModelingError as error:
            rows.append(_rejected(common, reason=str(error)))
            continue
        try:
            result = evaluate(candidate_case, devices)
        except ValueError as error:
            rows.append(_rejected(common, reason=f"evaluator_error:{error}"))
            continue
        if not isinstance(result, Mapping):
            raise ValueError("sweep_evaluator_must_return_mapping")
        row = {**deepcopy(dict(result)), **common}
        row.setdefault("status", "evaluated")
        row.setdefault("feasible", False)
        if sla_ms is not None and "batch_evaluator" in result:
            sizing = solve_sla_sizing(
                candidate_case, result["batch_evaluator"], sla_ms=float(sla_ms),
                max_sequences=max_sequences)
            row.update({
                "b_sla": sizing["b_sla"],
                "b_vram_max": sizing["b_vram_max"],
                "b_feasible": sizing["b_feasible"],
                "step_ms_feasible": sizing["step_ms_feasible"],
                "tps_feasible": sizing["tps_feasible"],
                "tps_at_sla": sizing["tps_at_sla"],
                "feasible": sizing["feasible"],
                "sla_search": sizing["search"],
            })
        step_b1 = row.get("step_ms_at_b1")
        tps_b1 = row.get("tps_at_b1")
        b_value = row.get("b_feasible")
        tps_feasible = row.get("tps_feasible")
        missing = []
        if step_b1 is None:
            missing.append("step_ms_at_b1")
        if tps_b1 is None:
            missing.append("tps_at_b1")
        if b_value is None:
            missing.append("b_feasible")
        if tps_feasible is None:
            missing.append("tps_feasible")
        if missing:
            row["feasible"] = False
            row["status"] = "rejected"
            row["rejection_reason"] = "missing_metric:" + ",".join(missing)
            row["total_feasible_concurrency"] = 0
            row["tps_per_die"] = None
            rows.append(row)
            continue
        b_feasible = int(b_value)
        row["total_feasible_concurrency"] = b_feasible * int(spec.dp)
        row["tps_at_b1"] = float(tps_b1)
        row["tps_feasible"] = float(tps_feasible)
        row["tps_per_die"] = (float(tps_feasible) / devices
                              if row["feasible"] else None)
        rows.append(row)
    rows.sort(key=lambda row: (
        not bool(row.get("feasible")),
        -(float(row["tps_per_die"])
          if row.get("tps_per_die") is not None else 0.0),
        str(row.get(CANDIDATE_ID_KEY, ""))))
    pareto = compute_pareto_frontier(rows)
    best = next((row for row in rows if row.get("feasible")), None)
    return {
        "schema": SCHEMA,
        "candidate_rows": rows,
        "pareto_frontier": pareto,
        "best": best,
        "coverage": {
            "candidates": len(rows),
            "evaluated": sum(row.get("status") == "evaluated" for row in rows),
            "rejected": sum(row.get("status") == "rejected" for row in rows),
            "feasible": sum(bool(row.get("feasible")) for row in rows),
            "pareto": len(pareto),
        },
        "solver_scope": {
            "topology_pareto": "exact_over_evaluated_rows",
            "pd_disaggregation": "deferred_to_optional_heavy_solver",
            "ranking": "predicted_within_equal_evaluator_contract",
        },
        "interpretation": (
            "Rows are ranked on their evaluator's predicted metrics; the sweep "
            "never uses observed time to choose a target and never fills a "
            "missing metric with zero."),
    }


__all__ = [
    "CANDIDATE_ID_KEY", "CaseEvaluator", "PARETO_EPS", "SCHEMA",
    "compute_pareto_frontier", "compute_sweep_candidate_id",
    "enumerate_parallel_candidates", "parallel_report", "sweep_topologies",
]
