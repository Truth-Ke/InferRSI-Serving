"""SLA-constrained concurrency sizing by monotone bisection.

[Role] Find ``B* = min(B*_SLA, B*_VRAM)`` from an evaluator that reports the
  decode-step time and capacity feasibility for a batch size.
[Invariants] Batch sizes start at one; there is no serving floor.  A predicate
  must be monotone; a violation raises instead of fabricating a maximum.  The
  evaluator owns every physical number; this module applies no model-id
  multiplier and no residual backfill.
[Timeouts & Locks] O(log B) evaluator calls per predicate; no threads.
[Side-Effect Policy] Reads the case and calls the supplied evaluator only.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..schema.case import Case, parse_case
from ..unmodeled import assert_timing_supported

SCHEMA = "metax-sim.sla-sizing/1"


class BatchEvaluator(Protocol):
    """The physical evaluator supplied by the prediction layer.

    ``__call__(batch)`` returns at least ``step_ms`` (one decode step wall time
    for the whole DP replica at that batch).  Optional keys are ``tps``,
    ``vram_ok`` and ``unavailable_reasons``.  The evaluator may expose
    ``max_b_vram()`` or ``max_b_vram`` to avoid probing capacity.
    """

    def __call__(self, batch: int) -> Mapping[str, Any]: ...


@dataclass
class _Cache:
    evaluate: Callable[[int], Mapping[str, Any]]
    rows: dict[int, Mapping[str, Any]] = field(default_factory=dict)
    calls: int = 0

    def get(self, batch: int) -> Mapping[str, Any]:
        if batch not in self.rows:
            row = self.evaluate(int(batch))
            if not isinstance(row, Mapping):
                raise ValueError("sla_evaluator_must_return_mapping")
            self.rows[batch] = row
            self.calls += 1
        return self.rows[batch]

    def step_ms(self, batch: int) -> float:
        row = self.get(batch)
        if row.get("step_ms") is None:
            raise ValueError(
                "sla_evaluator_step_ms_required:"
                + ",".join(str(item) for item in
                           row.get("unavailable_reasons", ("unknown",))))
        value = row["step_ms"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"sla_evaluator_step_ms_invalid:{value}")
        return float(value)

    def vram_ok(self, batch: int) -> bool:
        row = self.get(batch)
        if "vram_ok" in row:
            return bool(row["vram_ok"])
        if "feasible" in row:
            return bool(row["feasible"])
        return True


def _max_true(cache: _Cache, predicate: Callable[[int], bool], high: int,
              *, label: str) -> int:
    """Largest b in [1, high] with a monotone true predicate, else 0."""
    if high < 1:
        return 0
    if not predicate(1):
        return 0
    if predicate(high):
        return high
    low, upper = 1, high
    while low + 1 < upper:
        middle = (low + upper) // 2
        if predicate(middle):
            low = middle
        else:
            upper = middle
    return low


def _verify_monotone(cache: _Cache, *, label: str, getter) -> None:
    points = sorted(cache.rows)
    previous = None
    for batch in points:
        value = getter(batch)
        if previous is not None:
            prev_batch, prev_value = previous
            if value < prev_value:
                raise ValueError(
                    f"sla_{label}_not_monotone:{prev_batch}->{batch}:"
                    f"{prev_value}->{value}")
        previous = (batch, value)


def _declared_max_vram(evaluate) -> int | None:
    value = getattr(evaluate, "max_b_vram", None)
    if value is None:
        return None
    value = value() if callable(value) else value
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("sla_max_b_vram_invalid")
    return max(0, int(value))


def solve_sla_sizing(
    case: Case | Mapping[str, Any],
    evaluate: BatchEvaluator,
    *,
    sla_ms: float,
    max_sequences: int,
    tokens_per_seq: int = 1,
    emitted_tokens_per_seq: float | None = None,
    phase: str = "decode",
    require_monotone: bool = True,
) -> dict[str, Any]:
    """Solve the maximum SLA-feasible concurrency and its throughput.

    ``sla_ms`` is the per-request inter-token budget.  The evaluator's
    ``step_ms(b)`` is the wall time of one decode step at batch ``b``.  The
    capacity bound comes from ``max_b_vram`` or the evaluator's ``vram_ok``.
    """
    assert_timing_supported(case, entry="solve_sla_sizing")
    parsed = parse_case(case)
    if isinstance(sla_ms, bool) or not isinstance(sla_ms, (int, float)) \
            or not math.isfinite(float(sla_ms)) or float(sla_ms) <= 0:
        raise ValueError(f"sla_ms_must_be_positive_finite:{sla_ms}")
    if isinstance(max_sequences, bool) or not isinstance(max_sequences, int) \
            or max_sequences < 1:
        raise ValueError(
            f"max_sequences_must_be_positive_int:{max_sequences}")
    if isinstance(tokens_per_seq, bool) or not isinstance(tokens_per_seq, int) \
            or tokens_per_seq < 1:
        raise ValueError(
            f"tokens_per_seq_must_be_positive_int:{tokens_per_seq}")
    if phase not in {"prefill", "decode"}:
        raise ValueError(f"sla_phase_invalid:{phase}")
    emitted = (float(emitted_tokens_per_seq) if emitted_tokens_per_seq is not None
               else float(tokens_per_seq))
    if not math.isfinite(emitted) or emitted <= 0:
        raise ValueError("emitted_tokens_per_seq_must_be_positive_finite")
    runtime = parsed.runtime
    batch_budget = max(1, runtime.max_num_batched_tokens // tokens_per_seq)
    b_max = min(int(max_sequences), int(runtime.max_num_seqs),
                batch_budget)
    if runtime.enable_chunked_prefill:
        b_max = max(b_max, min(int(max_sequences), int(runtime.max_num_seqs), 1))
    if b_max < 1:
        raise ValueError("sla_no_positive_batch_capacity")
    cache = _Cache(evaluate)
    b_sla = _max_true(cache, lambda b: cache.step_ms(b) <= float(sla_ms),
                      b_max, label="sla")
    declared_vram = _declared_max_vram(evaluate)
    if declared_vram is not None:
        # A declared capacity bound is authoritative; probing above it would
        # reinterpret "unknown capacity" as a real feasibility claim.
        b_vram = min(b_max, declared_vram)
    else:
        b_vram = _max_true(cache, cache.vram_ok, b_max, label="vram")
    b_feasible = min(b_sla, b_vram)
    if require_monotone:
        _verify_monotone(cache, label="step", getter=cache.step_ms)

    def tps(batch: int) -> float:
        if batch < 1:
            return 0.0
        row = cache.get(batch)
        declared = row.get("tps")
        if declared is not None:
            value = float(declared)
            if not math.isfinite(value) or value < 0:
                raise ValueError("sla_evaluator_tps_invalid")
            return value
        return emitted * batch * 1000.0 / cache.step_ms(batch)

    # The b=1 baseline is always evaluated: every reported gain is against a
    # real one-sequence step, never against a fabricated zero.
    step_b1 = cache.step_ms(1)
    tps_b1 = tps(1)
    step_feasible = cache.step_ms(b_feasible) if b_feasible >= 1 else None
    tps_feasible = tps(b_feasible) if b_feasible >= 1 else 0.0
    return {
        "schema": SCHEMA,
        "geometry": {"phase": phase, "tokens_per_seq": tokens_per_seq,
                     "emitted_tokens_per_seq": emitted,
                     "b_max": b_max, "sla_ms": float(sla_ms)},
        "b_sla": int(b_sla), "b_vram_max": int(b_vram),
        "b_feasible": int(b_feasible),
        "b_sla_is_proven_max": True,
        "feasible": bool(b_feasible >= 1),
        "feasibility_status": ("feasible" if b_feasible >= 1
                               else "no_sequence_fits_sla_or_vram"),
        "step_ms_at_b1": step_b1, "step_ms_feasible": step_feasible,
        "tps_at_b1": tps_b1,
        "tps_at_sla": tps_feasible,
        "tps_feasible": tps_feasible,
        "tps_per_die": None,
        "search": {
            "method": "monotone_bisection",
            "evaluations": cache.calls,
            "evaluated_batches": sorted(cache.rows),
            "max_sequences": int(max_sequences),
            "declared_vram_bound": declared_vram,
            "monotonicity_required": bool(require_monotone),
        },
        "evaluator_rows": {str(batch): dict(row)
                          for batch, row in sorted(cache.rows.items())},
        "interpretation": (
            "B* = min(B*_SLA, B*_VRAM); throughput uses emitted tokens per "
            "sequence and the evaluator's real step time. No serving floor, "
            "model-id multiplier or residual backfill is applied."),
    }


__all__ = ["BatchEvaluator", "SCHEMA", "solve_sla_sizing"]
