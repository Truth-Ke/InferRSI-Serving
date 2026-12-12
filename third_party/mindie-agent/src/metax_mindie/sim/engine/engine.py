"""Unique causal Engine: clock, event frontier and transaction settlement.

[Role] Execute selected physical work as causal service on shared resources.
  The Engine is the only writer of its RuntimeState clock, frontier, event
  sequences and transaction commits.
[Invariants] Service conserves work. Completion wakes only actual successors
  and releases declared allocations. FIFO is non-preemptive; fair service is
  capped max-min over the actual physical units. No second runtime, script
  replay, model-id latency multiplier, serving floor or residual backfill
  exists. Resource units are work per millisecond. The pure-Python engine is
  the only engine; optional native acceleration is not attached.
[Timeouts & Locks] Finite virtual events only; no threads, sleeps or I/O. A
  bounded settle/step budget reports zero progress instead of spinning.
[Side-Effect Policy] Mutates the inherited RuntimeState and Event handles it
  creates. A callback failure aborts advance; the Engine is not promised
  reusable after a contract error.
"""
from __future__ import annotations

from contextlib import contextmanager
import heapq
import math
from typing import Any, Mapping, Sequence

from .arbiter import component_rates, _fast_eligible_task
from .coupled import coupled_rates
from .lifecycle import _EngineLifecycleMixin
from .prepare import _EnginePrepareMixin
from .solo_step import _EngineSoloStepMixin
from .submit import _EngineSubmitMixin
from .types import (
    Allocation, Event, ExecutionError, PreparedStage, Resource,
    _EMPTY_TASK, _PreparedTask, _Task,
)
from .state import RuntimeState


#: Default no-progress guard of one Engine advance (structural, not physics).
DEFAULT_ZERO_PROGRESS_LIMIT = 100_000


def _stop_window(now: float, horizon: float, releases, latency_active, tasks) -> float:
    """Earliest boundary that must be observed before integrating further."""
    dt = horizon - now
    if releases:
        rel_dt = releases[0][0] - now
        if rel_dt < dt:
            dt = rel_dt
    if latency_active:
        if len(latency_active) == 1:
            ltask = tasks[next(iter(latency_active))]
            if ltask.start + ltask.latency > now:
                lat_dt = ltask.start + ltask.latency - now
                if lat_dt < dt:
                    dt = lat_dt
        else:
            for lkey in latency_active:
                ltask = tasks[lkey]
                if ltask.start + ltask.latency > now:
                    lat_dt = ltask.start + ltask.latency - now
                    if lat_dt < dt:
                        dt = lat_dt
    return dt


class Engine(
    _EnginePrepareMixin, _EngineSubmitMixin, _EngineLifecycleMixin,
    _EngineSoloStepMixin, RuntimeState,
):
    """One clock and one mutable causal root; see module invariants."""

    def __init__(
        self, resources: Sequence[Resource], *,
        pools: Mapping[str, float] | None = None, trace_limit: int = 0,
        pool_units: Mapping[str, int] | None = None,
        zero_progress_limit: int = DEFAULT_ZERO_PROGRESS_LIMIT,
    ):
        if not isinstance(zero_progress_limit, int) or isinstance(
                zero_progress_limit, bool) or zero_progress_limit < 1:
            raise ExecutionError("zero_progress_limit_invalid")
        resource_map = {}
        for resource in resources:
            if not isinstance(resource, Resource):
                raise ExecutionError("resource_requires_Resource")
            if resource.name in resource_map:
                raise ExecutionError(f"resource_already_declared:{resource.name}")
            resource_map[resource.name] = resource
        super().__init__(
            resources=resource_map, pools=pools, trace_limit=trace_limit,
            pool_units=pool_units, zero_progress_limit=zero_progress_limit)
        self._memory_context: dict | None = None
        self._memory_context_fast: tuple | None = None
        self._stage_id_prepared: dict[int, tuple[Any, _PreparedTask]] = {}
        self._stage_proto_prepared: dict[tuple, tuple] = {}
        self._compiled_programs: dict[int, tuple[Any, Any]] = {}
        self._seen_floor_peaks: set[int] = set()
        self._empty_task: _PreparedTask = _EMPTY_TASK
        self.memory_ledger_error: str | None = None
        self._fifo_live = 0
        self._fifo_names: frozenset[str] = frozenset()
        self._fifo_resource_count = -1

    @property
    def accel_backend(self) -> str:
        return "python"

    @property
    def accel_reason(self):
        return "native_acceleration_deferred"

    def accel_status(self) -> dict:
        """Explicit no-accelerator telemetry; there is no native mirror."""
        return {
            "accel_backend": self.accel_backend,
            "requested": None,
            "backend_reason": self.accel_reason,
            "python_steps": int(self.advance_steps),
        }

    def _frontier_next_release(self) -> float:
        return self._releases[0][0] if self._releases else math.inf

    def fifo_resource_names(self) -> frozenset[str]:
        """Declared ``fifo`` resource names, memoized on the resource count."""
        if len(self.resources) != self._fifo_resource_count:
            self._fifo_names = frozenset(
                name for name, resource in self.resources.items()
                if resource.policy == "fifo")
            self._fifo_resource_count = len(self.resources)
        return self._fifo_names

    def task_uses_fifo(self, task: _Task) -> bool:
        names = self.fifo_resource_names()
        if not names:
            return False
        return any(name in names for name in task.demand)

    def extend(self, resources=(), pools=None, pool_units=None):
        """Add a disjoint physical pool to the same virtual clock."""
        for resource in resources:
            existing = self.resources.get(resource.name)
            if existing is not None:
                if existing != resource:
                    raise ExecutionError(
                        f"resource_redeclared_differently:{resource.name}")
                continue
            self.resources[resource.name] = resource
            self.serviced[resource.name] = self.busy_ms[resource.name] = 0
        for name, capacity in (pools or {}).items():
            units = (pool_units or {}).get(name, 1)
            if name in self.pools:
                if self.pools[name] != capacity or self.pool_units[name] != units:
                    raise ExecutionError(f"pool_redeclared_differently:{name}")
                continue
            self.pools[name] = capacity
            self.pool_units[name] = units
            self.allocated[name] = self.peak_allocated[name] = 0
            self._pool_unit_masks[name] = 0
            self._alloc_state_version += 1
        self._seen_floor_peaks.clear()
        self._compiled_programs.clear()
        self._stage_id_prepared.clear()
        self._stage_proto_prepared.clear()
        self._pair_rate_cache.clear()

    def bind_memory(self, memory, *, pools: Sequence[str] = ("hbm",)) -> bool:
        """Idempotently bind one default allocation ledger.

        The ledger is a caller-owned capacity object with ``bind_runtime`` and
        optional grant methods; the Engine never invents a ledger.  A different
        already-bound ledger is never overwritten.
        """
        if memory is None:
            return self.memory is None
        if self.memory is not None and self.memory is not memory:
            return False
        already = (self.memory is memory
                   and getattr(memory, "runtime_state", None) is self)
        self.memory = memory
        self.memory_pools.update(str(pool) for pool in pools)
        self._memory_pools_frozen = frozenset(self.memory_pools)
        self._memory_ledgers[id(memory)] = memory
        if already:
            return True
        binder = getattr(memory, "bind_runtime", None)
        if binder is not None:
            try:
                binder(self)
            except ValueError as error:
                if "pool_capacity_invalid" not in str(error):
                    raise
                self.memory_ledger_error = str(error)
        return True

    @contextmanager
    def memory_scope(self, memory=None, *, replica: int = 0, stage: int = 0,
                     pools: Sequence[str] = ("hbm",), bindings=None):
        """Attach a real ledger/binding to tasks submitted inside this block."""
        previous = self._memory_context
        previous_fast = self._memory_context_fast
        ledger = memory if memory is not None else self.memory
        if ledger is not None:
            self._memory_ledgers[id(ledger)] = ledger
        pools_frozen = (
            pools if pools.__class__ is frozenset
            else frozenset(str(pool) for pool in pools))
        norm_bindings = dict(bindings) if bindings else {}
        rep_i, stg_i = int(replica), int(stage)
        context = {"memory": ledger, "pools": pools_frozen,
                   "replica": rep_i, "stage": stg_i,
                   "bindings": norm_bindings}
        self._memory_context = context
        self._memory_context_fast = (
            ledger, pools_frozen, norm_bindings if norm_bindings else None,
            rep_i, stg_i)
        try:
            yield context
        finally:
            self._memory_context = previous
            self._memory_context_fast = previous_fast

    def memory_grant(self, name: str) -> dict | None:
        record = self._memory_grants.get(str(name))
        if record is None:
            return None
        return {"name": str(name), "replica": record["replica"],
                "ledger": record["ledger"], "binding": dict(record["binding"])}

    def _rates(self) -> dict[str, dict[int, float]]:
        return component_rates(
            self.resources, self._tasks, self._active,
            coupled_solver=coupled_rates,
            coupled_active=self._coupled_active,
            placed_active=self._placed_active)

    def _wake(self, event: Event) -> None:
        from . import frontier
        frontier.wake_successors(self, event)

    def _push_ready(self, key: int) -> None:
        from . import frontier
        frontier.push_ready(self, key)

    def _push_completable(self, key: int) -> None:
        from . import frontier
        frontier.push_completable(self, key)

    def _queue(self, task: _Task) -> None:
        from . import frontier
        frontier.queue_ready(self, task)

    def settle(self) -> None:
        """Drain due releases, admissions, zero-work completions and callbacks."""
        self._settle()

    def advance(
        self, *, until: Sequence[Event] = (), horizon: float = math.inf,
        first: bool = True, max_steps: int | None = None,
    ) -> tuple[Event, ...]:
        """Advance to a target completion/arrival without skipping releases."""
        if horizon < self.now:
            raise ExecutionError("time_cannot_move_backwards")
        if max_steps is not None and (not isinstance(max_steps, int)
                                      or isinstance(max_steps, bool)
                                      or max_steps < 1):
            raise ExecutionError("max_steps_invalid")
        until_tuple = until if until.__class__ is tuple else tuple(until)
        n_until = len(until_tuple)
        until_one = until_tuple[0] if n_until == 1 else None
        until_two_0 = until_tuple[0] if n_until == 2 else None
        until_two_1 = until_tuple[1] if n_until == 2 else None
        self.advance_calls += 1
        steps = 0
        active = self._active
        tasks = self._tasks
        releases = self._releases
        latency_active = self._latency_active
        busy_ms = self.busy_ms
        serviced = self.serviced
        completable = self._completable
        completable_seen = self._completable_seen
        resources = self.resources
        _settle = self._settle
        _step_solo_fast = self._step_solo_fast
        _isfinite = math.isfinite
        _ulp = math.ulp
        _nextafter = math.nextafter
        _heappush = heapq.heappush
        _inf = math.inf
        while True:
            _settle()
            if until_one is not None:
                if until_one.time is not None:
                    return until_tuple
                complete = ()
            elif until_two_0 is not None:
                d0 = until_two_0.time is not None
                d1 = until_two_1.time is not None
                if d0 and d1:
                    return until_tuple
                if d0 or d1:
                    complete = (until_two_0,) if d0 else (until_two_1,)
                    if first:
                        return complete
                else:
                    complete = ()
            elif first and n_until:
                complete = ()
                for event in until_tuple:
                    if event.time is not None:
                        return tuple(ev for ev in until_tuple
                                     if ev.time is not None)
            elif n_until:
                complete = tuple(ev for ev in until_tuple if ev.time is not None)
                if len(complete) == n_until:
                    return complete
            else:
                complete = ()
            if not tasks and self._promises:
                raise ExecutionError("execution_has_unresolved_programs")
            now = self.now
            if not tasks or now >= horizon:
                return complete
            if max_steps is not None and steps >= max_steps:
                raise ExecutionError("execution_step_budget_exhausted")
            n_act = len(active)
            if n_act == 0:
                dt = horizon - now
                if releases:
                    rel_dt = releases[0][0] - now
                    if rel_dt < dt:
                        dt = rel_dt
                if not _isfinite(dt):
                    names = ",".join(t.event.name for t in tasks.values())
                    raise ExecutionError(f"execution_stalled:{names[:300]}")
                next_time = now + dt
                if dt > 0 and next_time == now:
                    next_time = _nextafter(now, _inf)
                self.advance_steps += 1
                steps += 1
                self.now = next_time
                continue
            solo_key = 0
            solo_task = None
            if n_act == 1:
                solo_key = next(iter(active))
                solo_task = tasks[solo_key]
            if solo_task is not None and _fast_eligible_task(resources, solo_task):
                next_solo = _step_solo_fast(solo_key, solo_task, now, horizon,
                                            max_steps)
                if next_solo is not None:
                    self.advance_steps += 1
                    steps += 1
                    self.now = next_solo
                    continue
            rates = self._rates()
            dt = _stop_window(now, horizon, releases, latency_active, tasks)
            for name, consumers in rates.items():
                for key, rate in consumers.items():
                    if rate == 0.0:
                        raise ExecutionError(f"service_rate_underflow:{name}")
                    work_dt = tasks[key].remaining[name] / rate
                    if work_dt < dt:
                        dt = work_dt
            if not _isfinite(dt):
                names = ",".join(task.event.name for task in tasks.values())
                raise ExecutionError(f"execution_stalled:{names[:300]}")
            next_time = now + dt
            if dt > 0 and next_time == now:
                next_time = _nextafter(now, _inf)
            for name, consumers in rates.items():
                busy_ms[name] += dt
                for key, rate in consumers.items():
                    task = tasks[key]
                    remaining = task.remaining[name]
                    scaled = dt * rate
                    if scaled >= remaining:
                        used, residual = remaining, 0.0
                    else:
                        residual = remaining - scaled
                        if residual <= 4 * _ulp(remaining):
                            used, residual = remaining, 0.0
                        else:
                            used = scaled
                    service = task.service
                    service[name] = service.get(name, 0.0) + used
                    serviced[name] += used
                    if residual:
                        task.remaining[name] = residual
                    else:
                        del task.remaining[name]
                        if not task.remaining and task.latency <= 0.0:
                            completable_seen.add(key)
                            _heappush(completable, key)
            self.advance_steps += 1
            steps += 1
            self.now = next_time

    def service_of(self, event: Event) -> dict[str, float]:
        task = self._tasks.get(event.sequence)
        return {} if task is None else dict(task.service)

    def summary(self) -> dict:
        return {
            "time_ms": self.now, "serviced": dict(self.serviced),
            "resource_busy_ms": dict(self.busy_ms),
            "peak_allocated": dict(self.peak_allocated),
            "live_allocated": dict(self.allocated),
            "peak_allocated_per_unit": {
                f"{pool}:unit{unit}": value
                for (pool, unit), value in self.peak_unit_allocated.items()},
            "completed_tasks": self.completed_count, "live_tasks": len(self._tasks),
            "live_programs": len(self._promises),
            "peak_live_tasks": self.peak_tasks,
            "blocked_tasks": len(self._ready_heap),
            "advance_calls": self.advance_calls,
            "advance_steps": self.advance_steps,
            "python_steps": int(self.advance_steps),
            "allocation_events": self.allocation_event_count,
            "retained_allocation_events": len(self.allocation_trace),
            "retained_trace_events": len(self.trace),
            "trace_dropped": self.trace_dropped,
            "accel_backend": self.accel_backend,
            "accel_reason": self.accel_reason,
        }


__all__ = [
    "Allocation", "Engine", "Event", "ExecutionError", "PreparedStage",
    "Resource",
]
