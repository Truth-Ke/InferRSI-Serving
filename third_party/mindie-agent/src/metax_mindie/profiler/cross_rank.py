"""Cross-rank p50 statistics, slow-rank vs slow-link attribution, and MoE EP balance.

Source files (read-only port provenance):
  profiler/mindie_profiler/cross_rank.py
  profiler/mindie_profiler/cross_rank_clock.py
  profiler/mindie_profiler/cross_rank_span.py
  profiler/mindie_profiler/cross_rank_stragglers.py


Ported from ``mindie-agent-ref/profiler/mindie_profiler/cross_rank.py`` plus
``cross_rank_clock.py``, ``cross_rank_span.py`` and
``cross_rank_stragglers.py``.

Dropped or generalized as Ascend-specific: the HCCS transport entry in the
bandwidth-floor table (transport floors are now caller-supplied data),
``hcom_*`` collective naming (normalized collective kind is used), and
AI-CPU accounting.  Thresholds are explicit keyword arguments rather than
chip- or fabric-specific calibration constants.

[Role]
  Aggregate per-window observations into per-rank and per-step medians, find
  the slowest rank by wall p50, separate collective ``slow_rank`` (compute or
  host-dispatch straggler causing peer wait) from ``slow_link`` (communication
  transport bottleneck), and evaluate MoE Expert Parallelism load balance and
  communication masking.

[Invariants]
  * Every statistic is computed from measured window observations or explicit
    records; missing values stay ``None`` and are never fabricated as 0.
  * ``slow_rank`` identifies the latest-entering rank (largest preceding
    compute/host lag) as the perpetrator and earliest-entering ranks as
    victims.  Entry/exit skew is computed only through a declared common clock
    reference; raw per-rank starts are never shifted by subtracting each
    rank's minimum.
  * A missing clock relation leaves local durations, transport evidence and
    the union unavailable only for spans/order that need it.
  * A slow-link rank needs its own paired payload/explicit transit result or
    retransmission.  A group-level payload is not divided by another rank's
    transit, and the longest local duration is never a rank-attribution
    fallback; missing pairs stay unknown.
  * Activity sums are not wall clock; window counts are not step counts.
  * No thermal/power conclusion is drawn from timing alone.

[Timeouts & Locks]
  O(N log N) medians and linear collective/MoE scans over bounded
  observations; no I/O, subprocesses, or locks.

[Side-Effect Policy]
  Pure computation over immutable observations and mappings.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import replace
from typing import Any, Iterable, Mapping, Sequence

from .accounting import DEFAULT_ALL_BLOCKS, account_window
from .events import ClockDomain, Event, Observation, Window

MOE_OP_KEYWORDS = (
    "groupedmatmul",
    "grouped_matmul",
    "moedistributedispatch",
    "moedistributecombine",
    "moecomputeexperttokens",
    "moegatingtopksoftmax",
    "moetokenpermute",
    "moeinitrouting",
    "moe_token",
    "moe_gating",
    "moe_distribute",
)

_COLLECTIVE_KINDS = (
    "allreduce", "allgather", "reducescatter", "alltoallv", "alltoall",
    "broadcast", "send", "recv",
)


def p50(values: Iterable[float | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return None
    return round(float(statistics.median(clean)), 6)


def _ms(value: int | float | None) -> float | None:
    return None if value is None else round(float(value) / 1_000_000.0, 6)


def _common_reference_domain(observations: Sequence[Observation]) -> str | None:
    events = [event for obs in observations for event in obs.events]
    if not events:
        return None
    references = set()
    for event in events:
        clock = event.clock
        if not clock.comparable:
            return None
        references.add(str(clock.reference_domain))
    for obs in observations:
        window_clock = obs.window.clock
        if window_clock is not None:
            if not window_clock.comparable:
                return None
            references.add(str(window_clock.reference_domain))
    if len(references) != 1:
        return None
    return references.pop()


def _resolve_window_clock(obs: Observation) -> tuple[ClockDomain | None, str | None]:
    """Resolve the window's clock relation without using event order.

    An explicit ``Window.clock`` always wins.  Otherwise the relation is usable
    only when all contributing events declare one coordinate domain and the
    unique clock relation maps both window endpoints to one reference interval.
    """
    window = obs.window
    if window.clock is not None:
        if not window.clock.comparable:
            return None, "window_clock_not_comparable"
        start_ns = window.clock.to_reference_ns(window.start_ns)
        end_ns = window.clock.to_reference_ns(window.end_ns)
        if start_ns is None or end_ns is None or end_ns <= start_ns:
            return None, "window_clock_unmappable"
        return window.clock, None
    if not obs.events:
        return None, "no_events"
    domains = {event.clock.domain for event in obs.events}
    if len(domains) != 1:
        return None, "window_clock_ambiguous"
    candidates = sorted(
        {event.clock for event in obs.events},
        key=lambda clock: (
            clock.domain, clock.reference_domain or "",
            clock.reference_scale_num, clock.reference_scale_den,
            clock.offset_ns if clock.offset_ns is not None else 0,
            clock.valid_from_ns if clock.valid_from_ns is not None else -1,
            clock.valid_to_ns if clock.valid_to_ns is not None else -1,
        ),
    )
    mapped: dict[tuple[int, int], ClockDomain] = {}
    for clock in candidates:
        if not clock.comparable:
            continue
        start_ns = clock.to_reference_ns(window.start_ns)
        end_ns = clock.to_reference_ns(window.end_ns)
        if start_ns is None or end_ns is None or end_ns <= start_ns:
            continue
        mapped[(start_ns, end_ns)] = clock
    if not mapped:
        return None, "window_clock_unmappable"
    if len(mapped) > 1:
        return None, "window_clock_ambiguous"
    (_start, _end), clock = next(iter(mapped.items()))
    return clock, None


def _map_event_interval(
    obs: Observation,
    event: Event,
    window_clock: ClockDomain | None,
) -> tuple[int, int, str | None] | tuple[None, None, str]:
    """Map one event to the common reference after the correct clipping."""
    clock = event.clock
    if not clock.comparable:
        return None, None, "no_reference_mapping"
    if window_clock is not None:
        if event.clock.domain == window_clock.domain:
            clipped = event.clipped(obs.window.start_ns, obs.window.end_ns)
            if clipped is None:
                return None, None, "outside_window"
            local_start, local_end = clipped
        else:
            mapped_start = clock.to_reference_ns(event.start_ns)
            mapped_end = clock.to_reference_ns(event.end_ns)
            window_start = window_clock.to_reference_ns(obs.window.start_ns)
            window_end = window_clock.to_reference_ns(obs.window.end_ns)
            if mapped_start is None or mapped_end is None:
                return None, None, "outside_validity"
            if window_start is None or window_end is None:
                return None, None, "window_clock_unmappable"
            local_start = max(mapped_start, window_start)
            local_end = min(mapped_end, window_end)
            if local_end <= local_start:
                return None, None, "outside_window"
            return int(local_start), int(local_end), None
    else:
        local_start, local_end = event.start_ns, event.end_ns
    mapped_start = clock.to_reference_ns(local_start)
    mapped_end = clock.to_reference_ns(local_end)
    if mapped_start is None or mapped_end is None:
        return None, None, "outside_validity"
    if mapped_end < mapped_start:
        return None, None, "mapping_unavailable"
    return int(mapped_start), int(mapped_end), None


def _preceding_projection(obs: Observation, reference: str | None) -> dict[str, Any] | None:
    """Map this observation's window and events for preceding-gap facts."""
    if reference is None or not obs.events:
        return None
    window_clock, window_reason = _resolve_window_clock(obs)
    if window_clock is None:
        return {
            "window": None,
            "mapped_by_id": {},
            "preceding_available": False,
            "reason": window_reason,
        }
    start_ns = window_clock.to_reference_ns(obs.window.start_ns)
    end_ns = window_clock.to_reference_ns(obs.window.end_ns)
    if start_ns is None or end_ns is None or end_ns <= start_ns:
        return {
            "window": None,
            "mapped_by_id": {},
            "preceding_available": False,
            "reason": "window_clock_unmappable",
        }
    mapped_by_id: dict[int, Event] = {}
    preceding_available = True
    for event in obs.events:
        mapped_start, mapped_end, _reason = _map_event_interval(obs, event, window_clock)
        if mapped_start is None or mapped_end is None:
            preceding_available = False
            continue
        mapped_by_id[id(event)] = replace(event, start_ns=mapped_start, end_ns=mapped_end)
    return {
        "window": Window(
            start_ns,
            end_ns,
            step=obs.window.step,
            label=obs.window.label,
            source=obs.window.source,
        ),
        "mapped_by_id": mapped_by_id,
        "preceding_available": preceding_available,
        "reason": None if preceding_available else "event_interval_unmappable",
    }


def _reference_projections(
    observations: Sequence[Observation],
) -> tuple[str, dict[int, dict[str, Any]]] | None:
    """Build mapped event/window/accounting copies for one common reference."""
    reference = _common_reference_domain(observations)
    if reference is None:
        return None
    projections: dict[int, dict[str, Any]] = {}
    for obs in observations:
        if not obs.events:
            return None
        window_clock, window_reason = _resolve_window_clock(obs)
        mapped_events: list[Event] = []
        unmapped = 0
        for event in obs.events:
            mapped_start, mapped_end, _reason = _map_event_interval(obs, event, window_clock)
            if mapped_start is None or mapped_end is None:
                unmapped += 1
                continue
            mapped_events.append(replace(event, start_ns=mapped_start, end_ns=mapped_end))
        if not mapped_events:
            return None
        if window_clock is not None:
            start_ns = window_clock.to_reference_ns(obs.window.start_ns)
            end_ns = window_clock.to_reference_ns(obs.window.end_ns)
        else:
            start_ns = min(event.start_ns for event in mapped_events)
            end_ns = max(event.end_ns for event in mapped_events)
        if start_ns is None or end_ns is None or end_ns <= start_ns:
            return None
        mapped_window = Window(
            start_ns,
            end_ns,
            step=obs.window.step,
            label=obs.window.label,
            source=obs.window.source,
        )
        projections[id(obs)] = {
            "reference_domain": reference,
            "events": mapped_events,
            "window": mapped_window,
            "accounting": account_window(mapped_events, mapped_window),
            "mapped_event_count": len(mapped_events),
            "unmapped_event_count": unmapped,
            "complete": unmapped == 0,
            "window_clock_reason": window_reason,
        }
    return reference, projections


def _observation_accounting(obs: Observation, projections: dict[int, dict[str, Any]] | None):
    if projections is None:
        return obs.accounting
    return projections[id(obs)]["accounting"]


def _local_moe_ms(obs: Observation) -> float | None:
    moe_ns = obs.accounting.block_union_ns.get("MoE") or 0
    if moe_ns > 0:
        return moe_ns / 1_000_000.0
    total = 0
    for event in obs.events:
        text = f"{event.op_type} {event.name}".lower()
        if event.block == "MoE" or any(kw in text for kw in MOE_OP_KEYWORDS):
            total += max(0, event.end_ns - event.start_ns)
    return total / 1_000_000.0 if total > 0 else None


def _metric(accounting, name: str) -> float | None:
    value = getattr(accounting, f"{name}_ns", None)
    return _ms(value)


def _block_ms(accounting, block: str) -> float | None:
    return _ms(accounting.block_union_ns.get(block))


def _block_share(accounting, block: str) -> float | None:
    return accounting.block_share_pct.get(block)


def cross_rank_union_span(
    observations: Sequence[Observation],
    *,
    reference_domain: str | None = None,
) -> dict[str, Any]:
    """Union span plus the coverage facts from one streaming clipped pass."""
    rank_domains: dict[str, set[str]] = {}
    window_ranks: set[str] = set()
    mapped_ranks: set[str] = set()
    declared_references: set[str] = set()
    mapped_references: set[str] = set()
    window_keys: set[tuple[Any, Any, int, int]] = set()
    window_labels: set[str] = set()
    failure_reasons: dict[str, int] = {}

    def fail(reason: str) -> None:
        failure_reasons[reason] = failure_reasons.get(reason, 0) + 1

    scanned_event_count = 0
    clipped_event_count = 0
    mapped_event_count = 0
    window_endpoint_count = 0
    mapped_window_endpoint_count = 0
    mapped_window_count = 0
    min_start_ns: int | None = None
    max_end_ns: int | None = None
    for obs in observations:
        window = obs.window
        window_keys.add((window.step, window.label, int(window.start_ns), int(window.end_ns)))
        if window.label:
            window_labels.add(str(window.label))
        window_endpoint_count += 2
        window_clock, window_reason = _resolve_window_clock(obs)
        if window_clock is None:
            fail(window_reason or "window_clock_unavailable")
        else:
            mapped_window_start = window_clock.to_reference_ns(window.start_ns)
            mapped_window_end = window_clock.to_reference_ns(window.end_ns)
            if (
                mapped_window_start is None or mapped_window_end is None
                or mapped_window_end <= mapped_window_start
            ):
                fail("window_clock_unmappable")
            else:
                mapped_window_count += 1
                mapped_window_endpoint_count += 2
                declared_references.add(str(window_clock.reference_domain))
                mapped_references.add(str(window_clock.reference_domain))
                if window.clock is not None:
                    min_start_ns = (
                        mapped_window_start if min_start_ns is None
                        else min(min_start_ns, mapped_window_start)
                    )
                    max_end_ns = (
                        mapped_window_end if max_end_ns is None
                        else max(max_end_ns, mapped_window_end)
                    )
        for event in obs.events:
            scanned_event_count += 1
            rank_domains.setdefault(obs.rank_id, set()).add(event.clock.domain)
            clipped = event.clipped(window.start_ns, window.end_ns)
            if clipped is None:
                continue
            clipped_event_count += 1
            window_ranks.add(obs.rank_id)
            clock = event.clock
            if not clock.comparable:
                fail("no_reference_mapping")
                continue
            declared_references.add(str(clock.reference_domain))
            start_ns, end_ns, reason = _map_event_interval(obs, event, window_clock)
            if start_ns is None or end_ns is None:
                fail(reason or "mapping_unavailable")
                continue
            mapped_event_count += 1
            mapped_ranks.add(obs.rank_id)
            mapped_references.add(str(clock.reference_domain))
            min_start_ns = start_ns if min_start_ns is None else min(min_start_ns, start_ns)
            max_end_ns = end_ns if max_end_ns is None else max(max_end_ns, end_ns)

    ordered_rank_domains = {rank: sorted(domains) for rank, domains in sorted(rank_domains.items())}
    unmapped_event_count = clipped_event_count - mapped_event_count
    mapped_rank_count = len(mapped_ranks)
    window_mapping_complete = mapped_window_count == len(observations)
    unmapped_rank_ids = sorted(window_ranks - mapped_ranks)
    declared_sorted = sorted(declared_references)
    mapped_sorted = sorted(mapped_references)
    actual_reference = (
        declared_sorted[0] if len(declared_sorted) == 1
        else mapped_sorted[0] if len(mapped_sorted) == 1
        else None
    )
    if len(declared_references) > 1:
        fail("reference_domain_mismatch")
    if reference_domain is not None and declared_references and declared_sorted != [reference_domain]:
        fail("requested_reference_domain_mismatch")
    if clipped_event_count == 0:
        fail("no_window_events")
    elif mapped_event_count == 0:
        fail("no_mapped_events")
    elif unmapped_event_count > 0:
        fail("partial_mapping")
    if not window_mapping_complete:
        fail("window_mapping_unavailable")

    if clipped_event_count == 0:
        reason = "no_window_events"
    elif len(declared_references) > 1:
        reason = "reference_domain_mismatch"
    elif reference_domain is not None and declared_references and declared_sorted != [reference_domain]:
        reason = "requested_reference_domain_mismatch"
    elif mapped_event_count == 0:
        reason = (
            "outside_validity" if failure_reasons.get("outside_validity")
            else "no_reference_mapping" if failure_reasons.get("no_reference_mapping")
            else "no_mapped_events"
        )
    elif unmapped_event_count > 0:
        reason = "outside_validity" if failure_reasons.get("outside_validity") else "partial_mapping"
    elif not window_mapping_complete:
        reason = "window_mapping_unavailable"
    elif len(declared_references) != 1:
        reason = "reference_domain_unavailable"
    else:
        reason = None

    common = {
        "clock_relation": "no_events" if clipped_event_count == 0 else (
            "sourced_reference" if reason is None else "unavailable_clock_relation"
        ),
        "requested_reference_domain": reference_domain,
        "actual_reference_domain": actual_reference,
        "declared_reference_domains": declared_sorted,
        "mapped_reference_domains": mapped_sorted,
        "reference_available": reason is None,
        "reason": reason,
        "failure_reason": reason,
        "failure_reasons": dict(sorted(failure_reasons.items())),
        "scanned_event_count": scanned_event_count,
        "event_count": clipped_event_count,
        "window_event_count": clipped_event_count,
        "mapped_event_count": mapped_event_count,
        "unmapped_event_count": unmapped_event_count,
        "endpoint_count": clipped_event_count * 2,
        "mapped_endpoint_count": mapped_event_count * 2,
        "window_endpoint_count": window_endpoint_count,
        "mapped_window_endpoint_count": mapped_window_endpoint_count,
        "mapped_window_count": mapped_window_count,
        "window_mapping_complete": window_mapping_complete,
        "mapped_rank_count": mapped_rank_count,
        "window_rank_count": len(window_ranks),
        "unmapped_rank_ids": unmapped_rank_ids,
        "window_count": len(window_keys),
        "window_labels": sorted(window_labels),
        "rank_count": len(rank_domains),
        "rank_domains": ordered_rank_domains,
    }
    if clipped_event_count == 0:
        return {**common, "status": "no_events", "reference_domain": None,
                "span_ns": None, "span_ms": None}
    span_available = (
        reason is None
        and len(declared_references) == 1
        and min_start_ns is not None
        and max_end_ns is not None
        and mapped_event_count == clipped_event_count
        and window_mapping_complete
    )
    if not span_available:
        return {**common, "status": "unavailable_clock_relation", "reference_domain": None,
                "span_ns": None, "span_ms": None}
    resolved_reference = next(iter(declared_references))
    span_ns = max_end_ns - min_start_ns
    return {**common, "status": "available", "reference_domain": resolved_reference,
            "span_ns": int(span_ns), "span_ms": _ms(span_ns)}


def aggregate_observations(observations: Sequence[Observation]) -> dict:
    reference_data = _reference_projections(observations)
    projections = reference_data[1] if reference_data is not None else None
    comparison_domain = reference_data[0] if reference_data is not None else "local"

    def accounting_for(obs: Observation):
        return _observation_accounting(obs, projections)

    usable = [obs for obs in observations if obs.accounting.available]
    steps = sorted({obs.window.step for obs in observations if obs.window.step is not None})
    comparison_complete = bool(projections is not None) and all(
        projections[id(obs)].get("complete", False) for obs in usable
    )
    comparison_unmapped = sum(
        projections[id(obs)].get("unmapped_event_count", 0) for obs in usable
    ) if projections is not None else 0
    return {
        "comparison_domain": comparison_domain,
        "comparison_complete": comparison_complete,
        "comparison_unmapped_event_count": comparison_unmapped,
        "observation_count": len(observations),
        "observations_with_data": len(usable),
        "step_count": len(steps),
        "rank_count": len({obs.rank_id for obs in observations}),
        "steady_steps": steps,
        "request_wall_ms_p50": p50(_metric(obs.accounting, "request_wall") for obs in usable),
        "observed_event_span_ms_p50": p50(_metric(accounting_for(obs), "observed_event_span") for obs in usable),
        "device_busy_union_ms_p50": p50(_metric(accounting_for(obs), "busy_union") for obs in usable),
        "device_activity_sum_ms_p50": p50(_metric(accounting_for(obs), "device_activity_sum") for obs in usable),
        "exposed_comm_ms_p50": p50(_metric(accounting_for(obs), "exposed_comm") for obs in usable),
        "device_uncovered_ms_p50": p50(_metric(accounting_for(obs), "device_uncovered") for obs in usable),
        "total_cost_ms_p50": p50(_metric(accounting_for(obs), "total_cost") for obs in usable),
        "clipped_event_count": sum(obs.accounting.clipped_event_count for obs in usable),
        "local_wall_ms_p50": p50(_metric(obs.accounting, "observed_event_span") for obs in usable),
        # Deprecated aliases.
        "wall_ms_p50": p50(_metric(accounting_for(obs), "observed_event_span") for obs in usable),
        "busy_union_ms_p50": p50(_metric(accounting_for(obs), "busy_union") for obs in usable),
        "kernel_sum_ms_p50": p50(_metric(accounting_for(obs), "device_activity_sum") for obs in usable),
        "host_gap_ms_p50": p50(_metric(accounting_for(obs), "device_uncovered") for obs in usable),
        "underfeed_bubble_ratio_p50": p50(accounting_for(obs).underfeed_ratio for obs in usable),
        "coverage_ratio_p50": p50(accounting_for(obs).coverage_ratio for obs in usable),
    }


def rank_summaries(observations: Sequence[Observation]) -> list[dict]:
    reference_data = _reference_projections(observations)
    projections = reference_data[1] if reference_data is not None else None
    comparison_domain = reference_data[0] if reference_data is not None else "local"

    def accounting_for(obs: Observation):
        return _observation_accounting(obs, projections)

    by_rank: dict[str, list[Observation]] = {}
    for obs in observations:
        by_rank.setdefault(obs.rank_id, []).append(obs)
    rows: list[dict] = []
    for rank_id in sorted(by_rank):
        group = by_rank[rank_id]
        usable = [obs for obs in group if obs.accounting.available]
        rank_index = next((obs.rank_index for obs in group if obs.rank_index is not None), None)
        comparison_complete = bool(projections is not None) and all(
            projections[id(obs)].get("complete", False) for obs in usable
        )
        comparison_unmapped = sum(
            projections[id(obs)].get("unmapped_event_count", 0) for obs in usable
        ) if projections is not None else 0
        row = {
            "rank": rank_index if rank_index is not None else rank_id,
            "rank_id": rank_id,
            "rank_index": rank_index,
            "observations": len(group),
            "observations_with_data": len(usable),
            "empty_windows": len(group) - len(usable),
            "steps": sorted({obs.window.step for obs in group if obs.window.step is not None}),
            "event_count": sum(obs.accounting.event_count for obs in group),
            "comm_event_count": sum(obs.accounting.comm_event_count for obs in group),
            "clipped_event_count": sum(obs.accounting.clipped_event_count for obs in group),
            "clock_domains": sorted({event.clock.domain for obs in group for event in obs.events}),
            "clock_reference_domains": sorted({
                event.clock.reference_domain
                for obs in group for event in obs.events
                if event.clock.reference_domain is not None
            }),
            "comparison_domain": comparison_domain,
            "comparison_complete": comparison_complete,
            "comparison_unmapped_event_count": comparison_unmapped,
            "request_wall_ms_p50": p50(_metric(obs.accounting, "request_wall") for obs in usable),
            "observed_event_span_ms_p50": p50(_metric(accounting_for(obs), "observed_event_span") for obs in usable),
            "device_busy_union_ms_p50": p50(_metric(accounting_for(obs), "busy_union") for obs in usable),
            "device_activity_sum_ms_p50": p50(_metric(accounting_for(obs), "device_activity_sum") for obs in usable),
            "exposed_comm_ms_p50": p50(_metric(accounting_for(obs), "exposed_comm") for obs in usable),
            "device_uncovered_ms_p50": p50(_metric(accounting_for(obs), "device_uncovered") for obs in usable),
            "total_cost_ms_p50": p50(_metric(accounting_for(obs), "total_cost") for obs in usable),
            "wall_ms_p50": p50(_metric(accounting_for(obs), "observed_event_span") for obs in usable),
            "busy_union_ms_p50": p50(_metric(accounting_for(obs), "busy_union") for obs in usable),
            "kernel_sum_ms_p50": p50(_metric(accounting_for(obs), "device_activity_sum") for obs in usable),
            "host_gap_ms_p50": p50(_metric(accounting_for(obs), "device_uncovered") for obs in usable),
            "underfeed_bubble_ratio_p50": p50(accounting_for(obs).underfeed_ratio for obs in usable),
            "coverage_ratio_p50": p50(accounting_for(obs).coverage_ratio for obs in usable),
            "local_wall_ms_p50": p50(_metric(obs.accounting, "observed_event_span") for obs in usable),
            "local_block_union_ms_p50": {
                block: p50(_block_ms(obs.accounting, block) for obs in usable)
                for block in DEFAULT_ALL_BLOCKS
            },
            "block_union_ms_p50": {
                block: p50(_block_ms(accounting_for(obs), block) for obs in usable)
                for block in DEFAULT_ALL_BLOCKS
            },
            "block_share_pct_p50": {
                block: p50(_block_share(accounting_for(obs), block) for obs in usable)
                for block in DEFAULT_ALL_BLOCKS
            },
        }
        rows.append(row)
    return rows


def slowest_rank(summaries: Sequence[dict]) -> dict | None:
    candidates = [row for row in summaries if row.get("wall_ms_p50") is not None]
    if not candidates:
        return None
    slowest = max(
        candidates,
        key=lambda row: (row["wall_ms_p50"], row.get("busy_union_ms_p50") or 0.0, row["rank_id"]),
    )
    others = [row for row in summaries if row["rank_id"] != slowest["rank_id"]]
    excesses: list[tuple[float, str]] = []
    for block in DEFAULT_ALL_BLOCKS:
        mine = slowest["block_union_ms_p50"].get(block)
        peers = [row["block_union_ms_p50"].get(block) for row in others]
        peers = [value for value in peers if value is not None]
        if mine is None or not peers:
            continue
        baseline = float(statistics.median(peers))
        excesses.append((round(mine - baseline, 6), block))
    dominant = max(excesses, default=None)
    return {
        "rank": slowest["rank"],
        "rank_id": slowest["rank_id"],
        "rank_index": slowest["rank_index"],
        "wall_ms_p50": slowest["wall_ms_p50"],
        "busy_union_ms_p50": slowest["busy_union_ms_p50"],
        "dominant_excess_block": dominant[1] if dominant and dominant[0] > 0 else None,
        "dominant_excess_ms": dominant[0] if dominant and dominant[0] > 0 else None,
        "baseline_rank_count": len(others),
        "dominant_excess_reason": (
            None
            if dominant and dominant[0] > 0
            else ("no comparable rank/block median" if not excesses else "slowest rank has no positive block excess")
        ),
    }


def _normalize_collective_name(event_name: str, op_type: str) -> str:
    raw = (op_type or event_name or "collective").lower().replace("_", "")
    for kind in _COLLECTIVE_KINDS:
        if kind in raw:
            return kind
    return op_type or event_name or "collective"


def _extract_collective_groups_from_observations(
    observations: Sequence[Observation],
) -> list[dict[str, Any]]:
    reference = _common_reference_domain(observations)
    projections = (
        {id(obs): _preceding_projection(obs, reference) for obs in observations}
        if reference is not None else {}
    )
    by_window_rank: dict[tuple[int | None, str], list[tuple[Observation, list[Event]]]] = {}
    for obs in observations:
        comm_events = sorted(
            [ev for ev in obs.events if ev.is_comm or ev.block == "Comm"],
            key=lambda e: (e.start_ns, e.end_ns, str(e.task_id or "")),
        )
        if not comm_events:
            continue
        win_key = (obs.window.step, obs.window.label or f"{obs.window.start_ns}_{obs.window.end_ns}")
        by_window_rank.setdefault(win_key, []).append((obs, comm_events))

    groups: list[dict[str, Any]] = []
    for (step, win_label), rank_entries in sorted(
        by_window_rank.items(), key=lambda x: (x[0][0] if x[0][0] is not None else -1, x[0][1])
    ):
        if len(rank_entries) < 2:
            continue
        per_rank_by_kind: dict[str, dict[str, list[tuple[Observation, Event]]]] = {}
        for obs, comm_evs in rank_entries:
            for ev in comm_evs:
                kind = _normalize_collective_name(ev.name, ev.op_type)
                per_rank_by_kind.setdefault(kind, {}).setdefault(obs.rank_id, []).append((obs, ev))

        for kind, rank_map in sorted(per_rank_by_kind.items()):
            if len(rank_map) < 2:
                continue
            min_len = min(len(items) for items in rank_map.values())
            for ordinal in range(min_len):
                participants: list[dict[str, Any]] = []
                for rank_id in sorted(rank_map):
                    obs, ev = rank_map[rank_id][ordinal]
                    projection = projections.get(id(obs))
                    if projection is not None and projection["preceding_available"]:
                        mapped_by_id = projection["mapped_by_id"]
                        compare_ev = mapped_by_id.get(id(ev), ev)
                        compare_window = projection["window"]
                        compare_events = [mapped_by_id.get(id(original), original) for original in obs.events]
                        time_domain = "reference"
                    elif projection is not None:
                        compare_ev = ev
                        compare_window = obs.window
                        compare_events = obs.events
                        time_domain = "unavailable"
                    else:
                        compare_ev = ev
                        compare_window = obs.window
                        compare_events = obs.events
                        time_domain = "local"
                    pre_compute = [
                        k for k in compare_events
                        if not k.is_comm and k.start_ns < compare_ev.start_ns
                    ]
                    pre_compute_ns = sum(
                        max(0, min(k.end_ns, compare_ev.start_ns) - k.start_ns)
                        for k in pre_compute
                    )
                    win_elapsed_ns = max(0, compare_ev.start_ns - compare_window.start_ns)
                    pre_host_gap_ns = max(0, win_elapsed_ns - pre_compute_ns)
                    local_pre_compute = [
                        k for k in obs.events
                        if not k.is_comm and k.start_ns < ev.start_ns
                    ]
                    local_pre_compute_ns = sum(
                        max(0, min(k.end_ns, ev.start_ns) - k.start_ns)
                        for k in local_pre_compute
                    )
                    local_host_gap_ns = max(0, ev.start_ns - obs.window.start_ns - local_pre_compute_ns)
                    participants.append({
                        "rank_id": rank_id,
                        "rank_index": obs.rank_index,
                        "start_ns": int(ev.start_ns),
                        "end_ns": int(ev.end_ns),
                        "clock": ev.clock,
                        "wait_ns": int(ev.wait_ns) if ev.wait_ns is not None else None,
                        "preceding_compute_ns": pre_compute_ns,
                        "preceding_host_gap_ns": pre_host_gap_ns,
                        "local_preceding_compute_ns": local_pre_compute_ns,
                        "local_preceding_host_gap_ns": local_host_gap_ns,
                        "time_domain": time_domain,
                    })
                groups.append({
                    "step": step,
                    "window_label": win_label,
                    "collective_op": kind,
                    "ordinal": ordinal,
                    "ranks": participants,
                })
    return groups


def _empty_straggler_result(
    *,
    thresholds_configured: bool = False,
    threshold_source: str | None = None,
    reason: str | None = None,
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "status": "not_applicable", "collective_count": 0, "primary_classification": None,
        "primary_straggler_rank_id": None, "primary_straggler_cause": None,
        "primary_victim_rank_ids": [], "primary_slow_link_ranks": [],
        "perpetrator_vote_counts": {}, "collectives": [], "findings": [],
        "clock_unverified_groups": 0,
        "link_attribution_unknown_groups": 0,
        "thresholds_configured": bool(thresholds_configured),
        "threshold_source": threshold_source,
        "reason": reason,
        "thresholds": dict(thresholds or {}),
    }


def _policy_number(policy: Mapping[str, Any] | None, name: str) -> float | None:
    if not isinstance(policy, Mapping):
        return None
    value = policy.get(name)
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_ns(mapping: Mapping[str, Any], ns_key: str, us_key: str, ms_key: str) -> int | None:
    if mapping.get(ns_key) is not None:
        return int(mapping[ns_key])
    if mapping.get(us_key) is not None:
        return int(round(float(mapping[us_key]) * 1000.0))
    if mapping.get(ms_key) is not None:
        return int(round(float(mapping[ms_key]) * 1_000_000.0))
    return None


def attribute_cluster_stragglers_and_links(
    observations: Sequence[Observation] | None = None,
    *,
    collective_groups: Sequence[Mapping[str, Any]] | None = None,
    min_skew_ms: float | None = None,
    entry_skew_share_threshold: float | None = None,
    tight_exit_ratio_threshold: float | None = None,
    tight_exit_floor_ms: float | None = None,
    victim_lead_share: float | None = None,
    transport_floors_gbps: Mapping[str, float] | None = None,
    policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Separate slow-rank (compute/host straggler) from slow-link (transport).

    Every cut-off is explicit caller policy: ``min_skew_ms``,
    ``entry_skew_share_threshold``, ``tight_exit_ratio_threshold``,
    ``tight_exit_floor_ms``, ``victim_lead_share`` and
    ``transport_floors_gbps`` (or the equivalent keys in ``policy``). When any
    of the five classification cut-offs is absent, measured skew/bandwidth
    facts are still reported but no straggler/link classification is made
    (``status="not_classified"``); universal numbers are never borrowed from
    another SKU or workload. An empty floors mapping leaves bandwidth-floor
    evidence unavailable rather than inventing a threshold.
    """
    explicit = {
        "min_skew_ms": min_skew_ms,
        "entry_skew_share_threshold": entry_skew_share_threshold,
        "tight_exit_ratio_threshold": tight_exit_ratio_threshold,
        "tight_exit_floor_ms": tight_exit_floor_ms,
        "victim_lead_share": victim_lead_share,
    }
    resolved = {
        name: (
            value if value is not None else _policy_number(policy, name)
        )
        for name, value in explicit.items()
    }
    thresholds_configured = all(value is not None for value in resolved.values())
    explicit_thresholds = any(value is not None for value in explicit.values())
    if thresholds_configured:
        threshold_source = "explicit" if explicit_thresholds else "policy"
        reason = None
    else:
        missing = sorted(name for name, value in resolved.items() if value is None)
        threshold_source = "unconfigured"
        reason = (
            "straggler_policy_incomplete:" + ",".join(missing)
            if explicit_thresholds or isinstance(policy, Mapping)
            else "straggler_policy_not_configured"
        )
    if thresholds_configured:
        min_skew_ms = float(resolved["min_skew_ms"])
        entry_skew_share_threshold = float(resolved["entry_skew_share_threshold"])
        tight_exit_ratio_threshold = float(resolved["tight_exit_ratio_threshold"])
        tight_exit_floor_ms = float(resolved["tight_exit_floor_ms"])
        victim_lead_share = float(resolved["victim_lead_share"])
    threshold_facts = {
        **{name: resolved[name] for name in resolved},
        "transport_floors_gbps": (
            {str(key).upper(): float(value) for key, value in (transport_floors_gbps or {}).items()}
            or (
                {
                    str(key).upper(): float(value)
                    for key, value in (policy.get("transport_floors_gbps") or {}).items()
                }
                if isinstance(policy, Mapping)
                and isinstance(policy.get("transport_floors_gbps"), Mapping)
                else {}
            )
        ),
    }
    floors = dict(threshold_facts["transport_floors_gbps"])
    raw_groups: list[Mapping[str, Any]] = []
    if collective_groups is not None:
        raw_groups.extend(collective_groups)
    elif observations is not None:
        raw_groups.extend(_extract_collective_groups_from_observations(observations))
    if not raw_groups:
        return _empty_straggler_result(
            thresholds_configured=thresholds_configured,
            threshold_source=threshold_source,
            reason=reason or "no_collective_groups",
            thresholds=threshold_facts,
        )

    evaluated: list[dict[str, Any]] = []
    classification_counts: dict[str, int] = {
        "slow_rank": 0,
        "slow_link": 0,
        "mixed_straggler_and_link": 0,
        "balanced": 0,
        "clock_unverified": 0,
        "link_attribution_unknown": 0,
        "not_classified": 0,
    }

    for idx, group in enumerate(raw_groups):
        ranks_raw = group.get("ranks") or []
        if len(ranks_raw) < 2:
            continue
        rows: list[dict[str, Any]] = []
        for r in ranks_raw:
            s_ns = _to_ns(r, "start_ns", "start_us", "start_ms") or 0
            e_ns = _to_ns(r, "end_ns", "end_us", "end_ms")
            if e_ns is None:
                e_ns = s_ns + (_to_ns(r, "duration_ns", "duration_us", "duration_ms") or 0)
            dur_ns = max(0, e_ns - s_ns)
            transport_value = r.get("transport")
            transport_source = (
                "rank" if transport_value is not None
                else ("group" if group.get("transport") is not None else None)
            )
            if transport_value is None:
                transport_value = group.get("transport")
            size_value = r.get("size_bytes")
            size_source = (
                "rank" if size_value is not None
                else ("group" if group.get("size_bytes") is not None else None)
            )
            if size_value is None:
                size_value = group.get("size_bytes")
            rows.append({
                "rank_id": str(r.get("rank_id") if r.get("rank_id") is not None else f"rank_{r.get('rank', 0)}"),
                "rank_index": r.get("rank_index", r.get("rank")),
                "start_ns": s_ns,
                "end_ns": e_ns,
                "duration_ns": dur_ns,
                "clock": r.get("clock"),
                "explicit_wait_ns": _to_ns(r, "wait_ns", "wait_us", "wait_ms"),
                "explicit_transit_ns": _to_ns(r, "transit_ns", "transit_us", "transit_ms"),
                "preceding_compute_ns": _to_ns(r, "preceding_compute_ns", "preceding_compute_us", "preceding_compute_ms"),
                "preceding_host_gap_ns": _to_ns(r, "preceding_host_gap_ns", "preceding_host_gap_us", "preceding_host_gap_ms"),
                "local_preceding_compute_ns": _to_ns(
                    r, "local_preceding_compute_ns",
                    "local_preceding_compute_us", "local_preceding_compute_ms"
                ),
                "local_preceding_host_gap_ns": _to_ns(
                    r, "local_preceding_host_gap_ns",
                    "local_preceding_host_gap_us", "local_preceding_host_gap_ms"
                ),
                "preceding_time_domain": r.get("time_domain", "caller_declared"),
                "retry": int(r.get("retry") or 0),
                "relay": int(r.get("relay") or 0),
                "transport": str(transport_value or "").upper() or None,
                "transport_source": transport_source,
                "size_bytes": int(size_value) if size_value not in (None, 0) else None,
                "size_source": size_source,
            })

        local_durations = [r["duration_ns"] for r in rows]
        local_min_dur = min(local_durations)
        local_max_dur = max(local_durations)

        has_clock_metadata = any(isinstance(r.get("clock"), ClockDomain) for r in rows)
        aligned_starts: list[int] = []
        aligned_ends: list[int] = []
        if has_clock_metadata:
            clocks = [r.get("clock") for r in rows]
            references = {
                clock.reference_domain
                for clock in clocks
                if isinstance(clock, ClockDomain)
                and clock.comparable
                and clock.offset_ns is not None
            }
            if len(references) == 1 and all(
                isinstance(clock, ClockDomain) and clock.comparable for clock in clocks
            ):
                reference = next(iter(references))
                mapped = [
                    (clock.to_reference_ns(r["start_ns"]), clock.to_reference_ns(r["end_ns"]))
                    for clock, r in zip(clocks, rows)
                ]
                if all(start is not None and end is not None for start, end in mapped):
                    aligned_starts = [int(start) for start, _end in mapped]
                    aligned_ends = [int(end) for _start, end in mapped]
                    clock_relation = "sourced_reference"
                    clock_reference = reference
                else:
                    clock_relation = "unavailable_clock_relation"
                    clock_reference = None
            else:
                clock_relation = "unavailable_clock_relation"
                clock_reference = None
        else:
            aligned_starts = [r["start_ns"] for r in rows]
            aligned_ends = [r["end_ns"] for r in rows]
            clock_relation = "caller_declared"
            clock_reference = None

        if clock_relation == "unavailable_clock_relation":
            launch_skew_ns: int | None = None
            end_skew_ns: int | None = None
            duration_domain = "local"
            comparison_durations = local_durations
        else:
            launch_skew_ns = max(aligned_starts) - min(aligned_starts)
            end_skew_ns = max(aligned_ends) - min(aligned_ends)
            duration_domain = "reference" if clock_relation == "sourced_reference" else "caller_declared"
            comparison_durations = [
                end_ns - start_ns for start_ns, end_ns in zip(aligned_starts, aligned_ends)
            ]
        min_dur = min(comparison_durations)
        max_dur = max(comparison_durations)
        dur_skew_ns = max_dur - min_dur
        comparison_duration_by_rank = {
            r["rank_id"]: int(duration) for r, duration in zip(rows, comparison_durations)
        }

        explicit_transits = [r["explicit_transit_ns"] for r in rows if r["explicit_transit_ns"] is not None]
        transit_ns = int(statistics.median(explicit_transits)) if explicit_transits else local_min_dur
        if not explicit_transits:
            transit_source = "min_duration_estimate"
        elif len(explicit_transits) == len(rows):
            transit_source = "explicit"
        else:
            transit_source = "mixed"
        launch_skew_ms = None if launch_skew_ns is None else (_ms(launch_skew_ns) or 0.0)
        end_skew_ms = None if end_skew_ns is None else (_ms(end_skew_ns) or 0.0)
        dur_skew_ms = _ms(dur_skew_ns) or 0.0
        transit_ms = _ms(transit_ns) or 0.0
        max_dur_ms = _ms(max_dur) or 0.0

        rank_facts: dict[str, dict[str, Any]] = {}
        for r in rows:
            size_bytes = r["size_bytes"]
            rank_transit_ns = r["explicit_transit_ns"]
            transport_value = r["transport"]
            floor = floors.get(transport_value) if transport_value is not None else None
            missing_reasons: list[str] = []
            if size_bytes is None:
                missing_reasons.append("size_missing")
            if rank_transit_ns is None:
                missing_reasons.append("transit_missing")
            elif rank_transit_ns <= 0:
                missing_reasons.append("transit_not_positive")
            if transport_value is None:
                missing_reasons.append("transport_missing")
            elif floor is None:
                missing_reasons.append(f"transport_unrecognized:{transport_value}")
            bandwidth = None
            if size_bytes is not None and rank_transit_ns is not None and rank_transit_ns > 0:
                bandwidth = round(float(size_bytes) / float(rank_transit_ns), 4)
            low_bandwidth = bool(bandwidth is not None and floor is not None and bandwidth < floor)
            retried = r["retry"] > 0
            if retried and low_bandwidth:
                evidence = "retransmission_and_low_bandwidth"
            elif retried:
                evidence = "retransmission"
            elif low_bandwidth:
                evidence = "low_bandwidth"
            else:
                evidence = None
            rank_facts[r["rank_id"]] = {
                "collective_index": idx,
                "rank_id": r["rank_id"],
                "size_bytes": size_bytes,
                "size_source": r["size_source"],
                "transit_ms": _ms(rank_transit_ns),
                "transit_source": ("explicit" if rank_transit_ns is not None else "missing"),
                "transport": transport_value,
                "transport_source": r["transport_source"],
                "applicable_floor_gbps": floor,
                "bandwidth_gbps": bandwidth,
                "retry": r["retry"],
                "local_duration_ms": _ms(r["duration_ns"]),
                "comparison_duration_ms": _ms(comparison_duration_by_rank[r["rank_id"]]),
                "duration_domain": duration_domain,
                "missing_reasons": missing_reasons,
                "link_evidence": evidence,
            }
        rank_transits_ms = {rank: fact["transit_ms"] for rank, fact in rank_facts.items()}
        rank_sizes_bytes = {rank: fact["size_bytes"] for rank, fact in rank_facts.items()}
        rank_size_sources = {rank: fact["size_source"] for rank, fact in rank_facts.items()}
        rank_transports = {rank: fact["transport"] for rank, fact in rank_facts.items()}
        rank_transport_sources = {rank: fact["transport_source"] for rank, fact in rank_facts.items()}
        rank_bandwidths: dict[str, float | None] = {
            rank: fact["bandwidth_gbps"] for rank, fact in rank_facts.items()
        }
        rank_low_bandwidth = {
            rank for rank, fact in rank_facts.items()
            if fact["link_evidence"] in {"low_bandwidth", "retransmission_and_low_bandwidth"}
        }
        paired_bandwidths = [value for value in rank_bandwidths.values() if value is not None]
        if not paired_bandwidths:
            bandwidth_status = "unavailable"
        elif len(paired_bandwidths) < len(rows):
            bandwidth_status = "incomplete"
        elif len(set(paired_bandwidths)) == 1:
            bandwidth_status = "uniform"
        else:
            bandwidth_status = "per_rank"
        effective_bandwidth_gbps = paired_bandwidths[0] if bandwidth_status == "uniform" else None
        bandwidth_source = "explicit_transit" if bandwidth_status in {"uniform", "per_rank"} else None
        retry_ranks = [rank for rank, fact in rank_facts.items() if fact["retry"] > 0]
        has_retry = bool(retry_ranks)
        bw_degraded = bool(rank_low_bandwidth)
        link_bottleneck_ranks = sorted(
            rank for rank, fact in rank_facts.items() if fact["link_evidence"] is not None
        )
        rank_link_evidence = {rank: fact["link_evidence"] for rank, fact in rank_facts.items()}
        transports = {fact["transport"] for fact in rank_facts.values() if fact["transport"] is not None}
        transport = next(iter(transports)) if len(transports) == 1 else None

        earliest_rank = None
        latest_rank = None
        if clock_relation != "unavailable_clock_relation":
            earliest_rank = min(
                zip(aligned_starts, rows),
                key=lambda item: (item[0], -comparison_duration_by_rank[item[1]["rank_id"]], item[1]["rank_id"]),
            )[1]
            latest_rank = max(
                zip(aligned_starts, rows),
                key=lambda item: (item[0], -comparison_duration_by_rank[item[1]["rank_id"]], item[1]["rank_id"]),
            )[1]
        if thresholds_configured:
            entry_skew_dominant = bool(
                launch_skew_ms is not None
                and latest_rank is not None
                and earliest_rank is not None
                and launch_skew_ms >= min_skew_ms
                and max_dur_ms > 0
                and (launch_skew_ms / max_dur_ms) >= entry_skew_share_threshold
                and earliest_rank["rank_id"] != latest_rank["rank_id"]
            )
            tight_exit = bool(
                end_skew_ms is not None
                and launch_skew_ms is not None
                and end_skew_ms <= max(
                    tight_exit_floor_ms,
                    tight_exit_ratio_threshold * launch_skew_ms,
                )
            )
            exit_or_link_skew = bool(
                (end_skew_ms is not None and end_skew_ms >= min_skew_ms)
                or dur_skew_ms >= min_skew_ms
                or bw_degraded
                or has_retry
            )
        else:
            entry_skew_dominant = False
            tight_exit = False
            exit_or_link_skew = False

        perpetrator_id: str | None = None
        straggler_cause: str | None = None
        victims: list[str] = []
        transport_anomaly: str | None = None
        preceding_unavailable = any(
            r.get("preceding_time_domain") == "unavailable" for r in rows
        )

        if not thresholds_configured:
            classification = "not_classified"
        elif entry_skew_dominant and tight_exit and not has_retry and not bw_degraded:
            classification = "slow_rank"
            perpetrator_id = latest_rank["rank_id"]
            max_aligned_start = max(aligned_starts)
            lead_ns = int(launch_skew_ns or 0)
            victims = [
                r["rank_id"]
                for r, aligned_start in zip(rows, aligned_starts)
                if r["rank_id"] != perpetrator_id
                and (max_aligned_start - aligned_start)
                >= int(victim_lead_share * lead_ns)
            ]
            peers = [r for r in rows if r["rank_id"] != perpetrator_id]
            peer_comp = [r["preceding_compute_ns"] for r in peers if r["preceding_compute_ns"] is not None]
            peer_gap = [r["preceding_host_gap_ns"] for r in peers if r["preceding_host_gap_ns"] is not None]
            perp_comp = latest_rank["preceding_compute_ns"]
            perp_gap = latest_rank["preceding_host_gap_ns"]
            comp_excess = (perp_comp - statistics.median(peer_comp)) if (perp_comp is not None and peer_comp) else 0.0
            gap_excess = (perp_gap - statistics.median(peer_gap)) if (perp_gap is not None and peer_gap) else 0.0
            if preceding_unavailable:
                straggler_cause = None
            elif gap_excess > comp_excess and gap_excess > 0:
                straggler_cause = "host_dispatch_straggler"
            else:
                straggler_cause = "compute_straggler"
        elif not entry_skew_dominant and exit_or_link_skew:
            if has_retry or bw_degraded:
                classification = "slow_link"
                transport_anomaly = "retransmission" if has_retry else "low_link_bandwidth"
            elif clock_relation == "unavailable_clock_relation":
                classification = "clock_unverified"
            else:
                classification = "link_attribution_unknown"
        elif entry_skew_dominant and exit_or_link_skew:
            if has_retry or bw_degraded:
                classification = "mixed_straggler_and_link"
                perpetrator_id = latest_rank["rank_id"]
                straggler_cause = "compute_straggler"
                victims = [r["rank_id"] for r in rows if r["rank_id"] != perpetrator_id]
                transport_anomaly = "retransmission" if has_retry else "low_link_bandwidth"
            elif clock_relation == "unavailable_clock_relation":
                classification = "clock_unverified"
            else:
                classification = "link_attribution_unknown"
        elif clock_relation == "unavailable_clock_relation":
            classification = "clock_unverified"
        else:
            classification = "balanced"

        classification_counts[classification] = classification_counts.get(classification, 0) + 1
        evaluated.append({
            "collective_index": idx,
            "step": group.get("step"),
            "collective_op": str(group.get("collective_op") or group.get("op_name") or "collective"),
            "classification": classification,
            "clock_relation": clock_relation,
            "clock_reference_domain": clock_reference,
            "launch_skew_ms": launch_skew_ms,
            "end_skew_ms": end_skew_ms,
            "duration_skew_ms": dur_skew_ms,
            "transit_duration_ms": transit_ms,
            "transit_source": transit_source,
            "rank_transits_ms": rank_transits_ms,
            "rank_sizes_bytes": rank_sizes_bytes,
            "rank_size_sources": rank_size_sources,
            "rank_transports": rank_transports,
            "rank_transport_sources": rank_transport_sources,
            "max_duration_ms": max_dur_ms,
            "local_max_duration_ms": _ms(local_max_dur),
            "min_duration_ms": _ms(min_dur),
            "duration_domain": duration_domain,
            "rank_bandwidths_gbps": rank_bandwidths,
            "bandwidth_status": bandwidth_status,
            "effective_bandwidth_gbps": effective_bandwidth_gbps,
            "bandwidth_source": bandwidth_source,
            "rank_link_evidence": rank_link_evidence,
            "rank_link_facts": rank_facts,
            "preceding_compute_ns_by_rank": {r["rank_id"]: r["preceding_compute_ns"] for r in rows},
            "preceding_host_gap_ns_by_rank": {r["rank_id"]: r["preceding_host_gap_ns"] for r in rows},
            "local_preceding_compute_ns_by_rank": {r["rank_id"]: r["local_preceding_compute_ns"] for r in rows},
            "local_preceding_host_gap_ns_by_rank": {r["rank_id"]: r["local_preceding_host_gap_ns"] for r in rows},
            "preceding_time_domain": sorted({r["preceding_time_domain"] for r in rows}) if rows else [],
            "transport": transport,
            "transports": sorted(transports),
            "perpetrator_rank_id": perpetrator_id,
            "straggler_cause": straggler_cause,
            "cause_unavailable_reason": (
                "preceding_time_domain_unavailable"
                if preceding_unavailable and straggler_cause is None else None
            ),
            "victim_rank_ids": victims,
            "link_bottleneck_rank_ids": link_bottleneck_ranks,
            "transport_anomaly": transport_anomaly,
        })

    if not evaluated:
        return _empty_straggler_result()

    slow_link_view: list[dict[str, Any]] = []
    slow_rank_view: list[dict[str, Any]] = []
    for c in evaluated:
        if c["classification"] == "not_classified":
            continue
        link_ranks = {
            rank: evidence for rank, evidence in c["rank_link_evidence"].items()
            if evidence is not None
        }
        if link_ranks:
            anomaly = c["transport_anomaly"]
            if anomaly is None:
                has_retry = any(str(evidence).startswith("retransmission") for evidence in link_ranks.values())
                anomaly = "retransmission" if has_retry else "low_link_bandwidth"
            slow_link_view.append({
                "collective_index": c["collective_index"],
                "step": c["step"],
                "collective_op": c["collective_op"],
                "transport_anomaly": anomaly,
                "bottleneck_rank_ids": sorted(link_ranks),
                "rank_link_evidence": c["rank_link_evidence"],
                "rank_bandwidths_gbps": c["rank_bandwidths_gbps"],
                "transit_source": c["transit_source"],
            })
        if c["perpetrator_rank_id"] is not None:
            slow_rank_view.append({
                "collective_index": c["collective_index"],
                "step": c["step"],
                "collective_op": c["collective_op"],
                "classification": c["classification"],
                "perpetrator_rank_id": c["perpetrator_rank_id"],
                "straggler_cause": c["straggler_cause"],
                "cause_unavailable_reason": c.get("cause_unavailable_reason"),
                "victim_rank_ids": c["victim_rank_ids"],
                "launch_skew_ms": c["launch_skew_ms"],
                "end_skew_ms": c["end_skew_ms"],
            })

    slow_link_rank_union = sorted({
        rank for item in slow_link_view for rank in item["bottleneck_rank_ids"]
    })
    vote_counts: dict[str, int] = {}
    cause_votes: dict[str, dict[str, int]] = {}
    for item in slow_rank_view:
        perpetrator = item["perpetrator_rank_id"]
        vote_counts[perpetrator] = vote_counts.get(perpetrator, 0) + 1
        cause = item["straggler_cause"]
        if cause is not None:
            cause_votes.setdefault(perpetrator, {})[cause] = (
                cause_votes.get(perpetrator, {}).get(cause, 0) + 1
            )
    primary_straggler: str | None = None
    primary_cause: str | None = None
    victim_set: set[str] = set()
    if vote_counts:
        primary_straggler = max(sorted(vote_counts), key=lambda r: vote_counts[r])
        causes = cause_votes.get(primary_straggler, {})
        if causes:
            primary_cause = max(sorted(causes), key=lambda c: causes[c])
        victim_set.update(
            victim for item in slow_rank_view
            if item["perpetrator_rank_id"] == primary_straggler
            for victim in item["victim_rank_ids"]
        )

    if not thresholds_configured:
        primary_class = None
    elif classification_counts["slow_rank"] > 0 and classification_counts["slow_rank"] >= classification_counts["slow_link"]:
        primary_class = "slow_rank"
    elif classification_counts["slow_link"] > 0:
        primary_class = "slow_link"
    elif classification_counts["mixed_straggler_and_link"] > 0:
        primary_class = "mixed_straggler_and_link"
    elif classification_counts.get("clock_unverified", 0) > 0:
        primary_class = "clock_unverified"
    elif classification_counts.get("link_attribution_unknown", 0) > 0:
        primary_class = "link_attribution_unknown"
    else:
        primary_class = "balanced"

    findings: list[dict[str, Any]] = []
    if slow_rank_view:
        summary_parts = [
            f"step {item['step']} {item['collective_op']}: "
            f"{item['perpetrator_rank_id']} ({item['straggler_cause'] or 'cause_unavailable'}); "
            f"victims {sorted(item['victim_rank_ids'])}"
            for item in slow_rank_view
        ]
        findings.append({
            "finding_type": "cluster_slow_rank_straggler",
            "severity": "high",
            "confidence": "high",
            "summary": f"Slow-rank evidence in {len(slow_rank_view)} collective(s): " + "; ".join(summary_parts),
            "evidence_ref": primary_cause or "slow_rank",
            "evidence_scope": {"perpetrator_rank_id": primary_straggler, "slow_rank_evidence": slow_rank_view},
        })
    if slow_link_view:
        summary_parts = [
            f"step {item['step']} {item['collective_op']}: "
            f"ranks {item['bottleneck_rank_ids']} ({item['transport_anomaly']})"
            for item in slow_link_view
        ]
        findings.append({
            "finding_type": "cluster_slow_communication_link",
            "severity": "high",
            "confidence": "high",
            "summary": f"Slow-link evidence in {len(slow_link_view)} collective(s): " + "; ".join(summary_parts),
            "evidence_ref": "slow_link_evidence",
            "evidence_scope": {"slow_link_evidence": slow_link_view, "slow_link_rank_union": slow_link_rank_union},
        })
    if not slow_rank_view and not slow_link_view and primary_class == "clock_unverified":
        sample = next(c for c in evaluated if c["classification"] == "clock_unverified")
        findings.append({
            "finding_type": "cross_rank_clock_relation_unavailable",
            "severity": "medium",
            "confidence": "high",
            "summary": (
                "Collective entry/exit order cannot be compared because participant ranks "
                "do not share a sourced clock reference. Local durations, transport evidence "
                "and inventory remain usable; no per-rank-minimum offset was invented."
            ),
            "evidence_ref": "clock_relation_unavailable",
            "evidence_scope": {
                "step": sample["step"],
                "collective_op": sample["collective_op"],
                "clock_unverified_groups": classification_counts["clock_unverified"],
            },
        })
    if not slow_rank_view and not slow_link_view and primary_class == "link_attribution_unknown":
        sample = next(c for c in evaluated if c["classification"] == "link_attribution_unknown")
        findings.append({
            "finding_type": "cross_rank_link_evidence_missing",
            "severity": "medium",
            "confidence": "high",
            "summary": (
                "Timing or completion asymmetry is present, but no rank has a paired "
                "payload/explicit-transit low-bandwidth result or retransmission. "
                "Rank-level link attribution is left unknown."
            ),
            "evidence_ref": "link_evidence_missing",
            "evidence_scope": {
                "step": sample["step"],
                "collective_op": sample["collective_op"],
                "bandwidth_status": sample["bandwidth_status"],
                "rank_bandwidths_gbps": sample["rank_bandwidths_gbps"],
                "rank_link_evidence": sample["rank_link_evidence"],
            },
        })

    if slow_rank_view or slow_link_view:
        status = "detected"
    elif not thresholds_configured:
        status = "not_classified"
    elif primary_class == "clock_unverified":
        status = "clock_relation_unavailable"
    elif primary_class == "link_attribution_unknown":
        status = "link_attribution_unknown"
    else:
        status = "balanced"
    return {
        "status": status,
        "collective_count": len(evaluated),
        "classification_counts": classification_counts,
        "clock_unverified_groups": classification_counts["clock_unverified"],
        "link_attribution_unknown_groups": classification_counts["link_attribution_unknown"],
        "primary_classification": primary_class,
        "thresholds_configured": thresholds_configured,
        "threshold_source": threshold_source,
        "reason": reason,
        "thresholds": threshold_facts,
        "primary_straggler_rank_id": primary_straggler,
        "primary_straggler_cause": primary_cause,
        "primary_victim_rank_ids": sorted(victim_set),
        "primary_slow_link_ranks": slow_link_rank_union,
        "slow_link_rank_union": slow_link_rank_union,
        "slow_link_evidence": slow_link_view,
        "slow_rank_evidence": slow_rank_view,
        "perpetrator_vote_counts": vote_counts,
        "collectives": evaluated,
        "findings": findings,
    }


def _parse_routed_tokens_from_shapes(input_shapes: str | None) -> int | None:
    """Extract total routed expert tokens from grouped/matmul input shapes.

    Accepts both the compact grammar (``"1,8;8,8"``) and bracketed spellings
    (``"[[1,8],[8,8]]"``, ``"[[768],[4096]]"``). The first dimension of each
    listed tensor is the token count; the existing compact-grammar rule is
    preserved (one or two groups: first group; more: sum).
    """
    if not input_shapes:
        return None
    cleaned = input_shapes.strip().strip('"').strip("'")
    if not cleaned:
        return None
    groups = re.findall(r"\[([^\[\]]*)\]", cleaned)
    if not groups:
        groups = cleaned.split(";")
    first_dims: list[int] = []
    for group in groups:
        dims = [token.strip() for token in group.split(",") if token.strip()]
        if not dims:
            continue
        first = dims[0].strip("[]() ")
        if first.isdigit():
            value = int(first)
            if value > 0:
                first_dims.append(value)
    if not first_dims:
        return None
    return first_dims[0] if len(first_dims) <= 2 else sum(first_dims)


def evaluate_ep_load_balance(
    observations: Sequence[Observation] | None = None,
    *,
    expert_loads: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
    cv_threshold: float | None = None,
    straggler_ratio_threshold: float | None = None,
    policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate MoE Expert Parallelism token/duration balance and comm masking.

    Thresholds are explicit policy. With neither ``cv_threshold`` /
    ``straggler_ratio_threshold`` nor a ``policy`` mapping, the function
    reports metrics only: ``imbalance_detected`` is ``None`` and no
    classification is claimed. Policy is an observation threshold, never a
    prescribed action. ``policy`` may carry ``cv_threshold``,
    ``straggler_ratio_threshold``, ``severity_high_cv``,
    ``severity_high_straggler_ratio`` and ``dual_stream_overlap_ratio``.
    Explicit keyword thresholds win over the policy values.
    """
    def _policy_number(name: str) -> float | None:
        if not isinstance(policy, Mapping):
            return None
        value = policy.get(name)
        if value is None or isinstance(value, bool):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    explicit_thresholds = (
        cv_threshold is not None or straggler_ratio_threshold is not None
    )
    cv_threshold = (
        cv_threshold if cv_threshold is not None else _policy_number("cv_threshold")
    )
    straggler_ratio_threshold = (
        straggler_ratio_threshold
        if straggler_ratio_threshold is not None
        else _policy_number("straggler_ratio_threshold")
    )
    severity_high_cv = _policy_number("severity_high_cv")
    severity_high_straggler = _policy_number("severity_high_straggler_ratio")
    dual_stream_cutoff = _policy_number("dual_stream_overlap_ratio")
    threshold_source = (
        "explicit"
        if explicit_thresholds
        else (
            "policy"
            if isinstance(policy, Mapping)
            and (cv_threshold is not None or straggler_ratio_threshold is not None)
            else None
        )
    )

    by_rank_tokens: dict[str, list[float]] = {}
    by_rank_moe_ms: dict[str, list[float]] = {}
    by_rank_masking: dict[str, list[float]] = {}
    masking_ratios: list[float] = []
    dual_stream_candidate = False

    def ingest(rank_key: str, tokens: Any, moe_ms: Any, masking: Any,
               comm_union_ms: Any = None, exposed_comm_ms: Any = None) -> None:
        nonlocal dual_stream_candidate
        if tokens is not None:
            by_rank_tokens.setdefault(rank_key, []).append(float(tokens))
        if moe_ms is not None:
            by_rank_moe_ms.setdefault(rank_key, []).append(float(moe_ms))
        if masking is not None:
            ratio = float(masking)
            by_rank_masking.setdefault(rank_key, []).append(ratio)
            masking_ratios.append(ratio)
            dual_stream_candidate = True
        elif comm_union_ms is not None and exposed_comm_ms is not None:
            cu = float(comm_union_ms)
            ec = float(exposed_comm_ms)
            if cu > 0:
                ratio = max(0.0, min(1.0, (cu - ec) / cu))
                by_rank_masking.setdefault(rank_key, []).append(ratio)
                masking_ratios.append(ratio)
                dual_stream_candidate = True

    if isinstance(expert_loads, Mapping):
        for rank_key, val in expert_loads.items():
            rk = str(rank_key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                ingest(rk, val, None, None)
            elif isinstance(val, Mapping):
                ingest(
                    rk,
                    val.get("tokens") if val.get("tokens") is not None else val.get("routed_tokens"),
                    val.get("moe_compute_ms"),
                    val.get("comm_masking_ratio"),
                    val.get("comm_union_ms"),
                    val.get("exposed_comm_ms"),
                )
    elif isinstance(expert_loads, Sequence):
        for row in expert_loads:
            if not isinstance(row, Mapping):
                continue
            rk = str(row.get("rank_id") or (f"rank_{row['rank']}" if row.get("rank") is not None else "rank_0"))
            ingest(
                rk,
                row.get("tokens") if row.get("tokens") is not None else row.get("routed_tokens"),
                row.get("moe_compute_ms"),
                row.get("comm_masking_ratio"),
                row.get("comm_union_ms"),
                row.get("exposed_comm_ms"),
            )

    reference_data = _reference_projections(observations) if observations else None
    projections = reference_data[1] if reference_data is not None else None
    duration_domain = reference_data[0] if reference_data is not None else "local"
    local_by_rank_moe_ms: dict[str, list[float]] = {}
    if observations:
        for obs in observations:
            if not obs.accounting.available:
                continue
            comparison_accounting = _observation_accounting(obs, projections)
            rk = str(obs.rank_id)
            moe_union_ns = comparison_accounting.block_union_ns.get("MoE") or 0
            comm_union_ns = comparison_accounting.block_union_ns.get("Comm") or 0
            exposed_comm_ns = comparison_accounting.exposed_comm_ns or 0
            if comm_union_ns > 0:
                masked_ns = max(0, comm_union_ns - exposed_comm_ns)
                mask_ratio = masked_ns / float(comm_union_ns)
                by_rank_masking.setdefault(rk, []).append(mask_ratio)
                masking_ratios.append(mask_ratio)
                if masked_ns > 0 and comparison_accounting.stream_count >= 2:
                    dual_stream_candidate = True
            local_moe_ms = _local_moe_ms(obs)
            if local_moe_ms is not None:
                local_by_rank_moe_ms.setdefault(rk, []).append(local_moe_ms)

            step_tokens = 0
            has_tokens = False
            moe_keyword_intervals: list[tuple[int, int]] = []
            comparison_events = (
                projections[id(obs)]["events"] if projections is not None else obs.events
            )
            for ev in comparison_events:
                text = f"{ev.op_type} {ev.name}".lower()
                is_moe = ev.block == "MoE" or any(kw in text for kw in MOE_OP_KEYWORDS)
                if not is_moe:
                    continue
                moe_keyword_intervals.append((ev.start_ns, ev.end_ns))
                if "groupedmatmul" in text or "grouped_matmul" in text or "moe" in text:
                    parsed_tok = _parse_routed_tokens_from_shapes(ev.input_shapes)
                    if parsed_tok is not None:
                        step_tokens += parsed_tok
                        has_tokens = True
            keyword_union_ns = 0
            if moe_keyword_intervals:
                clipped = sorted(moe_keyword_intervals)
                left, right = clipped[0]
                for next_left, next_right in clipped[1:]:
                    if next_left <= right:
                        right = max(right, next_right)
                    else:
                        keyword_union_ns += max(0, right - left)
                        left, right = next_left, next_right
                keyword_union_ns += max(0, right - left)
            effective_moe_ns = moe_union_ns if moe_union_ns > 0 else keyword_union_ns
            if effective_moe_ns > 0:
                by_rank_moe_ms.setdefault(rk, []).append(effective_moe_ns / 1_000_000.0)
            if has_tokens:
                by_rank_tokens.setdefault(rk, []).append(float(step_tokens))

    all_ranks = sorted(set(by_rank_tokens) | set(by_rank_moe_ms) | set(by_rank_masking))
    rank_token_p50 = {rk: p50(by_rank_tokens[rk]) for rk in sorted(by_rank_tokens) if by_rank_tokens[rk]}
    rank_moe_ms_p50 = {rk: p50(by_rank_moe_ms[rk]) for rk in sorted(by_rank_moe_ms) if by_rank_moe_ms[rk]}
    local_rank_moe_ms_p50 = {
        rk: p50(local_by_rank_moe_ms[rk]) for rk in sorted(local_by_rank_moe_ms) if local_by_rank_moe_ms[rk]
    }
    rank_masking_p50 = {rk: p50(by_rank_masking[rk]) for rk in sorted(by_rank_masking) if by_rank_masking[rk]}
    comm_masking_p50 = p50(rank_masking_p50.values())

    token_vals = [v for v in rank_token_p50.values() if v is not None]
    dur_vals = [v for v in rank_moe_ms_p50.values() if v is not None]
    local_dur_vals = [v for v in local_rank_moe_ms_p50.values() if v is not None]

    def _stats(vals: list[float]) -> tuple[float | None, float | None, float | None]:
        if len(vals) < 2:
            return None, None, None
        mean_v = statistics.mean(vals)
        med_v = statistics.median(vals)
        max_v = max(vals)
        cv = round(statistics.pstdev(vals) / mean_v, 6) if mean_v > 0 else 0.0
        s_to_med = round(max_v / med_v, 6) if med_v > 0 else None
        max_to_mean = round(max_v / mean_v, 6) if mean_v > 0 else None
        return cv, s_to_med, max_to_mean

    token_cv, token_straggler_ratio, token_max_to_mean = _stats(token_vals)
    dur_cv, dur_straggler_ratio, dur_max_to_mean = _stats(dur_vals)
    local_dur_cv, _local_dur_straggler, _local_dur_max_to_mean = _stats(local_dur_vals)

    ep_cv = token_cv if token_cv is not None else dur_cv
    straggler_ratio = (
        token_straggler_ratio if token_straggler_ratio is not None else dur_straggler_ratio
    )
    max_to_mean = token_max_to_mean if token_max_to_mean is not None else dur_max_to_mean

    primary_map = rank_token_p50 if len(token_vals) >= 2 else rank_moe_ms_p50
    hot_rank = max(primary_map, key=lambda r: (primary_map[r] or 0.0, r)) if len(primary_map) >= 2 else None
    cold_rank = min(primary_map, key=lambda r: (primary_map[r] or 0.0, r)) if len(primary_map) >= 2 else None

    tokens_max = round(max(token_vals), 2) if token_vals else None
    tokens_min = round(min(token_vals), 2) if token_vals else None
    tokens_median = round(statistics.median(token_vals), 2) if token_vals else None
    tokens_mean = round(statistics.mean(token_vals), 2) if token_vals else None
    tokens_diff = round(tokens_max - tokens_min, 2) if (tokens_max is not None and tokens_min is not None) else None

    threshold_hit = bool(
        (cv_threshold is not None and ep_cv is not None and ep_cv >= cv_threshold)
        or (straggler_ratio_threshold is not None and straggler_ratio is not None
            and straggler_ratio >= straggler_ratio_threshold)
    )
    thresholds_configured = cv_threshold is not None or straggler_ratio_threshold is not None
    imbalance_detected: bool | None = (
        threshold_hit if thresholds_configured else None
    )

    max_masking_ratio = max(masking_ratios) if masking_ratios else None
    if dual_stream_cutoff is None or max_masking_ratio is None:
        dual_stream_overlap_active: bool | None = None
    else:
        dual_stream_overlap_active = bool(
            dual_stream_candidate and max_masking_ratio > dual_stream_cutoff
        )

    # Profiler observes and classifies; it never prescribes an action such as
    # enabling EPLB. The policy only decides whether the measured thresholds
    # were crossed.
    findings: list[dict[str, Any]] = []
    if len(primary_map) >= 2 and imbalance_detected is not None:
        status = "imbalanced" if imbalance_detected else "balanced"
    elif rank_masking_p50:
        status = "masking_only"
    else:
        status = "not_applicable"

    return {
        "status": status, "rank_count_evaluated": len(all_ranks),
        "ep_imbalance_cv": ep_cv, "token_cv": token_cv, "duration_cv": dur_cv,
        "duration_domain": duration_domain,
        "local_duration_cv": local_dur_cv,
        "local_rank_moe_compute_ms_p50": local_rank_moe_ms_p50,
        "straggler_to_median_ratio": straggler_ratio,
        "token_straggler_to_median_ratio": token_straggler_ratio,
        "duration_straggler_to_median_ratio": dur_straggler_ratio,
        "max_to_mean_ratio": max_to_mean,
        "tokens_max": tokens_max, "tokens_min": tokens_min,
        "tokens_median": tokens_median, "tokens_mean": tokens_mean, "tokens_diff": tokens_diff,
        "hot_expert_rank_id": hot_rank, "cold_expert_rank_id": cold_rank,
        "imbalance_detected": imbalance_detected,
        "classification": status,
        "thresholds_configured": thresholds_configured,
        "threshold_source": threshold_source,
        "policy_supplied": isinstance(policy, Mapping),
        "thresholds": {
            "cv_threshold": cv_threshold,
            "straggler_ratio_threshold": straggler_ratio_threshold,
            "severity_high_cv": severity_high_cv,
            "severity_high_straggler_ratio": severity_high_straggler,
            "dual_stream_overlap_ratio": dual_stream_cutoff,
        },
        "comm_masking_ratio_p50": comm_masking_p50,
        "max_comm_masking_ratio": max_masking_ratio,
        "dual_stream_overlap_active": dual_stream_overlap_active,
        "per_rank_routed_tokens_p50": rank_token_p50,
        "per_rank_moe_compute_ms_p50": rank_moe_ms_p50,
        "per_rank_comm_masking_ratio_p50": rank_masking_p50,
        "findings": findings,
    }


def cross_rank_stats(
    observations: Sequence[Observation],
    *,
    ep_load_balance_policy: Mapping[str, Any] | None = None,
    straggler_policy: Mapping[str, Any] | None = None,
) -> dict:
    summaries = rank_summaries(observations)
    walls = [row["wall_ms_p50"] for row in summaries if row["wall_ms_p50"] is not None]
    local_walls = [row["local_wall_ms_p50"] for row in summaries if row.get("local_wall_ms_p50") is not None]
    slowest = slowest_rank(summaries)
    skew = round(max(walls) - min(walls), 6) if len(walls) >= 2 else None
    ratio = round(max(walls) / min(walls), 6) if len(walls) >= 2 and min(walls) > 0 else None
    local_skew = round(max(local_walls) - min(local_walls), 6) if len(local_walls) >= 2 else None
    local_ratio = (
        round(max(local_walls) / min(local_walls), 6)
        if len(local_walls) >= 2 and min(local_walls) > 0 else None
    )
    straggler_vs_link = attribute_cluster_stragglers_and_links(
        observations, policy=straggler_policy
    )
    ep_balance = evaluate_ep_load_balance(
        observations, policy=ep_load_balance_policy
    )
    return {
        "rank_summaries": summaries,
        "slowest_rank": slowest,
        "rank_count_with_data": len(walls),
        "comparison_domain": summaries[0].get("comparison_domain", "local") if summaries else "local",
        "comparison_complete": bool(summaries) and all(
            row.get("comparison_complete", False) for row in summaries
        ),
        "wall_skew_ms": skew,
        "wall_ratio": ratio,
        "local_wall_skew_ms": local_skew,
        "local_wall_ratio": local_ratio,
        "cross_rank_union_span": cross_rank_union_span(observations),
        "straggler_and_link_attribution": straggler_vs_link,
        "ep_load_balance": ep_balance,
    }


__all__ = [
    "MOE_OP_KEYWORDS",
    "aggregate_observations",
    "attribute_cluster_stragglers_and_links",
    "cross_rank_stats",
    "cross_rank_union_span",
    "evaluate_ep_load_balance",
    "p50",
    "rank_summaries",
    "slowest_rank",
]
