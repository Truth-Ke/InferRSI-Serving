"""Dependency frontier and bounded event-interest bookkeeping.

[Role] Own the ready/release/completion ordering of one RuntimeState and the
  subscription of successor events to their predecessors.
[Invariants] Every heap entry is a live task sequence; stale entries are
  discarded on pop. Release order is (time, sequence); admission order is
  (priority, sequence). No second scheduler exists.
[Timeouts & Locks] None; callers bound settle rounds through the Engine.
[Side-Effect Policy] Mutates only the frontier containers passed in.
"""
from __future__ import annotations

import heapq


def queue_ready(state, task) -> None:
    """Queue one dependency-satisfied task at its release boundary."""
    key = task.event.sequence
    if task.release <= state.now:
        push_ready(state, key)
    else:
        heapq.heappush(state._releases, (task.release, key))


def push_ready(state, key: int) -> None:
    task = state._tasks.get(key)
    if task is None or key in state._ready_seen:
        return
    state._ready_seen.add(key)
    heapq.heappush(state._ready_heap, (task.priority, key))


def push_completable(state, key: int) -> None:
    if key not in state._completable_seen:
        state._completable_seen.add(key)
        heapq.heappush(state._completable, key)


def take_completable(state):
    """Drain a stable screenshot of already-finished tasks."""
    batch = [heapq.heappop(state._completable)
             for _ in range(len(state._completable))]
    for key in batch:
        state._completable_seen.discard(key)
    return batch


def pop_due_releases(state) -> tuple[int, ...]:
    """Release all tasks whose declared release time is at the current tick."""
    due = []
    while state._releases and state._releases[0][0] <= state.now:
        _, key = heapq.heappop(state._releases)
        due.append(key)
    return tuple(due)


def wake_successors(state, event) -> None:
    """Decrement only the actual successors of a completed event."""
    for successor in event._waiters:
        dependent = state._tasks.get(successor)
        if dependent is None:
            continue
        dependent.waiting -= 1
        if not dependent.waiting:
            queue_ready(state, dependent)
    event._waiters.clear()
