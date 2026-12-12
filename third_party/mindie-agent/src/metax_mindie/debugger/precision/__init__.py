"""Public surface of the precision-debugging primitives.

[Role]
  Re-export the shared storage-graph foundation, the lockstep differ and the
  call-capsule freezer/replayer.  Metrics, jitter and stimulus live in the
  parent ``metax_mindie.debugger`` package.

[Invariants]
  * Importing this package does not import ``torch`` or any vendor extension;
    runtime entry points use the lazy ``_require_torch`` helper.
  * Every public name is owned by a module in this package; no logic is copied.
  * State snapshots are explicit runtime objects, never import-time state.

[Timeouts & Locks]
  Import-time only.  All bounded work belongs to the owning modules.

[Side-Effect Policy]
  None at import time.  Callers opt in to capture, replay or checkpoint writes.
"""
from .storage_graph import (
    CapturePolicy,
    DEFAULT_SAMPLE_SIZE,
    StateSnapshot,
    StorageGraph,
    StorageNode,
    TensorValueRecord,
    TensorViewSpec,
    _require_torch,
    capture_state_snapshot,
    flatten_tree_with_paths,
    map_tree,
    path_to_string,
    reconstruct_from_snapshot,
    restore_state_snapshot,
    snapshot_tensor_map,
    walk_tree,
)
from .lockstep_diff import LockstepDiffer, resolve_healing_frontier
from .call_repro import (
    CAPSULE_SUMMARY_SCHEMA,
    CallCapsule,
    FakeQuantContract,
    capture_call,
    capsule_document,
    capsule_summary,
    fake_quantize,
    replay_call,
)


def main(argv=None) -> int:
    """CLI entry point (lazy import; package import stays torch-free)."""
    from .cli import main as _main

    return _main(argv)


cli_main = main

__all__ = [
    "CapturePolicy",
    "DEFAULT_SAMPLE_SIZE",
    "StateSnapshot",
    "StorageGraph",
    "StorageNode",
    "TensorValueRecord",
    "TensorViewSpec",
    "_require_torch",
    "capture_state_snapshot",
    "restore_state_snapshot",
    "reconstruct_from_snapshot",
    "snapshot_tensor_map",
    "walk_tree",
    "map_tree",
    "flatten_tree_with_paths",
    "path_to_string",
    "LockstepDiffer",
    "resolve_healing_frontier",
    "CallCapsule",
    "CAPSULE_SUMMARY_SCHEMA",
    "FakeQuantContract",
    "capture_call",
    "replay_call",
    "capsule_summary",
    "capsule_document",
    "fake_quantize",
    "main",
    "cli_main",
]
