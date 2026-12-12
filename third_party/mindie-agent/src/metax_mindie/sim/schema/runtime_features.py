"""Canonical runtime/parallel feature normalization and validation.

[Role]
  Provide one pure normalization entry point for the Issue #34 runtime and
  parallel feature surface: local projection widths, collective startup mode,
  matrix compute policy, prefix pooling/read modes, homogeneous graph reuse and
  redundant expert slots.  Parsing (``Case``/``Software``/``ParallelSpec``), the
  CLI and JSON aliases all converge here.

[Invariants]
  * Inputs are never mutated; every function returns a fresh copy.
  * Only the declared canonical names are emitted.  ``kda_proj_tp`` is an input
    alias of ``linear_proj_tp``; equal duplicates are accepted, unequal ones
    raise ``runtime_feature_conflict:<canonical>``.
  * Booleans are not integers, widths/counts are nonnegative integers and
    modes come from fixed registries.
  * ``runtime.routing.redundant_experts_per_rank`` is lifted into
    ``runtime.parallel`` and removed before routing-policy parsing.
  * The narrow top-level ``software.recover_ssm`` alias accepts only that key
    and must agree with ``runtime.recover_ssm`` when both are present.

[Timeouts & Locks]
  Pure metadata arithmetic; no I/O, locks or background work.

[Side-Effect Policy]
  Read-only: no filesystem, network or global mutation.
"""
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from metax_mindie.sim.schema.common import ModelingError


ZERO: int = 0
ONE: int = 1

COLLECTIVE_STARTUP_MODES = frozenset(
    {"legacy", "ring", "log2", "direct", "concurrent", "topology"}
)
COLLECTIVE_STARTUP_NORMALIZED = MappingProxyType({
    "legacy": "legacy",
    "ring": "ring",
    "log2": "log2",
    "direct": "concurrent",
    "concurrent": "concurrent",
    "topology": "topology",
})
MATRIX_COMPUTE_POLICIES = frozenset({"auto", "declared"})
PREFIX_CACHE_MODES = frozenset({"private", "shared"})
PREFIX_READ_MODES = frozenset({"auto", "per_sequence", "batch_shared"})
HOMOGENEOUS_GRAPH_REUSE_MODES = frozenset({"off", "auto", "require"})
REDUNDANT_EXPERTS_KEY = "redundant_experts_per_rank"
LOCAL_PARALLEL_DEFAULTS = MappingProxyType({
    "o_proj_tp": ONE,
    "linear_proj_tp": ONE,
    "lm_head_tp": ONE,
    REDUNDANT_EXPERTS_KEY: ZERO,
})
RUNTIME_MODE_DEFAULTS = MappingProxyType({
    "collective_startup_mode": "legacy",
    "matrix_compute_policy": "auto",
    "prefix_cache_mode": "private",
    "prefix_read_mode": "auto",
    "homogeneous_graph_reuse": "off",
})
KDA_PROJ_TP_ALIAS = "kda_proj_tp"
LINEAR_PROJ_TP = "linear_proj_tp"
COMPILATION_BOOL_NAMES = (
    "enable_torch_compile",
    "enable_static_kernel",
    "enable_super_kernel",
)
PARALLEL_FEATURE_NAMES = frozenset(LOCAL_PARALLEL_DEFAULTS) | {KDA_PROJ_TP_ALIAS}
ROUTING_KEY = "routing"
PARALLEL_KEY = "parallel"


def _feature_int(value: Any, name: str, *, minimum: int = ZERO) -> int:
    if isinstance(value, bool):
        raise ModelingError(f"runtime_feature_invalid:{name}:{value!r}")
    if isinstance(value, float):
        if not value.is_integer():
            raise ModelingError(f"runtime_feature_invalid:{name}:{value!r}")
        value = int(value)
    if not isinstance(value, int) or value < minimum:
        raise ModelingError(f"runtime_feature_invalid:{name}:{value!r}")
    return int(value)


def _feature_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ModelingError(f"runtime_feature_invalid:{name}:{value!r}")
    return value


def _feature_mode(value: Any, name: str, allowed: frozenset[str]) -> str:
    if not isinstance(value, str):
        raise ModelingError(f"runtime_feature_invalid:{name}:{value!r}")
    mode = value.strip().lower()
    if mode not in allowed:
        raise ModelingError(f"runtime_feature_unsupported:{name}:{value}")
    return COLLECTIVE_STARTUP_NORMALIZED.get(mode, mode)


def _parallel_int(raw: Mapping[str, Any], canonical: str) -> tuple[bool, int]:
    present = canonical in raw
    value: Any = raw.get(canonical)
    alias_present = canonical == LINEAR_PROJ_TP and KDA_PROJ_TP_ALIAS in raw
    if alias_present:
        alias_value = _feature_int(raw[KDA_PROJ_TP_ALIAS], KDA_PROJ_TP_ALIAS)
        if present:
            declared = _feature_int(value, canonical)
            if declared != alias_value:
                raise ModelingError(f"runtime_feature_conflict:{canonical}")
            return True, declared
        return True, alias_value
    if not present:
        return False, LOCAL_PARALLEL_DEFAULTS[canonical]
    return True, _feature_int(value, canonical)


def normalize_parallel_features(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy with canonical local projection widths and slot count."""
    if not isinstance(raw, Mapping):
        raise ModelingError("runtime_feature_invalid:parallel")
    result = dict(raw)
    for canonical in LOCAL_PARALLEL_DEFAULTS:
        present, value = _parallel_int(raw, canonical)
        if present:
            result[canonical] = value
    result.pop(KDA_PROJ_TP_ALIAS, None)
    return result


def normalize_runtime_features(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize runtime feature fields without mutating the caller."""
    if not isinstance(raw, Mapping):
        raise ModelingError("runtime_feature_invalid:runtime")
    result = dict(raw)
    parallel = result.get(PARALLEL_KEY)
    if parallel is None:
        parallel = {}
    elif not isinstance(parallel, Mapping):
        raise ModelingError("runtime_feature_invalid:parallel")
    routing = result.get(ROUTING_KEY)
    if routing is not None and not isinstance(routing, Mapping):
        raise ModelingError("runtime_feature_invalid:routing")
    routing_copy = dict(routing or {})
    normalized_parallel = normalize_parallel_features(parallel)
    if REDUNDANT_EXPERTS_KEY in routing_copy:
        lifted = _feature_int(routing_copy[REDUNDANT_EXPERTS_KEY], REDUNDANT_EXPERTS_KEY)
        if REDUNDANT_EXPERTS_KEY in parallel:
            declared = _feature_int(parallel[REDUNDANT_EXPERTS_KEY], REDUNDANT_EXPERTS_KEY)
            if declared != lifted:
                raise ModelingError(f"runtime_feature_conflict:{REDUNDANT_EXPERTS_KEY}")
        normalized_parallel[REDUNDANT_EXPERTS_KEY] = lifted
        routing_copy.pop(REDUNDANT_EXPERTS_KEY)
    if normalized_parallel:
        result[PARALLEL_KEY] = normalized_parallel
    if routing is not None:
        result[ROUTING_KEY] = routing_copy
    overlap_aliases = ("enable_shared_expert_overlap", "overlap_shared_expert")
    for alias in overlap_aliases:
        if alias in result:
            result["multistream_overlap_shared_expert"] = _feature_bool(result.pop(alias), alias)
    dbo_aliases = ("dbo", "dual_batch_overlap", "enable_dual_batch_overlap")
    for alias in dbo_aliases:
        if alias in result:
            result["enable_dbo"] = _feature_bool(result.pop(alias), alias)
    for name in RUNTIME_MODE_DEFAULTS:
        if name in result:
            result[name] = _feature_mode(result[name], name, _MODES[name])
    if "recover_ssm" in result:
        value = result["recover_ssm"]
        if not isinstance(value, bool):
            raise ModelingError("runtime_recover_ssm_invalid")
        result["recover_ssm"] = value
    for flag in COMPILATION_BOOL_NAMES:
        if flag in result:
            result[flag] = _feature_bool(result[flag], flag)
    return result


_MODES = {
    "collective_startup_mode": COLLECTIVE_STARTUP_MODES,
    "matrix_compute_policy": MATRIX_COMPUTE_POLICIES,
    "prefix_cache_mode": PREFIX_CACHE_MODES,
    "prefix_read_mode": PREFIX_READ_MODES,
    "homogeneous_graph_reuse": HOMOGENEOUS_GRAPH_REUSE_MODES,
}


