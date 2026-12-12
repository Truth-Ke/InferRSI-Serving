"""Unique causal runtime: frozen contracts, one state root, one Engine.

[Role] Public import surface for every sim producer/consumer.
[Invariants] ``Engine``/``Event`` resolve from the single ``engine`` module;
  no second engine, script replay or compatibility fallback is exported.
[Timeouts & Locks] None.
[Side-Effect Policy] Import only.
"""
from __future__ import annotations

from .accel import accel_available, build_accel, make_backend
from .contracts import (
    AllocationBinding, AllocationKey, BackingKey, BindingFrame,
    CapacityDomainState, CapTerm, CatalogGeneration, EdgeSpec, EventKey,
    FiniteProgramSpec, GrantResult, HostProgramSpec, OccurrenceKey,
    PlacementSpec, PoolKey, PortBinding, PortSpec, ProgramCatalog, ReaderKey,
    ReleaseResult, ReleaseSpec, Submission, TranslationCertificate,
    VersionBinding, WorkTerm,
)
from .engine import (
    Allocation, Engine, Event, ExecutionError, PreparedStage, Resource,
)

__all__ = [
    "Allocation", "AllocationBinding", "AllocationKey", "BackingKey",
    "BindingFrame", "CapacityDomainState", "CapTerm", "CatalogGeneration",
    "EdgeSpec", "Engine", "Event", "EventKey", "ExecutionError",
    "FiniteProgramSpec", "GrantResult", "HostProgramSpec", "OccurrenceKey",
    "PlacementSpec", "PoolKey", "PortBinding", "PortSpec", "PreparedStage",
    "ProgramCatalog", "ReaderKey", "ReleaseResult", "ReleaseSpec", "Resource",
    "Submission", "TranslationCertificate", "VersionBinding", "WorkTerm",
    "accel_available", "build_accel", "make_backend",
]
