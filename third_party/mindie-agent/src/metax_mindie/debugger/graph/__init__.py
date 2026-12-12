"""MXMACA Graph tooling.

The runtime probe reports ``AVAILABLE``, ``PARTIAL`` or ``N/A`` from exported
symbols only. Importing this package is side-effect free; no device context is
created until the caller invokes a probe.
"""

from .mxmaca import (
    GRAPH_GUARD_SCHEMA,
    GRAPH_SCHEMA,
    GraphAvailability,
    PROVENANCE,
    format_availability,
    format_guard,
    guard_graph,
    inspect_graph,
    probe_graph_availability,
)

__all__ = [
    "GRAPH_GUARD_SCHEMA",
    "GRAPH_SCHEMA",
    "GraphAvailability",
    "PROVENANCE",
    "format_availability",
    "format_guard",
    "guard_graph",
    "inspect_graph",
    "probe_graph_availability",
]
