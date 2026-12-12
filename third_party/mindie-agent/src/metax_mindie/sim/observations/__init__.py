"""Observations: store, calibration handoff, accuracy and scoreboard.

[Role] Read observations independently of prediction and calibration admission.
[Invariants] Importing this package performs no simulation or device work.
  Measured, ideal and predicted values stay separate; missing is ``None``.
[Timeouts & Locks] No waits or locks.
[Side-Effect Policy] No I/O at import.
"""
from __future__ import annotations

from .accuracy import accuracy_report
from .calibration import (
    apply_resource_profile, attach_operator_resource_service_binding,
    bind_operator_resource_service, export_resource_profile,
    load_resource_profile, resource_service_binding,
    select_resource_service_candidate, service_conditions_match,
)
from .scoreboard import (
    gap, model_scoreboard, prediction_from_probe, render_markdown,
    step_comparison,
)
from .services import (
    NormalizedResourceService, normalize_resource_service,
    resolve_nominal_rate,
)
from .store import (
    ObservationIndex, PROFILER_ROWS_SCHEMA, digest_file, json_items,
    json_kvitems, json_top_fields, profiler_rows, source_kind,
)

__all__ = [
    "NormalizedResourceService", "ObservationIndex", "PROFILER_ROWS_SCHEMA",
    "accuracy_report", "apply_resource_profile",
    "attach_operator_resource_service_binding",
    "bind_operator_resource_service", "digest_file",
    "export_resource_profile", "gap", "json_items", "json_kvitems",
    "json_top_fields", "load_resource_profile", "model_scoreboard",
    "normalize_resource_service", "prediction_from_probe", "profiler_rows",
    "render_markdown", "resolve_nominal_rate", "resource_service_binding",
    "select_resource_service_candidate", "service_conditions_match",
    "source_kind", "step_comparison",
]
