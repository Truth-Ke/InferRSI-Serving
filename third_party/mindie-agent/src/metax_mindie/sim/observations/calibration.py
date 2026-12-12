"""Calibration handoff: normalized resource-service profiles and bindings.

[Role] Load one data-driven resource-service profile, match its declared
  conditions against a placement context, and attach the selected service to an
  OpSpec.  Observed values select a service; they never become a prediction.
[Invariants] In-memory and file profiles use the identical normalization path.
  A declared condition that does not match has no fallback; ambiguity raises.
  A binding carries the normalized rate once and is not re-multiplied.
[Timeouts & Locks] Bounded file reads; no locks.
[Side-Effect Policy] Reads the requested profile; ``export_resource_profile``
  writes only the explicit path it is given.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .services import (
    NormalizedResourceService, RESOURCE_SERVICE_BINDING_SCHEMA,
    RESOURCE_SERVICE_PROFILE_SCHEMA, RESOURCE_SERVICE_SCHEMA,
    normalize_resource_service,
)

_RESOURCE_PROFILE_MAX_BYTES = 50 * 1024 * 1024


def identity_digest(value: Any) -> str:
    """Normalize one declared image/source digest exactly once."""
    text = str(value or "").strip().lower()
    return text.split(":", 1)[1] if text.startswith("sha256:") else text


def _resource_profile_payload(source, *, source_kind=None):
    if isinstance(source, Mapping):
        payload = deepcopy(dict(source))
        origin = {
            "kind": source_kind or "in_memory",
            "label": str(payload.get("name") or "resource_service_profile"),
        }
        return payload, origin
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise ValueError("resource_profile_source_missing:" + str(path))
    size = path.stat().st_size
    if size > _RESOURCE_PROFILE_MAX_BYTES:
        raise ValueError("resource_profile_source_exceeds_50_mib")
    raw = path.read_bytes()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("resource_profile_source_requires_utf8_json") from exc
    if not isinstance(payload, dict):
        raise ValueError("resource_profile_source_requires_object")
    return payload, {
        "kind": source_kind or "file", "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(), "bytes": size,
    }


def _profile_origin(source):
    """Return a preserved loaded-profile origin, never a caller request."""
    if not isinstance(source, Mapping):
        return None
    if source.get("schema") != RESOURCE_SERVICE_PROFILE_SCHEMA:
        return None
    origin = source.get("source")
    if not isinstance(origin, Mapping):
        return None
    kind = origin.get("kind")
    if kind not in {"file", "builtin", "in_memory", "user"}:
        return None
    if kind == "file" and not (origin.get("path") and origin.get("sha256")):
        return None
    return deepcopy(dict(origin))


def load_resource_profile(source, *, nominal_rates=None, hardware=None,
                          source_kind=None):
    """Load one built-in or user resource-service profile through one path.

    Every declared multiplier resolves against an explicit nominal rate; an
    incompatible or incomplete profile raises instead of falling back.
    """
    preserved_origin = (_profile_origin(source)
                        if source_kind is None else None)
    raw, origin = _resource_profile_payload(source, source_kind=source_kind)
    if preserved_origin is not None:
        origin = preserved_origin
    schema = raw.get("schema")
    if schema == RESOURCE_SERVICE_PROFILE_SCHEMA:
        services = raw.get("services")
        profile_hardware = raw.get("hardware")
        profile_scope = raw.get("scope") or "resource_and_phase_services"
        profile_provenance = raw.get("provenance") or {}
        profile_source = raw.get("source")
    elif schema == RESOURCE_SERVICE_SCHEMA:
        services = [raw]
        profile_hardware = None
        profile_scope = "single_resource_service"
        profile_provenance = raw.get("provenance") or {}
        profile_source = None
    else:
        raise ValueError("resource_profile_schema_unknown")
    if not isinstance(services, (list, tuple)) or not services:
        raise ValueError(
            "resource_profile_requires_at_least_one_service")
    if not isinstance(profile_provenance, Mapping):
        raise ValueError(
            "resource_profile_provenance_requires_mapping")
    try:
        profile_provenance = json.loads(json.dumps(
            dict(profile_provenance), sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "resource_profile_provenance_requires_json_values") from exc
    if hardware and profile_hardware and str(profile_hardware) != str(hardware):
        raise ValueError("resource_profile_hardware_mismatch")
    effective_hardware = str(hardware or profile_hardware or "") or None
    normalized = []
    identifiers = set()
    for index, service in enumerate(services):
        if not isinstance(service, Mapping):
            raise ValueError(
                f"resource_profile_service_{index}_requires_mapping")
        item = deepcopy(dict(service))
        conditions = item.get("conditions") or {}
        if not isinstance(conditions, Mapping):
            raise ValueError(
                "resource_profile_service_conditions_requires_mapping")
        conditions = dict(conditions)
        if effective_hardware and not conditions.get("hardware"):
            conditions["hardware"] = effective_hardware
        item["conditions"] = conditions
        provenance = item.get("provenance") or {}
        if not isinstance(provenance, Mapping):
            raise ValueError(
                "resource_profile_service_provenance_requires_mapping")
        provenance = dict(provenance)
        provenance.setdefault("profile_source", origin)
        item["provenance"] = provenance
        model = normalize_resource_service(
            item, nominal_rates=nominal_rates, hardware=effective_hardware)
        if model.service_id in identifiers:
            raise ValueError(
                "resource_profile_requires_distinct_service_ids")
        identifiers.add(model.service_id)
        normalized.append(model)
    formulas = {model.service_id: model.formula for model in normalized}
    return {
        "schema": RESOURCE_SERVICE_PROFILE_SCHEMA, "source": origin,
        "profile_source": deepcopy(profile_source),
        "hardware": effective_hardware, "scope": profile_scope,
        "provenance": deepcopy(profile_provenance),
        "services": [model.to_dict() for model in normalized],
        "formulas": formulas,
        "service_ids": [model.service_id for model in normalized],
        "normalization": {
            "applied_once": True, "service_count": len(normalized),
            "nominal_rates_supplied": nominal_rates is not None,
        },
    }


def export_resource_profile(profile, *, path=None):
    """Export normalized parameters and formulas; write only when asked."""
    if not isinstance(profile, Mapping):
        raise ValueError("resource_profile_export_requires_mapping")
    schema = profile.get("schema")
    if schema == RESOURCE_SERVICE_PROFILE_SCHEMA:
        payload = deepcopy(dict(profile))
        services = payload.get("services")
        if not isinstance(services, (list, tuple)) or not services:
            raise ValueError(
                "resource_profile_export_requires_services")
        models = [normalize_resource_service(service) for service in services]
        if len({model.service_id for model in models}) != len(models):
            raise ValueError(
                "resource_profile_requires_distinct_service_ids")
        payload["services"] = [model.to_dict() for model in models]
        payload["formulas"] = {model.service_id: model.formula
                               for model in models}
        payload["service_ids"] = [model.service_id for model in models]
        payload["normalization"] = {
            **dict(payload.get("normalization") or {}),
            "applied_once": True, "service_count": len(models),
        }
    elif schema == RESOURCE_SERVICE_SCHEMA:
        model = normalize_resource_service(profile)
        payload = {
            "schema": RESOURCE_SERVICE_PROFILE_SCHEMA,
            "source": {"kind": "in_memory", "label": model.service_id},
            "services": [model.to_dict()],
            "formulas": {model.service_id: model.formula},
            "service_ids": [model.service_id],
            "normalization": {"applied_once": True, "service_count": 1},
        }
    else:
        raise ValueError(
            "resource_profile_export_requires_loaded_or_service_schema")
    try:
        text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "resource_profile_export_requires_json_values") from exc
    if path is None:
        return payload
    target = Path(path).expanduser().resolve()
    data = (text + "\n").encode("utf-8")
    target.write_bytes(data)
    return {
        "path": str(target), "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data), "profile": payload,
    }


def apply_resource_profile(case, source, *, nominal_rates=None, hardware=None):
    """Attach a normalized profile to a new Case metadata handoff.

    The function does not rewrite recipes, service regimes or hardware rates; a
    later consumer owns how a service enters its program.
    """
    if not isinstance(case, Mapping):
        raise ValueError("resource_profile_case_requires_mapping")
    profile = load_resource_profile(
        source, nominal_rates=nominal_rates, hardware=hardware)
    result = deepcopy(dict(case))
    runtime = result.setdefault("runtime", {})
    if not isinstance(runtime, dict):
        raise ValueError("resource_profile_case_runtime_requires_mapping")
    metadata = runtime.setdefault("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError(
            "resource_profile_case_runtime_metadata_requires_mapping")
    metadata["resource_service_profile"] = deepcopy(profile)
    metadata["resource_service_profile_source"] = deepcopy(profile.get("source"))
    metadata["resource_service_profile_hardware"] = profile.get("hardware")
    return result


_CONDITION_MISSING = object()


def _condition_value(context, path):
    value = context
    for part in str(path).split("."):
        if isinstance(value, Mapping):
            if part not in value:
                return _CONDITION_MISSING
            value = value[part]
        elif (isinstance(value, (list, tuple)) and part.isdigit()
              and int(part) < len(value)):
            value = value[int(part)]
        else:
            return _CONDITION_MISSING
    return value


def _condition_matches(actual, expected, path=""):
    if str(path).endswith("image_digest"):
        return identity_digest(actual) == identity_digest(expected)
    if str(path) == "dtype":
        return str(actual).lower() == str(expected).lower()
    if isinstance(expected, Mapping) and set(expected) <= {"min", "max"}:
        try:
            number = float(actual)
            if "min" in expected and number < float(expected["min"]):
                return False
            if "max" in expected and number > float(expected["max"]):
                return False
            return True
        except (TypeError, ValueError):
            return False
    if (isinstance(actual, (int, float)) and not isinstance(actual, bool)
            and isinstance(expected, (int, float))
            and not isinstance(expected, bool)):
        return math.isclose(float(actual), float(expected),
                            rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        return (actual.keys() == expected.keys()
                and all(_condition_matches(actual[key], expected[key], path)
                        for key in expected))
    if (isinstance(actual, (list, tuple))
            and isinstance(expected, (list, tuple))):
        return (len(actual) == len(expected)
                and all(_condition_matches(a, b, path)
                        for a, b in zip(actual, expected)))
    return actual == expected


def service_conditions_match(service, context):
    """Check only the conditions the service actually declares.

    Extra keys in a broader physical contract are not identity.  A declared
    rate/mode/unit/environment condition must still match, so a real change in
    the depended-on supply is rejected.  ``conditions`` may use dotted paths.
    """
    if not isinstance(context, Mapping):
        raise ValueError("service_condition_context_requires_mapping")
    conditions = getattr(service, "conditions", None)
    if conditions is None and isinstance(service, Mapping):
        conditions = service.get("conditions")
    if conditions is None:
        raise ValueError("service_condition_service_requires_conditions")
    if not isinstance(conditions, Mapping):
        raise ValueError(
            "service_condition_conditions_requires_mapping")
    checks = []
    for path, expected in conditions.items():
        actual = _condition_value(context, path)
        present = actual is not _CONDITION_MISSING
        matched = present and _condition_matches(actual, expected, path)
        checks.append({
            "path": str(path), "expected": deepcopy(expected),
            "actual": deepcopy(actual) if present else None,
            "present": present, "matched": matched, "optional": False,
        })
    optional = getattr(service, "optional_conditions", None)
    if optional is None and isinstance(service, Mapping):
        optional = service.get("optional_conditions")
    if optional:
        if not isinstance(optional, Mapping):
            raise ValueError(
                "service_optional_conditions_requires_mapping")
        for path, expected in optional.items():
            actual = _condition_value(context, path)
            present = actual is not _CONDITION_MISSING
            if not present or actual is None:
                checks.append({
                    "path": str(path), "expected": deepcopy(expected),
                    "actual": None, "present": present, "matched": True,
                    "optional": True,
                })
                continue
            checks.append({
                "path": str(path), "expected": deepcopy(expected),
                "actual": deepcopy(actual), "present": True,
                "matched": _condition_matches(actual, expected, path),
                "optional": True,
            })
    return {
        "applies": all(check["matched"] for check in checks),
        "checks": checks,
        "policy": ("only_declared_condition_paths; unrelated physical "
                   "contract keys are ignored"),
    }


def _condition_failure_reason(service, result):
    failed = [check for check in result["checks"] if not check["matched"]]
    if not failed:
        return "conditions_matched"
    parts = []
    for check in failed:
        actual = check["actual"] if check["present"] else "<missing>"
        parts.append(f"{check['path']}={actual!r}!={check['expected']!r}")
    return service.service_id + ":" + ";".join(parts)


def select_resource_service_candidate(services, context, *, service_id=None):
    """Narrow by optional ID, then apply the one condition matcher to all.

    Explicit ID, single candidate and automatic selection all pass through the
    same condition check.  A missing ID, missing condition, value mismatch or
    ambiguity raises a specific error; there is no nominal fallback.
    """
    if not isinstance(context, Mapping):
        raise ValueError("resource_service_context_requires_mapping")
    candidates = list(services or ())
    if service_id is not None:
        candidates = [item for item in candidates
                      if item.service_id == service_id]
        if not candidates:
            raise ValueError("resource_service_id_not_found:" + str(service_id))
    checked = []
    selected = []
    for service in candidates:
        result = service_conditions_match(service, context)
        checked.append((service, result))
        if result["applies"]:
            selected.append(service)
    if len(selected) == 1:
        return selected[0]
    if not selected:
        reasons = ";".join(
            _condition_failure_reason(service, result)
            for service, result in checked)
        raise ValueError(
            "resource_service_conditions_have_no_match:" + reasons)
    raise ValueError("resource_service_conditions_are_ambiguous:"
                     + ",".join(item.service_id for item in selected))


def resource_service_binding(service, *, resource_role=None, phase=None,
                             work_unit=None, conditions=None):
    """Generate the exact program binding for one normalized service."""
    if not isinstance(service, NormalizedResourceService):
        service = normalize_resource_service(service)
    if service.scope != "independent_resource" or service.kind != "resource_rate":
        raise ValueError(
            "resource_service_binding_requires_independent_rate")
    role = str(resource_role or service.resource or "")
    if role not in service.resources:
        raise ValueError(
            "resource_service_binding_role_not_declared:" + role)
    unit = str(work_unit or service.work_unit)
    if unit != service.work_unit:
        raise ValueError(
            "resource_service_binding_work_unit_mismatch:"
            + service.service_id + ":" + unit + ":" + service.work_unit)
    selected_phase = str(phase or service.phase)
    if service.phase and selected_phase != service.phase:
        raise ValueError(
            "resource_service_binding_phase_mismatch:"
            + service.service_id + ":" + selected_phase + ":" + service.phase)
    if service.conditions:
        if conditions is None:
            raise ValueError(
                "resource_service_binding_requires_conditions_context:"
                + service.service_id)
        if not service_conditions_match(service, conditions)["applies"]:
            raise ValueError(
                "resource_service_binding_conditions_do_not_match:"
                + service.service_id)
    source = deepcopy(service.provenance.get("source")
                      or service.provenance.get("sources"))
    return {
        "schema": RESOURCE_SERVICE_BINDING_SCHEMA,
        "service_id": service.service_id, "model_id": service.model_id,
        "resource_role": role, "work_unit": unit, "phase": selected_phase,
        "rate_scope": service.rate_scope,
        "active_units": service.active_units,
        "fixed_us": service.fixed_us,
        "effective_rate": service.effective_rate,
        "formula": service.formula,
        "conditions": deepcopy(service.conditions),
        "optional_conditions": deepcopy(service.optional_conditions),
        "conditions_checked": bool(service.conditions
                                   or service.optional_conditions),
        "boundary": service.boundary, "resource": service.resource,
        "resources": list(service.resources),
        "startup_us": service.startup_us,
        "response_us": service.response_us,
        "work_scope": service.rate_scope,
        "aggregate_rate": service.aggregate_rate,
        "per_owner_rate": service.per_owner_rate,
        "identification": deepcopy(service.identification),
        "rate_representation": deepcopy(service.rate_representation),
        "normalization": {**deepcopy(service.normalization),
                          "applied_once": True},
        "startup_once": True, "fixed_once": True,
        "source": source, "production_prediction": True, "legacy": False,
    }


def attach_operator_resource_service_binding(op, binding):
    """Attach a previously selected binding to an OpSpec without re-selecting."""
    if not isinstance(binding, Mapping):
        raise ValueError("resource_service_binding_requires_mapping")
    metadata = [(key, value) for key, value in tuple(op.metadata)
                if key != "resource_service"]
    previous = dict(op.metadata).get("resource_service")
    if previous is not None and previous != dict(binding):
        raise ValueError("resource_service_binding_already_present")
    metadata.append(("resource_service", dict(binding)))
    return replace(op, metadata=tuple(metadata))


def bind_operator_resource_service(op, service, *, resource_role=None,
                                   phase=None, work_unit=None, conditions=None):
    """Return a new OpSpec carrying the exact resource-service binding."""
    binding = resource_service_binding(
        service, resource_role=resource_role, phase=phase,
        work_unit=work_unit, conditions=conditions)
    binding.update({
        "op_id": getattr(op, "op_id", None),
        "op_family": getattr(op, "family", None),
        "op_stage": getattr(op, "stage", None),
        "op_phase": getattr(op, "phase", None),
    })
    return attach_operator_resource_service_binding(op, binding)


__all__ = [
    "apply_resource_profile", "attach_operator_resource_service_binding",
    "bind_operator_resource_service", "export_resource_profile",
    "identity_digest", "load_resource_profile", "resource_service_binding",
    "select_resource_service_candidate", "service_conditions_match",
]
