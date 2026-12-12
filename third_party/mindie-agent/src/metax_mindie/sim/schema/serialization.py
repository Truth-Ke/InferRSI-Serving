"""Explicit model/layer-plan parsing and declared overrides.

[Role] Build a ModelSpec from an explicit geometry declaration and apply
  caller overrides without re-selecting a catalog entry.
[Invariants] Explicit declarations are authoritative.  Unknown layer-plan
  fields raise; a layer count must agree with the supplied plans.
[Timeouts & Locks] Pure metadata parsing.
[Side-Effect Policy] No I/O; returns new frozen records.
"""
from __future__ import annotations

from dataclasses import fields, replace
from typing import Any, Mapping, Sequence

from .common import ModelingError, _int, _mapping, _metadata, _unknown
from .model import LayerPlan, ModelSpec
from .quant import parse_quant

_LAYER_PLAN_FIELDS = {item.name for item in fields(LayerPlan)}
_MODEL_FIELDS = {item.name for item in fields(ModelSpec)}


def immutable_sequences(value: Any) -> Any:
    """Recursively snapshot lists as tuples for frozen records."""
    if isinstance(value, Mapping):
        return {str(key): immutable_sequences(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(immutable_sequences(item) for item in value)
    return value


def _layer_plan(raw: Any, index: int, model: Mapping[str, Any]) -> LayerPlan:
    value = _mapping(raw, f"model.layer_plans[{index}]_invalid")
    _unknown(value, _LAYER_PLAN_FIELDS, f"model.layer_plans[{index}]")
    declared = dict(value)
    declared.setdefault("index", index)
    if declared["index"] != index:
        raise ModelingError(
            f"model.layer_plans_index_mismatch:{declared['index']}!={index}")
    # Inherit only geometry the layer did not declare; this is not a catalog
    # lookup and it never invents a value beyond the model's own declaration.
    inherited = {
        "attention": model.get("attention", "gqa"),
        "ffn": model.get("ffn", "dense"),
        "num_heads": model.get("num_heads", 0),
        "num_kv_heads": model.get("num_kv_heads", 0),
        "head_dim": model.get("head_dim", 0),
        "intermediate_size": model.get("intermediate_size", 0),
        "num_experts": model.get("num_experts", 0),
        "top_k": model.get("top_k", 0),
        "moe_intermediate_size": model.get("moe_intermediate_size", 0),
        "num_shared_experts": model.get("num_shared_experts", 0),
    }
    for key, item in inherited.items():
        if key in _LAYER_PLAN_FIELDS and declared.get(key) in (None, 0, ""):
            declared[key] = item
    return LayerPlan(**declared)


def explicit_model(raw: Mapping[str, Any]) -> ModelSpec:
    """Parse a model whose geometry and layer plans are fully explicit."""
    value = dict(raw)
    plans = value.get("layer_plans")
    if not isinstance(plans, Sequence) or isinstance(plans, (str, bytes)) or not plans:
        raise ModelingError("model.layer_plans_required")
    layers = _int(value.get("layers", len(plans)),
                  "model.layers_required", minimum=1)
    if len(plans) != layers:
        raise ModelingError("model.layer_plan_count_differs_from_layers")
    value["layers"] = layers
    parsed_plans = tuple(
        plan if isinstance(plan, LayerPlan) else _layer_plan(plan, index, value)
        for index, plan in enumerate(plans))
    value["layer_plans"] = parsed_plans
    overrides = value.pop("layer_overrides", None)
    if overrides is not None:
        if not isinstance(overrides, Mapping):
            raise ModelingError("model.layer_overrides_invalid")
        revised = list(parsed_plans)
        for key, patch in overrides.items():
            try:
                index = int(key)
            except (TypeError, ValueError) as exc:
                raise ModelingError("model.layer_overrides_invalid") from exc
            if index < 0 or index >= len(revised):
                raise ModelingError(f"model.layer_overrides_index:{index}")
            if not isinstance(patch, Mapping):
                raise ModelingError("model.layer_overrides_invalid")
            _unknown(patch, _LAYER_PLAN_FIELDS, f"model.layer_overrides[{index}]")
            revised[index] = replace(revised[index], **dict(patch))
        value["layer_plans"] = tuple(revised)
    if value.get("quant") is not None:
        value["quant"] = parse_quant(value["quant"])
    metadata = value.pop("metadata", None)
    model_fields = {key: item for key, item in value.items()
                    if key in _MODEL_FIELDS and key != "metadata"}
    unknown = set(value) - _MODEL_FIELDS
    if unknown:
        raise ModelingError(
            "model_unknown_fields:" + ",".join(sorted(unknown)))
    model = ModelSpec(**model_fields)
    if metadata is not None:
        model = replace(model, metadata=_metadata({"metadata": metadata}))
    return model


def apply_model_overrides(model: ModelSpec, raw: Mapping[str, Any]) -> ModelSpec:
    """Apply caller overrides to an already resolved ModelSpec.

    Only declared fields are accepted; a change to ``layers`` regenerates no
    implicit layer plans, because that would fabricate structure.
    """
    if not isinstance(model, ModelSpec):
        raise ModelingError("model_override_requires_modelspec")
    value = dict(raw)
    value.pop("name", None)
    unknown = set(value) - _MODEL_FIELDS
    if unknown:
        raise ModelingError(
            "model_override_unknown_fields:" + ",".join(sorted(unknown)))
    if "layers" in value:
        declared = _int(value["layers"], "model.layers_invalid", minimum=1)
        if model.layer_plans and declared != len(model.layer_plans):
            raise ModelingError("model_override_layers_require_layer_plans")
        value["layers"] = declared
    if "quant" in value:
        value["quant"] = parse_quant(value["quant"])
    if value.get("mla") is not None and not hasattr(value["mla"], "q_lora_rank"):
        from .model import MlaSpec
        value["mla"] = MlaSpec.from_mapping(value["mla"])
    if "layer_plans" in value:
        raise ModelingError("model_override_layer_plans_require_explicit_model")
    if "layer_overrides" in value:
        overrides = value.pop("layer_overrides")
        if not isinstance(overrides, Mapping):
            raise ModelingError("model.layer_overrides_invalid")
        plans = list(model.layer_plans)
        for key, patch in overrides.items():
            index = int(key)
            if index < 0 or index >= len(plans):
                raise ModelingError(f"model.layer_overrides_index:{index}")
            _unknown(patch, _LAYER_PLAN_FIELDS, f"model.layer_overrides[{index}]")
            plans[index] = replace(plans[index], **dict(patch))
        model = replace(model, layer_plans=tuple(plans))
    if "metadata" in value:
        declared = value["metadata"]
        if isinstance(declared, (list, tuple)):
            declared = dict(declared)
        value["metadata"] = _metadata({"metadata": declared})
    return replace(model, **value)


__all__ = ["apply_model_overrides", "explicit_model", "immutable_sequences"]
