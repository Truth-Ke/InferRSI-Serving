"""Declared quantization representation for one model.

[Role] Bind weight/expert/activation/KV formats and block geometry.
[Invariants] A format is a declaration; bytes are derived from the declared
  block geometry and never from a model name or a vendor label.
[Timeouts & Locks] Pure immutable arithmetic.
[Side-Effect Policy] No I/O or global mutation.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping

from .common import ModelingError, dtype_bytes

#: Named presets are a convenience spelling, not a hidden global format.  They
#: expand to explicit fields and every field may be overridden.
_QUANTIZATION_PRESETS: dict[str, dict[str, Any]] = {
    "none": {"name": "none", "weight_format": "bf16",
             "activation_format": "bf16", "expert_weight_format": "bf16"},
    "bf16": {"name": "bf16", "weight_format": "bf16",
             "activation_format": "bf16", "expert_weight_format": "bf16"},
    "fp8": {"name": "fp8", "weight_format": "fp8",
            "activation_format": "fp8", "expert_weight_format": "fp8",
            "scale_format": "fp32"},
    "w8a8": {"name": "w8a8", "weight_format": "int8",
             "activation_format": "int8", "expert_weight_format": "int8",
             "scale_format": "fp32"},
    "int8": {"name": "int8", "weight_format": "int8",
             "activation_format": "int8", "expert_weight_format": "int8"},
    "int4": {"name": "int4", "weight_format": "int4",
             "activation_format": "bf16", "expert_weight_format": "int4"},
    "w4a8": {"name": "w4a8", "weight_format": "int4",
             "activation_format": "int8", "expert_weight_format": "int4"},
    "mxfp8": {"name": "mxfp8", "weight_format": "mxfp8",
              "activation_format": "mxfp8", "expert_weight_format": "mxfp8",
              "weight_block": (1, 32), "scale_format": "e8m0"},
    "mxfp4": {"name": "mxfp4", "weight_format": "mxfp4",
              "activation_format": "mxfp8", "expert_weight_format": "mxfp4",
              "weight_block": (1, 32), "expert_block": 32,
              "scale_format": "e8m0"},
}

@dataclass(frozen=True)
class QuantSpec:
    """Explicit representation plan; never a single global activation dtype."""

    name: str = "none"
    weight_format: str = "bf16"
    activation_format: str = "bf16"
    expert_weight_format: str = "bf16"
    weight_block: tuple[int, int] = (0, 0)
    expert_block: int = 32
    scale_format: str = "fp32"
    kv_dtype: str = "bf16"

    def __post_init__(self) -> None:
        for field_name in ("weight_format", "activation_format",
                           "expert_weight_format", "scale_format", "kv_dtype"):
            value = str(getattr(self, field_name) or "").strip().lower()
            if not value:
                raise ModelingError(f"quant_{field_name}_required")
            # dtype_bytes also validates the declared precision vocabulary.
            dtype_bytes(value)
            object.__setattr__(self, field_name, value)
        block = tuple(int(value) for value in self.weight_block)
        if len(block) != 2 or any(value < 0 for value in block):
            raise ModelingError("quant_weight_block_invalid")
        object.__setattr__(self, "weight_block", block)
        if isinstance(self.expert_block, bool) or int(self.expert_block) < 0:
            raise ModelingError("quant_expert_block_invalid")
        object.__setattr__(self, "expert_block", int(self.expert_block))

    @property
    def weight_bytes_per_element(self) -> float:
        return dtype_bytes(self.weight_format)

    @property
    def expert_weight_bytes_per_element(self) -> float:
        return dtype_bytes(self.expert_weight_format)

    def to_dict(self) -> dict[str, Any]:
        return {item.name: getattr(self, item.name) for item in fields(self)}


def quant_preset(name: str) -> QuantSpec:
    """Expand one named preset; unknown names raise instead of defaulting."""
    key = str(name or "").strip().lower()
    if key not in _QUANTIZATION_PRESETS:
        raise ModelingError(f"quantization_preset_unknown:{name}")
    return QuantSpec(**_QUANTIZATION_PRESETS[key])


def parse_quant(value: Any) -> QuantSpec | None:
    """Parse an explicit quant block or a named preset."""
    if value is None:
        return None
    if isinstance(value, QuantSpec):
        return value
    if isinstance(value, str):
        return quant_preset(value)
    if not isinstance(value, Mapping):
        raise ModelingError("quant_block_invalid")
    raw = dict(value)
    unknown = set(raw) - {item.name for item in fields(QuantSpec)}
    if unknown:
        raise ModelingError(
            "quant_block_unknown_fields:" + ",".join(sorted(unknown)))
    return QuantSpec(**raw)
