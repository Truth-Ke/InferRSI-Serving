"""MACA operator-family registry.

[Role] Map a declared operator family name to its mechanistic model module.
[Invariants] Registration is explicit and closed; an unknown family is a
  modeling error, never a default model.
[Timeouts & Locks] Import only.
[Side-Effect Policy] No I/O.
"""
from __future__ import annotations

from . import attention, communication, gemm, moe, norm_rope_quant

FAMILIES = {
    "gemm": gemm,
    "attention": attention,
    "moe": moe,
    "norm_rope_quant": norm_rope_quant,
    "communication": communication,
}

__all__ = ["FAMILIES", "attention", "communication", "gemm", "moe",
           "norm_rope_quant"]
