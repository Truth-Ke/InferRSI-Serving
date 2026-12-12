"""Operator inspection / observed-ABI / repro-recipe views from mcoplib dumps.

The plan's ``inspect-op``, ``inspect-op-abi`` and ``repro-op`` surfaces are fed
by the mcoplib parameter dump (``MCOP_DEBUG_PARAMS_DUMP=1``). The views report
only what the dump contains. There is no op-ABI registry in this repository,
and the profiler cannot replay an operator, so those capabilities are marked
``not_available`` with a reason instead of being faked.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional

from .sources import DEFAULT_MAX_TEXT_BYTES, SOURCE_MCOPLIB_DUMP, canonical_json
from .sources import mcoplib_dump

INSPECT_SCHEMA = "metax-profiler-op-inspect/1"
ABI_SCHEMA = "metax-profiler-op-abi/1"
REPRO_SCHEMA = "metax-op-repro-recipe/1"


def _parse(
    root: Path,
    *,
    max_files: int,
    max_value_chars: int,
    max_text_bytes: int,
) -> Any:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"op dump root does not exist: {root}")
    return mcoplib_dump.parse(
        root,
        root=root,
        max_files=max_files,
        max_value_chars=max_value_chars,
        max_text_bytes=max_text_bytes,
        include_hash=True,
    )


def _available_document(
    *,
    schema_name: str,
    kind: str,
    result: Any,
    reason: str = "tool_unavailable",
) -> dict[str, Any]:
    return {
        "schema": schema_name,
        "kind": kind,
        "source": SOURCE_MCOPLIB_DUMP,
        "status": "not_available",
        "reason": reason,
        "records": [],
        "warnings": list(getattr(result, "warnings", []) or []),
    }


def inspect_op(
    root: Path,
    *,
    function: Optional[str] = None,
    top: Optional[int] = 20,
    max_files: int = 20000,
    max_value_chars: int = 4096,
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
) -> dict[str, Any]:
    """Report observed parameter dumps for one operator (or all calls)."""
    result = _parse(
        root,
        max_files=max_files,
        max_value_chars=max_value_chars,
        max_text_bytes=max_text_bytes,
    )
    calls = [
        record
        for record in result.records
        if record.get("kind") == "op_call"
        and (function is None or record.get("function") == function)
    ]
    if result.status == "unavailable":
        return _available_document(
            schema_name=INSPECT_SCHEMA, kind="op_inspect", result=result
        )
    if not calls:
        document = _available_document(
            schema_name=INSPECT_SCHEMA,
            kind="op_inspect",
            result=result,
            reason="op_not_found" if function is not None else "no_calls",
        )
        document["function"] = function
        return document
    if top is not None and top > 0:
        calls = calls[:top]
    return {
        "schema": INSPECT_SCHEMA,
        "kind": "op_inspect",
        "source": SOURCE_MCOPLIB_DUMP,
        "status": "observed",
        "function": function,
        "call_count_total": len(result.records),
        "call_count_selected": len(calls),
        "calls": calls,
        "warnings": list(result.warnings),
    }


def inspect_op_abi(
    root: Path,
    *,
    function: Optional[str] = None,
    top: Optional[int] = 50,
    max_files: int = 20000,
    max_value_chars: int = 4096,
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
) -> dict[str, Any]:
    """Summarise the *observed* call ABI per function.

    This is an observation of mcoplib dumps, not a registry contract. The
    document therefore declares ``registry_status="not_available"`` and a
    reason; consumers must not treat it as a versioned ABI authority.
    """
    result = _parse(
        root,
        max_files=max_files,
        max_value_chars=max_value_chars,
        max_text_bytes=max_text_bytes,
    )
    if result.status == "unavailable":
        return _available_document(
            schema_name=ABI_SCHEMA, kind="op_abi", result=result
        )
    functions: dict[str, dict[str, Any]] = {}
    for record in result.records:
        name = record.get("function")
        if not name or (function is not None and name != function):
            continue
        entry = functions.setdefault(
            str(name),
            {
                "function": str(name),
                "call_count": 0,
                "signatures": set(),
                "dtypes": set(),
                "shapes": set(),
                "parameter_names": set(),
                "tensor_parameter_names": set(),
            },
        )
        entry["call_count"] += 1
        entry["signatures"].add(str(record.get("signature")))
        for parameter in record.get("parameters") or []:
            if parameter.get("dtype"):
                entry["dtypes"].add(str(parameter["dtype"]))
            if parameter.get("shape"):
                entry["shapes"].add(str(parameter["shape"]))
            if parameter.get("name"):
                entry["parameter_names"].add(str(parameter["name"]))
                if parameter.get("is_tensor"):
                    entry["tensor_parameter_names"].add(str(parameter["name"]))
    if not functions:
        document = _available_document(
            schema_name=ABI_SCHEMA,
            kind="op_abi",
            result=result,
            reason="op_not_found" if function is not None else "no_calls",
        )
        document["function"] = function
        return document
    rows = []
    for entry in sorted(functions.values(), key=lambda item: item["function"]):
        signatures = sorted(entry["signatures"])
        abi_id = hashlib.sha256(
            canonical_json(signatures).encode("utf-8")
        ).hexdigest()
        rows.append(
            {
                "function": entry["function"],
                "abi_id": abi_id,
                "abi_basis": "observed_param_dump_signature",
                "call_count": entry["call_count"],
                "signature_count": len(signatures),
                "signatures": signatures,
                "parameter_names": sorted(entry["parameter_names"]),
                "tensor_parameter_names": sorted(entry["tensor_parameter_names"]),
                "dtypes": sorted(entry["dtypes"]),
                "shapes": sorted(entry["shapes"]),
                "registry_status": "not_available",
                "registry_reason": "no_op_abi_registry_in_repository",
            }
        )
    if top is not None and top > 0:
        rows = rows[:top]
    return {
        "schema": ABI_SCHEMA,
        "kind": "op_abi",
        "source": SOURCE_MCOPLIB_DUMP,
        "status": "observed",
        "registry_status": "not_available",
        "registry_reason": "no_op_abi_registry_in_repository",
        "function_count": len(functions),
        "rows": rows,
        "warnings": list(result.warnings),
    }


def repro_op(
    root: Path,
    *,
    function: Optional[str] = None,
    call_index: Optional[int] = None,
    max_files: int = 20000,
    max_value_chars: int = 4096,
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
) -> dict[str, Any]:
    """Build a deterministic single-operator repro recipe from a dump.

    The recipe preserves the observed function, signature, tensor shapes and
    bounded value excerpts. Execution is not claimed: replay needs the mcoplib
    runtime, so ``replay.supported`` is false with a reason.
    """
    result = _parse(
        root,
        max_files=max_files,
        max_value_chars=max_value_chars,
        max_text_bytes=max_text_bytes,
    )
    calls = [
        record
        for record in result.records
        if record.get("kind") == "op_call"
        and (function is None or record.get("function") == function)
    ]
    if result.status == "unavailable" or not calls:
        reason = (
            "tool_unavailable"
            if result.status == "unavailable"
            else ("op_not_found" if function else "no_calls")
        )
        document = _available_document(
            schema_name=REPRO_SCHEMA,
            kind="op_repro",
            result=result,
            reason=reason,
        )
        document["function"] = function
        return document
    selected = calls
    if call_index is not None:
        if call_index < 0 or call_index >= len(calls):
            document = _available_document(
                schema_name=REPRO_SCHEMA,
                kind="op_repro",
                result=result,
                reason="call_index_out_of_range",
            )
            document["call_index"] = call_index
            return document
        selected = [calls[call_index]]
    call = selected[0]
    tensor_specs = []
    scalar_parameters = []
    for parameter in call.get("parameters") or []:
        spec = {
            "name": parameter.get("name"),
            "type": parameter.get("type"),
            "dtype": parameter.get("dtype"),
            "shape": parameter.get("shape"),
            "bytes": parameter.get("bytes"),
            "data_ptr": parameter.get("data_ptr"),
        }
        if parameter.get("is_tensor"):
            spec["sample_count"] = parameter.get("sample_count")
            spec["element_count"] = parameter.get("element_count")
            spec["value_excerpt"] = parameter.get("value_excerpt")
            tensor_specs.append(spec)
        else:
            scalar_parameters.append(spec)
    return {
        "schema": REPRO_SCHEMA,
        "kind": "op_repro",
        "source": SOURCE_MCOPLIB_DUMP,
        "status": "recipe_ready",
        "replay": {
            "supported": False,
            "reason": "mcoplib_runtime_not_available_in_profiler",
            "note": "this document is an input recipe; it does not claim an executed run",
        },
        "function": call.get("function"),
        "signature": call.get("signature"),
        "signature_sha256": call.get("signature_sha256"),
        "call_index": call.get("call_index"),
        "file": call.get("file"),
        "tensor_specs": tensor_specs,
        "scalar_parameters": scalar_parameters,
        "warnings": list(result.warnings),
    }


__all__ = [
    "ABI_SCHEMA",
    "INSPECT_SCHEMA",
    "REPRO_SCHEMA",
    "inspect_op",
    "inspect_op_abi",
    "repro_op",
]
