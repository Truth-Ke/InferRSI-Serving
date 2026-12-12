"""mcoplib operator parameter-dump parser.

``MCOP_DEBUG_PARAMS_DUMP=1`` makes mcoplib append one JSON object per operator
call to ``mcoplib_op_params_dump_<timestamp>/<function>.json`` (the exact
directory is configurable through ``MCOP_DEBUG_DUMP_DIR``). The format is::

    {
      "function": "fused_gelu_bwd",
      "parameters": [
        {"name": "input", "type": "at::Tensor", "dtype": "Float",
         "shape": "[4096, 1, 14336]",
         "value": "[-0.03, ...] (showing 40 of 58720256 elements, ...) [data_ptr=0x...]",
         "bytes": 234881024}
      ]
    }

Files contain *concatenated* objects, so they are decoded with
``raw_decode`` rather than ``json.load``. Tensor values are sampled by
mcoplib; this parser keeps a bounded excerpt plus ``data_ptr`` / element
counts so an op-ABI or repro workflow can act without re-reading the raw file.

No timing metric exists in this format; the parser therefore reports call and
parameter facts only. It never invents a duration.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Optional

from metax_mindie.contracts import ReasonCode

from . import (
    DEFAULT_MAX_TEXT_BYTES,
    SOURCE_MCOPLIB_DUMP,
    Detection,
    ParseResult,
    canonical_json,
    display_path,
    local_provenance,
    missing_observation,
    parse_int,
    parse_json_documents,
    read_head,
    read_text_capped,
    walk_files,
)

NAME = SOURCE_MCOPLIB_DUMP

_DATA_PTR_RE = re.compile(r"data_ptr\s*=\s*(0x[0-9a-fA-F]+)")
_SAMPLE_RE = re.compile(r"showing\s+(\d+)\s+of\s+(\d+)\s+elements", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def detect(path: Path) -> Optional[Detection]:
    path = Path(path)
    if not path.is_file() or path.suffix.lower() != ".json":
        return None
    head = read_head(path, 8192)
    if '"function"' in head and '"parameters"' in head:
        return Detection(NAME, path, "param_dump_json", "mcoplib parameter dump")
    return None


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def _shape_dims(shape: Any) -> Optional[list[int]]:
    if shape is None:
        return None
    text = str(shape).strip()
    if not (text.startswith("[") and text.endswith("]")):
        return None
    inner = text[1:-1].strip()
    if not inner:
        return []
    dims: list[int] = []
    for token in inner.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            dims.append(int(token))
        except ValueError:
            return None
    return dims


def _value_meta(value: Any, max_value_chars: int) -> dict[str, Any]:
    text = "" if value is None else str(value)
    data_ptr_match = _DATA_PTR_RE.search(text)
    sample_match = _SAMPLE_RE.search(text)
    meta: dict[str, Any] = {}
    if data_ptr_match:
        meta["data_ptr"] = data_ptr_match.group(1)
    if sample_match:
        meta["sample_count"] = int(sample_match.group(1))
        meta["element_count"] = int(sample_match.group(2))
    if text:
        if len(text) > max_value_chars:
            meta["value_excerpt"] = text[:max_value_chars]
            meta["value_truncated"] = True
        else:
            meta["value_excerpt"] = text
            meta["value_truncated"] = False
    return meta


def _normalize_parameter(param: Any, *, max_value_chars: int) -> Optional[dict[str, Any]]:
    if not isinstance(param, dict):
        return None
    name = param.get("name")
    type_name = param.get("type")
    dtype = param.get("dtype")
    shape = param.get("shape")
    record: dict[str, Any] = {
        "name": None if name is None else str(name),
        "type": None if type_name is None else str(type_name),
        "dtype": None if dtype is None else str(dtype),
        "shape": None if shape is None else str(shape),
        "shape_dims": _shape_dims(shape),
        "bytes": parse_int(param.get("bytes")),
    }
    record.update(_value_meta(param.get("value"), max_value_chars))
    record["is_tensor"] = "tensor" in str(type_name or "").lower()
    return record


def _signature(function: str, parameters: list[dict[str, Any]]) -> str:
    parts = []
    for param in parameters:
        parts.append(
            f"{param.get('name')}:{param.get('type')}:{param.get('dtype')}:{param.get('shape')}"
        )
    return f"{function}({','.join(parts)})"


# ---------------------------------------------------------------------------
# Source entry point
# ---------------------------------------------------------------------------


def _candidate_files(path: Path, *, max_files: int) -> tuple[list[Path], list[str]]:
    if path.is_file():
        return ([path] if detect(path) else []), []
    files, warnings = walk_files(path, max_files=max_files)
    candidates = [candidate for candidate in files if detect(candidate) is not None]
    return candidates, warnings


def parse(
    path: Path,
    *,
    root: Optional[Path] = None,
    unit: str = "ms",
    **options: Any,
) -> ParseResult:
    path = Path(path)
    root = Path(root) if root else path
    max_files = int(options.get("max_files", 20000) or 20000)
    max_value_chars = int(options.get("max_value_chars", 4096) or 4096)
    max_text_bytes = int(
        options.get("max_text_bytes", DEFAULT_MAX_TEXT_BYTES) or DEFAULT_MAX_TEXT_BYTES
    )
    include_hash = bool(options.get("include_hash", False))
    truncated_files = 0
    result = ParseResult(source=NAME, root=root)
    candidates, warnings = _candidate_files(path, max_files=max_files)
    for warning in warnings:
        result.warn(warning)
    if not candidates:
        result.warn(f"no mcoplib parameter dump found under {path}")
        result.observations.append(
            missing_observation(
                "mcoplib_param_dump.call_count", "count", ReasonCode.TOOL_UNAVAILABLE
            )
        )
        result.set_status(parsed_any=False, complete=False)
        return result

    functions: dict[str, dict[str, Any]] = {}
    calls: list[dict[str, Any]] = []
    total_bytes = 0.0
    bytes_seen = False
    bytes_complete = True
    parameters_missing = False
    used_files: list[Path] = []

    for candidate in candidates:
        result.add_file(candidate, "param_dump_json")
        used_files.append(candidate)
        text, truncated = read_text_capped(candidate, max_bytes=max_text_bytes)
        if truncated:
            truncated_files += 1
            result.warn(
                f"{display_path(candidate, root)}: truncated at {max_text_bytes} bytes; "
                "only the decoded prefix is analyzed"
            )
        documents, decode_errors = parse_json_documents(text)
        for error in decode_errors:
            result.warn(f"{display_path(candidate, root)}: {error}")
        expanded: list[Any] = []
        for document in documents:
            if isinstance(document, list):
                expanded.extend(document)
            else:
                expanded.append(document)
        for call_index, document in enumerate(expanded):
            if not isinstance(document, dict):
                result.warn(f"{display_path(candidate, root)}: non-object dump entry skipped")
                continue
            function = document.get("function")
            if not function:
                result.warn(f"{display_path(candidate, root)}: dump entry without function")
                continue
            raw_parameters = document.get("parameters")
            if not isinstance(raw_parameters, list):
                parameters_missing = True
                result.warn(
                    f"{display_path(candidate, root)}: {function} has no parameters list"
                )
                raw_parameters = []
            parameters = []
            for raw_parameter in raw_parameters:
                normalized = _normalize_parameter(
                    raw_parameter, max_value_chars=max_value_chars
                )
                if normalized is None:
                    result.warn(
                        f"{display_path(candidate, root)}: {function} has a non-object parameter"
                    )
                    continue
                parameters.append(normalized)
                if normalized["bytes"] is None:
                    bytes_complete = False
                else:
                    total_bytes += float(normalized["bytes"])
                    bytes_seen = True
            signature = _signature(str(function), parameters)
            call_record: dict[str, Any] = {
                "kind": "op_call",
                "source": NAME,
                "function": str(function),
                "call_index": call_index,
                "parameter_count": len(parameters),
                "tensor_count": sum(1 for param in parameters if param["is_tensor"]),
                "total_bytes": sum(
                    int(param["bytes"]) for param in parameters if param["bytes"] is not None
                )
                if any(param["bytes"] is not None for param in parameters)
                else None,
                "signature": signature,
                "parameters": parameters,
                "file": display_path(candidate, root),
            }
            if include_hash:
                call_record["signature_sha256"] = hashlib.sha256(
                    signature.encode("utf-8")
                ).hexdigest()
            calls.append(call_record)

            summary = functions.setdefault(
                str(function),
                {
                    "function": str(function),
                    "calls": 0,
                    "parameter_names": set(),
                    "parameter_types": set(),
                    "dtypes": set(),
                    "shapes": set(),
                    "tensor_parameters": set(),
                    "total_bytes": 0,
                    "bytes_seen": False,
                    "bytes_complete": True,
                    "signatures": set(),
                },
            )
            summary["calls"] += 1
            for param in parameters:
                if param["name"]:
                    summary["parameter_names"].add(param["name"])
                if param["type"]:
                    summary["parameter_types"].add(param["type"])
                if param["dtype"]:
                    summary["dtypes"].add(param["dtype"])
                if param["shape"]:
                    summary["shapes"].add(param["shape"])
                if param["is_tensor"] and param["name"]:
                    summary["tensor_parameters"].add(param["name"])
                if param["bytes"] is not None:
                    summary["total_bytes"] += int(param["bytes"])
                    summary["bytes_seen"] = True
                else:
                    summary["bytes_complete"] = False
            summary["signatures"].add(signature)

    result.records.extend(calls)
    provenance = [local_provenance(file, root) for file in used_files]
    if truncated_files:
        result.observe(
            "mcoplib_param_dump.truncated",
            "count",
            None,
            reason=ReasonCode.INSUFFICIENT_EVIDENCE,
        )
    call_count = len(calls)
    result.observe(
        "mcoplib_param_dump.call_count",
        "count",
        call_count if call_count else None,
        reason=None if call_count else ReasonCode.EMPTY_WINDOW,
        provenance=provenance,
    )
    result.observe(
        "mcoplib_param_dump.function_count",
        "count",
        len(functions) if functions else None,
        reason=None if functions else ReasonCode.EMPTY_WINDOW,
        provenance=provenance,
    )
    distinct_parameters = {
        (summary["function"], name)
        for summary in functions.values()
        for name in summary["parameter_names"]
    }
    result.observe(
        "mcoplib_param_dump.parameter_count",
        "count",
        len(distinct_parameters) if distinct_parameters else None,
        reason=None if distinct_parameters else ReasonCode.OPTIONAL_TABLE_MISSING,
        qualified=not parameters_missing,
        provenance=provenance,
    )
    result.observe(
        "mcoplib_param_dump.tensor_bytes_total",
        "bytes",
        total_bytes if bytes_seen else None,
        reason=None if bytes_seen else ReasonCode.OPTIONAL_TABLE_MISSING,
        qualified=bytes_complete and bytes_seen,
        provenance=provenance,
    )

    table_functions: dict[str, Any] = {}
    for name, summary in sorted(functions.items()):
        row = {
            "function": name,
            "calls": summary["calls"],
            "parameter_names": sorted(summary["parameter_names"]),
            "parameter_types": sorted(summary["parameter_types"]),
            "dtypes": sorted(summary["dtypes"]),
            "shapes": sorted(summary["shapes"]),
            "tensor_parameters": sorted(summary["tensor_parameters"]),
            "total_bytes": summary["total_bytes"] if summary["bytes_seen"] else None,
            "bytes_complete": summary["bytes_complete"],
            "signatures": sorted(summary["signatures"]),
        }
        if include_hash:
            row["signature_sha256"] = hashlib.sha256(
                canonical_json(sorted(summary["signatures"])).encode("utf-8")
            ).hexdigest()
        table_functions[name] = row
    result.tables = {"functions": table_functions, "call_count": call_count}
    result.set_status(
        parsed_any=call_count > 0,
        complete=call_count > 0 and not result.warnings and not parameters_missing and bytes_complete,
    )
    if candidates and result.status == "unavailable":
        result.status = "partial"
    return result
