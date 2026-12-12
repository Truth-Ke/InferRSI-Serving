"""maca-samples profilerScope / mcProfiler counter parser.

``profilerScope`` uses ``mcProfilerStart`` / ``mcProfilerStop`` and reads the
configuration from a JSON document (see ``mcProfiler.json``)::

    {"action": "config,disable,kernel_collect,read_dump,enable",
     "conditions": {"kernelnames": [], "counts": 40,
                    "profile_from_start": true, "is_perkernel": false},
     "perfList": {"CE": [[1, "CE_PERF_ACTIVE_CYCLES"], ...],
                  "RM": [[2, "RM_PERF_BUSY_CYCLES_P0"], ...]}}

This format is a hardware-counter *contract*: block names and counter ids are
data, not constants. Counter dump output from ``read_kernel_counter`` /
``read_process`` / ``read_all`` is not represented in the reference sample, so
the parser also accepts a tolerant set of measured shapes (records /
kernel_counters / counters keyed by declared block and counter). When no
measured counter records are present, the sample-count observation is ``None``
with ``OPTIONAL_TABLE_MISSING`` rather than a fabricated zero.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from metax_mindie.contracts import ReasonCode

from . import (
    DEFAULT_MAX_TEXT_BYTES,
    SOURCE_PROFILER_SCOPE,
    Detection,
    ParseResult,
    display_path,
    local_provenance,
    missing_observation,
    parse_number,
    read_head,
    read_text_capped,
    walk_files,
)

NAME = SOURCE_PROFILER_SCOPE

_CONFIG_FILENAMES = {"mcprofiler.json", "profiling_read.json"}
_SAMPLE_KEYS = ("records", "kernel_counters", "counters", "samples", "data")


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def detect(path: Path) -> Optional[Detection]:
    path = Path(path)
    if not path.is_file() or path.suffix.lower() != ".json":
        return None
    head = read_head(path, 8192)
    if '"perfList"' in head:
        return Detection(NAME, path, "mcprofiler_json", "profilerScope counter contract")
    if path.name.lower() in _CONFIG_FILENAMES and head.lstrip().startswith("{"):
        return Detection(NAME, path, "mcprofiler_json", "profilerScope config")
    return None


# ---------------------------------------------------------------------------
# Contract normalization
# ---------------------------------------------------------------------------


def _normalize_perf_list(perf_list: Any) -> dict[str, list[dict[str, Any]]]:
    blocks: dict[str, list[dict[str, Any]]] = {}
    if not isinstance(perf_list, dict):
        return blocks
    for block, entries in perf_list.items():
        normalized: list[dict[str, Any]] = []
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                normalized.append(
                    {"id": entry[0], "counter": str(entry[1])}
                )
            elif isinstance(entry, dict):
                counter = entry.get("counter") or entry.get("name")
                if counter is not None:
                    normalized.append(
                        {"id": entry.get("id"), "counter": str(counter)}
                    )
            elif isinstance(entry, str):
                normalized.append({"id": None, "counter": entry})
        blocks[str(block)] = normalized
    return blocks


def _normalize_actions(action: Any) -> list[str]:
    if action is None:
        return []
    if isinstance(action, str):
        return [part.strip() for part in action.split(",") if part.strip()]
    if isinstance(action, list):
        return [str(part).strip() for part in action if str(part).strip()]
    return [str(action)]


def _normalize_conditions(conditions: Any) -> dict[str, Any]:
    if not isinstance(conditions, dict):
        return {}
    result: dict[str, Any] = {}
    for key, value in conditions.items():
        if key == "kernelnames":
            result[key] = list(value) if isinstance(value, list) else value
        elif key in {"counts", "profile_from_start", "is_perkernel"}:
            result[key] = value
        else:
            result[key] = value
    return result


# ---------------------------------------------------------------------------
# Tolerant measured-counter extraction
# ---------------------------------------------------------------------------


def _declared_index(blocks: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    names: dict[str, set[str]] = {}
    ids: dict[str, dict[str, str]] = {}
    for block, entries in blocks.items():
        names[block] = set()
        ids[block] = {}
        for entry in entries:
            counter = entry["counter"]
            names[block].add(counter)
            if entry.get("id") is not None:
                ids[block][str(entry["id"])] = counter
    return {"names": names, "ids": ids}


def _collect_samples(
    document: dict[str, Any],
    blocks: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    index = _declared_index(blocks)
    samples: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    def emit(block: Optional[str], counter: str, value: Any, kernel: Optional[str], path: str) -> None:
        number = parse_number(value)
        if number is None:
            return
        marker = f"{path}|{kernel}|{block}|{counter}|{value}"
        if marker in seen_paths:
            return
        seen_paths.add(marker)
        samples.append(
            {
                "kind": "counter_sample",
                "source": NAME,
                "block": block,
                "counter": counter,
                "value": number,
                "kernel": kernel,
                "path": path,
            }
        )

    def walk(
        value: Any,
        *,
        block: Optional[str],
        kernel: Optional[str],
        path: str,
    ) -> None:
        if isinstance(value, dict):
            local_kernel = kernel
            for kernel_key in ("kernel", "kernelname", "kernel_name", "name"):
                candidate = value.get(kernel_key)
                if isinstance(candidate, str) and candidate:
                    local_kernel = candidate
                    break
            for key, child in value.items():
                key_text = str(key)
                if key_text in blocks and isinstance(child, (dict, list)):
                    walk(child, block=key_text, kernel=local_kernel, path=f"{path}.{key_text}")
                    continue
                if block is not None:
                    names = index["names"].get(block, set())
                    if key_text in names:
                        emit(block, key_text, child, local_kernel, f"{path}.{key_text}")
                        continue
                    mapped = index["ids"].get(block, {}).get(key_text)
                    if mapped is not None:
                        emit(block, mapped, child, local_kernel, f"{path}.{key_text}")
                        continue
                if isinstance(child, (dict, list)):
                    walk(child, block=block, kernel=local_kernel, path=f"{path}.{key_text}")
        elif isinstance(value, list):
            if block is not None and all(
                isinstance(item, (list, tuple)) and len(item) >= 2 for item in value
            ):
                ids = index["ids"].get(block, {})
                for item in value:
                    counter = ids.get(str(item[0]))
                    if counter is not None:
                        emit(block, counter, item[1], kernel, f"{path}[{item[0]}]")
                return
            for position, item in enumerate(value):
                walk(item, block=block, kernel=kernel, path=f"{path}[{position}]")

    sample_containers = [
        (key, document[key])
        for key in _SAMPLE_KEYS
        if key in document and key != "data"
    ]
    if "data" in document and not isinstance(document.get("data"), (str, int, float)):
        sample_containers.append(("data", document["data"]))
    for key, value in document.items():
        if key in blocks:
            sample_containers.append((key, value))
    for key, value in sample_containers:
        walk(value, block=key if key in blocks else None, kernel=None, path=key)
    return samples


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
    max_text_bytes = int(
        options.get("max_text_bytes", DEFAULT_MAX_TEXT_BYTES) or DEFAULT_MAX_TEXT_BYTES
    )
    result = ParseResult(source=NAME, root=root)
    candidates, warnings = _candidate_files(path, max_files=max_files)
    for warning in warnings:
        result.warn(warning)
    if not candidates:
        result.warn(f"no profilerScope/mcProfiler JSON found under {path}")
        result.observations.append(
            missing_observation(
                "profiler_scope.counter_samples", "count", ReasonCode.TOOL_UNAVAILABLE
            )
        )
        result.set_status(parsed_any=False, complete=False)
        return result

    contracts: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    used_files: list[Path] = []
    any_perf_list = False
    any_kernel_filter = False
    truncated_files = 0

    for candidate in candidates:
        result.add_file(candidate, "mcprofiler_json")
        used_files.append(candidate)
        text, truncated = read_text_capped(candidate, max_bytes=max_text_bytes)
        if truncated:
            truncated_files += 1
            result.warn(
                f"{display_path(candidate, root)}: truncated at {max_text_bytes} bytes; "
                "only the decoded prefix is analyzed"
            )
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError) as exc:
            result.warn(f"{display_path(candidate, root)}: {exc}")
            continue
        documents = data if isinstance(data, list) else [data]
        for document in documents:
            if not isinstance(document, dict):
                result.warn(
                    f"{display_path(candidate, root)}: non-object profiler document skipped"
                )
                continue
            blocks = _normalize_perf_list(document.get("perfList"))
            if blocks:
                any_perf_list = True
            actions = _normalize_actions(document.get("action"))
            conditions = _normalize_conditions(document.get("conditions"))
            if isinstance(conditions.get("kernelnames"), list):
                any_kernel_filter = True
            contracts.append(
                {
                    "kind": "counter_contract",
                    "source": NAME,
                    "file": display_path(candidate, root),
                    "actions": actions,
                    "conditions": conditions,
                    "perf_list": blocks,
                }
            )
            for sample in _collect_samples(document, blocks):
                sample["file"] = display_path(candidate, root)
                samples.append(sample)

    result.records.extend(contracts)
    result.records.extend(samples)
    provenance = [local_provenance(file, root) for file in used_files]
    declared_blocks: set[str] = set()
    declared_counters: set[tuple[str, str, str]] = set()
    for contract in contracts:
        for block, entries in contract["perf_list"].items():
            declared_blocks.add(block)
            for entry in entries:
                declared_counters.add(
                    (block, entry["counter"], str(entry.get("id")))
                )
    block_count = len(declared_blocks)
    counter_count = len(declared_counters)
    if truncated_files:
        result.observe(
            "profiler_scope.truncated",
            "count",
            None,
            reason=ReasonCode.INSUFFICIENT_EVIDENCE,
        )
    result.observe(
        "profiler_scope.blocks",
        "count",
        block_count if any_perf_list else None,
        reason=None if any_perf_list else ReasonCode.OPTIONAL_TABLE_MISSING,
        provenance=provenance,
    )
    result.observe(
        "profiler_scope.counter_count",
        "count",
        counter_count if any_perf_list else None,
        reason=None if any_perf_list else ReasonCode.OPTIONAL_TABLE_MISSING,
        provenance=provenance,
    )
    result.observe(
        "profiler_scope.counter_samples",
        "count",
        len(samples) if samples else None,
        reason=None if samples else ReasonCode.OPTIONAL_TABLE_MISSING,
        provenance=provenance,
    )
    kernel_filter_names = {
        str(name)
        for contract in contracts
        for name in (
            contract["conditions"].get("kernelnames")
            if isinstance(contract["conditions"].get("kernelnames"), list)
            else []
        )
    }
    if any_kernel_filter:
        result.observe(
            "profiler_scope.kernel_filter_count",
            "count",
            len(kernel_filter_names),
            provenance=provenance,
        )
    else:
        result.observe(
            "profiler_scope.kernel_filter_count",
            "count",
            None,
            reason=ReasonCode.OPTIONAL_TABLE_MISSING,
            provenance=provenance,
        )
    result.tables = {
        "contracts": contracts,
        "samples": samples,
        "declared": {
            contract["file"]: contract["perf_list"] for contract in contracts
        },
    }
    result.set_status(
        parsed_any=bool(contracts),
        complete=bool(contracts) and bool(samples) and not result.warnings,
    )
    if candidates and result.status == "unavailable":
        result.status = "partial"
    return result
