"""gpuBenchmark run/compile JSON + ``bench_cases.yaml`` parser.

``tools/run_bench_cases.py`` writes two JSON shapes:

compile::

    {"date_time": ..., "module": "fft", "duration": 1234.5,
     "exit_code": 0, "output": "...", "error": ""}

run::

    {"gpu_name": "MetaX ...",
     "result": [{"date_time": ..., "module": "fft", "cmd": "./fft 3 100",
                 "duration": 42.0, "exit_code": 0, "output": "...",
                 "error": "", "metric_unit": "GB/s", "metric_value": 123.4}]}

The regex/unit contract for each case lives in ``tools/bench_cases.yaml``.
PyYAML is a hard project dependency and is used unconditionally; there is no
second hand-written YAML parser. Regex patterns are validated; an invalid
pattern is reported, never silently guessed.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from metax_mindie.contracts import ReasonCode

from . import (
    DEFAULT_MAX_TEXT_BYTES,
    SOURCE_GPU_BENCHMARK,
    Detection,
    ParseResult,
    bandwidth_to_gbps,
    display_path,
    local_provenance,
    missing_observation,
    parse_int,
    parse_number,
    read_head,
    read_text_capped,
    time_to_ms,
    walk_files,
)

NAME = SOURCE_GPU_BENCHMARK

_CASE_TYPES = {"max", "min", "mean", "median", "any"}


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def detect(path: Path) -> Optional[Detection]:
    path = Path(path)
    if not path.is_file():
        return None
    name = path.name.lower()
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"} and "bench_case" in name:
        return Detection(NAME, path, "cases_yaml", "gpuBenchmark case contract")
    if suffix != ".json":
        return None
    head = read_head(path, 16384)
    if "bench_result" in name:
        fmt = "compile_json" if "compile" in name else "run_json"
        return Detection(NAME, path, fmt, "gpuBenchmark result JSON")
    if '"metric_value"' in head:
        return Detection(NAME, path, "run_json", "gpuBenchmark run result")
    if '"gpu_name"' in head and '"result"' in head:
        return Detection(NAME, path, "run_json", "gpuBenchmark aggregate run result")
    if '"exit_code"' in head and '"module"' in head and '"duration"' in head:
        return Detection(NAME, path, "compile_json", "gpuBenchmark compile result")
    return None


def _normalize_case(item: Any) -> Optional[dict[str, Any]]:
    if not isinstance(item, dict):
        return None
    name = item.get("name")
    if not name:
        return None
    build = item.get("build") if isinstance(item.get("build"), dict) else {}
    execution = item.get("execution") if isinstance(item.get("execution"), dict) else {}
    expected = item.get("expected_output") if isinstance(item.get("expected_output"), dict) else {}
    return {
        "name": str(name),
        "description": item.get("description"),
        "directory": build.get("directory"),
        "command": build.get("command"),
        "target": execution.get("target_name"),
        "parameters": execution.get("parameters"),
        "reg_pattern": expected.get("reg_pattern"),
        "unit": expected.get("unit"),
        "metric_type": expected.get("metric_type"),
        "base": expected.get("base"),
    }


def load_bench_cases(
    path: Path, *, max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES
) -> tuple[Optional[dict[str, dict[str, Any]]], list[str]]:
    """Load ``bench_cases.yaml`` into ``{case_name: contract}``.

    Returns ``(None, errors)`` when the file cannot be parsed. A case with an
    invalid regex is kept in the map but reported by :func:`_validate_cases`.
    """
    path = Path(path)
    text, truncated = read_text_capped(path, max_bytes=max_text_bytes)
    if truncated:
        return None, [
            f"{path}: truncated at {max_text_bytes} bytes; benchmark cases were not parsed"
        ]
    if not text.strip():
        return None, [f"{path}: empty bench-case file"]
    data: Any
    errors: list[str] = []
    import yaml  # hard dependency; no fallback parser

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return None, [f"{path}: {exc}"]
    if isinstance(data, dict) and isinstance(data.get("cases"), list):
        data = data["cases"]
    elif isinstance(data, dict):
        data = [
            {"name": key, **value} if isinstance(value, dict) else {"name": key}
            for key, value in data.items()
        ]
    if not isinstance(data, list):
        return None, [f"{path}: expected a list of bench cases"]
    cases: dict[str, dict[str, Any]] = {}
    for item in data:
        normalized = _normalize_case(item)
        if normalized is None:
            errors.append(f"{path}: bench case without a name skipped")
            continue
        cases[normalized["name"]] = normalized
    return cases, errors


def _validate_cases(cases: dict[str, dict[str, Any]]) -> list[str]:
    warnings: list[str] = []
    for name, case in cases.items():
        pattern = case.get("reg_pattern")
        if not pattern:
            warnings.append(f"case {name}: missing reg_pattern")
            continue
        try:
            re.compile(str(pattern))
        except re.error as exc:
            warnings.append(f"case {name}: invalid reg_pattern: {exc}")
        metric_type = case.get("metric_type")
        if metric_type is not None and str(metric_type).lower() not in _CASE_TYPES:
            warnings.append(f"case {name}: unknown metric_type {metric_type!r}")
    return warnings


# ---------------------------------------------------------------------------
# Record normalization
# ---------------------------------------------------------------------------


def _metric_kind(unit: Optional[str]) -> Optional[str]:
    if not unit:
        return None
    low = unit.lower()
    if any(token in low for token in ("b/s", "byte", "bytes")):
        return "bandwidth"
    if any(token in low for token in ("flop", "tops")):
        return "compute"
    if low in {"s", "sec", "secs", "second", "seconds", "ms", "msec", "us", "ns"}:
        return "duration"
    return "other"


def _extract_metric_from_output(output: Any, pattern: Any) -> Optional[float]:
    """Apply the bench-case regex to stdout, mirroring the upstream runner.

    The upstream runner sums every regex match (multiple occurrences are treated as
    multiple sub-metrics). A malformed or non-matching pattern yields ``None``;
    it is never coerced to zero.
    """
    if not isinstance(output, str) or not pattern:
        return None
    try:
        matches = re.findall(str(pattern), output)
    except re.error:
        return None
    if not matches:
        return None
    numbers: list[float] = []
    for match in matches:
        if isinstance(match, tuple):
            candidate = next((part for part in match if part is not None and part != ""), None)
        else:
            candidate = match
        number = parse_number(candidate)
        if number is not None:
            numbers.append(number)
    return sum(numbers) if numbers else None


def _normalize_result_item(
    item: Any,
    *,
    gpu_name: Optional[str],
    case: Optional[dict[str, Any]],
    path: Path,
    root: Optional[Path],
) -> Optional[dict[str, Any]]:
    if not isinstance(item, dict):
        return None
    module = item.get("module")
    if module is None and case is not None:
        module = case.get("name")
    metric_unit = item.get("metric_unit")
    if metric_unit is None and case is not None:
        metric_unit = case.get("unit")
    metric_value = parse_number(item.get("metric_value"))
    metric_source = "result_json" if metric_value is not None else None
    if metric_value is None and case is not None:
        metric_value = _extract_metric_from_output(
            item.get("output"), case.get("reg_pattern")
        )
        if metric_value is not None:
            metric_source = "output_regex"
            if metric_unit is None:
                metric_unit = case.get("unit")
    exit_code = parse_int(item.get("exit_code"))
    output = item.get("output")
    failed_output = isinstance(output, str) and "FAIL" in output
    record: dict[str, Any] = {
        "kind": "run",
        "source": NAME,
        "module": None if module is None else str(module),
        "gpu_name": gpu_name,
        "cmd": item.get("cmd"),
        "date_time": item.get("date_time"),
        "duration_ms": parse_number(item.get("duration")),
        "exit_code": exit_code,
        "metric_value": metric_value,
        "metric_unit": None if metric_unit is None else str(metric_unit),
        "metric_kind": _metric_kind(None if metric_unit is None else str(metric_unit)),
        "metric_source": metric_source,
        "output": output,
        "error": item.get("error"),
        "case": case,
        "file": display_path(path, root),
    }
    if record["metric_kind"] == "bandwidth" and metric_value is not None:
        record["bandwidth_gbps"] = bandwidth_to_gbps(
            metric_value, assume_unit=str(metric_unit)
        )
    if record["metric_kind"] == "duration" and metric_value is not None:
        record["metric_duration_ms"] = time_to_ms(
            metric_value, assume_unit=str(metric_unit)
        )
    if exit_code is None:
        record["succeeded"] = None
    else:
        record["succeeded"] = exit_code == 0 and metric_value is not None and not failed_output
    return record


def _normalize_compile_item(
    item: Any, *, path: Path, root: Optional[Path]
) -> Optional[dict[str, Any]]:
    if not isinstance(item, dict):
        return None
    module = item.get("module")
    if module is None:
        return None
    exit_code = parse_int(item.get("exit_code"))
    return {
        "kind": "compile",
        "source": NAME,
        "module": str(module),
        "date_time": item.get("date_time"),
        "duration_ms": parse_number(item.get("duration")),
        "exit_code": exit_code,
        "succeeded": None if exit_code is None else exit_code == 0,
        "output": item.get("output"),
        "error": item.get("error"),
        "file": display_path(path, root),
    }


# ---------------------------------------------------------------------------
# Source entry point
# ---------------------------------------------------------------------------


def _candidate_files(path: Path, *, max_files: int) -> tuple[list[tuple[Path, str]], list[str]]:
    if path.is_file():
        files = [path]
        warnings: list[str] = []
    else:
        files, warnings = walk_files(path, max_files=max_files)
    candidates: list[tuple[Path, str]] = []
    for candidate in files:
        detection = detect(candidate)
        if detection is not None:
            candidates.append((candidate, detection.format))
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
    truncated_files = 0
    result = ParseResult(source=NAME, root=root)
    candidates, warnings = _candidate_files(path, max_files=max_files)
    for warning in warnings:
        result.warn(warning)
    if not candidates:
        result.warn(f"no gpuBenchmark result JSON or bench_cases.yaml found under {path}")
        result.observations.append(
            missing_observation(
                "gpu_benchmark.available", "count", ReasonCode.TOOL_UNAVAILABLE
            )
        )
        result.set_status(parsed_any=False, complete=False)
        return result

    cases: dict[str, dict[str, Any]] = {}
    yaml_seen = False
    yaml_valid = False
    runs: list[dict[str, Any]] = []
    compiles: list[dict[str, Any]] = []
    used_files: list[Path] = []

    # Contracts first: run JSONs may only carry ``metric_value`` and rely on
    # the YAML for their unit/pattern.
    ordered = sorted(candidates, key=lambda item: (item[1] != "cases_yaml", str(item[0])))
    for candidate, fmt in ordered:
        result.add_file(candidate, fmt)
        used_files.append(candidate)
        if fmt == "cases_yaml":
            yaml_seen = True
            loaded, errors = load_bench_cases(
                candidate, max_text_bytes=max_text_bytes
            )
            if any("truncated at" in error for error in errors):
                truncated_files += 1
            for error in errors:
                result.warn(error)
            if loaded is not None:
                cases.update(loaded)
                yaml_valid = True
                for warning in _validate_cases(loaded):
                    result.warn(warning)
            continue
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
        if fmt == "compile_json":
            compiles.append(_normalize_compile_item(data, path=candidate, root=root))
            continue
        gpu_name = data.get("gpu_name") if isinstance(data, dict) else None
        items = data.get("result") if isinstance(data, dict) else None
        if not isinstance(items, list):
            items = data if isinstance(data, list) else [data]
        for item in items:
            module = item.get("module") if isinstance(item, dict) else None
            case = cases.get(str(module)) if module is not None else None
            normalized = _normalize_result_item(
                item, gpu_name=gpu_name, case=case, path=candidate, root=root
            )
            if normalized is not None:
                runs.append(normalized)

    runs = [row for row in runs if row is not None]
    compiles = [row for row in compiles if row is not None]
    result.records.extend(runs)
    result.records.extend(compiles)

    provenance = [local_provenance(file, root) for file in used_files]
    run_count = len(runs)
    compile_count = len(compiles)
    result.observe(
        "gpu_benchmark.run_count",
        "count",
        run_count if run_count else None,
        reason=None if run_count else ReasonCode.OPTIONAL_TABLE_MISSING,
        qualified=not (yaml_seen and not yaml_valid),
        provenance=provenance,
    )
    result.observe(
        "gpu_benchmark.compile_count",
        "count",
        compile_count if compile_count else None,
        reason=None if compile_count else ReasonCode.OPTIONAL_TABLE_MISSING,
        provenance=provenance,
    )
    if runs:
        result.observe(
            "gpu_benchmark.failed_run_count",
            "count",
            sum(1 for row in runs if row.get("succeeded") is False),
            provenance=provenance,
        )
    else:
        result.observe(
            "gpu_benchmark.failed_run_count",
            "count",
            None,
            reason=ReasonCode.OPTIONAL_TABLE_MISSING,
            provenance=provenance,
        )
    if compiles:
        result.observe(
            "gpu_benchmark.failed_compile_count",
            "count",
            sum(1 for row in compiles if row.get("succeeded") is False),
            provenance=provenance,
        )
    else:
        result.observe(
            "gpu_benchmark.failed_compile_count",
            "count",
            None,
            reason=ReasonCode.OPTIONAL_TABLE_MISSING,
            provenance=provenance,
        )
    if yaml_valid:
        result.observe(
            "gpu_benchmark.case_count",
            "count",
            len(cases),
            provenance=provenance,
        )
        valid_patterns = 0
        for case in cases.values():
            pattern = case.get("reg_pattern")
            if not pattern:
                continue
            try:
                re.compile(str(pattern))
                valid_patterns += 1
            except re.error:
                pass
        result.observe(
            "gpu_benchmark.valid_case_regex_count",
            "count",
            valid_patterns,
            provenance=provenance,
        )
    else:
        result.observe(
            "gpu_benchmark.case_count",
            "count",
            None,
            reason=ReasonCode.OPTIONAL_TABLE_MISSING,
            provenance=provenance,
        )

    # Latest successful metric per module, stable across repeated runs.
    latest: dict[str, tuple[tuple[str, int], dict[str, Any]]] = {}
    for index, row in enumerate(runs):
        module = row.get("module")
        if module is None:
            continue
        key = (str(row.get("date_time") or ""), index)
        if module not in latest or key >= latest[module][0]:
            latest[module] = (key, row)
    for module, (_key, row) in sorted(latest.items()):
        metric_unit = row.get("metric_unit") or "unitless"
        result.observe(
            f"gpu_benchmark.metric.{module}",
            str(metric_unit),
            row.get("metric_value"),
            reason=None if row.get("metric_value") is not None else ReasonCode.OPTIONAL_TABLE_MISSING,
            qualified=row.get("succeeded") is True,
            provenance=provenance,
        )

    if truncated_files:
        result.observe(
            "gpu_benchmark.truncated",
            "count",
            None,
            reason=ReasonCode.INSUFFICIENT_EVIDENCE,
            provenance=provenance,
        )
    result.tables = {
        "cases": cases,
        "run_count": run_count,
        "compile_count": compile_count,
        "yaml_seen": yaml_seen,
        "yaml_valid": yaml_valid,
    }
    parsed_any = run_count > 0 or compile_count > 0 or yaml_valid
    complete = run_count > 0 and not result.warnings and all(
        row.get("metric_value") is not None for row in runs
    )
    result.set_status(parsed_any=parsed_any, complete=complete)
    if candidates and result.status == "unavailable":
        result.status = "partial"
    return result
