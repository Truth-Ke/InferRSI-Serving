"""mxbench / NVBench CSV and Markdown parser.

The ``mcoplib`` benchmark harness writes one CSV row per (op, dtype, shape)
with Cold/Batch timing, noise, element throughput, memory bandwidth and
bandwidth utilisation. The same harness can emit NVBench Markdown tables.
Both shapes are normalized to one benchmark record here.

Header-driven facts:

* ``GPU Time (sec)`` / ``CPU Time (sec)`` are seconds; NVBench Markdown uses
  ``ms`` / ``us`` suffixes. The unit is always taken from the header or the
  cell, never assumed from a device.
* ``GlobalMem BW (bytes/sec)`` is bytes per second in the CSV; Markdown cells
  carry ``GB/s`` / ``TB/s`` suffixes.
* ``BWUtil`` is a fraction in the mcoplib CSV (``0.037`` -> ``3.7%``); the
  parser promotes any value in ``[0, 1]`` and keeps larger values as percent.
"""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any, Optional

from metax_mindie.contracts import ReasonCode

from . import (
    DEFAULT_MAX_RECORDS,
    DEFAULT_MAX_TEXT_BYTES,
    SOURCE_MXBENCH,
    Detection,
    ParseResult,
    bandwidth_to_gbps,
    display_path,
    local_provenance,
    missing_observation,
    ms_to_unit,
    parse_bool,
    parse_int,
    parse_number,
    percent_value,
    read_head,
    read_text,
    read_text_capped,
    stats,
    time_to_ms,
    walk_files,
)

NAME = SOURCE_MXBENCH

_DEVICE_LINE_RE = re.compile(r"^##\s+\[(\d+)\]\s+`?([^`]+?)`?\s*$")
_HEADING_RE = re.compile(r"^(#{2,6})\s+(.*)$")
_SEPARATOR_CELL_RE = re.compile(r"^:?-{3,}:?$")


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def detect(path: Path) -> Optional[Detection]:
    path = Path(path)
    if not path.is_file():
        return None
    suffix = path.suffix.lower()
    if suffix == ".csv":
        head = read_head(path, 65536)
        first = ""
        for line in head.splitlines():
            if line.strip():
                first = line
                break
        low = first.lower()
        if "op_name" in low:
            return Detection(NAME, path, "csv", "mcoplib benchmark CSV")
        if "gpu time" in low and ("op" in low or "kernel" in low or "dtype" in low):
            return Detection(NAME, path, "csv", "NVBench/mcoplib CSV")
        if all(token in low for token in ("op", "dtype", "shape", "samples")):
            return Detection(NAME, path, "csv", "NVBench CSV without GPU Time")
        return None
    if suffix in {".md", ".markdown"}:
        text = read_text(path, limit=256 * 1024)
        for line in text.splitlines():
            low = line.lower()
            if "|" in low and "gpu time" in low and ("op" in low or "dtype" in low):
                return Detection(NAME, path, "markdown", "NVBench Markdown table")
        return None
    return None


# ---------------------------------------------------------------------------
# Header classification
# ---------------------------------------------------------------------------


def _norm_header(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


def _classify_header(name: str) -> str:
    norm = _norm_header(name)
    if norm in {"op_name", "op", "kernel", "kernel_name", "name"}:
        return "op"
    if norm in {"dtype", "datatype", "type"}:
        return "dtype"
    if norm == "shape":
        return "shape"
    if norm == "device":
        return "device"
    if norm == "device name":
        return "device_name"
    if norm in {"acc_pass", "acc pass", "accuracy pass"}:
        return "acc_pass"
    if norm in {"cos_dist", "cos dist", "cosine distance"}:
        return "cos_dist"
    if norm.startswith("cpu time"):
        return "cpu_time"
    if norm.startswith("gpu time"):
        return "gpu_time"
    if norm.startswith("batch gpu"):
        return "batch_gpu"
    if norm == "noise":
        return "noise"
    if norm.startswith("elem/s") or norm.startswith("elem/sec") or norm.startswith("elements/s"):
        return "elem_s"
    if norm.startswith("globalmem bw") or norm.startswith("global mem bw"):
        return "bw"
    if norm.startswith("bwutil") or norm.startswith("bw util") or norm.startswith("bandwidth util"):
        return "bw_util"
    if norm == "samples":
        return "samples"
    if norm in {"bits", "scenario_id", "scenario"}:
        return norm
    return "extra"


def _column_map(header: list[str]) -> dict[str, Any]:
    mapping: dict[str, Any] = {"noise": [], "extra": [], "header": list(header)}
    for index, name in enumerate(header):
        kind = _classify_header(name)
        if kind in {"noise", "extra"}:
            mapping[kind].append(index)
        else:
            mapping.setdefault(kind, index)
    # mcoplib's key column wins over the display column when both exist.
    for index, name in enumerate(header):
        if _norm_header(name) == "op_name":
            mapping["op"] = index
            break
    return mapping


def _time_unit_from_header(name: str, *, default: str) -> str:
    low = _norm_header(name)
    if "(ms)" in low or "[ms]" in low or low.endswith(" ms"):
        return "ms"
    if "(us)" in low or "(µs)" in low or "(μs)" in low:
        return "us"
    if "(ns)" in low or "[ns]" in low:
        return "ns"
    if "(s)" in low or "sec" in low:
        return "s"
    return default


def _bw_unit_from_header(name: str) -> Optional[str]:
    low = _norm_header(name)
    if "tb/s" in low:
        return "tb/s"
    if "gb/s" in low:
        return "gb/s"
    if "mb/s" in low:
        return "mb/s"
    if "kb/s" in low:
        return "kb/s"
    if "bytes/sec" in low or "bytes/s" in low:
        return "b/s"
    return None


def _cell(row: list[str], index: Optional[int]) -> Optional[str]:
    if index is None or index >= len(row):
        return None
    value = row[index].strip()
    return value or None


def _measurement_from(text: str) -> Optional[str]:
    low = text.lower()
    if "cold" in low:
        return "cold"
    if "batch" in low:
        return "batch"
    return None


def _noise_fraction(value: Any, *, percent_cell: bool) -> Optional[float]:
    number = parse_number(value)
    if number is None:
        return None
    if isinstance(value, str) and "%" in value:
        return number / 100.0
    if percent_cell:
        return number / 100.0
    return number


# ---------------------------------------------------------------------------
# Record construction
# ---------------------------------------------------------------------------


def _util_percent(value: Any, *, fmt: str) -> Optional[float]:
    """Normalize BWUtil.

    The mcoplib CSV column is a ratio by definition, so a bare number is
    multiplied by 100. Markdown cells normally carry ``%``; a bare Markdown
    cell is already percent. No range clamp is applied: an out-of-range source
    value stays visible instead of being silently rewritten.
    """
    if isinstance(value, str) and "%" in value:
        return percent_value(value)
    if fmt == "csv":
        number = parse_number(value)
        return number * 100.0 if number is not None else None
    return percent_value(value)


def _make_record(
    *,
    path: Path,
    fmt: str,
    row: list[str],
    columns: dict[str, Any],
    measurement: Optional[str],
    device: Optional[int],
    device_name: Optional[str],
    root: Optional[Path] = None,
    max_bw_util_pct: float = 1000.0,
) -> dict[str, Any]:
    def get(kind: str) -> Optional[str]:
        return _cell(row, columns.get(kind))

    header = columns.get("header") or []
    gpu_index = columns.get("gpu_time")
    cpu_index = columns.get("cpu_time")
    bw_index = columns.get("bw")
    noise_indices = list(columns.get("noise") or [])
    cpu_noise_index = noise_indices[0] if noise_indices else None
    gpu_noise_index = noise_indices[1] if len(noise_indices) > 1 else None

    gpu_assume = _time_unit_from_header(header[gpu_index], default="s") if gpu_index is not None and gpu_index < len(header) else "s"
    cpu_assume = _time_unit_from_header(header[cpu_index], default="s") if cpu_index is not None and cpu_index < len(header) else "s"
    batch_index = columns.get("batch_gpu")
    batch_assume = _time_unit_from_header(header[batch_index], default="s") if batch_index is not None and batch_index < len(header) else "s"
    bw_assume = (_bw_unit_from_header(header[bw_index]) if bw_index is not None and bw_index < len(header) else None) or "b/s"

    extra: dict[str, Any] = {}
    for index in columns.get("extra") or []:
        if index < len(header):
            value = _cell(row, index)
            if value is not None and header[index] not in extra:
                extra[header[index]] = value

    record: dict[str, Any] = {
        "kind": "benchmark",
        "source": NAME,
        "format": fmt,
        "measurement": measurement,
        "op": get("op"),
        "device": device if device is not None else parse_int(get("device")),
        "device_name": device_name or get("device_name"),
        "dtype": get("dtype"),
        "shape": get("shape"),
        "samples": parse_int(get("samples")),
        "gpu_time_ms": time_to_ms(get("gpu_time"), assume_unit=gpu_assume) if gpu_index is not None else None,
        "cpu_time_ms": time_to_ms(get("cpu_time"), assume_unit=cpu_assume) if cpu_index is not None else None,
        "batch_gpu_ms": time_to_ms(get("batch_gpu"), assume_unit=batch_assume)
        if batch_index is not None
        else None,
        "noise": _noise_fraction(_cell(row, cpu_noise_index), percent_cell=fmt == "markdown")
        if cpu_noise_index is not None
        else None,
        "gpu_noise": _noise_fraction(_cell(row, gpu_noise_index), percent_cell=fmt == "markdown")
        if gpu_noise_index is not None
        else None,
        "elements_per_s": parse_number(get("elem_s")),
        "bw_gbps": bandwidth_to_gbps(get("bw"), assume_unit=bw_assume) if bw_index is not None else None,
        "bw_util_pct": _util_percent(get("bw_util"), fmt=fmt)
        if columns.get("bw_util") is not None
        else None,
        "acc_pass": parse_bool(get("acc_pass")),
        "cos_dist": parse_number(get("cos_dist")),
        "file": display_path(path, root),
    }
    if extra:
        record["extra"] = extra
    util = record.get("bw_util_pct")
    if util is not None and (util < 0.0 or util > float(max_bw_util_pct)):
        record["bw_util_out_of_range"] = util
        record["bw_util_pct"] = None
    return record


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


def _looks_like_separator(row: list[str]) -> bool:
    first = next((cell.strip() for cell in row if cell.strip()), "")
    return bool(first) and set(first) <= {"=", "-"}


def _looks_like_header(row: list[str]) -> bool:
    if not row:
        return False
    first = _norm_header(row[0])
    if first not in {"op_name", "op", "kernel", "kernel_name"}:
        return False
    joined = " ".join(_norm_header(cell) for cell in row)
    return "gpu time" in joined or "dtype" in joined or "shape" in joined


def parse_csv_file(
    path: Path,
    *,
    root: Optional[Path] = None,
    max_records: int = DEFAULT_MAX_RECORDS,
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    max_bw_util_pct: float = 1000.0,
) -> tuple[list[dict[str, Any]], list[str], bool, dict[str, Any]]:
    """Parse one mxbench/NVBench CSV.

    Embedded separator lines and repeated headers (the reference C500 export
    contains both) rebuild the column map instead of being parsed as data.
    Returns ``(records, warnings, table_found, table_info)``.
    """
    text, text_truncated = read_text_capped(path, max_bytes=max_text_bytes)
    warnings: list[str] = []
    if text_truncated:
        warnings.append(f"{path}: CSV truncated at max_text_bytes={max_text_bytes}")
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        return [], [f"{path}: empty CSV"], False, {}
    while header and not any(cell.strip() for cell in header):
        try:
            header = next(reader)
        except StopIteration:
            return [], [f"{path}: no header row"], False, {}
    columns = _column_map(header)
    table_found = "gpu_time" in columns or "op" in columns
    if not table_found:
        return [], [f"{path}: unrecognized CSV header"], False, {"header": header}
    records: list[dict[str, Any]] = []
    measurement = _measurement_from(path.name)
    embedded_headers = 0
    embedded_separators = 0
    out_of_range = 0
    truncated_records = False
    for row in reader:
        if not row or not any(cell.strip() for cell in row):
            continue
        if _looks_like_separator(row):
            embedded_separators += 1
            continue
        if _looks_like_header(row):
            header = row
            columns = _column_map(header)
            embedded_headers += 1
            warnings.append(
                f"{path}: embedded header at row {reader.line_num}; column map rebuilt"
            )
            continue
        if len(records) >= max_records:
            truncated_records = True
            warnings.append(f"{path}: CSV row cap reached at max_records={max_records}")
            break
        record = _make_record(
            path=path,
            fmt="csv",
            row=row,
            columns=columns,
            measurement=measurement,
            device=None,
            device_name=None,
            root=root,
            max_bw_util_pct=max_bw_util_pct,
        )
        if record.get("bw_util_out_of_range") is not None:
            out_of_range += 1
        records.append(record)
    return (
        records,
        warnings,
        True,
        {
            "header": header,
            "embedded_header_count": embedded_headers,
            "embedded_separator_count": embedded_separators,
            "bw_util_out_of_range_count": out_of_range,
            "records_truncated": truncated_records,
            "text_truncated": text_truncated,
        },
    )


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _markdown_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _is_separator(line: str) -> bool:
    if "|" not in line:
        return False
    cells = _markdown_cells(line)
    return bool(cells) and all(_SEPARATOR_CELL_RE.match(cell) for cell in cells)


def parse_markdown_file(
    path: Path,
    *,
    root: Optional[Path] = None,
    max_records: int = DEFAULT_MAX_RECORDS,
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    max_bw_util_pct: float = 1000.0,
) -> tuple[list[dict[str, Any]], list[str], bool, dict[str, Any]]:
    text, text_truncated = read_text_capped(path, max_bytes=max_text_bytes)
    warnings: list[str] = []
    if text_truncated:
        warnings.append(
            f"{path}: Markdown truncated at max_text_bytes={max_text_bytes}"
        )
    records: list[dict[str, Any]] = []
    table_found = False
    device: Optional[int] = None
    device_name: Optional[str] = None
    heading = ""
    lines = text.splitlines()
    index = 0
    tables = 0
    out_of_range = 0
    truncated_records = False
    while index < len(lines):
        line = lines[index]
        heading_match = _HEADING_RE.match(line.strip())
        if heading_match:
            heading = heading_match.group(2).strip()
            device_match = _DEVICE_LINE_RE.match(line.strip())
            if device_match:
                device = int(device_match.group(1))
                device_name = device_match.group(2).strip()
            index += 1
            continue
        if "|" in line and index + 1 < len(lines) and _is_separator(lines[index + 1]):
            header = _markdown_cells(line)
            low = " ".join(cell.lower() for cell in header)
            if "gpu time" not in low:
                index += 1
                continue
            columns = _column_map(header)
            table_found = True
            tables += 1
            measurement = _measurement_from(heading)
            index += 2
            while index < len(lines):
                row_line = lines[index]
                if not row_line.strip() or "|" not in row_line:
                    break
                if _is_separator(row_line) or _HEADING_RE.match(row_line.strip()):
                    break
                row = _markdown_cells(row_line)
                if any(cell for cell in row):
                    if len(records) >= max_records:
                        truncated_records = True
                        warnings.append(
                            f"{path}: Markdown row cap reached at max_records={max_records}"
                        )
                        break
                    record = _make_record(
                        path=path,
                        fmt="markdown",
                        row=row,
                        columns=columns,
                        measurement=measurement,
                        device=device,
                        device_name=device_name,
                        root=root,
                        max_bw_util_pct=max_bw_util_pct,
                    )
                    if record.get("bw_util_out_of_range") is not None:
                        out_of_range += 1
                    records.append(record)
                index += 1
            if truncated_records:
                break
            continue
        index += 1
    if not table_found:
        warnings.append(f"{path}: no GPU-time Markdown table found")
    return (
        records,
        warnings,
        table_found,
        {
            "tables": tables,
            "bw_util_out_of_range_count": out_of_range,
            "records_truncated": truncated_records,
            "text_truncated": text_truncated,
        },
    )


# ---------------------------------------------------------------------------
# Source entry point
# ---------------------------------------------------------------------------


def _candidate_files(path: Path, *, max_files: int) -> tuple[list[tuple[Path, str]], list[str]]:
    warnings: list[str] = []
    if path.is_file():
        files = [path]
    else:
        files, warnings = walk_files(path, max_files=max_files)
    candidates: list[tuple[Path, str]] = []
    for candidate in files:
        detection = detect(candidate)
        if detection is not None:
            candidates.append((candidate, detection.format))
    return candidates, warnings


def _build_observations(
    result: ParseResult,
    *,
    unit: str,
    records: list[dict[str, Any]],
    table_found: bool,
    files: list[Path],
    root: Optional[Path],
) -> None:
    provenance = [local_provenance(path, root) for path in files]
    if not records:
        reason = ReasonCode.EMPTY_WINDOW if table_found else ReasonCode.OPTIONAL_TABLE_MISSING
        result.observe("mxbench.record_count", "count", None, reason=reason, provenance=provenance)
        result.observe("mxbench.gpu_time_total", unit, None, reason=reason, provenance=provenance)
        if not table_found:
            result.observe("mxbench.table", "count", None, reason=reason, provenance=provenance)
        return

    gpu_values = [row.get("gpu_time_ms") for row in records]
    gpu_stats = stats(gpu_values)
    result.observe(
        "mxbench.record_count",
        "count",
        len(records),
        provenance=provenance,
    )
    result.observe(
        "mxbench.gpu_time_total",
        unit,
        ms_to_unit(gpu_stats["sum"], unit) if gpu_stats else None,
        reason=None if gpu_stats else ReasonCode.OPTIONAL_TABLE_MISSING,
        qualified=gpu_stats is not None and gpu_stats["count"] == len(records),
        provenance=provenance,
    )
    result.observe(
        "mxbench.gpu_time_mean",
        unit,
        ms_to_unit(gpu_stats["mean"], unit) if gpu_stats else None,
        reason=None if gpu_stats else ReasonCode.OPTIONAL_TABLE_MISSING,
        qualified=gpu_stats is not None and gpu_stats["count"] == len(records),
        provenance=provenance,
    )
    result.observe(
        "mxbench.gpu_time_median",
        unit,
        ms_to_unit(gpu_stats["median"], unit) if gpu_stats else None,
        reason=None if gpu_stats else ReasonCode.OPTIONAL_TABLE_MISSING,
        qualified=gpu_stats is not None and gpu_stats["count"] == len(records),
        provenance=provenance,
    )
    bw_stats = stats(row.get("bw_gbps") for row in records)
    result.observe(
        "mxbench.bw_gbps_mean",
        "GB/s",
        bw_stats["mean"] if bw_stats else None,
        reason=None if bw_stats else ReasonCode.OPTIONAL_TABLE_MISSING,
        qualified=bw_stats is not None and bw_stats["count"] == len(records),
        provenance=provenance,
    )
    util_stats = stats(row.get("bw_util_pct") for row in records)
    result.observe(
        "mxbench.bw_util_pct_mean",
        "percent",
        util_stats["mean"] if util_stats else None,
        reason=None if util_stats else ReasonCode.OPTIONAL_TABLE_MISSING,
        qualified=util_stats is not None and util_stats["count"] == len(records),
        provenance=provenance,
    )
    result.observe(
        "mxbench.bw_util_pct_median",
        "percent",
        util_stats["median"] if util_stats else None,
        reason=None if util_stats else ReasonCode.OPTIONAL_TABLE_MISSING,
        qualified=util_stats is not None and util_stats["count"] == len(records),
        provenance=provenance,
    )
    acc_values = [row.get("acc_pass") for row in records]
    present_acc = [value for value in acc_values if value is not None]
    if present_acc:
        result.observe(
            "mxbench.acc_pass_rate_pct",
            "percent",
            100.0 * sum(1 for value in present_acc if value) / len(present_acc),
            qualified=len(present_acc) == len(records),
            provenance=provenance,
        )
    else:
        result.observe(
            "mxbench.acc_pass_rate_pct",
            "percent",
            None,
            reason=ReasonCode.OPTIONAL_TABLE_MISSING,
            provenance=provenance,
        )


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
    max_records = int(options.get("max_records", DEFAULT_MAX_RECORDS) or DEFAULT_MAX_RECORDS)
    max_text_bytes = int(
        options.get("max_text_bytes", DEFAULT_MAX_TEXT_BYTES) or DEFAULT_MAX_TEXT_BYTES
    )
    max_bw_util_pct = float(options.get("max_bw_util_pct", 1000.0))
    result = ParseResult(source=NAME, root=root)
    candidates, warnings = _candidate_files(path, max_files=max_files)
    for warning in warnings:
        result.warn(warning)
    if not candidates:
        result.warn(f"no mxbench/NVBench CSV or Markdown found under {path}")
        result.observations.append(
            missing_observation("mxbench.available", "count", ReasonCode.TOOL_UNAVAILABLE)
        )
        result.set_status(parsed_any=False, complete=False)
        return result
    records: list[dict[str, Any]] = []
    table_found = False
    used_files: list[Path] = []
    embedded_header_count = 0
    embedded_separator_count = 0
    out_of_range_count = 0
    truncated = False
    for candidate, fmt in candidates:
        result.add_file(candidate, fmt)
        used_files.append(candidate)
        if fmt == "csv":
            file_records, file_warnings, found, info = parse_csv_file(
                candidate,
                root=root,
                max_records=max_records,
                max_text_bytes=max_text_bytes,
                max_bw_util_pct=max_bw_util_pct,
            )
        else:
            file_records, file_warnings, found, info = parse_markdown_file(
                candidate,
                root=root,
                max_records=max_records,
                max_text_bytes=max_text_bytes,
                max_bw_util_pct=max_bw_util_pct,
            )
        records.extend(file_records)
        table_found = table_found or found
        embedded_header_count += int(info.get("embedded_header_count") or 0)
        embedded_separator_count += int(info.get("embedded_separator_count") or 0)
        out_of_range_count += int(info.get("bw_util_out_of_range_count") or 0)
        truncated = truncated or bool(info.get("records_truncated")) or bool(
            info.get("text_truncated")
        )
        for warning in file_warnings:
            result.warn(warning)
    result.records.extend(records)
    _build_observations(
        result,
        unit=unit,
        records=records,
        table_found=table_found,
        files=used_files,
        root=root,
    )
    result.tables = {
        "row_count": len(records),
        "table_found": table_found,
        "embedded_header_count": embedded_header_count,
        "embedded_separator_count": embedded_separator_count,
        "bw_util_out_of_range_count": out_of_range_count,
        "truncated": truncated,
        "files": [display_path(file, root) for file in used_files],
    }
    provenance = [local_provenance(file, root) for file in used_files]
    result.observe(
        "mxbench.embedded_header_count",
        "count",
        embedded_header_count,
        provenance=provenance,
    )
    result.observe(
        "mxbench.bw_util_out_of_range_count",
        "count",
        out_of_range_count if any(record.get("bw_util_pct") is not None for record in records) or out_of_range_count else None,
        reason=None
        if (out_of_range_count or any(record.get("bw_util_pct") is not None for record in records))
        else ReasonCode.OPTIONAL_TABLE_MISSING,
        qualified=out_of_range_count == 0,
        provenance=provenance,
    )
    if truncated:
        result.observe(
            "mxbench.truncated",
            "count",
            None,
            reason=ReasonCode.INSUFFICIENT_EVIDENCE,
            provenance=provenance,
        )
    result.set_status(
        parsed_any=bool(records) or table_found,
        complete=bool(records)
        and table_found
        and not truncated
        and any(record.get("gpu_time_ms") is not None for record in records),
    )
    if candidates and result.status == "unavailable":
        result.status = "partial"
    return result
