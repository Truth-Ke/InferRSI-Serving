"""Profiler data-source parsers.

Every parser module in this package exposes a uniform surface:

``NAME``
    Stable source id (also used as the CLI ``--source`` alias).
``detect(path) -> Detection | None``
    Cheap, read-only probe of a single file. Directories are handled by the
    inventory walker, which probes each file in the tree.
``parse(path, *, root=None, unit="ms", **options) -> ParseResult``
    Parse a file or a directory tree and return structured records plus
    :class:`~metax_mindie.contracts.Observation` values.

Design rules (see AGENTS.md and plan section 11.4):

* measured / ideal / predicted stay distinct; this package only emits
  ``measured`` observations,
* a missing value is ``None`` plus a :class:`ReasonCode`, never ``0``,
* no chip names, SDK paths, ports, thresholds or hardware constants are
  hardcoded; every tuning knob is a keyword argument or CLI option,
* parsers are read-only and never touch devices.

The helpers below are shared by the source modules. They are defined before
the parser imports at the bottom of this module so parser modules can import
them back from the package without a circular-import problem.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from metax_mindie.contracts import EvidenceKind, Observation, Provenance, ReasonCode

# ---------------------------------------------------------------------------
# Source registry
# ---------------------------------------------------------------------------

SOURCE_MXBENCH = "mxbench"
SOURCE_MCOPLIB_DUMP = "mcoplib_param_dump"
SOURCE_GPU_BENCHMARK = "gpu_benchmark"
SOURCE_PROFILER_SCOPE = "profiler_scope"
SOURCE_TORCH_TRACE = "torch_trace"
SOURCE_MSPROBE = "msprobe"

SOURCE_NAMES: tuple[str, ...] = (
    SOURCE_MXBENCH,
    SOURCE_MCOPLIB_DUMP,
    SOURCE_GPU_BENCHMARK,
    SOURCE_PROFILER_SCOPE,
    SOURCE_TORCH_TRACE,
    SOURCE_MSPROBE,
)

# ``--source`` accepts both coarse format families and exact source ids.
SOURCE_ALIASES: dict[str, tuple[str, ...]] = {
    "auto": SOURCE_NAMES,
    "all": SOURCE_NAMES,
    "csv": (SOURCE_MXBENCH,),
    "markdown": (SOURCE_MXBENCH,),
    "md": (SOURCE_MXBENCH,),
    "trace": (SOURCE_TORCH_TRACE,),
    "torch": (SOURCE_TORCH_TRACE,),
    "chrome_trace": (SOURCE_TORCH_TRACE,),
    "json": (
        SOURCE_MCOPLIB_DUMP,
        SOURCE_GPU_BENCHMARK,
        SOURCE_PROFILER_SCOPE,
        SOURCE_MSPROBE,
    ),
    SOURCE_MXBENCH: (SOURCE_MXBENCH,),
    SOURCE_MCOPLIB_DUMP: (SOURCE_MCOPLIB_DUMP,),
    "mcoplib": (SOURCE_MCOPLIB_DUMP,),
    "param_dump": (SOURCE_MCOPLIB_DUMP,),
    SOURCE_GPU_BENCHMARK: (SOURCE_GPU_BENCHMARK,),
    "gpubenchmark": (SOURCE_GPU_BENCHMARK,),
    SOURCE_PROFILER_SCOPE: (SOURCE_PROFILER_SCOPE,),
    "profilerscope": (SOURCE_PROFILER_SCOPE,),
    "mcprofiler": (SOURCE_PROFILER_SCOPE,),
    SOURCE_TORCH_TRACE: (SOURCE_TORCH_TRACE,),
    SOURCE_MSPROBE: (SOURCE_MSPROBE,),
    "mindstudio_probe": (SOURCE_MSPROBE,),
}

DURATION_UNITS: tuple[str, ...] = ("ms", "us", "s")


def expand_source_filter(source: str) -> tuple[str, ...]:
    """Expand a CLI ``--source`` value into concrete source ids.

    Unknown names raise :class:`ValueError`; silently ignoring a filter would
    produce an empty report that looks like "no data" instead of a typo.
    """
    key = str(source or "auto").strip().lower()
    if key in SOURCE_ALIASES:
        return SOURCE_ALIASES[key]
    raise ValueError(
        f"unknown source filter {source!r}; expected one of "
        f"{sorted(SOURCE_ALIASES)} or a source id from {list(SOURCE_NAMES)}"
    )


def normalize_unit(unit: str) -> str:
    value = str(unit or "ms").strip().lower()
    if value not in DURATION_UNITS:
        raise ValueError(f"unsupported duration unit {unit!r}; use one of {DURATION_UNITS}")
    return value


def ms_to_unit(value_ms: Optional[float], unit: str) -> Optional[float]:
    """Convert canonical milliseconds to the requested display unit."""
    if value_ms is None:
        return None
    unit = normalize_unit(unit)
    factor = {"ms": 1.0, "us": 1000.0, "s": 0.001}[unit]
    return float(value_ms) * factor


# ---------------------------------------------------------------------------
# Detection / parse result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Detection:
    """A single artifact discovered by a source ``detect`` probe."""

    source: str
    path: Path
    format: str
    detail: str = ""


@dataclass
class ParseResult:
    """Normalized result of parsing one source (possibly many files)."""

    source: str
    root: Optional[Path] = None
    files: list[Path] = field(default_factory=list)
    formats: dict[str, str] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)
    observations: list[Observation] = field(default_factory=list)
    tables: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    status: str = "ok"

    # -- bookkeeping -----------------------------------------------------
    def add_file(self, path: Path, fmt: Optional[str] = None) -> None:
        path = Path(path)
        if path not in self.files:
            self.files.append(path)
        if fmt:
            self.formats[str(path)] = fmt

    def add_record(self, record: dict[str, Any]) -> dict[str, Any]:
        self.records.append(record)
        return record

    def warn(self, message: str) -> None:
        self.warnings.append(str(message))

    def observe(
        self,
        name: str,
        unit: str,
        value: Optional[float],
        *,
        reason: Optional[ReasonCode] = None,
        qualified: bool = False,
        provenance: Optional[Sequence[Provenance]] = None,
        kind: EvidenceKind = EvidenceKind.MEASURED,
    ) -> Observation:
        obs = make_observation(
            name,
            unit,
            value,
            reason=reason,
            qualified=qualified,
            provenance=provenance,
            kind=kind,
        )
        self.observations.append(obs)
        return obs

    def set_status(self, *, parsed_any: bool, complete: bool) -> None:
        if not parsed_any:
            self.status = "unavailable"
        elif complete and not self.warnings:
            self.status = "ok"
        else:
            self.status = "partial"

    def to_dict(self) -> dict[str, Any]:
        file_rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for path in self.files:
            display = display_path(path, self.root)
            if display in seen:
                continue
            seen.add(display)
            file_rows.append(
                {
                    "path": display,
                    "format": self.formats.get(str(path)),
                    "size_bytes": file_size(path),
                    "sha256": sha256_file(path),
                }
            )
        return {
            "source": self.source,
            "root": display_path(self.root, self.root) if self.root else None,
            "status": self.status,
            "files": file_rows,
            "records": self.records,
            "observations": [obs.to_dict() for obs in self.observations],
            "tables": self.tables,
            "warnings": self.warnings,
        }


# ---------------------------------------------------------------------------
# Observation helpers
# ---------------------------------------------------------------------------


def make_observation(
    name: str,
    unit: str,
    value: Optional[float],
    *,
    reason: Optional[ReasonCode] = None,
    qualified: bool = False,
    provenance: Optional[Sequence[Provenance]] = None,
    kind: EvidenceKind = EvidenceKind.MEASURED,
) -> Observation:
    """Build an Observation, defaulting missing values to an explicit reason."""
    if value is None and reason is None:
        reason = ReasonCode.OPTIONAL_TABLE_MISSING
    return Observation(
        name=name,
        kind=kind,
        unit=unit,
        value=None if value is None else float(value),
        reason=reason if value is None else None,
        qualified=bool(qualified),
        provenance=list(provenance or ()),
    )


def missing_observation(
    name: str,
    unit: str,
    reason: ReasonCode = ReasonCode.OPTIONAL_TABLE_MISSING,
    *,
    qualified: bool = False,
    provenance: Optional[Sequence[Provenance]] = None,
) -> Observation:
    return make_observation(
        name,
        unit,
        None,
        reason=reason,
        qualified=qualified,
        provenance=provenance,
    )


def unavailable_result(source: str, root: Optional[Path], detail: str = "") -> ParseResult:
    result = ParseResult(source=source, root=Path(root) if root else None, status="unavailable")
    if detail:
        result.warn(detail)
    result.observations.append(
        missing_observation(f"{source}.available", "count", ReasonCode.TOOL_UNAVAILABLE)
    )
    return result


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------

_PRUNE_DIRS = {".git", "__pycache__", "node_modules"}

# Bounded-read defaults (soft guides, overridable at every parser boundary).
DEFAULT_MAX_TEXT_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_RECORDS = 200_000
DEFAULT_MAX_TRACE_EVENTS = 1_000_000


def file_size(path: Path) -> Optional[int]:
    try:
        return int(Path(path).stat().st_size)
    except OSError:
        return None


_SHA256_CACHE: dict[tuple[str, int, int], Optional[str]] = {}


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> Optional[str]:
    """Stream a file digest; cached by resolved path, size and mtime.

    Provenance digests are read-only evidence. Hashing is streamed so a large
    trace is never loaded into memory, and a cached digest is reused across the
    many provenance objects a report creates for one file.
    """
    path = Path(path)
    try:
        stat = path.stat()
    except OSError:
        return None
    try:
        key = (str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns))
    except OSError:
        key = (str(path), int(stat.st_size), int(stat.st_mtime_ns))
    if key in _SHA256_CACHE:
        return _SHA256_CACHE[key]
    digest = hashlib.sha256()
    try:
        # Hash the artifact as stored. A ``.gz`` trace is hashed over its
        # compressed bytes so the digest matches ``sha256sum`` and a fixture
        # manifest; decompressed content is the parser's concern, not identity.
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(chunk_size), b""):
                digest.update(chunk)
    except OSError:
        _SHA256_CACHE[key] = None
        return None
    value = digest.hexdigest()
    _SHA256_CACHE[key] = value
    return value


def load_sha256_manifest(path: Path) -> tuple[dict[str, str], list[str]]:
    """Read a ``sha256sum``-style fixture manifest.

    Returns ``({relative_path: digest}, warnings)``. Blank/comment lines are
    ignored; malformed lines are reported, never guessed.
    """
    path = Path(path)
    entries: dict[str, str] = {}
    warnings: list[str] = []
    if not path.is_file():
        return entries, [f"{path}: manifest not found"]
    try:
        text = read_text(path)
    except OSError as exc:
        return entries, [f"{path}: manifest could not be read: {exc}"]
    for line_number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            warnings.append(f"{path}:{line_number}: malformed sha256 line")
            continue
        relative = parts[1].strip().lstrip("*").lstrip("./")
        entries[relative] = parts[0].lower()
    return entries, warnings


def display_path(path: Optional[Path], root: Optional[Path]) -> str:
    """Render *path* relative to *root* for stable report output."""
    if path is None:
        return ""
    path = Path(path)
    if root is None:
        return path.name
    base = Path(root)
    if not base.is_dir():
        base = base.parent
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except (ValueError, OSError):
        try:
            return os.path.relpath(str(path), str(base))
        except ValueError:
            return path.name


def local_provenance(
    path: Path, root: Optional[Path] = None, *, source_sha256: Optional[str] = None
) -> Provenance:
    digest = source_sha256
    if digest is None:
        digest = sha256_file(path)
    return Provenance(
        repository="local-input",
        revision="local",
        relative_path=display_path(path, root),
        source_sha256=digest,
    )


def walk_files(
    root: Path,
    *,
    max_files: int = 20000,
    predicate: Optional[Any] = None,
) -> tuple[list[Path], list[str]]:
    """Walk *root* without following links, pruning VCS / bytecode dirs.

    Returns ``(files, warnings)``. The file cap is a safety valve for
    accidental scans of a full source tree; it is configurable and only
    truncates the scan, never inventing results.
    """
    root = Path(root)
    warnings: list[str] = []
    if root.is_file():
        files = [root]
        if predicate is not None:
            files = [p for p in files if predicate(p)]
        return files, warnings
    if not root.is_dir():
        return [], [f"path does not exist: {root}"]
    files: list[Path] = []

    def _on_walk_error(exc: OSError) -> None:
        warnings.append(f"scan error under {root}: {exc}")

    for dirpath, dirnames, filenames in os.walk(root, onerror=_on_walk_error):
        dirnames[:] = sorted(d for d in dirnames if d not in _PRUNE_DIRS)
        for name in sorted(filenames):
            if len(files) >= max_files:
                warnings.append(
                    f"scan truncated at max_files={max_files} under {root}"
                )
                return files, warnings
            path = Path(dirpath) / name
            if predicate is None or predicate(path):
                files.append(path)
    return files, warnings


def read_head(path: Path, limit: int = 65536) -> str:
    """Read a small prefix of a plain or gzip file for format detection."""
    path = Path(path)
    try:
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as handle:
                raw = handle.read(limit)
        else:
            with open(path, "rb") as handle:
                raw = handle.read(limit)
    except (OSError, EOFError):
        return ""
    return raw.decode("utf-8-sig", errors="replace")


def parse_json_documents(text: str) -> tuple[list[Any], list[str]]:
    """Decode one or more concatenated JSON values.

    ``mcoplib`` parameter dumps append one JSON object per call without a
    separator, so ``json.load`` cannot read them. Malformed trailing content is
    reported and the successfully decoded prefix is kept.
    """
    decoder = json.JSONDecoder()
    documents: list[Any] = []
    errors: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        while index < length and text[index].isspace():
            index += 1
        if index >= length:
            break
        try:
            value, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError as exc:
            errors.append(f"JSON decode error at offset {index}: {exc.msg}")
            break
        documents.append(value)
        index = end
    return documents, errors


def read_text(path: Path, *, limit: Optional[int] = None) -> str:
    """Read text up to ``limit`` characters.

    IO errors propagate: an unreadable artifact is a data error, not an empty
    measurement.  Format detection uses :func:`read_head`, which is allowed to
    treat an unreadable prefix as "not detected".
    """
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8-sig", errors="replace") as handle:
            return handle.read() if limit is None else handle.read(limit)
    with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
        return handle.read() if limit is None else handle.read(limit)


def read_text_capped(
    path: Path, *, max_bytes: int = DEFAULT_MAX_TEXT_BYTES
) -> tuple[str, bool]:
    """Read a text/JSON artifact up to ``max_bytes``.

    Returns ``(text, truncated)``. The size check uses the stored size for
    plain files; gzip is read through its decompression stream so the cap is
    on decompressed bytes. Truncation is explicit, never silent.
    """
    path = Path(path)
    size = file_size(path)
    if size is not None and path.suffix != ".gz" and size > max_bytes:
        return read_text(path, limit=max_bytes), True
    text = read_text(path, limit=max_bytes + 1)
    if len(text.encode("utf-8", errors="ignore")) > max_bytes:
        return text[:max_bytes], True
    return text, False


# ---------------------------------------------------------------------------
# Scalar parsing helpers
# ---------------------------------------------------------------------------

_NUMBER = r"[-+]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][-+]?\d+)?"
_QUANTITY_RE = re.compile(rf"^\s*({_NUMBER})\s*([A-Za-z%µμ/]+)?\s*$")

_TIME_MS = {
    "s": 1000.0,
    "sec": 1000.0,
    "secs": 1000.0,
    "second": 1000.0,
    "seconds": 1000.0,
    "ms": 1.0,
    "msec": 1.0,
    "msecs": 1.0,
    "millisecond": 1.0,
    "milliseconds": 1.0,
    "us": 0.001,
    "usec": 0.001,
    "usecs": 0.001,
    "microsecond": 0.001,
    "microseconds": 0.001,
    "ns": 1e-6,
    "nsec": 1e-6,
    "nanosecond": 1e-6,
    "nanoseconds": 1e-6,
}

_BANDWIDTH_GBPS = {
    "b/s": 1e-9,
    "byte/s": 1e-9,
    "bytes/s": 1e-9,
    "kb/s": 1e-6,
    "kib/s": 1.024e-6,
    "mb/s": 1e-3,
    "mib/s": 1.048576e-3,
    "gb/s": 1.0,
    "gib/s": 1.073741824,
    "tb/s": 1e3,
    "tib/s": 1.099511627776e3,
}

def parse_quantity(value: Any) -> tuple[Optional[float], Optional[str]]:
    """Parse ``"2.5 TB/s"`` / ``3.7`` / ``"0.25 ms"`` into ``(number, unit)``.

    Returns ``(None, None)`` when the cell is not a finite number; callers
    decide whether that means an optional field is missing.
    """
    if value is None or isinstance(value, bool):
        return None, None
    if isinstance(value, (int, float)):
        number = float(value)
        return (number, None) if math.isfinite(number) else (None, None)
    text = str(value).strip()
    if not text:
        return None, None
    match = _QUANTITY_RE.match(text)
    if match is None and "," in text:
        # Markdown/CSV cells sometimes use thousands separators.
        match = _QUANTITY_RE.match(text.replace(",", ""))
    if not match:
        return None, None
    number = float(match.group(1))
    if not math.isfinite(number):
        return None, None
    unit = match.group(2)
    return number, (unit.strip() if unit else None)


def parse_number(value: Any) -> Optional[float]:
    number, _unit = parse_quantity(value)
    return number


def parse_int(value: Any) -> Optional[int]:
    number = parse_number(value)
    return int(number) if number is not None else None


def _normalize_unit_token(unit: Optional[str]) -> Optional[str]:
    if not unit:
        return None
    return unit.strip().lower().replace("μ", "u").replace("µ", "u").replace(" ", "")


def time_to_ms(value: Any, *, assume_unit: str = "s") -> Optional[float]:
    """Convert a duration cell to milliseconds.

    ``assume_unit`` is used only when the cell carries no unit suffix; it comes
    from the table header, not from a hardware assumption.
    """
    number, unit = parse_quantity(value)
    if number is None:
        return None
    token = _normalize_unit_token(unit) or _normalize_unit_token(assume_unit)
    factor = _TIME_MS.get(token or "")
    return number * factor if factor is not None else None


def bandwidth_to_gbps(value: Any, *, assume_unit: Optional[str] = None) -> Optional[float]:
    number, unit = parse_quantity(value)
    if number is None:
        return None
    token = _normalize_unit_token(unit) or _normalize_unit_token(assume_unit)
    factor = _BANDWIDTH_GBPS.get(token or "")
    return number * factor if factor is not None else None


def percent_value(value: Any, *, fraction_if_le_one: bool = False) -> Optional[float]:
    """Convert a percent-ish cell to percent units (``0.5`` -> ``50``)."""
    number, unit = parse_quantity(value)
    if number is None:
        return None
    token = _normalize_unit_token(unit)
    if token == "%":
        return number
    if fraction_if_le_one and 0.0 <= number <= 1.0:
        return number * 100.0
    return number


def parse_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "pass", "passed", "ok"}:
        return True
    if text in {"0", "false", "no", "n", "fail", "failed"}:
        return False
    return None


def stats(values: Iterable[Optional[float]]) -> Optional[dict[str, float]]:
    """Summary stats over the values that are actually present."""
    present = sorted(float(v) for v in values if v is not None)
    if not present:
        return None
    middle = len(present) // 2
    if len(present) % 2:
        median = present[middle]
    else:
        median = (present[middle - 1] + present[middle]) / 2.0
    return {
        "count": len(present),
        "sum": sum(present),
        "min": present[0],
        "max": present[-1],
        "mean": sum(present) / len(present),
        "median": median,
    }


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Detection aggregation
# ---------------------------------------------------------------------------


def detect_all(
    root: Path,
    *,
    max_files: int = 20000,
) -> tuple[list[Detection], list[str]]:
    """Probe *root* (file or tree) with every registered source parser."""
    root = Path(root)
    if not root.exists():
        return [], [f"path does not exist: {root}"]
    files, warnings = walk_files(root, max_files=max_files)
    detections: list[Detection] = []
    for path in files:
        for parser in PARSERS:
            try:
                detection = parser.detect(path)
            except Exception as exc:  # detection must never abort the inventory
                warnings.append(f"{parser.NAME}: detection failed for {path}: {exc}")
                continue
            if detection is not None:
                detections.append(detection)
    return detections, warnings


def group_detections(detections: Sequence[Detection]) -> dict[str, list[Detection]]:
    grouped: dict[str, list[Detection]] = {name: [] for name in SOURCE_NAMES}
    for detection in detections:
        grouped.setdefault(detection.source, []).append(detection)
    for rows in grouped.values():
        rows.sort(key=lambda d: str(d.path))
    return grouped


# Parser modules are imported last: they import the helpers above from the
# partially-initialized package namespace, which is safe once definitions
# precede these imports.
from . import gpu_benchmark, mcoplib_dump, msprobe, mxbench, profiler_scope, torch_trace  # noqa: E402

PARSERS = (mxbench, mcoplib_dump, gpu_benchmark, profiler_scope, torch_trace, msprobe)
PARSER_BY_NAME = {parser.NAME: parser for parser in PARSERS}

__all__ = [
    "SOURCE_NAMES",
    "SOURCE_MXBENCH",
    "SOURCE_MCOPLIB_DUMP",
    "SOURCE_GPU_BENCHMARK",
    "SOURCE_PROFILER_SCOPE",
    "SOURCE_TORCH_TRACE",
    "SOURCE_MSPROBE",
    "SOURCE_ALIASES",
    "DURATION_UNITS",
    "Detection",
    "ParseResult",
    "PARSERS",
    "PARSER_BY_NAME",
    "expand_source_filter",
    "normalize_unit",
    "ms_to_unit",
    "make_observation",
    "missing_observation",
    "unavailable_result",
    "display_path",
    "local_provenance",
    "sha256_file",
    "load_sha256_manifest",
    "walk_files",
    "read_head",
    "parse_json_documents",
    "read_text",
    "read_text_capped",
    "DEFAULT_MAX_TEXT_BYTES",
    "DEFAULT_MAX_RECORDS",
    "DEFAULT_MAX_TRACE_EVENTS",
    "parse_quantity",
    "parse_number",
    "parse_int",
    "time_to_ms",
    "bandwidth_to_gbps",
    "percent_value",
    "parse_bool",
    "stats",
    "canonical_json",
    "detect_all",
    "group_detections",
    "file_size",
]
