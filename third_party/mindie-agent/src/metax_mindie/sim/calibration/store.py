"""Measured-operator calibration store for MACA SKUs.

[Role] Parse the bundled per-op benchmark statistics into provenance-bearing
  measurement rows and expose exact lookups without cross-SKU fallback.
[Invariants] A source file belongs to one SKU declared by the profile; a
  device-name mismatch is an error, never a silent import.  ``heldout`` rows
  are partitioned deterministically and are never returned by a train lookup.
  Missing sources and missing rows are ``None`` plus a reason, never 0.
[Timeouts & Locks] Bounded CSV reads with a per-instance cache; no locks.
[Side-Effect Policy] Read-only; no external writes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import csv
import hashlib
from pathlib import Path
import re
import statistics
from typing import Any, Iterable, Mapping

from metax_mindie.contracts import CACHE_PARTITIONS, Provenance, ReasonCode

from ..schema.common import ModelingError

TRAIN_PARTITIONS = frozenset({"train", "shared"})

#: Measurement columns that are outcomes/targets, not logical case identity.
#: A deterministic validation split must not be keyed on the value it predicts.
MEASUREMENT_TARGET_FIELDS = frozenset({
    "gpu_time_s", "cpu_time_s", "global_mem_bw_bps", "bw_util",
    "elem_per_s", "samples",
})


@dataclass(frozen=True)
class Measurement:
    """One measured operator row (or the median of identical rows)."""

    op_name: str
    device_name: str
    dtype: str
    shape: str
    gpu_time_s: float
    cpu_time_s: float | None = None
    samples: int | None = None
    global_mem_bw_bps: float | None = None
    bw_util: float | None = None
    elem_per_s: float | None = None
    row: int = 0
    rows: int = 1
    source: Provenance | None = None
    partition: str = "train"

    def provenance(self) -> Provenance | None:
        return self.source

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_name": self.op_name,
            "device_name": self.device_name,
            "dtype": self.dtype,
            "shape": self.shape,
            "gpu_time_s": self.gpu_time_s,
            "cpu_time_s": self.cpu_time_s,
            "samples": self.samples,
            "global_mem_bw_bps": self.global_mem_bw_bps,
            "bw_util": self.bw_util,
            "elem_per_s": self.elem_per_s,
            "row": self.row,
            "rows": self.rows,
            "partition": self.partition,
            "source": self.source.to_dict() if self.source else None,
        }


def _float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        result = float(text)
    except ValueError:
        return None
    return result


def _int(value: Any) -> int | None:
    number = _float(value)
    return None if number is None else int(number)


def normalize_dtype(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    if "->" in text:
        text = text.split("->", 1)[0].strip()
    text = text.removeprefix("torch.")
    aliases = {
        "float16": "fp16", "half": "fp16",
        "bfloat16": "bf16",
        "float32": "fp32", "float": "fp32",
        "float8_e4m3fn": "fp8", "float8_e5m2": "fp8",
        "int32": "int32", "int64": "int64", "int8": "int8",
        "uint8": "uint8",
    }
    return aliases.get(text, text)


def normalize_shape(value: Any) -> str:
    text = str(value or "").strip()
    return re.sub(r"\s+", " ", text)


def normalize_device(value: Any) -> str:
    text = re.sub(r"[^a-z0-9]", "", str(value or "").lower())
    return text.removeprefix("metax")


def repo_root(start: Path | None = None) -> Path:
    """Locate the repository root from this file without a hard-coded path."""
    current = (start or Path(__file__)).resolve()
    for parent in (current, *current.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    return current.parents[3] if len(current.parents) > 3 else current.parent


#: Package-relative root for measured calibration data that ships with Sim.
#: A profile may declare ``source_root: "bundled:<subdir>"`` so the default
#: calibration path works without an external checkout.
BUNDLED_ROOT = Path(__file__).resolve().parents[1] / "data"


class CalibrationStore:
    """One immutable view of a profile document's measured sources.

    Measured-source path contract: ``measured_ops.path`` is relative to the
    source tree declared by ``measured_ops.source_root`` (a repo-root-relative
    path, or ``bundled:<subdir>`` for data shipped inside the Sim package).
    ``source_root=`` overrides that declared tree root for every SKU.  A
    repo-root-relative full path is therefore never joined to a tree root; use
    ``source_root`` + a tree-relative ``path``.
    """

    def __init__(self, document: Mapping[str, Any], *,
                 source_root: str | Path | None = None) -> None:
        if not isinstance(document, Mapping):
            raise ModelingError("calibration_document_invalid")
        self.document = document
        self.profiles = document.get("skus") or {}
        self.policy = document.get("calibration_policy") or {}
        self.repo_root = repo_root()
        self.source_root_override = (
            Path(source_root).expanduser().resolve() if source_root else None)
        self.source_root = self.source_root_override or self.repo_root
        self._records: dict[str, tuple[Measurement, ...]] = {}
        self._errors: dict[str, str | None] = {}

    # -- profile/source access -------------------------------------------
    def profile(self, sku: str) -> Mapping[str, Any] | None:
        return self.profiles.get(sku)

    def source_config(self, sku: str) -> Mapping[str, Any] | None:
        profile = self.profile(sku)
        if not profile:
            return None
        source = ((profile.get("calibration") or {}).get("measured_ops"))
        return source if isinstance(source, Mapping) else None

    def source_base(self, sku: str) -> Path:
        """Tree root for this SKU's measured source (override wins)."""
        if self.source_root_override is not None:
            return self.source_root_override
        source = self.source_config(sku) or {}
        declared = source.get("source_root")
        if declared:
            text = str(declared)
            if text.startswith("bundled:"):
                return BUNDLED_ROOT / text.split(":", 1)[1]
            root = Path(text).expanduser()
            return root if root.is_absolute() else self.repo_root / root
        return self.repo_root

    def source_path(self, sku: str) -> Path | None:
        source = self.source_config(sku)
        source_path = source.get("path") or source.get("relative_path")
        if not source_path:
            return None
        path = Path(str(source_path)).expanduser()
        return path if path.is_absolute() else self.source_base(sku) / path

    def unavailable_reason(self, sku: str) -> tuple[ReasonCode, str] | None:
        profile = self.profile(sku)
        if profile is None:
            return ReasonCode.UNSUPPORTED_SKU, f"sku_not_registered:{sku}"
        source = self.source_config(sku)
        if not source or not (source.get("path") or source.get("relative_path")):
            return ReasonCode.OPTIONAL_TABLE_MISSING, (
                f"no measured_ops source declared for {sku}")
        path = self.source_path(sku)
        if path is None or not path.is_file():
            return ReasonCode.TOOL_UNAVAILABLE, (
                f"measured source missing: {path} "
                f"(source_root={self.source_base(sku)})")
        return None

    def source_sha256(self, sku: str) -> str | None:
        path = self.source_path(sku)
        if path is None or not path.is_file():
            return None
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    # -- parsing ---------------------------------------------------------
    def records(self, sku: str, *, refresh: bool = False) -> tuple[Measurement, ...]:
        if not refresh and sku in self._records:
            return self._records[sku]
        unavailable = self.unavailable_reason(sku)
        if unavailable is not None:
            self._records[sku] = ()
            self._errors[sku] = unavailable[1]
            return ()
        path = self.source_path(sku)
        source_config = self.source_config(sku) or {}
        digest = self.source_sha256(sku)
        declared_digest = source_config.get("source_sha256")
        if declared_digest and digest and declared_digest != digest:
            raise ModelingError(
                f"calibration_source_digest_mismatch:{sku}:"
                f"declared={declared_digest}:actual={digest}")
        provenance = Provenance(
            repository=str(source_config.get("repository") or "unknown"),
            revision=str(source_config.get("revision") or "unknown"),
            relative_path=str(source_config.get("relative_path") or source_config.get("path") or path.name),
            source_sha256=digest,
        )
        profile = self.profile(sku) or {}
        aliases = profile.get("aliases") or [profile.get("display_name") or sku]
        allowed_devices = {normalize_device(alias) for alias in aliases}
        allowed_devices.add(normalize_device(profile.get("display_name") or sku))
        rows: list[Measurement] = []
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            for row_number, raw in enumerate(reader, start=2):
                op_name = str(raw.get("op_name") or "").strip()
                device = str(raw.get("Device Name") or "").strip()
                if not op_name or op_name in {"=======", "Device Name"}:
                    continue
                if not device or device == "Device Name":
                    continue
                if allowed_devices and normalize_device(device) not in allowed_devices:
                    raise ModelingError(
                        f"calibration_source_device_mismatch:{sku}:{device}:"
                        f"{source_config.get('path')}")
                gpu_time = _float(raw.get("GPU Time (sec)"))
                if gpu_time is None or gpu_time <= 0:
                    continue
                rows.append(Measurement(
                    op_name=op_name,
                    device_name=device,
                    dtype=normalize_dtype(raw.get("dtype")),
                    shape=normalize_shape(raw.get("Shape")),
                    gpu_time_s=gpu_time,
                    cpu_time_s=_float(raw.get("CPU Time (sec)")),
                    samples=_int(raw.get("Samples")),
                    global_mem_bw_bps=_float(raw.get("GlobalMem BW (bytes/sec)")),
                    bw_util=_float(raw.get("BWUtil")),
                    elem_per_s=_float(raw.get("Elem/s (elem/sec)")),
                    row=row_number,
                    source=provenance,
                ))
        self._records[sku] = tuple(rows)
        self._errors[sku] = None if rows else "calibration_source_empty"
        return self._records[sku]

    def error(self, sku: str) -> str | None:
        return self._errors.get(sku)

    # -- partitions ------------------------------------------------------
    def partition(self, measurement: Measurement) -> str:
        holdout = self.policy.get("holdout")
        if not isinstance(holdout, Mapping) or "ratio" not in holdout:
            raise ModelingError("calibration_policy_missing:holdout.ratio")
        ratio = float(holdout["ratio"])
        if ratio <= 0:
            return "train"
        if "identity_fields" not in holdout or "seed" not in holdout:
            raise ModelingError(
                "calibration_policy_missing:holdout.identity_fields/seed")
        fields = tuple(str(field) for field in holdout["identity_fields"])
        targets = sorted(set(fields) & MEASUREMENT_TARGET_FIELDS)
        if targets:
            raise ModelingError(
                "calibration_holdout_identity_uses_target:"
                + ",".join(targets))
        seed = str(holdout["seed"])
        identity = "|".join(str(getattr(measurement, field, "")) for field in fields)
        digest = hashlib.sha256(f"{seed}|{identity}".encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % 1000
        return "heldout" if bucket < round(ratio * 1000) else "train"

    def train_records(self, sku: str) -> tuple[Measurement, ...]:
        return tuple(item for item in self.records(sku)
                     if self.partition(item) in TRAIN_PARTITIONS)

    def heldout_records(self, sku: str) -> tuple[Measurement, ...]:
        return tuple(item for item in self.records(sku)
                     if self.partition(item) == "heldout")

    def partition_counts(self, sku: str) -> dict[str, int]:
        counts = dict.fromkeys(CACHE_PARTITIONS, 0)
        for item in self.records(sku):
            counts[self.partition(item)] += 1
        return counts

    # -- lookup ----------------------------------------------------------
    def lookup(self, sku: str, op_name: str, *,
               shape: str | None = None, dtype: str | None = None,
               partition: str = "train") -> Measurement | None:
        """Exact measured lookup restricted to the requested partition.

        ``shape=None`` returns only an unambiguous match.  Identical rows are
        aggregated by median GPU time, so a lookup is still a measurement of
        this SKU (provenance retained, ``row`` of the first matching row).
        """
        if partition not in {"train", "heldout", "any", "shared"}:
            raise ModelingError(f"calibration_partition_invalid:{partition}")
        if partition in {"train", "shared"}:
            allowed = TRAIN_PARTITIONS
        elif partition == "heldout":
            allowed = frozenset({"heldout"})
        else:
            allowed = frozenset(CACHE_PARTITIONS)
        wanted_shape = normalize_shape(shape) if shape is not None else None
        wanted_dtype = normalize_dtype(dtype) if dtype else None
        matches = []
        for item in self.records(sku):
            if item.op_name != op_name:
                continue
            if wanted_shape is not None and item.shape != wanted_shape:
                continue
            # A typed request matches only a typed row of the same dtype.  An
            # unlabelled CSV row is not evidence for any particular dtype.
            if wanted_dtype is not None and item.dtype != wanted_dtype:
                continue
            if self.partition(item) not in allowed:
                continue
            matches.append(item)
        if not matches:
            return None
        if wanted_shape is None:
            shapes = {item.shape for item in matches}
            if len(shapes) != 1:
                return None
        first = matches[0]
        return Measurement(
            op_name=first.op_name,
            device_name=first.device_name,
            dtype=first.dtype,
            shape=first.shape,
            gpu_time_s=statistics.median(item.gpu_time_s for item in matches),
            cpu_time_s=statistics.median(
                item.cpu_time_s for item in matches
                if item.cpu_time_s is not None) if any(
                    item.cpu_time_s is not None for item in matches) else None,
            samples=sum(item.samples or 0 for item in matches) or None,
            global_mem_bw_bps=statistics.median(
                item.global_mem_bw_bps for item in matches
                if item.global_mem_bw_bps is not None) if any(
                    item.global_mem_bw_bps is not None for item in matches) else None,
            bw_util=statistics.median(
                item.bw_util for item in matches
                if item.bw_util is not None) if any(
                    item.bw_util is not None for item in matches) else None,
            elem_per_s=statistics.median(
                item.elem_per_s for item in matches
                if item.elem_per_s is not None) if any(
                    item.elem_per_s is not None for item in matches) else None,
            row=first.row,
            rows=len(matches),
            source=first.source,
            partition=self.partition(first),
        )

    def op_counts(self, sku: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.records(sku):
            counts[item.op_name] = counts.get(item.op_name, 0) + 1
        return counts

    def family_counts(self, sku: str) -> dict[str, int]:
        groups = ((self.document.get("catalog") or {}).get("groups") or {})
        op_group = {op: name for name, entry in groups.items()
                    for op in (entry.get("ops") or ())}
        counts: dict[str, int] = {}
        for item in self.records(sku):
            group = op_group.get(item.op_name)
            if group:
                counts[group] = counts.get(group, 0) + 1
        return counts


def percentile(values: Iterable[float], pct: float) -> float | None:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (float(pct) / 100.0)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    fraction = rank - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction
