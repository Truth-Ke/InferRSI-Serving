"""Five-key Case: machine / model / workload / runtime / slo.

Observed timings live ONLY in ``Runtime.observed_profile``. Missing values are
``None`` (never 0). This module is hardware-neutral; vendor names select input
adapters only.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

#: Top-level keys of a Sim materialized hardware declaration
#: (``sim/schema/hardware.py::Hardware.to_dict`` / ``metax-sim.maca-machine/1``).
#: A producer may pass such a declaration to ``export-sim-case --machine``; the
#: shared Machine keeps the declaration under ``topology`` (the documented
#: "discovered topology" carrier) instead of flattening or rejecting it.  That
#: is what makes the Sim producer shape legal for the shared five-key Case.
_SIM_HARDWARE_DECLARATION_KEYS = frozenset({
    "schema", "protocol", "backend", "name",
    "architecture", "arch_family", "hardware_key",
    "ranks_per_node", "dies_per_package",
    "links", "assumptions", "calibration_status", "profile_provenance",
    "inter_node_bw_gbps", "intra_node_bw_gbps",
    "intra_node_bw_util", "inter_node_bw_util",
})


@dataclass(init=False)
class Machine:
    """One machine identity plus the two compatible device declarations.

    ``devices`` is the shared rank projection (``list[int]``) and
    ``topology`` carries a full Sim hardware declaration when one was supplied.
    A Sim device record (a mapping with ``rank`` and the physical fields) is
    accepted and reduced to its rank; the original records are kept under
    ``topology["devices"]`` so nothing is lost.  ``num_devices`` is accepted as
    the Sim spelling of ``device_count``.
    """

    sku: str
    xcore_arch: Optional[str] = None
    device_count: Optional[int] = None
    devices: Optional[list[int]] = None
    driver_version: Optional[str] = None
    maca_version: Optional[str] = None
    maca_inner_version: Optional[str] = None
    maca_packages: Optional[dict[str, Any]] = None
    topology: Optional[dict[str, Any]] = None

    def __init__(
        self,
        sku: str,
        xcore_arch: Optional[str] = None,
        device_count: Optional[int] = None,
        devices: Optional[list[Any]] = None,
        driver_version: Optional[str] = None,
        maca_version: Optional[str] = None,
        maca_inner_version: Optional[str] = None,
        maca_packages: Optional[dict[str, Any]] = None,
        topology: Optional[dict[str, Any]] = None,
        *,
        num_devices: Optional[int] = None,
        **declaration: Any,
    ) -> None:
        unknown = sorted(set(declaration) - _SIM_HARDWARE_DECLARATION_KEYS)
        if unknown:
            raise TypeError(
                "Machine() got unexpected hardware declaration field(s): "
                + ", ".join(unknown)
            )
        if num_devices is not None:
            if isinstance(num_devices, bool) or not isinstance(num_devices, int) \
                    or num_devices < 0:
                raise ValueError("machine.num_devices must be a non-negative integer")
            if device_count is not None and int(device_count) != num_devices:
                raise ValueError(
                    "machine.num_devices disagrees with machine.device_count "
                    f"({num_devices} != {device_count})"
                )
            device_count = num_devices

        ranks, records = _device_projection(devices)
        if device_count is None and records is not None:
            # A materialized hardware declaration lists every device; its
            # record count is the visible-device count.  A bare rank list can
            # be a selected subset, so it is not used to infer the count.
            device_count = len(ranks or ())
        merged: dict[str, Any] = dict(declaration)
        if num_devices is not None:
            merged.setdefault("num_devices", num_devices)
        if records is not None:
            merged.setdefault("devices", records)
        if topology:
            merged.update(topology)

        self.sku = sku
        self.xcore_arch = xcore_arch
        self.device_count = device_count
        self.devices = ranks
        self.driver_version = driver_version
        self.maca_version = maca_version
        self.maca_inner_version = _optional_text(
            maca_inner_version, "machine.maca_inner_version")
        self.maca_packages = _optional_str_map(
            maca_packages, "machine.maca_packages")
        self.topology = merged if (merged or topology is not None) else None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Machine":
        return cls(**dict(data))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _optional_text(value: Any, field_name: str) -> Optional[str]:
    """Unknown stack facts stay ``None``; an empty string is not a value."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string or None")
    return value or None


def _optional_str_map(value: Any, field_name: str) -> Optional[dict[str, Any]]:
    """Static package/lib facts are a non-empty string map or ``None``.

    An empty mapping is normalized to ``None`` so the environment fingerprint
    records the fact as unknown (and reports the partial projection) instead
    of hashing an empty declaration as if it were complete.
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping or None")
    result: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{field_name} keys must be non-empty strings")
        if item is not None and (not isinstance(item, str) or not item):
            raise ValueError(
                f"{field_name}.{key} must be a non-empty string or None")
        result[key] = item
    return result or None


def _device_projection(
    devices: Optional[list[Any]],
) -> tuple[Optional[list[int]], Optional[list[dict[str, Any]]]]:
    """Split ``devices`` into shared ranks and optional Sim device records.

    Integers are ranks.  Mappings are Sim device records and must carry an
    integer ``rank``; they are preserved verbatim for the Sim hardware parser.
    Mixing the two forms in one list is rejected because the resulting
    declaration would be ambiguous.
    """
    if devices is None:
        return None, None
    if not isinstance(devices, (list, tuple)):
        raise ValueError("machine.devices must be a list of ranks or device records")
    ranks: list[int] = []
    records: list[dict[str, Any]] = []
    for index, item in enumerate(devices):
        if isinstance(item, Mapping):
            rank = item.get("rank", index)
            if isinstance(rank, bool) or not isinstance(rank, int):
                raise ValueError(f"machine.devices[{index}].rank must be an integer")
            records.append(dict(item))
            ranks.append(rank)
        elif isinstance(item, int) and not isinstance(item, bool):
            ranks.append(item)
        else:
            raise ValueError(
                f"machine.devices[{index}] must be a rank integer or a device record"
            )
    if records and len(records) != len(ranks):
        raise ValueError(
            "machine.devices must be either all ranks or all device records"
        )
    if len(set(ranks)) != len(ranks):
        raise ValueError("machine.devices contains duplicate ranks")
    return ranks, (records or None)


@dataclass
class Model:
    name: str
    family: Optional[str] = None
    phase: Optional[str] = None  # prefill | decode | both
    config: dict[str, Any] = field(default_factory=dict)
    layers: Optional[int] = None
    hidden_size: Optional[int] = None
    num_heads: Optional[int] = None
    dtype: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Workload:
    batch: Optional[int] = None
    input_len: Optional[int] = None
    output_len: Optional[int] = None
    concurrency: Optional[int] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Runtime:
    torch_version: Optional[str] = None
    torch_maca_version: Optional[str] = None
    mcoplib_version: Optional[str] = None
    vllm_version: Optional[str] = None
    vllm_commit: Optional[str] = None
    sglang_version: Optional[str] = None
    sglang_commit: Optional[str] = None
    triton_version: Optional[str] = None
    custom_op_libs: Optional[dict[str, Any]] = None
    timing_protocol_id: Optional[str] = None
    kernel_provider: Optional[str] = None  # mcoplib | source | mixed | unknown
    observed_profile: Optional[dict[str, Any]] = None
    extra: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.custom_op_libs = _optional_str_map(
            self.custom_op_libs, "runtime.custom_op_libs")
        self.timing_protocol_id = _optional_text(
            self.timing_protocol_id, "runtime.timing_protocol_id")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_runtime(value: Runtime) -> Runtime:
    """Accept the plan spelling ``runtime.metadata.observed_profile``.

    The authoritative carrier stays ``runtime.observed_profile``; a plan-shaped
    document is lifted instead of rejected.  Keeping one carrier prevents two
    copies of the same measurement from diverging.
    """
    if value.observed_profile is None and isinstance(value.metadata, dict):
        metadata = dict(value.metadata)
        lifted = metadata.pop("observed_profile", None)
        if lifted is not None:
            return Runtime(
                **{
                    **{k: getattr(value, k) for k in (
                        "torch_version", "torch_maca_version", "mcoplib_version",
                        "vllm_version", "vllm_commit", "sglang_version",
                        "sglang_commit", "triton_version", "custom_op_libs",
                        "timing_protocol_id", "kernel_provider",
                        "extra")},
                    "observed_profile": lifted,
                    "metadata": metadata,
                }
            )
    return value


@dataclass
class Slo:
    ttft_ms: Optional[float] = None
    tpot_ms: Optional[float] = None
    throughput: Optional[float] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Case:
    machine: Machine
    model: Model
    workload: Workload = field(default_factory=Workload)
    runtime: Runtime = field(default_factory=Runtime)
    slo: Slo = field(default_factory=Slo)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Case":
        runtime = _normalize_runtime(Runtime(**(data.get("runtime") or {})))
        return cls(
            machine=Machine.from_dict(data["machine"]),
            model=Model(**data["model"]),
            workload=Workload(**(data.get("workload") or {})),
            runtime=runtime,
            slo=Slo(**(data.get("slo") or {})),
        )

    def validate(self) -> list[str]:
        """Return human-readable problems; empty means valid."""
        problems: list[str] = []
        if not self.machine.sku:
            problems.append("machine.sku is required")
        if self.machine.device_count is not None and (
            isinstance(self.machine.device_count, bool)
            or not isinstance(self.machine.device_count, int)
            or self.machine.device_count < 0
        ):
            problems.append("machine.device_count must be a non-negative integer")
        if not self.model.name:
            problems.append("model.name is required")
        if self.model.phase not in (None, "prefill", "decode", "both"):
            problems.append(f"model.phase invalid: {self.model.phase!r}")
        if self.runtime.kernel_provider not in (None, "mcoplib", "source", "mixed", "unknown"):
            problems.append(f"runtime.kernel_provider invalid: {self.runtime.kernel_provider!r}")
        return problems
