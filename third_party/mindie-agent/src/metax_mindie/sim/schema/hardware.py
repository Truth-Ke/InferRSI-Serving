"""Device-independent resource descriptions.

[Role] Describe compute rates, memory, buffers, submission and physical links.
[Invariants] Vendor names are labels. The declared resource graph, rates and
  storage capacities determine execution. Precision peaks are never inferred
  from a vendor or a model name. A link's effective capacity is
  ``peak_capacity * bw_utilization``. A backend name selects an input
  materializer only; it never branches inside a resource calculation.
[Timeouts & Locks] Pure metadata parsing; no driver calls or device contexts.
[Side-Effect Policy] Immutable input records; no I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

from .common import ModelingError, _positive_float, _unknown

ZERO = 0
ONE = 1

#: Physical resource roles carry their canonical work unit.  Vendor adapters
#: may add roles; an unknown unit is never silently renamed.
NATIVE_WORK_UNITS = {
    **dict.fromkeys(
        ("hbm", "l2", "link", "host_memory", "read", "write"), "bytes"),
    "cube": "flops", "vector": "ops", "host": "ms",
}

_QUANTITY_SCOPES = {
    "memory": "per_device",
    "buffers": "per_owner",
    "compute_peaks": "device_total",
    "rates": "device_total",
    "resource_units": "owners_per_device",
    "buffer_units": "owners_per_device",
}


@dataclass(frozen=True)
class Device:
    rank: int
    memory_bytes: int
    compute_peaks: tuple[tuple[str, float], ...]
    rates: tuple[tuple[str, float], ...]
    buffers: tuple[tuple[str, int], ...] = ()
    compute_units: int = 1
    launch_us: float | None = None
    node: int = 0
    package: int = 0
    resource_units: tuple[tuple[str, int], ...] = ()
    buffer_units: tuple[tuple[str, int], ...] = ()
    work_units: tuple[tuple[str, str], ...] = ()
    service_modes: tuple[tuple[str, tuple[str, float]], ...] = ()
    sku: str = ""
    arch_family: str = ""

    @property
    def resource_signature(self):
        """Hashable physical identity without rank/node/package labels."""
        return (self.sku, self.arch_family, self.memory_bytes,
                self.compute_peaks, self.rates, self.buffers,
                self.compute_units, self.resource_units, self.buffer_units,
                self.work_units, self.launch_us)

    @property
    def hbm_bytes(self):
        return self.memory_bytes

    def peak(self, dtype: str) -> float:
        """Declared native compute peak for one precision."""
        peaks = dict(self.compute_peaks)
        aliases = {
            "bfloat16": "bf16", "float16": "fp16", "float32": "fp32",
            "fp8_e4m3": "fp8", "fp8_e5m2": "fp8",
        }
        name = aliases.get(str(dtype).lower(), str(dtype).lower())
        if name not in peaks:
            raise ModelingError(f"compute_precision_rate_required:{dtype}")
        return peaks[name]

    def units(self, resource: str) -> int:
        return dict(self.resource_units).get(resource, self.compute_units)

    def pool_units(self, pool: str) -> int:
        return dict(self.buffer_units).get(pool, self.compute_units)

    def owner_count(self, resource: str) -> int:
        return self.units(resource)

    def total_rate(self, resource: str) -> float:
        try:
            return dict(self.rates)[resource]
        except KeyError as exc:
            raise ModelingError(f"resource_rate_undeclared:{resource}") from exc

    def owner_rate(self, resource: str) -> float:
        count = self.owner_count(resource)
        if count < 1:
            raise ModelingError(f"resource_owner_count_nonpositive:{resource}")
        return self.total_rate(resource) / count

    def pool_capacity(self, pool: str) -> int:
        try:
            return dict(self.buffers)[pool]
        except KeyError as exc:
            raise ModelingError(f"buffer_pool_undeclared:{pool}") from exc

    def total_buffer_bytes(self, pool: str) -> int:
        return self.pool_capacity(pool) * self.pool_units(pool)

    @staticmethod
    def quantity_scope(quantity: str) -> str:
        try:
            return _QUANTITY_SCOPES[quantity]
        except KeyError as exc:
            raise ModelingError(
                f"device_quantity_scope_unknown:{quantity}") from exc

    def to_dict(self) -> dict:
        return {
            "rank": self.rank, "memory_bytes": self.memory_bytes,
            "compute_peaks": dict(self.compute_peaks),
            "rates": dict(self.rates), "buffers": dict(self.buffers),
            "compute_units": self.compute_units, "launch_us": self.launch_us,
            "node": self.node, "package": self.package,
            "resource_units": dict(self.resource_units),
            "buffer_units": dict(self.buffer_units),
            **({"service_modes": {
                name: {"resource": role, "rate": rate}
                for name, (role, rate) in self.service_modes}
               } if self.service_modes else {}),
            **({"work_units": dict(self.work_units)} if self.work_units else {}),
            **({"sku": self.sku} if self.sku else {}),
            **({"arch_family": self.arch_family} if self.arch_family else {}),
        }

    @classmethod
    def from_mapping(cls, value: Mapping, *, index: int = 0) -> "Device":
        raw = value
        if not isinstance(raw, Mapping):
            raise ModelingError("device_mapping_required")
        allowed = {
            "rank", "memory_bytes", "hbm_bytes", "compute_peaks", "rates",
            "buffers", "compute_units", "launch_us", "node", "package",
            "resource_units", "buffer_units", "work_units", "service_modes",
            "sku", "arch_family", "device",
        }
        _unknown(raw, allowed, "device")
        nested = raw.get("device")
        if nested is not None:
            if not isinstance(nested, Mapping):
                raise ModelingError("device_nested_mapping_required")
            merged = dict(nested)
            merged.update({key: item for key, item in raw.items()
                           if key != "device"})
            raw = merged
        memory = raw.get("memory_bytes", raw.get("hbm_bytes"))
        if isinstance(memory, bool) or not isinstance(memory, int) or memory <= 0:
            raise ModelingError("device_memory_bytes_required")
        peaks = {str(key): _positive_float(item, f"device_peak_invalid:{key}")
                 for key, item in (raw.get("compute_peaks") or {}).items()}
        rates = {str(key): _positive_float(item, f"device_rate_invalid:{key}")
                 for key, item in (raw.get("rates") or {}).items()}
        if not peaks or not rates:
            raise ModelingError("device_requires_compute_peaks_and_rates")
        compute_units = raw.get("compute_units", 1)
        if isinstance(compute_units, bool) or not isinstance(compute_units, int) \
                or compute_units < 1:
            raise ModelingError("device_compute_units_invalid")
        buffers = {}
        for key, item in (raw.get("buffers") or {}).items():
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ModelingError(f"device_buffer_invalid:{key}")
            buffers[str(key)] = int(item)
        resource_units = {}
        for key, item in (raw.get("resource_units") or {}).items():
            if isinstance(item, bool) or not isinstance(item, int) or item < 1:
                raise ModelingError(f"device_resource_units_invalid:{key}")
            resource_units[str(key)] = int(item)
        buffer_units = {}
        for key, item in (raw.get("buffer_units") or {}).items():
            if isinstance(item, bool) or not isinstance(item, int) or item < 1:
                raise ModelingError(f"device_buffer_units_invalid:{key}")
            buffer_units[str(key)] = int(item)
        work_units = {}
        for key, item in (raw.get("work_units") or {}).items():
            unit = str(item)
            if key in NATIVE_WORK_UNITS and NATIVE_WORK_UNITS[key] != unit:
                raise ModelingError(f"native_work_unit_conflict:{key}")
            work_units[str(key)] = unit
        for role, unit in NATIVE_WORK_UNITS.items():
            work_units.setdefault(role, unit)
        modes = {}
        for name, mode in (raw.get("service_modes") or {}).items():
            if isinstance(mode, str):
                # Compact form: service name -> resource role, using that
                # resource's declared total rate.
                role = mode
                rate = rates.get(role)
            elif isinstance(mode, Mapping):
                role = str(mode.get("resource", ""))
                rate = mode.get("rate", rates.get(role))
            else:
                raise ModelingError(f"device_service_mode_invalid:{name}")
            if role not in rates:
                raise ModelingError(f"device_service_mode_resource:{name}")
            modes[str(name)] = (role, _positive_float(
                rate, f"device_service_mode_rate:{name}"))
        launch_us = raw.get("launch_us")
        if launch_us is not None:
            if isinstance(launch_us, bool) or not isinstance(
                    launch_us, (int, float)) \
                    or not math.isfinite(float(launch_us)) \
                    or float(launch_us) < 0:
                raise ModelingError("device_launch_us_invalid")
            launch_us = float(launch_us)
        return cls(
            rank=int(raw.get("rank", index)),
            memory_bytes=int(memory),
            compute_peaks=tuple(sorted(peaks.items())),
            rates=tuple(sorted(rates.items())),
            buffers=tuple(sorted(buffers.items())),
            compute_units=int(compute_units),
            launch_us=launch_us,
            node=int(raw.get("node", 0)),
            package=int(raw.get("package", 0)),
            resource_units=tuple(sorted(resource_units.items())),
            buffer_units=tuple(sorted(buffer_units.items())),
            work_units=tuple(sorted(work_units.items())),
            service_modes=tuple(sorted(modes.items())),
            sku=str(raw.get("sku", "")),
            arch_family=str(raw.get("arch_family", "")),
        )


@dataclass(frozen=True)
class Link:
    name: str
    capacity_bytes_per_ms: float
    members: tuple[int, ...]
    #: ``None`` means the latency was not declared/calibrated.  It is never
    #: materialized as zero, which would claim an observed zero-latency link.
    latency_us: float | None = None
    latency_reason: str | None = None
    channel: str = "fabric"
    semantics: str = "shared"
    transaction_bytes: int | None = None
    alignment_bytes: int = 1
    protocol_overhead_bytes: int = 0
    switch_hops: int = 0
    switch_hop_latency_us: float = 0
    switch_capacity_bytes_per_ms: float | None = None
    bw_utilization: float = 1.0
    peak_capacity_bytes_per_ms: float | None = None
    endpoint_rates: tuple[tuple[int, float], ...] = ()

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ModelingError("link_name_required")
        if not math.isfinite(self.capacity_bytes_per_ms) \
                or self.capacity_bytes_per_ms <= 0:
            raise ModelingError(f"link_rate_invalid:{self.name}")
        if not self.members:
            raise ModelingError(f"link_members_required:{self.name}")
        if self.latency_us is not None:
            if isinstance(self.latency_us, bool) or not isinstance(
                    self.latency_us, (int, float)) \
                    or not math.isfinite(float(self.latency_us)) \
                    or float(self.latency_us) < 0:
                raise ModelingError(f"link_latency_us_invalid:{self.name}")
        if self.latency_reason is not None and (
                not isinstance(self.latency_reason, str)
                or not self.latency_reason.strip()):
            raise ModelingError(f"link_latency_reason_invalid:{self.name}")
        for field_name, minimum in (("transaction_bytes", 1),
                                    ("alignment_bytes", 1),
                                    ("protocol_overhead_bytes", 0)):
            value = getattr(self, field_name)
            if field_name == "transaction_bytes" and value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ModelingError(f"link_{field_name}_invalid:{self.name}")
        if self.transaction_bytes is None and (
                self.alignment_bytes != 1 or self.protocol_overhead_bytes):
            raise ModelingError(f"link_framing_requires_transaction_bytes:{self.name}")
        if not isinstance(self.switch_hops, int) or isinstance(self.switch_hops, bool) \
                or self.switch_hops < 0 or not math.isfinite(self.switch_hop_latency_us) \
                or self.switch_hop_latency_us < 0:
            raise ModelingError(f"link_switch_latency_invalid:{self.name}")
        if self.switch_capacity_bytes_per_ms is not None and (
                not math.isfinite(self.switch_capacity_bytes_per_ms)
                or self.switch_capacity_bytes_per_ms <= 0):
            raise ModelingError(f"link_switch_capacity_invalid:{self.name}")
        utilization = self.bw_utilization
        if isinstance(utilization, bool) or not isinstance(utilization, (int, float)) \
                or not math.isfinite(float(utilization)) or float(utilization) <= 0:
            raise ModelingError(f"link_bw_utilization_invalid:{self.name}")
        if float(utilization) > 1.0:
            raise ModelingError("link_bw_utilization_exceeds_unity")
        if self.peak_capacity_bytes_per_ms is not None and (
                isinstance(self.peak_capacity_bytes_per_ms, bool)
                or not isinstance(self.peak_capacity_bytes_per_ms, (int, float))
                or not math.isfinite(float(self.peak_capacity_bytes_per_ms))
                or float(self.peak_capacity_bytes_per_ms) <= 0):
            raise ModelingError(f"link_peak_capacity_invalid:{self.name}")
        seen = set()
        for rank, rate in self.endpoint_rates:
            if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0 \
                    or rank in seen:
                raise ModelingError(f"link_endpoint_rank_invalid:{self.name}")
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) \
                    or not math.isfinite(float(rate)) or float(rate) <= 0:
                raise ModelingError(f"link_endpoint_rate_invalid:{self.name}")
            seen.add(rank)
        if seen and not seen <= set(self.members):
            raise ModelingError(f"link_endpoint_member_unknown:{self.name}")

    @property
    def propagation_us(self) -> float | None:
        if self.latency_us is None:
            return None
        return self.latency_us + self.switch_hops * self.switch_hop_latency_us

    @property
    def effective_peak_capacity_bytes_per_ms(self) -> float:
        if self.peak_capacity_bytes_per_ms is not None:
            return float(self.peak_capacity_bytes_per_ms)
        return float(self.capacity_bytes_per_ms)

    def endpoint_capacity_bytes_per_ms(self, rank: int) -> float | None:
        return dict(self.endpoint_rates).get(rank)

    def capacity_at(self, rank: int) -> float:
        endpoint = self.endpoint_capacity_bytes_per_ms(rank)
        if endpoint is None:
            return float(self.capacity_bytes_per_ms)
        return min(float(self.capacity_bytes_per_ms), endpoint)

    def to_dict(self) -> dict:
        result = {
            "name": self.name,
            "capacity_bytes_per_ms": self.capacity_bytes_per_ms,
            "members": list(self.members), "latency_us": self.latency_us,
            "channel": self.channel, "semantics": self.semantics,
            **({"latency_us_reason": self.latency_reason}
               if self.latency_reason else {}),
            **({"switch_hops": self.switch_hops,
                "switch_hop_latency_us": self.switch_hop_latency_us}
               if self.switch_hops or self.switch_hop_latency_us else {}),
            **({"switch_capacity_bytes_per_ms": self.switch_capacity_bytes_per_ms}
               if self.switch_capacity_bytes_per_ms is not None else {}),
            **({"endpoint_rates": {str(rank): rate
                                   for rank, rate in self.endpoint_rates}}
               if self.endpoint_rates else {}),
            **({"transaction_bytes": self.transaction_bytes,
                "alignment_bytes": self.alignment_bytes,
                "protocol_overhead_bytes": self.protocol_overhead_bytes}
               if self.transaction_bytes is not None else {}),
        }
        if not math.isclose(self.bw_utilization, 1.0):
            result["bw_utilization"] = self.bw_utilization
        if self.peak_capacity_bytes_per_ms is not None:
            result["peak_capacity_bytes_per_ms"] = self.peak_capacity_bytes_per_ms
        return result

    @classmethod
    def from_mapping(cls, value: Mapping, *, default_members=()) -> "Link":
        if not isinstance(value, Mapping):
            raise ModelingError("link_mapping_required")
        allowed = {
            "name", "capacity_bytes_per_ms", "capacity_gbps", "gbps",
            "members", "latency_us", "latency_us_reason", "alpha_us_reason",
            "channel", "semantics",
            "transport_semantics", "transaction_bytes", "alignment_bytes",
            "protocol_overhead_bytes", "switch_hops",
            "switch_hop_latency_us", "switch_capacity_bytes_per_ms",
            "bw_utilization", "bw_ratio", "utilization",
            "peak_capacity_bytes_per_ms", "protocol", "transport_mode",
            "notes", "bandwidth_provenance", "channel_semantics",
            "endpoint_rates", "uni_peak_bw_gbps", "bi_peak_bw_gbps",
            "calibrated_uni_bw_gbps", "calibrated_bi_bw_gbps",
            "derived_uni_bw_gbps", "derived_bi_bw_gbps",
            "effective_uni_bw_gbps", "effective_bi_bw_gbps",
        }
        _unknown(value, allowed, "link")
        capacity = value.get("capacity_bytes_per_ms")
        if capacity is None:
            gbps = value.get("capacity_gbps", value.get("gbps"))
            if gbps is None:
                for key in ("calibrated_uni_bw_gbps", "effective_uni_bw_gbps",
                            "derived_uni_bw_gbps", "uni_peak_bw_gbps",
                            "bi_peak_bw_gbps", "calibrated_bi_bw_gbps",
                            "effective_bi_bw_gbps", "derived_bi_bw_gbps"):
                    if value.get(key) is not None:
                        gbps = value[key]
                        break
            if gbps is None:
                raise ModelingError("link_capacity_required")
            # 1 Gbit/s = 1e9/8 bytes/s = 125,000 bytes/ms.
            capacity = _positive_float(
                gbps, "link_capacity_invalid") * 125_000.0
        else:
            capacity = _positive_float(capacity, "link_capacity_invalid")
        members = value.get("members", default_members)
        if members is None:
            members = ()
        members = tuple(int(rank) for rank in members)
        semantics = str(value.get("semantics",
                                  value.get("transport_semantics", "shared")))
        if semantics not in {"shared", "per_port", "per_pair", "direct",
                             "fully_connected", "mesh", "switched", "unknown",
                             "none"}:
            raise ModelingError(f"link_semantics_unknown:{semantics}")
        utilization = value.get(
            "bw_utilization", value.get("bw_ratio", value.get("utilization", 1.0)))
        endpoint_rates = value.get("endpoint_rates") or {}
        if isinstance(endpoint_rates, Mapping):
            endpoint_rates = tuple(
                (int(rank), float(rate)) for rank, rate in endpoint_rates.items())
        raw_latency = value.get("latency_us")
        latency_us = None if raw_latency is None else float(raw_latency)
        latency_reason = value.get(
            "latency_us_reason", value.get("alpha_us_reason"))
        if latency_us is None and latency_reason is None:
            latency_reason = "latency_not_declared"
        if latency_us is not None:
            latency_reason = None
        return cls(
            name=str(value.get("name", "link")),
            capacity_bytes_per_ms=capacity,
            members=members,
            latency_us=latency_us,
            latency_reason=latency_reason,
            channel=str(value.get("channel", "fabric")),
            semantics=semantics,
            transaction_bytes=value.get("transaction_bytes"),
            alignment_bytes=int(value.get("alignment_bytes", 1)),
            protocol_overhead_bytes=int(value.get("protocol_overhead_bytes", 0)),
            switch_hops=int(value.get("switch_hops", 0)),
            switch_hop_latency_us=float(value.get("switch_hop_latency_us", 0)),
            switch_capacity_bytes_per_ms=value.get("switch_capacity_bytes_per_ms"),
            bw_utilization=float(utilization),
            peak_capacity_bytes_per_ms=value.get("peak_capacity_bytes_per_ms"),
            endpoint_rates=tuple(endpoint_rates),
        )


@dataclass(frozen=True)
class Hardware:
    name: str
    dies: tuple[Device, ...]
    links: tuple[Link, ...] = ()
    arch_family: str = "generic"
    hardware_key: str = ""
    ranks_per_node: int = 1
    dies_per_package: int = 1
    sku: str = ""
    assumptions: tuple[tuple[str, str], ...] = ()

    @property
    def die(self) -> Device:
        return self.dies[0]

    @property
    def devices(self) -> tuple[Device, ...]:
        return self.dies

    @property
    def homogeneous(self) -> bool:
        return len({device.resource_signature for device in self.dies}) <= 1

    def _require_homogeneous(self, query: str) -> None:
        if not self.homogeneous:
            raise ModelingError(f"hardware_resources_are_per_placement:{query}")

    @property
    def compute_peaks(self):
        return self.dies[0].compute_peaks

    def per_placement_peaks(self, dtype: str):
        return {device.rank: device.peak(dtype) for device in self.dies}

    def peak_flops_for(self, dtype: str):
        self._require_homogeneous("peak_flops_for")
        return min(device.peak(dtype) for device in self.dies)

    def package_memory_bytes(self, package: int) -> int:
        return sum(device.memory_bytes for device in self.dies
                   if device.package == package)

    def node_memory_bytes(self, node: int) -> int:
        return sum(device.memory_bytes for device in self.dies
                   if device.node == node)

    def placement_sku(self, rank: int) -> str:
        for device in self.dies:
            if device.rank == rank:
                return device.sku
        raise ModelingError(f"hardware_placement_unknown:{rank}")

    def hardware_context(self, rank: int = ZERO) -> dict:
        device = next((item for item in self.dies if item.rank == rank), None)
        if device is None:
            raise ModelingError(f"hardware_placement_unknown:{rank}")
        return {
            "schema": "metax-sim.hardware-context/1",
            "name": self.name, "sku": self.sku,
            "arch_family": self.arch_family, "homogeneous": self.homogeneous,
            "placement": {"rank": device.rank, "node": device.node,
                          "package": device.package},
            "device_sku": device.sku,
            "device_arch_family": device.arch_family,
            "memory_bytes": device.memory_bytes,
            "compute_units": device.compute_units,
            "compute_peaks": dict(device.compute_peaks),
            "rates": dict(device.rates),
            "resource_units": dict(device.resource_units),
            "buffers": dict(device.buffers),
            "buffer_units": dict(device.buffer_units),
            "work_units": dict(device.work_units),
            "launch_us": device.launch_us,
        }

    def validate_placement(self, parallel) -> None:
        if parallel.world_size > len(self.dies):
            raise ModelingError("placement_exceeds_physical_devices")
        if len({device.rank for device in self.dies}) != len(self.dies):
            raise ModelingError("device_rank_duplicate")

    @classmethod
    def from_mapping(cls, raw: Mapping) -> "Hardware":
        """Parse an already materialized hardware declaration.

        A bare hardware/backend name is not a hardware declaration: the caller
        must first call the adapter (for MACA, ``backends.maca.materialize``)
        with a data-driven profile.  This keeps vendor selection out of the
        resource calculations.
        """
        if not isinstance(raw, Mapping):
            raise ModelingError("hardware_mapping_required")
        backend = raw.get("backend")
        raw_devices = raw.get("devices", raw.get("dies"))
        if not raw_devices:
            if backend:
                raise ModelingError(
                    f"hardware_backend_materialization_required:{backend}")
            raise ModelingError("hardware_devices_required")
        count = int(raw.get("num_devices", len(raw_devices)))
        records = list(raw_devices)
        if len(records) != count:
            raise ModelingError("num_devices_differs_from_explicit_device_records")
        ranks_per_node = int(raw.get("ranks_per_node", count))
        package = int(raw.get("dies_per_package", 1))
        devices = []
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise ModelingError(f"device_record_invalid:{index}")
            device = Device.from_mapping(record, index=index)
            devices.append(device)
        link_records = raw.get("links") or ()
        links = tuple(Link.from_mapping(link, default_members=range(len(devices)))
                      for link in link_records)
        links = apply_network_overrides(links, raw)
        ranks = {device.rank for device in devices}
        for link in links:
            if not set(link.members) <= ranks:
                raise ModelingError(f"link_member_unknown:{link.name}")
        device_families = {device.arch_family for device in devices}
        machine_family = (device_families.pop() if len(device_families) == 1
                          else "mixed")
        device_skus = {device.sku for device in devices if device.sku}
        machine_sku = (device_skus.pop() if len(device_skus) == 1
                       else "mixed" if device_skus else str(raw.get("sku", "")))
        return cls(
            name=str(raw.get("name", raw.get("sku", "declared"))),
            dies=tuple(devices), links=links, arch_family=machine_family,
            hardware_key=str(raw.get("hardware_key", raw.get("name", ""))),
            ranks_per_node=ranks_per_node, dies_per_package=package,
            sku=machine_sku,
            assumptions=tuple(sorted((raw.get("assumptions") or {}).items())),
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name, "architecture": self.arch_family,
            "hardware_key": self.hardware_key, "sku": self.sku,
            "devices": [device.to_dict() for device in self.dies],
            "links": [link.to_dict() for link in self.links],
            "ranks_per_node": self.ranks_per_node,
            "dies_per_package": self.dies_per_package,
            "assumptions": dict(self.assumptions),
        }


def apply_network_overrides(links, raw: Mapping, *,
                            gbps_to_bytes_per_ms: float = 125_000.0):
    """Apply declared machine-level link overrides to materialized links.

    Declarations use neutral physical units: ``<kind>_bw_gbps`` is converted
    with the explicit ``gbps_to_bytes_per_ms`` factor, while
    ``<kind>_bw_bytes_per_ms`` is authoritative.  No SKU-specific scale is
    assumed.
    """
    if not isinstance(raw, Mapping):
        return tuple(links)
    result = []
    kinds = ("inter_node", "intra_node", "intra_package")
    for link in links:
        capacity = float(link.capacity_bytes_per_ms)
        utilization = float(link.bw_utilization)
        latency = None if link.latency_us is None else float(link.latency_us)
        latency_reason = link.latency_reason
        kind = next((name for name in kinds if name in str(link.channel)), None)
        if kind is None:
            if "intra" in str(link.channel):
                kind = "intra_node"
            elif "fabric" in str(link.channel) or "inter" in str(link.channel):
                kind = "inter_node"
        if kind is not None:
            direct = raw.get(f"{kind}_bw_bytes_per_ms")
            gbps = raw.get(f"{kind}_bw_gbps")
            if direct is not None:
                capacity = _positive_float(direct, f"{kind}_bw_invalid")
            elif gbps is not None:
                capacity = _positive_float(gbps, f"{kind}_bw_invalid") * float(gbps_to_bytes_per_ms)
            declared_util = raw.get(f"{kind}_bw_util")
            if declared_util is not None:
                utilization = _positive_float(declared_util,
                                              f"{kind}_bw_util_invalid")
            declared_latency = raw.get(f"{kind}_latency_us")
            if declared_latency is not None:
                latency = _positive_float(declared_latency,
                                          f"{kind}_latency_invalid",
                                          allow_zero=True)
                latency_reason = None
        result.append(Link(
            name=link.name, capacity_bytes_per_ms=capacity,
            members=link.members, latency_us=latency,
            latency_reason=latency_reason, channel=link.channel,
            semantics=link.semantics, transaction_bytes=link.transaction_bytes,
            alignment_bytes=link.alignment_bytes,
            protocol_overhead_bytes=link.protocol_overhead_bytes,
            switch_hops=link.switch_hops,
            switch_hop_latency_us=link.switch_hop_latency_us,
            switch_capacity_bytes_per_ms=link.switch_capacity_bytes_per_ms,
            bw_utilization=utilization,
            peak_capacity_bytes_per_ms=link.peak_capacity_bytes_per_ms,
            endpoint_rates=link.endpoint_rates,
        ))
    return tuple(result)


def parse_hardware(raw: Mapping) -> Hardware:
    if not isinstance(raw, Mapping):
        raise ModelingError("hardware_mapping_required")
    return Hardware.from_mapping(raw)


__all__ = [
    "Device", "Hardware", "Link", "NATIVE_WORK_UNITS",
    "apply_network_overrides", "parse_hardware",
]
