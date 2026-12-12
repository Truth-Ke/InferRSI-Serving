"""MACA public-SKU capability input adapter and operator-family facade.

[Role]
  Materialize a MACA SKU into the neutral ``schema.hardware.Hardware`` mapping,
  discover the running SKU through ``mx-smi``, and price operators through the
  declared family models.

[Engine adapter protocol v1]
  ``materialize(raw) -> Mapping``
      Returns a mapping consumed by ``schema.hardware.Hardware.from_mapping``:
      ``devices``/``dies`` records with neutral units, plus ``num_devices``,
      ``ranks_per_node``, ``dies_per_package``, optional ``links`` and
      ``assumptions``.  Vendor selection ends here.
  ``ProfileRegistry.get(sku) -> Mapping``
      Loads ``profiles/*.json`` at runtime; an unregistered SKU raises
      ``ProfileNotCalibrated`` instead of borrowing another SKU's constants.
  ``discover(runner=None, output=None) -> Mapping``
      Parses one ``mx-smi`` inventory into a SKU + device count.  This is the
      only place a hardware product name is read, and it only selects an input
      profile.
  ``predict(OperatorRequest) -> FamilyPrediction``
      Returns algorithmic work plus measured/ideal/predicted timings.  A
      missing calibration is ``None`` with a reason code, never 0.

[Invariants]
  No chip name appears in an execution branch.  All rates, thresholds,
  capacities and capabilities come from the loaded profile document.  An
  unknown or uncalibrated SKU is N/A; no fallback profile exists.

[Timeouts & Locks]
  Bounded local JSON/CSV reads.  ``mx-smi`` runs only when ``discover`` is
  called, with an explicit timeout; import performs no device work.

[Side-Effect Policy]
  Read-only over profiles and bundled statistics; no external writes.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Callable, Iterable, Mapping

from metax_mindie.contracts import Provenance, ReasonCode

from ..schema.common import ModelingError
from ..errors import CapabilityGap, UnmodeledCapabilityError
from ..calibration.fit import fit_profile
from ..calibration.store import CalibrationStore, normalize_device
from ..families import FAMILIES
from ..families.common import FamilyContext, OperatorRequest

PROFILE_SCHEMA = "metax-sim-profiles/1"
ADAPTER_PROTOCOL = "metax-sim.maca-adapter/1"
DISCOVERY_SCHEMA = "metax-sim.discovery/1"
DEFAULT_PROFILE_DIR = Path(__file__).resolve().parent.parent / "profiles"
DISCOVERY_TIMEOUT_S = 20.0


class ProfileNotCalibrated(CapabilityGap):
    """Unknown or uncalibrated SKU; no other SKU's constants are substituted."""

    def __init__(self, sku: str, *, code: str = "sku_not_registered",
                 detail: str = "") -> None:
        message = detail or (
            f"no calibrated MACA profile is registered for SKU {sku!r}")
        super().__init__(
            capability="maca_profile", entry=str(sku or "<missing>"),
            kind="insufficient_fields", code=code, message=message,
            affected_results=("materialize", "predict"),
            minimal_replay_input={"sku": sku},
        )
        self.sku = sku


def _profile_dir(value: str | Path | None = None) -> Path:
    if value is not None:
        return Path(value).expanduser().resolve()
    import os
    env = os.environ.get("METAX_MINDIE_PROFILE_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return DEFAULT_PROFILE_DIR


def _norm_alias(value: Any) -> str:
    return normalize_device(value)


class ProfileRegistry:
    """Runtime registry over every ``profiles/*.json`` file."""

    def __init__(self, profile_dir: str | Path | None = None) -> None:
        self.profile_dir = _profile_dir(profile_dir)
        self._skus: dict[str, dict[str, Any]] = {}
        self._aliases: dict[str, str] = {}
        self._catalog: dict[str, Any] = {"groups": {}, "families": {}}
        self._policy: dict[str, Any] = {}
        self._documents: list[dict[str, Any]] = []
        self._sku_context: dict[str, dict[str, Any]] = {}
        self._skipped: list[str] = []
        self._load()

    def _load(self) -> None:
        if not self.profile_dir.is_dir():
            return
        for path in sorted(self.profile_dir.glob("*.json")):
            try:
                with path.open(encoding="utf-8") as stream:
                    document = json.load(stream)
            except json.JSONDecodeError:
                self._skipped.append(path.name)
                continue
            self._accept(path, document)

    def _accept(self, path: Path, document: Any) -> None:
        if (not isinstance(document, Mapping)
                or document.get("schema") != PROFILE_SCHEMA):
            # A profiles/ directory may also hold trace facts or other JSON
            # artifacts.  Only profile-schema documents are registered; a
            # non-profile file never contributes SKUs.
            self._skipped.append(path.name)
            return
        self._documents.append(dict(document))
        catalog = document.get("catalog")
        catalog = dict(catalog) if isinstance(catalog, Mapping) else {}
        policy = document.get("calibration_policy")
        policy = dict(policy) if isinstance(policy, Mapping) else {}
        self._merge_catalog(catalog)
        if policy and not self._policy:
            self._policy = policy
        skus = document.get("skus") or {}
        if not isinstance(skus, Mapping):
            raise ModelingError(f"profile_skus_invalid:{path.name}")
        for key, profile in skus.items():
            if not isinstance(profile, Mapping):
                raise ModelingError(f"profile_sku_invalid:{path.name}:{key}")
            if key in self._skus:
                raise ModelingError(f"profile_duplicate_sku:{key}")
            record = dict(profile)
            record.setdefault("sku", str(key))
            self._skus[str(key)] = record
            self._sku_context[str(key)] = {
                "catalog": catalog, "calibration_policy": policy,
                "document": path.name,
            }
            aliases = [key, profile.get("display_name"), *(
                profile.get("aliases") or ())]
            for alias in aliases:
                if alias is None:
                    continue
                normalized = _norm_alias(alias)
                existing = self._aliases.get(normalized)
                if existing is not None and existing != str(key):
                    raise ModelingError(
                        f"profile_duplicate_alias:{alias}:{existing}:{key}")
                self._aliases[normalized] = str(key)

    def _merge_catalog(self, catalog: Mapping[str, Any]) -> None:
        """Union catalogs; per-SKU documents keep their own catalog.

        Two profile documents may declare different group/family sets.  The
        registry-wide view unions them for listing; a SKU always uses its own
        document's catalog so a small measured profile never inherits the
        bundled envelope groups or vice versa.  Same-name conflicts keep the
        first document's entry in the registry-wide view only.
        """
        for section in ("groups", "families"):
            incoming = catalog.get(section)
            if not isinstance(incoming, Mapping):
                continue
            target = self._catalog.setdefault(section, {})
            for name, entry in incoming.items():
                target.setdefault(str(name), entry)

    # -- access ----------------------------------------------------------
    @property
    def profiles(self) -> Mapping[str, Mapping[str, Any]]:
        return self._skus

    @property
    def catalog(self) -> Mapping[str, Any]:
        return self._catalog

    @property
    def policy(self) -> Mapping[str, Any]:
        return self._policy

    @property
    def document(self) -> Mapping[str, Any]:
        return {
            "schema": PROFILE_SCHEMA,
            "catalog": self._catalog,
            "calibration_policy": self._policy,
            "skus": self._skus,
        }

    def catalog_for(self, sku: str) -> Mapping[str, Any]:
        profile = self.get(sku)
        context = self._sku_context.get(str(profile.get("sku") or sku), {})
        catalog = profile.get("catalog") or context.get("catalog") or {}
        return catalog if catalog else self._catalog

    def policy_for(self, sku: str) -> Mapping[str, Any]:
        profile = self.get(sku)
        context = self._sku_context.get(str(profile.get("sku") or sku), {})
        policy = (profile.get("calibration_policy")
                  or context.get("calibration_policy") or {})
        return policy if policy else self._policy

    def document_for(self, sku: str) -> Mapping[str, Any]:
        """One SKU's effective document: its own catalog and policy."""
        profile = self.get(sku)
        canonical = str(profile.get("sku") or sku)
        return {
            "schema": PROFILE_SCHEMA,
            "catalog": self.catalog_for(canonical),
            "calibration_policy": self.policy_for(canonical),
            "skus": {canonical: profile},
        }

    def skus(self) -> tuple[str, ...]:
        return tuple(sorted(self._skus))

    @property
    def skipped_files(self) -> tuple[str, ...]:
        return tuple(self._skipped)

    def get(self, sku: str) -> Mapping[str, Any]:
        key = str(sku or "")
        if key in self._skus:
            return self._skus[key]
        canonical = self._aliases.get(_norm_alias(key))
        if canonical is not None:
            return self._skus[canonical]
        raise ProfileNotCalibrated(key)

    def calibration_status(self, profile: Mapping[str, Any]) -> str:
        declared = profile.get("calibration_status")
        if isinstance(declared, str) and declared:
            return declared
        fit = ((profile.get("calibration") or {}).get("fit") or {})
        return "calibrated" if (fit.get("groups") or {}) else "uncalibrated"

    def status(self, sku: str) -> str:
        return self.calibration_status(self.get(sku))

    def provenance(self, profile: Mapping[str, Any]) -> tuple[Provenance, ...]:
        result = []
        for item in profile.get("provenance") or ():
            if isinstance(item, Mapping) and "repository" in item:
                result.append(Provenance(
                    repository=str(item["repository"]),
                    revision=str(item["revision"]),
                    relative_path=str(item["relative_path"]),
                    source_sha256=item.get("source_sha256"),
                ))
        return tuple(result)


@lru_cache(maxsize=8)
def _cached_registry(profile_dir: str) -> ProfileRegistry:
    return ProfileRegistry(profile_dir)


def registry(profile_dir: str | Path | None = None) -> ProfileRegistry:
    return _cached_registry(str(_profile_dir(profile_dir)))


def profiles(profile_dir: str | Path | None = None) -> Mapping[str, Mapping[str, Any]]:
    return registry(profile_dir).profiles


# -- discovery -----------------------------------------------------------
_GPU_LINE = re.compile(r"^\s*GPU#?\s*(\d+)\b", re.I)
_MODEL_TOKEN = re.compile(
    r"\b(MXC\d{3}(?:U(?:L)?)?(?:-[A-Z0-9]+)*|C\d{3}(?:[-_ ]?U(?:L)?)?)\b",
    re.I)
_SECTION = re.compile(r"^==\s*(.*?)\s*==\s*$")


def _default_runner(command: list[str], timeout: float):
    return subprocess.run(command, capture_output=True, text=True,
                          timeout=timeout, check=False)


def _as_command_result(result: Any) -> tuple[int, str, str]:
    if isinstance(result, Mapping):
        return (int(result.get("returncode", 0)),
                str(result.get("stdout", "")), str(result.get("stderr", "")))
    return (int(getattr(result, "returncode", 0)),
            str(getattr(result, "stdout", "")),
            str(getattr(result, "stderr", "")))


def _inventory_section(text: str) -> str:
    """Take the ``mx-smi -L`` section from a multi-command env dump."""
    lines = str(text or "").splitlines()
    start = None
    for index, line in enumerate(lines):
        match = _SECTION.match(line.strip())
        if (match and "mx-smi" in match.group(1).lower()
                and "-l" in match.group(1).lower()):
            start = index + 1
            break
    if start is None:
        return "\n".join(lines)
    result = []
    for line in lines[start:]:
        if _SECTION.match(line.strip()):
            break
        result.append(line)
    return "\n".join(result)


def parse_mx_smi(text: str, registry_value: ProfileRegistry) -> dict[str, Any]:
    """Parse an ``mx-smi`` inventory without falling back on unknown models.

    Accepts the real ``GPU#0  MXC<model>  0000:...  Available`` layout, counts
    every physical GPU row, and reports availability separately.  A model
    token that has no registered profile stays a raw model; it is never
    mapped to a different SKU's profile.
    """
    models: list[str] = []
    gpu_indices: list[int] = []
    available: list[int] = []
    unavailable: list[int] = []
    saw_status = False
    for line in _inventory_section(text).splitlines():
        gpu = _GPU_LINE.match(line)
        if gpu:
            index = int(gpu.group(1))
            gpu_indices.append(index)
            lowered = line.lower()
            if "not available" in lowered:
                unavailable.append(index)
                saw_status = True
            elif "available" in lowered:
                available.append(index)
                saw_status = True
        for match in _MODEL_TOKEN.finditer(line):
            token = match.group(1)
            normalized = _norm_alias(token)
            canonical = registry_value._aliases.get(normalized)
            models.append(canonical if canonical is not None else token)
    unique = list(dict.fromkeys(models))
    sku = unique[0] if len(unique) == 1 else None
    reason = None
    if not unique:
        reason = "sku_unparsed"
    elif len(unique) > 1:
        reason = "mixed_sku"
    return {
        "sku": sku,
        "raw_models": unique,
        "device_count": len(gpu_indices) or None,
        "gpu_indices": gpu_indices,
        "available_count": len(available) if saw_status else None,
        "unavailable_count": len(unavailable) if saw_status else None,
        "available_gpus": available,
        "unavailable_gpus": unavailable,
        "reason": reason,
    }


def discover(*, runner: Callable[[list[str], float], Any] | None = None,
             output: str | None = None, mx_smi: str | None = None,
             timeout: float = DISCOVERY_TIMEOUT_S,
             profile_dir: str | Path | None = None) -> dict[str, Any]:
    """Discover the running SKU through one ``mx-smi -L`` inventory."""
    import os
    reg = registry(profile_dir)
    tool = mx_smi or os.environ.get("METAX_MINDIE_MX_SMI") or os.environ.get(
        "MACA_SMI") or "mx-smi"
    command = [tool, "-L"]
    if output is not None:
        candidate = Path(str(output)).expanduser()
        if candidate.is_file():
            output = candidate.read_text(encoding="utf-8", errors="replace")
        elif "\n" not in str(output) and "\r" not in str(output):
            # A named inventory file that does not exist is an input error,
            # not inventory text.  Parsing its path would hide the failure as
            # ``sku_unparsed``.
            return {
                "schema": DISCOVERY_SCHEMA, "backend": "maca",
                "command": command, "returncode": None, "device_count": None,
                "raw_models": [], "sku": None, "profile": None,
                "calibration_status": "unknown",
                "reason": ReasonCode.INVALID_INPUT.value,
                "detail": f"inventory file not found: {candidate}",
            }
    if output is None:
        runner = runner or _default_runner
        try:
            result = runner(command, timeout)
        except FileNotFoundError as exc:
            return {
                "schema": DISCOVERY_SCHEMA, "backend": "maca",
                "command": command, "returncode": None, "device_count": None,
                "raw_models": [], "sku": None, "profile": None,
                "calibration_status": "unknown",
                "reason": ReasonCode.TOOL_UNAVAILABLE.value,
                "detail": f"mx-smi not found: {exc}",
            }
        except (OSError, subprocess.SubprocessError) as exc:
            return {
                "schema": DISCOVERY_SCHEMA, "backend": "maca",
                "command": command, "returncode": None, "device_count": None,
                "raw_models": [], "sku": None, "profile": None,
                "calibration_status": "unknown",
                "reason": ReasonCode.TOOL_UNAVAILABLE.value,
                "detail": str(exc),
            }
        returncode, stdout, stderr = _as_command_result(result)
        if returncode != 0:
            return {
                "schema": DISCOVERY_SCHEMA, "backend": "maca",
                "command": command, "returncode": returncode,
                "device_count": None, "raw_models": [], "sku": None,
                "profile": None, "calibration_status": "unknown",
                "reason": ReasonCode.TOOL_UNAVAILABLE.value,
                "detail": (stderr or stdout or "").strip()[:500],
            }
    else:
        returncode, stdout, stderr = 0, output, ""
    parsed = parse_mx_smi(stdout, reg)
    sku = parsed["sku"]
    profile = None
    status = "unknown"
    reason = parsed["reason"]
    detail = ""
    if sku is not None and sku in reg.profiles:
        profile = reg.profiles[sku]
        status = reg.calibration_status(profile)
        if status == "uncalibrated":
            reason = ReasonCode.NOT_CALIBRATED.value
            detail = profile.get("calibration_gap", "")
    elif sku is not None:
        reason = ReasonCode.UNSUPPORTED_SKU.value
        detail = f"sku_not_registered:{sku}"
        sku = None
    return {
        "schema": DISCOVERY_SCHEMA, "backend": "maca",
        "protocol": ADAPTER_PROTOCOL,
        "command": command, "returncode": returncode,
        "device_count": parsed["device_count"],
        "gpu_indices": parsed["gpu_indices"],
        "available_count": parsed["available_count"],
        "unavailable_count": parsed["unavailable_count"],
        "available_gpus": parsed["available_gpus"],
        "unavailable_gpus": parsed["unavailable_gpus"],
        "raw_models": parsed["raw_models"], "sku": sku,
        "profile": ({
            "sku": sku,
            "display_name": profile.get("display_name"),
            "arch_family": profile.get("arch_family"),
            "calibration_status": status,
        } if profile else None),
        "calibration_status": status,
        "reason": reason,
        "detail": detail,
    }


# -- materialization -----------------------------------------------------
def _require(mapping: Mapping[str, Any], key: str, sku: str) -> Any:
    value = mapping.get(key)
    if value is None:
        raise CapabilityGap(
            capability="maca_device_materialization", entry=sku,
            kind="insufficient_fields",
            code=f"profile_field_unavailable:{key}",
            message=(f"SKU {sku!r} has no evidence-backed {key!r}; run "
                     "`metax-sim calibrate` on a live host or add the "
                     "profile field with provenance"),
            affected_results=("materialize",),
            minimal_replay_input={"sku": sku, "missing_field": key},
        )
    return value


def _device_record(profile: Mapping[str, Any], rank: int,
                   raw: Mapping[str, Any] | None = None) -> dict[str, Any]:
    sku = str(profile.get("sku") or "")
    geometry = profile.get("geometry") or {}
    hbm = profile.get("hbm") or {}
    raw = raw or {}
    memory_gb = raw.get("hbm_gb", geometry.get("hbm_gb"))
    memory_bytes = raw.get("memory_bytes")
    if memory_gb is None and memory_bytes is None:
        raise CapabilityGap(
            capability="maca_device_materialization", entry=sku,
            kind="insufficient_fields", code="profile_field_unavailable:hbm_gb",
            message=(f"SKU {sku!r} has no evidence-backed 'hbm_gb'; pass the "
                     "runtime-discovered capacity as `hbm_gb` or "
                     "`memory_bytes`, or add it to the profile with provenance"),
            affected_results=("materialize",),
            minimal_replay_input={"sku": sku, "missing_field": "hbm_gb"},
        )
    rate_gbps = raw.get("hbm_bw_gbps", hbm.get("measured_bw_gbps"))
    if rate_gbps is None:
        raise CapabilityGap(
            capability="maca_device_materialization", entry=sku,
            kind="insufficient_fields", code="profile_field_unavailable:"
            "measured_bw_gbps",
            message=(f"SKU {sku!r} has no measured or caller-declared HBM "
                     "bandwidth; pass `hbm_bw_gbps` after calibration"),
            affected_results=("materialize",),
            minimal_replay_input={"sku": sku,
                                  "missing_field": "hbm_bw_gbps"},
        )
    peaks_table = (profile.get("compute") or {}).get("peaks_tflops") or {}
    peaks: dict[str, float] = {}
    for name, entry in peaks_table.items():
        value = entry.get("value") if isinstance(entry, Mapping) else entry
        if value is not None:
            peaks[str(name)] = float(value) * 1e12
    if not peaks:
        raise CapabilityGap(
            capability="maca_device_materialization", entry=sku,
            kind="insufficient_fields", code="compute_peak_unavailable",
            message=f"SKU {sku!r} declares no numeric compute peak",
            affected_results=("materialize",),
            minimal_replay_input={"sku": sku},
        )
    rates = {"hbm": float(rate_gbps) * 1e9}
    vector = peaks.get("fp32")
    if vector:
        rates["vector"] = vector
    buffers: dict[str, int] = {}
    buffer_units: dict[str, int] = {}
    if geometry.get("l2_mb") is not None:
        buffers["l2"] = int(float(geometry["l2_mb"]) * 1024 ** 2)
        buffer_units["l2"] = 1
    if geometry.get("smem_kb") is not None:
        buffers["smem"] = int(float(geometry["smem_kb"]) * 1024)
        buffer_units["smem"] = int(_require(geometry, "ap_count", sku))
    launch = (profile.get("runtime") or {}).get("launch_us")
    launch_value = launch.get("value") if isinstance(launch, Mapping) else launch
    return {
        "rank": rank,
        "sku": sku,
        "arch_family": str(profile.get("arch_family") or "MACA"),
        "memory_bytes": (int(memory_bytes) if memory_bytes is not None
                         else int(float(memory_gb) * 1024 ** 3)),
        "compute_peaks": peaks,
        "rates": rates,
        "buffers": buffers,
        "buffer_units": buffer_units,
        "compute_units": int(_require(geometry, "ap_count", sku)),
        "resource_units": {
            "cube": int(geometry["ap_count"]),
            "vector": int(geometry["ap_count"]),
        },
        "launch_us": None if launch_value is None else float(launch_value),
    }


def _links(profile: Mapping[str, Any], count: int,
           per_node: int, per_package: int,
           raw: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    declared = profile.get("links")
    if isinstance(declared, list) and declared:
        return [dict(item) for item in declared]
    config = profile.get("communication") or {}
    config = dict(config) if isinstance(config, Mapping) else {}
    raw = raw or {}
    intra = raw.get("intra_node_bw_gbps", config.get("intra_node_bw_gbps"))
    inter = raw.get("inter_node_bw_gbps", config.get("inter_node_bw_gbps"))
    latency = config.get("alpha_us")
    latency_fields = (
        {"latency_us": float(latency)}
        if latency is not None
        else {"latency_us": None,
              "latency_us_reason": "alpha_us_not_calibrated"})
    links = []
    if intra is not None and count > 1:
        for first in range(0, count, max(per_node, 2)):
            members = list(range(first, min(first + per_node, count)))
            if len(members) > 1:
                links.append({
                    "name": f"mccl:intra-node:{first}",
                    "channel": "intra_node", "members": members,
                    "uni_peak_bw_gbps": float(intra),
                    **latency_fields,
                    "semantics": "shared",
                })
    if inter is not None and count > per_node:
        links.append({
            "name": "mccl:inter-node:0", "channel": "inter_node",
            "members": list(range(count)),
            "uni_peak_bw_gbps": float(inter),
            **latency_fields, "semantics": "shared",
        })
    return links


def materialize(raw: Mapping[str, Any], *,
                registry_value: ProfileRegistry | None = None,
                profile_dir: str | Path | None = None) -> dict[str, Any]:
    """Materialize one MACA machine declaration into neutral resources."""
    if not isinstance(raw, Mapping):
        raise ModelingError("maca_machine_mapping_required")
    source = raw.get("machine") if isinstance(raw.get("machine"), Mapping) else raw
    sku = source.get("sku") or raw.get("sku")
    if not sku:
        raise ProfileNotCalibrated("", code="sku_required",
                                   detail="machine declaration has no sku")
    reg = registry_value or registry(profile_dir)
    profile = reg.get(str(sku))
    profile_sku = str(profile.get("sku") or sku)
    geometry = profile.get("geometry") or {}
    count_value = raw.get("num_devices")
    if count_value is None:
        count_value = raw.get("device_count", 1)
    count = int(count_value)
    if count < 1:
        raise ModelingError("maca_num_devices_invalid")
    per_node_value = raw.get("ranks_per_node")
    if per_node_value is None:
        per_node_value = geometry.get("ranks_per_node", count)
    per_package_value = raw.get("dies_per_package")
    if per_package_value is None:
        per_package_value = geometry.get("dies_per_package", 1)
    per_node = int(per_node_value)
    per_package = int(per_package_value)
    xcore = profile.get("xcore_arch")
    xcore_arch = (xcore.get("value") if isinstance(xcore, Mapping)
                  else xcore)
    if xcore_arch is not None:
        xcore_arch = str(xcore_arch)
    devices = [_device_record(profile, rank, raw) for rank in range(count)]
    data = {
        "schema": "metax-sim.maca-machine/1",
        "protocol": ADAPTER_PROTOCOL,
        "backend": "maca",
        "name": str(raw.get("name") or profile.get("display_name") or profile_sku),
        "sku": profile_sku,
        "arch_family": str(profile.get("arch_family") or "MACA"),
        "num_devices": count,
        "ranks_per_node": per_node,
        "dies_per_package": per_package,
        "devices": devices,
        "links": _links(profile, count, per_node, per_package, raw),
        "assumptions": {
            "profile_source": "profiles/*.json",
            "hbm_rate": "measured effective bandwidth from the SKU profile",
            "compute_peak": "profile-declared theoretical or derived peak; "
                            "calibrated prediction requires calibrated_peaks",
            "launch_us": "profile launch floor when measured; None (not 0) "
                         "when no measured floor exists",
            "machine_overrides": "caller-provided hbm_gb/memory_bytes/"
                                 "hbm_bw_gbps override an unavailable profile "
                                 "field and are not calibration",
            **dict(profile.get("assumptions") or {}),
            **({"xcore_arch": xcore_arch} if xcore_arch is not None
               else {"xcore_arch_reason": "not_declared"}),
        },
        "calibration_status": reg.calibration_status(profile),
        "profile_provenance": [
            item.to_dict() for item in reg.provenance(profile)],
    }
    if data["devices"] and data["devices"][0].get("launch_us") is None:
        data["assumptions"]["launch_us_reason"] = "not_calibrated"
    if raw.get("links") is not None:
        data["links"] = [dict(item) for item in raw["links"]]
    for key in ("inter_node_bw_gbps", "intra_node_bw_gbps",
                "intra_node_bw_util", "inter_node_bw_util"):
        if key in raw:
            data[key] = raw[key]
    return data


# -- operator facade -----------------------------------------------------
class MacaBackend:
    """Engine-facing facade; see the module adapter protocol."""

    name = "maca"
    backend = "maca"
    protocol = ADAPTER_PROTOCOL

    def __init__(self, *, profile_dir: str | Path | None = None,
                 source_root: str | Path | None = None,
                 registry_value: ProfileRegistry | None = None) -> None:
        self.registry = registry_value or registry(profile_dir)
        self._source_root = source_root
        self.store = CalibrationStore(self.registry.document,
                                      source_root=source_root)
        self._stores: dict[str, CalibrationStore] = {}

    def store_for(self, sku: str) -> CalibrationStore:
        canonical = str(self.registry.get(sku).get("sku") or sku)
        if canonical not in self._stores:
            self._stores[canonical] = CalibrationStore(
                self.registry.document_for(canonical),
                source_root=self._source_root)
        return self._stores[canonical]

    def profiles(self) -> Mapping[str, Mapping[str, Any]]:
        return self.registry.profiles

    def profile(self, sku: str) -> Mapping[str, Any]:
        return self.registry.get(sku)

    def discover(self, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("profile_dir", str(self.registry.profile_dir))
        return discover(**kwargs)

    def materialize(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        return materialize(raw, registry_value=self.registry)

    def predict(self, request: OperatorRequest):
        sku = str(request.sku or "")
        if not sku:
            raise ProfileNotCalibrated("", code="sku_required",
                                       detail="operator request has no sku")
        profile = self.registry.get(sku)
        document = self.registry.document_for(sku)
        store = self.store_for(sku)
        family = request.family or FamilyContext(
            profile, document).family_for_op(request.op)
        if not family:
            raise UnmodeledCapabilityError(
                capability="maca_operator_family",
                entry=request.op,
                code=f"operator_family_not_declared:{request.op}",
                message=(f"operator {request.op!r} is not in the loaded MACA "
                         "operator catalog"),
                minimal_replay_input=request.to_dict(),
            )
        module = FAMILIES.get(str(family))
        if module is None:
            raise UnmodeledCapabilityError(
                capability="maca_operator_family", entry=str(family),
                code=f"operator_family_unmodeled:{family}",
                message=f"family {family!r} has no MACA model module",
                minimal_replay_input=request.to_dict(),
            )
        context = FamilyContext(profile, document, store)
        return module.predict(context, request)

    def calibrate(self, sku: str) -> dict[str, Any]:
        profile = self.registry.get(sku)
        canonical = str(profile.get("sku") or sku)
        return fit_profile(profile, self.store_for(canonical),
                           self.registry.document_for(canonical))

    def calibrate_many(self, skus: Iterable[str] | None = None
                       ) -> dict[str, Any]:
        selected = list(skus) if skus else list(self.registry.skus())
        results: dict[str, Any] = {}
        for sku in selected:
            try:
                results[sku] = self.calibrate(sku)
            except ProfileNotCalibrated as exc:
                results[sku] = {
                    "schema": "metax-sim.calibration-fit/1", "sku": sku,
                    "status": "not_calibrated", "reason": exc.code,
                    "detail": exc.message, "groups": {}, "provenance": [],
                }
        return {
            "schema": "metax-sim.calibration-fit-report/1",
            "source_root": str(self.store.source_root),
            "skus": results,
        }

    def operators(self, *, family: str | None = None,
                  sku: str | None = None) -> dict[str, Any]:
        catalog = ((self.registry.catalog_for(sku).get("families") or {})
                   if sku else (self.registry.catalog.get("families") or {}))
        store = self.store_for(sku) if sku else None
        unavailable = store.unavailable_reason(sku) if store else None
        measured = (store.family_counts(sku)
                    if store is not None and unavailable is None else {})
        rows = []
        for name, entry in catalog.items():
            if family and name != family:
                continue
            if name not in FAMILIES:
                continue
            rows.append({
                "family": name,
                "ops": list(entry.get("ops") or ()),
                "memory_dominant": entry.get("memory_dominant"),
                # No measured source is N/A, not a count of zero rows.
                "measured_rows": (
                    measured.get(str(entry.get("memory_group") or name), 0)
                    if sku and unavailable is None else None),
                "measured_reason": (
                    unavailable[1] if sku and unavailable else None),
                "provenance": entry.get("provenance"),
            })
        return {
            "schema": "metax-sim.operator-catalog/1",
            "backend": "maca",
            "sku": sku,
            "calibration_status": (
                self.registry.calibration_status(self.registry.get(sku))
                if sku else None),
            "measured_source_status": (
                None if not sku else
                "unavailable" if unavailable is not None else "present"),
            "measured_reason": unavailable[1] if unavailable else None,
            "families": rows,
        }

    def report(self) -> dict[str, Any]:
        skus = []
        for sku in self.registry.skus():
            profile = self.registry.profiles[sku]
            fit = ((profile.get("calibration") or {}).get("fit") or {})
            groups = fit.get("groups") or {}
            source = (profile.get("calibration") or {}).get("measured_ops") or {}
            skus.append({
                "sku": sku,
                "display_name": profile.get("display_name"),
                "aliases": list(profile.get("aliases") or ()),
                "calibration_status": self.registry.calibration_status(profile),
                "calibration_gap": profile.get("calibration_gap"),
                "geometry": dict(profile.get("geometry") or {}),
                "hbm": dict(profile.get("hbm") or {}),
                "compute_peaks_tflops": {
                    name: (entry.get("value") if isinstance(entry, Mapping)
                           else entry)
                    for name, entry in (
                        (profile.get("compute") or {}).get("peaks_tflops") or {}
                    ).items()},
                "measured_source": source.get("path"),
                "measured_source_root": source.get("source_root"),
                "measured_rows": fit.get("source_rows"),
                "compute_floor_tflops": (fit.get("compute") or {}).get(
                    "measured_floor_tflops"),
                "compute_floor_group": (fit.get("compute") or {}).get("group"),
                "calibrated_peak_group": (
                    (profile.get("compute") or {}).get(
                        "calibrated_peak_group")),
                "calibrated_compute_peaks_tflops": {
                    name: (entry.get("value") if isinstance(entry, Mapping)
                           else entry)
                    for name, entry in (
                        (profile.get("compute") or {}).get(
                            "calibrated_peaks_tflops") or {}
                    ).items()},
                "partition_counts": fit.get("partition_counts"),
                "calibrated_groups": sorted(groups),
                "holdout_verdict": (fit.get("holdout") or {}).get("verdict"),
                "capabilities": dict(profile.get("capabilities") or {}),
                "gaps": list(profile.get("gaps") or ()),
                "provenance": [
                    item.to_dict() for item in self.registry.provenance(profile)],
            })
        return {
            "schema": "metax-sim.maca-report/1",
            "backend": "maca",
            "protocol": ADAPTER_PROTOCOL,
            "source_root": str(self.store.source_root),
            "profile_dir": str(self.registry.profile_dir),
            "skus": skus,
        }


__all__ = [
    "ADAPTER_PROTOCOL", "DISCOVERY_SCHEMA", "MacaBackend",
    "PROFILE_SCHEMA", "ProfileNotCalibrated", "ProfileRegistry",
    "discover", "materialize", "parse_mx_smi",
    "profiles", "registry",
]
