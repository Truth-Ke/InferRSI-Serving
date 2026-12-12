"""Hardware-neutral simulation inputs.

[Role] Bind model geometry, hardware resources, software policy and requests.
[Invariants] Runtime configuration contains execution mechanisms only.
  Calibration and validation have separate interfaces.  The cross-module
  five-key boundary is ``metax_mindie.contracts.Case``; this module converts to
  it and never maintains a second copy of the shared contract.
[Timeouts & Locks] Pure metadata validation; no I/O or hardware access.
[Side-Effect Policy] Immutable records; mapping inputs are not mutated.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any

from metax_mindie.contracts import (
    Case as ContractCase,
    Machine as ContractMachine,
    Model as ContractModel,
    Runtime as ContractRuntime,
    Slo as ContractSlo,
    Workload as ContractWorkload,
    validate_observed_profile,
    OBSERVED_PROFILE,
    SIM_CASE,
)

from .common import ModelingError, _int, _mapping, _unknown
from .hardware import Hardware
from .model import ModelSpec, SloSpec, WorkloadSpec
from .parallel import PARALLEL_AXIS_ALIASES, PARALLEL_SWITCHES, ParallelSpec
from . import runtime_features


#: Upstream vLLM cudagraph mode -> (sim graph mode, full keys, piecewise keys).
_CUDAGRAPH_MODES = {
    "NONE": ("none", False, False),
    "PIECEWISE": ("piecewise", False, True),
    "FULL": ("full", True, False),
    "FULL_DECODE_ONLY": ("full", True, False),
    "FULL_AND_PIECEWISE": ("piecewise", True, True),
}

#: Upstream all2all backend -> (moe_recipe, deepep_high_throughput).
_ALL2ALL_BACKENDS = {
    "alltoallv": ("alltoall", False),
    "alltoall": ("alltoall", False),
    "deepep_high_throughput": ("deepep", True),
    "deepep_low_latency": ("deepep", False),
}

GRAPH_CAPTURE_MODES = frozenset({"none", "piecewise", "full"})
#: field -> (type, minimum).  The dataclass supplies the configurable default.
_SOFTWARE_SCALARS = {
    "pipeline_microbatches": (int, 1),
    "kv_block_size": (int, 0),
    "max_num_seqs": (int, 1),
    "max_num_batched_tokens": (int, 1),
    "max_model_len": (int, 1),
    "block_size": (int, 1),
    "enable_chunked_prefill": (bool, None),
    "async_scheduling": (bool, None),
    "multistream_overlap_shared_expert": (bool, None),
    "enable_dbo": (bool, None),
    "recover_ssm": (bool, None),
    "enable_torch_compile": (bool, None),
    "enable_static_kernel": (bool, None),
    "enable_super_kernel": (bool, None),
}
_SOFTWARE_MODES = {
    "moe_recipe": frozenset({"none", "alltoall", "deepep", "tp_join_reduce"}),
    "kernel_format": frozenset({"auto", "mcoplib", "source"}),
    "attention_policy": frozenset({"auto", "paged", "dense"}),
    "collective_startup_mode": runtime_features.COLLECTIVE_STARTUP_MODES,
    "matrix_compute_policy": runtime_features.MATRIX_COMPUTE_POLICIES,
    "prefix_cache_mode": runtime_features.PREFIX_CACHE_MODES,
    "prefix_read_mode": runtime_features.PREFIX_READ_MODES,
    "homogeneous_graph_reuse": runtime_features.HOMOGENEOUS_GRAPH_REUSE_MODES,
}


def _capture_sizes(value: Any, reason: str) -> tuple[int, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ModelingError(reason)
    sizes = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise ModelingError(reason)
        sizes.append(int(item))
    return tuple(sorted(set(sizes)))


def _compilation_fields(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Map an upstream ``compilation_config`` onto simulation graph fields."""
    config = raw.get("compilation_config")
    if config is None:
        return {}
    if not isinstance(config, Mapping):
        raise ModelingError("runtime_compilation_config_invalid")
    unknown = set(config) - {
        "cudagraph_mode", "cudagraph_capture_sizes", "splitting_ops", "level",
        "use_cudagraph", "cudagraph_num_of_warmups", "enable_torch_compile",
    }
    if unknown:
        raise ModelingError(
            "runtime_compilation_config_unknown:" + ",".join(sorted(unknown)))
    mode_raw = str(config.get("cudagraph_mode") or "").strip().upper()
    result: dict[str, Any] = {}
    if mode_raw:
        if mode_raw not in _CUDAGRAPH_MODES:
            raise ModelingError(f"runtime_cudagraph_mode_unknown:{mode_raw}")
        mode, full, piecewise = _CUDAGRAPH_MODES[mode_raw]
        sizes = _capture_sizes(config.get("cudagraph_capture_sizes"),
                               "runtime_cudagraph_capture_sizes_invalid")
        result.update({
            "graph_capture_mode": mode,
            "graph_capture_keys": sizes if full else (),
            "piecewise_capture_keys": sizes if piecewise else (),
            "captured_execution_mode": mode_raw,
        })
    splitting = config.get("splitting_ops")
    if splitting is not None:
        if not isinstance(splitting, (list, tuple)) or any(
                not isinstance(item, str) or not item.strip() for item in splitting):
            raise ModelingError("runtime_splitting_ops_invalid")
        result["splitting_ops"] = tuple(item.strip() for item in splitting)
    if "enable_torch_compile" in config:
        result["enable_torch_compile"] = bool(config["enable_torch_compile"])
    return result


def _all2all_fields(raw: Mapping[str, Any]) -> dict[str, Any]:
    value = raw.get("all2all_backend")
    if value is None:
        return {}
    key = str(value).strip().lower()
    if key not in _ALL2ALL_BACKENDS:
        raise ModelingError(f"runtime_all2all_backend_unknown:{value}")
    recipe, high = _ALL2ALL_BACKENDS[key]
    return {"moe_recipe": recipe, "deepep_high_throughput": high}


@dataclass(frozen=True)
class Software:
    """Execution mechanisms only: graph capture, kernels, parallel topology."""

    parallel: ParallelSpec = field(default_factory=ParallelSpec)
    pp_layer_partition: tuple[int, ...] = ()
    pipeline_microbatches: int = 1
    graph_capture_mode: str = "none"
    graph_capture_keys: tuple[int, ...] = ()
    piecewise_capture_keys: tuple[int, ...] = ()
    captured_execution_mode: str = ""
    splitting_ops: tuple[str, ...] = ()
    kv_block_size: int = 0
    moe_recipe: str = "none"
    deepep_high_throughput: bool = False
    kernel_format: str = "auto"
    attention_policy: str = "auto"
    routing: tuple[tuple[str, Any], ...] = ()
    tensor_layouts: tuple[tuple[str, str], ...] = ()
    lowering_passes: tuple[str, ...] = ()
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    max_model_len: int = 32768
    block_size: int = 16
    enable_chunked_prefill: bool = True
    async_scheduling: bool = False
    multistream_overlap_shared_expert: bool = False
    enable_dbo: bool = False
    collective_startup_mode: str = "legacy"
    matrix_compute_policy: str = "auto"
    prefix_cache_mode: str = "private"
    prefix_read_mode: str = "auto"
    homogeneous_graph_reuse: str = "off"
    recover_ssm: bool = False
    enable_torch_compile: bool = False
    enable_static_kernel: bool = False
    enable_super_kernel: bool = False
    o_proj_tp: int = 1
    linear_proj_tp: int = 1
    lm_head_tp: int = 1
    redundant_experts_per_rank: int = 0
    torch_version: str | None = None
    torch_maca_version: str | None = None
    mcoplib_version: str | None = None
    vllm_version: str | None = None
    sglang_version: str | None = None
    triton_version: str | None = None
    kernel_provider: str | None = None
    metadata: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        mode = str(self.graph_capture_mode or "none").strip().lower()
        if mode not in GRAPH_CAPTURE_MODES:
            raise ModelingError(f"graph_capture_mode_invalid:{mode}")
        object.__setattr__(self, "graph_capture_mode", mode)
        object.__setattr__(self, "graph_capture_keys",
                           _capture_sizes(self.graph_capture_keys,
                                          "graph_capture_keys_invalid"))
        object.__setattr__(self, "piecewise_capture_keys",
                           _capture_sizes(self.piecewise_capture_keys,
                                          "piecewise_capture_keys_invalid"))
        for name, allowed in _SOFTWARE_MODES.items():
            value = str(getattr(self, name) or "").strip().lower()
            if name == "collective_startup_mode":
                value = runtime_features.COLLECTIVE_STARTUP_NORMALIZED.get(
                    value, value)
            if value not in allowed:
                raise ModelingError(f"{name}_unsupported:{value}")
            object.__setattr__(self, name, value)
        for name, (kind, minimum) in _SOFTWARE_SCALARS.items():
            value = getattr(self, name)
            if kind is int:
                value = _int(value, f"{name}_invalid", minimum=minimum)
            elif not isinstance(value, bool):
                raise ModelingError(f"{name}_invalid")
            object.__setattr__(self, name, value)
        if self.kernel_provider not in (
                None, "mcoplib", "source", "mixed", "unknown"):
            raise ModelingError(
                f"kernel_provider_invalid:{self.kernel_provider}")
        for name, count in (("o_proj_tp", self.o_proj_tp),
                            ("linear_proj_tp", self.linear_proj_tp),
                            ("lm_head_tp", self.lm_head_tp)):
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ModelingError(f"{name}_invalid")
        if isinstance(self.redundant_experts_per_rank, bool) \
                or not isinstance(self.redundant_experts_per_rank, int) \
                or self.redundant_experts_per_rank < 0:
            raise ModelingError("redundant_experts_per_rank_invalid")
        partition = tuple(int(item) for item in self.pp_layer_partition)
        if any(item < 1 for item in partition):
            raise ModelingError("pp_layer_partition_invalid")
        if partition and len(partition) != self.parallel.pp:
            raise ModelingError("pp_layer_partition_count_mismatch")
        object.__setattr__(self, "pp_layer_partition", partition)

    @classmethod
    def from_mapping(cls, value: Any) -> "Software":
        if value is None:
            return cls()
        raw = runtime_features.normalize_runtime_features(
            _mapping(value, "software_invalid"))
        allowed = {
            "parallel", "pp_layer_partition", "pipeline_microbatches",
            "graph_capture_mode", "graph_capture_keys", "piecewise_capture_keys",
            "captured_execution_mode", "splitting_ops", "kv_block_size",
            "moe_recipe", "deepep_high_throughput", "kernel_format",
            "attention_policy", "routing", "tensor_layouts", "lowering_passes",
            "max_num_seqs", "max_num_batched_tokens", "max_model_len",
            "block_size", "enable_chunked_prefill", "async_scheduling",
            "multistream_overlap_shared_expert", "enable_dbo",
            "collective_startup_mode", "matrix_compute_policy",
            "prefix_cache_mode", "prefix_read_mode", "homogeneous_graph_reuse",
            "recover_ssm", "enable_torch_compile", "enable_static_kernel",
            "enable_super_kernel", "o_proj_tp", "linear_proj_tp",
            "kda_proj_tp", "lm_head_tp", "redundant_experts_per_rank",
            "torch_version", "torch_maca_version", "mcoplib_version",
            "vllm_version", "sglang_version", "triton_version",
            "kernel_provider", "metadata", "compilation_config",
            "all2all_backend", "cudagraph_mode", "cudagraph_capture_sizes",
            "max_num_seqs", "enable_expert_parallel",
            "prefill_cp_plan", "decode_cp_plan",
        }
        # Parallel axis aliases are accepted on the runtime mapping itself and
        # folded into the explicit parallel block.
        parallel_raw = raw.get("parallel")
        parallel_raw = {} if parallel_raw is None else dict(
            _mapping(parallel_raw, "software.parallel_invalid"))
        for alias, canonical in PARALLEL_AXIS_ALIASES.items():
            if alias in raw:
                if canonical in parallel_raw and parallel_raw[canonical] != raw[alias]:
                    raise ModelingError(f"parallel_axis_conflict:{canonical}")
                parallel_raw[canonical] = raw.pop(alias)
        for switch in PARALLEL_SWITCHES:
            if switch in raw:
                parallel_raw[switch] = raw.pop(switch)
        raw["parallel"] = parallel_raw
        allowed -= set(PARALLEL_AXIS_ALIASES) | set(PARALLEL_SWITCHES)
        mode_raw = raw.pop("cudagraph_mode", None)
        sizes_raw = raw.pop("cudagraph_capture_sizes", None)
        if mode_raw is not None or sizes_raw is not None:
            raw.setdefault("compilation_config", {})
            if mode_raw is not None:
                raw["compilation_config"]["cudagraph_mode"] = mode_raw
            if sizes_raw is not None:
                raw["compilation_config"]["cudagraph_capture_sizes"] = sizes_raw
        raw.update(_compilation_fields(raw))
        raw.update(_all2all_fields(raw))
        raw.pop("compilation_config", None)
        raw.pop("all2all_backend", None)
        _unknown(raw, allowed, "runtime")
        parallel = ParallelSpec.from_mapping(
            raw.pop("parallel", {}) or {}, prefix="runtime.parallel")
        routing = raw.pop("routing", None)
        if routing is not None and not isinstance(routing, Mapping):
            raise ModelingError("runtime.routing_invalid")
        layouts = raw.pop("tensor_layouts", None)
        if layouts is not None and not isinstance(layouts, Mapping):
            raise ModelingError("runtime.tensor_layouts_invalid")
        lowering = raw.pop("lowering_passes", None)
        if lowering is not None and (
                not isinstance(lowering, (list, tuple))
                or any(not isinstance(item, str) for item in lowering)):
            raise ModelingError("runtime.lowering_passes_invalid")
        metadata = raw.pop("metadata", None)
        scalars = {key: raw[key] for key in _SOFTWARE_SCALARS if key in raw}
        modes = {key: raw[key] for key in _SOFTWARE_MODES if key in raw}
        string_fields = {
            key: raw[key] for key in (
                "captured_execution_mode", "kernel_provider", "torch_version",
                "torch_maca_version", "mcoplib_version", "vllm_version",
                "sglang_version", "triton_version") if key in raw}
        other = {
            key: raw[key] for key in (
                "o_proj_tp", "linear_proj_tp", "lm_head_tp",
                "redundant_experts_per_rank") if key in raw}
        return cls(
            parallel=parallel,
            pp_layer_partition=tuple(
                _int(item, "pp_layer_partition_invalid", minimum=1)
                for item in raw.get("pp_layer_partition", ())),
            graph_capture_mode=str(raw.get("graph_capture_mode", "none")),
            graph_capture_keys=_capture_sizes(
                raw.get("graph_capture_keys"), "graph_capture_keys_invalid"),
            piecewise_capture_keys=_capture_sizes(
                raw.get("piecewise_capture_keys"),
                "piecewise_capture_keys_invalid"),
            splitting_ops=tuple(str(item) for item in raw.get("splitting_ops", ())),
            deepep_high_throughput=bool(raw.get("deepep_high_throughput", False)),
            routing=tuple(sorted((str(key), value) for key, value in
                                 (routing or {}).items())),
            tensor_layouts=tuple(sorted(
                (str(key), str(item)) for key, item in (layouts or {}).items())),
            lowering_passes=tuple(str(item) for item in (lowering or ())),
            metadata=tuple(sorted((str(key), value) for key, value in
                                  (metadata or {}).items())),
            **scalars, **modes, **string_fields, **other,
        )

    def to_dict(self) -> dict[str, Any]:
        data = {item.name: getattr(self, item.name) for item in fields(self)}
        data["parallel"] = self.parallel.to_dict()
        data["routing"] = dict(self.routing)
        data["tensor_layouts"] = dict(self.tensor_layouts)
        data["metadata"] = dict(self.metadata)
        for key in ("graph_capture_keys", "piecewise_capture_keys",
                    "splitting_ops", "pp_layer_partition", "lowering_passes"):
            data[key] = list(data[key])
        return data


@dataclass(frozen=True)
class Case:
    """Five-key simulation input: machine / model / workload / runtime / slo."""

    machine: Hardware
    model: ModelSpec
    workload: WorkloadSpec
    runtime: Software = field(default_factory=Software)
    slo: SloSpec = field(default_factory=SloSpec)
    schema: str = SIM_CASE

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "machine": self.machine.to_dict(),
            "model": self.model.to_dict(),
            "workload": self.workload.to_dict(),
            "runtime": self.runtime.to_dict(),
            "slo": self.slo.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Case":
        return parse_case(data)

    @classmethod
    def from_contract(cls, value: ContractCase) -> "Case":
        """Build a sim Case from the shared five-key contract.

        The shared contract intentionally carries only coarse model geometry.
        A full ``ModelSpec`` requires ``model.config`` to declare the remaining
        dimensions; a missing declaration raises instead of being guessed.
        """
        if not isinstance(value, ContractCase):
            raise ModelingError("case_contract_required")
        config = dict(value.model.config or {})
        config.setdefault("name", value.model.name)
        if value.model.layers is not None:
            config.setdefault("layers", value.model.layers)
        if value.model.hidden_size is not None:
            config.setdefault("hidden_size", value.model.hidden_size)
        if value.model.num_heads is not None:
            config.setdefault("num_heads", value.model.num_heads)
        if value.model.dtype is not None:
            config.setdefault("activation_dtype", value.model.dtype)
        config.setdefault("attention", config.get("attention", "gqa"))
        config.setdefault("ffn", config.get("ffn", "dense"))
        missing = [key for key in
                   ("layers", "hidden_size", "num_heads", "intermediate_size",
                    "vocab_size") if key not in config]
        if missing:
            raise ModelingError(
                "case_contract_model_geometry_missing:" + ",".join(missing))
        model = ModelSpec.from_mapping(config)
        machine = value.machine
        if machine.devices is not None or machine.topology:
            declaration = dict(machine.topology or {})
            declaration.setdefault("sku", machine.sku)
            declaration.setdefault("name", machine.sku)
            if machine.devices is not None:
                declaration.setdefault("num_devices", len(machine.devices))
                declaration.setdefault(
                    "devices", [{"rank": rank} for rank in machine.devices])
            if machine.xcore_arch:
                assumptions = dict(declaration.get("assumptions") or {})
                assumptions.setdefault("xcore_arch", machine.xcore_arch)
                declaration["assumptions"] = assumptions
            hardware = Hardware.from_mapping(declaration)
        else:
            raise ModelingError("case_contract_machine_devices_required")
        workload_raw: dict[str, Any] = {}
        sim_workload = (value.workload.extra or {}).get("sim_workload")
        if isinstance(sim_workload, Mapping):
            workload = WorkloadSpec.from_mapping(dict(sim_workload))
        else:
            if value.workload.batch is not None and value.workload.input_len is not None \
                    and value.workload.output_len is not None:
                workload_raw = {
                    "num_requests": int(value.workload.batch),
                    "prompt_tokens": int(value.workload.input_len),
                    "output_tokens": int(value.workload.output_len),
                }
            workload = (WorkloadSpec.from_mapping(workload_raw)
                        if workload_raw else WorkloadSpec._pure_model_sentinel())
        runtime_raw = {
            key: getattr(value.runtime, key) for key in (
                "torch_version", "torch_maca_version", "mcoplib_version",
                "vllm_version", "sglang_version", "triton_version",
                "kernel_provider") if getattr(value.runtime, key) is not None}
        metadata = dict(value.runtime.extra or {})
        if value.runtime.observed_profile is None:
            lifted = (value.runtime.metadata or {}).get("observed_profile")
            if lifted is not None:
                metadata["observed_profile"] = lifted
        sim_software = metadata.pop("sim_software", None)
        if value.runtime.observed_profile is not None:
            observed_profile = dict(value.runtime.observed_profile)
            if observed_profile.get("schema") == OBSERVED_PROFILE:
                problems = validate_observed_profile(observed_profile)
                if problems:
                    raise ModelingError(
                        "case_observed_profile_invalid:" + "; ".join(problems))
            metadata["observed_profile"] = observed_profile
        if isinstance(sim_software, Mapping):
            runtime_raw = {**dict(sim_software), **runtime_raw}
        if metadata:
            runtime_raw["metadata"] = {
                **dict((sim_software or {}).get("metadata") or {}),
                **metadata}
        runtime = Software.from_mapping(runtime_raw)
        slo = SloSpec(
            ttft_ms=value.slo.ttft_ms, tpot_ms=value.slo.tpot_ms,
            e2e_ms=(value.slo.extra or {}).get("e2e_ms"))
        return cls(machine=hardware, model=model, workload=workload,
                   runtime=runtime, slo=slo)

    def to_contract(self) -> ContractCase:
        first = self.workload.requests[0] if self.workload.requests else None
        metadata = dict(self.runtime.metadata)
        observed = metadata.get("observed_profile")
        # "MACA" is a vendor family, not an xcore generation.  Only a profile
        # field carried through materialization may populate this key; an
        # absent declaration stays None rather than becoming a wrong concrete
        # value.
        xcore_arch = dict(self.machine.assumptions).get("xcore_arch") or None
        return ContractCase(
            machine=ContractMachine(
                sku=self.machine.sku,
                xcore_arch=xcore_arch,
                device_count=len(self.machine.dies),
                devices=[device.rank for device in self.machine.dies],
                topology=self.machine.to_dict(),
            ),
            model=ContractModel(
                name=self.model.name, family=self.model.attention,
                phase=None, config=_model_config(self.model),
                layers=self.model.layers,
                hidden_size=self.model.hidden_size,
                num_heads=self.model.num_heads,
                dtype=self.model.compute_dtype,
            ),
            workload=ContractWorkload(
                batch=len(self.workload.requests),
                input_len=(first.prompt_tokens if first else None),
                output_len=(first.output_tokens if first else None),
                concurrency=len(self.workload.requests),
                extra={"sim_workload": self.workload.to_dict()},
            ),
            runtime=ContractRuntime(
                torch_version=self.runtime.torch_version,
                torch_maca_version=self.runtime.torch_maca_version,
                mcoplib_version=self.runtime.mcoplib_version,
                vllm_version=self.runtime.vllm_version,
                sglang_version=self.runtime.sglang_version,
                triton_version=self.runtime.triton_version,
                kernel_provider=self.runtime.kernel_provider,
                observed_profile=(dict(observed) if isinstance(observed, Mapping)
                                  else None),
                extra={
                    **{key: value for key, value in metadata.items()
                       if key != "observed_profile"},
                    "sim_software": self.runtime.to_dict(),
                },
            ),
            slo=ContractSlo(ttft_ms=self.slo.ttft_ms,
                            tpot_ms=self.slo.tpot_ms,
                            extra=({"e2e_ms": self.slo.e2e_ms}
                                   if self.slo.e2e_ms is not None else {})),
        )

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not self.machine.dies:
            problems.append("machine has no devices")
        if self.runtime.parallel.world_size > len(self.machine.dies):
            problems.append(
                f"parallel world_size {self.runtime.parallel.world_size} exceeds "
                f"device count {len(self.machine.dies)}")
        try:
            self.runtime.parallel.validate(self.model,
                                           layer_partition=self.runtime.pp_layer_partition or None)
        except ModelingError as error:
            problems.append(str(error))
        if self.workload.requests:
            max_len = self.runtime.max_model_len
            for request in self.workload.requests:
                total = request.prompt_tokens + request.output_tokens
                if total > max_len:
                    problems.append(
                        f"request {request.request_id} length {total} exceeds "
                        f"max_model_len {max_len}")
                    break
        return problems




def _model_config(model: ModelSpec) -> dict[str, Any]:
    """Minimal round-trippable model declaration for the shared contract."""
    config: dict[str, Any] = {
        "name": model.name, "layers": model.layers,
        "hidden_size": model.hidden_size, "num_heads": model.num_heads,
        "head_dim": model.head_dim,
        "intermediate_size": model.intermediate_size,
        "vocab_size": model.vocab_size, "attention": model.attention,
        "ffn": model.ffn, "num_kv_heads": model.num_kv_heads,
        "activation_dtype": model.activation_dtype,
        "weight_dtype": model.weight_dtype, "kv_dtype": model.kv_dtype,
        "compute_dtype": model.compute_dtype, "norm_eps": model.norm_eps,
        "quantization": model.quantization, "num_experts": model.num_experts,
        "top_k": model.top_k,
        "moe_intermediate_size": model.moe_intermediate_size,
        "num_shared_experts": model.num_shared_experts,
        "tie_word_embeddings": model.tie_word_embeddings,
        "accounting_scope": model.accounting_scope,
    }
    if model.mla is not None:
        config["mla"] = model.mla.to_dict()
    if model.quant is not None:
        config["quant"] = model.quant.to_dict()
    if model.expert_routing:
        config["expert_routing"] = list(model.expert_routing)
    if model.layer_plans:
        config["layer_plans"] = [plan.to_dict() for plan in model.layer_plans]
    return config


def parse_case(value: Any) -> Case:
    """Parse a mapping, a sim Case, or the shared five-key contract."""
    if isinstance(value, Case):
        return value
    if isinstance(value, ContractCase):
        return Case.from_contract(value)
    raw = _mapping(value, "case_invalid")
    _unknown(raw, {"machine", "model", "workload", "runtime", "slo",
                   "schema"}, "case")
    missing = {"machine", "model", "workload"} - set(raw)
    if missing:
        raise ModelingError("case_missing_fields:" + ",".join(sorted(missing)))
    return Case(
        machine=Hardware.from_mapping(raw["machine"]),
        model=ModelSpec.from_mapping(raw["model"]),
        workload=WorkloadSpec.from_mapping(raw.get("workload") or {}),
        runtime=Software.from_mapping(raw.get("runtime")),
        slo=SloSpec.from_mapping(raw.get("slo")),
    )


__all__ = ["Case", "GRAPH_CAPTURE_MODES", "Software", "parse_case"]
