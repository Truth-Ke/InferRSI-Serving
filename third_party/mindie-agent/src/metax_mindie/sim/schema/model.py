"""Model, layer-plan, workload and SLO typed contracts.

[Role] Own Dense/GQA/MLA and Dense/MoE model semantics, request workloads and
  SLO records used by both predictive and normative paths.
[Invariants] ``hidden_size`` is the residual width; Q/O projection width may
  differ. KV heads are replicated when TP exceeds the KV-head count. Expert
  routing distributions are explicit or uniform. Revision/source fields are
  metadata and never change semantics.
[Timeouts & Locks] Pure validation; no I/O, locks or device probes.
[Side-Effect Policy] No filesystem, network or global mutation.
"""
from __future__ import annotations

from copy import deepcopy
import math
from dataclasses import dataclass, fields, replace
from typing import Any, Mapping, Sequence

from .common import (
    ModelingError, _int, _mapping, _metadata, _normalize_dtype,
    _positive_float, _unknown, dtype_bytes,
)
from .quant import QuantSpec, parse_quant
from .workload_validation import (
    _request_int, _validate_request, _validate_workload,
)

ZERO = 0
ZERO_FLOAT = 0.0


@dataclass(frozen=True)
class MlaSpec:
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    o_lora_rank: int = 0
    o_groups: int = 0
    index_topk: int = 0
    index_head_dim: int = 0
    index_n_heads: int = 0
    compress_ratio: int = 0
    sliding_window: int = 0
    mla_use_nope: bool = False

    @classmethod
    def from_mapping(cls, value: Any) -> "MlaSpec":
        raw = _mapping(value, "model.mla_invalid")
        allowed = {
            "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim",
            "qk_rope_head_dim", "v_head_dim", "qk_head_dim", "o_lora_rank",
            "o_groups", "index_topk", "index_head_dim", "index_n_heads",
            "compress_ratio", "sliding_window", "mla_use_nope",
        }
        _unknown(raw, allowed, "model.mla")
        result = cls(
            q_lora_rank=_int(raw.get("q_lora_rank") or 0,
                             "model.mla.q_lora_rank_invalid", minimum=0),
            kv_lora_rank=_int(raw.get("kv_lora_rank", 0),
                              "model.mla.kv_lora_rank_invalid", minimum=1),
            qk_nope_head_dim=_int(raw.get("qk_nope_head_dim", 0),
                                  "model.mla.qk_nope_invalid", minimum=1),
            qk_rope_head_dim=_int(raw.get("qk_rope_head_dim", 0),
                                  "model.mla.qk_rope_invalid", minimum=0),
            v_head_dim=_int(raw.get("v_head_dim", 0),
                            "model.mla.v_head_dim_invalid", minimum=1),
            o_lora_rank=_int(raw.get("o_lora_rank", 0),
                             "model.mla.o_lora_rank_invalid", minimum=0),
            o_groups=_int(raw.get("o_groups", 0),
                          "model.mla.o_groups_invalid", minimum=0),
            index_topk=_int(raw.get("index_topk", 0),
                            "model.mla.index_topk_invalid", minimum=0),
            index_head_dim=_int(raw.get("index_head_dim", 0),
                                "model.mla.index_head_dim_invalid", minimum=0),
            index_n_heads=_int(raw.get("index_n_heads", 0),
                               "model.mla.index_n_heads_invalid", minimum=0),
            compress_ratio=_int(raw.get("compress_ratio", 0),
                                "model.mla.compress_ratio_invalid", minimum=0),
            sliding_window=_int(raw.get("sliding_window", 0),
                                "model.mla.sliding_window_invalid", minimum=0),
            mla_use_nope=bool(raw.get("mla_use_nope", False)),
        )
        declared = raw.get("qk_head_dim")
        if declared is not None:
            declared_width = _int(declared, "model.mla.qk_head_dim_invalid",
                                  minimum=1)
            if declared_width != result.qk_head_dim:
                raise ModelingError(
                    f"model.mla.qk_head_dim_conflict:"
                    f"{declared_width}!={result.qk_head_dim}")
        return result

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def to_dict(self) -> dict[str, Any]:
        data = {key: getattr(self, key) for key in self.__dataclass_fields__}
        data["qk_head_dim"] = self.qk_head_dim
        return data


#: HuggingFace config keys that carry sim geometry.  Other config keys
#: (versions, rope scaling, training flags, token ids) are not model geometry
#: and are intentionally not copied into a declaration.
HF_CONFIG_SEMANTIC_FIELDS = frozenset({
    "name", "hidden_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "head_dim", "intermediate_size", "vocab_size",
    "rms_norm_eps", "tie_word_embeddings", "dtype", "torch_dtype",
    "attention", "ffn", "num_experts", "n_routed_experts",
    "num_experts_per_tok", "moe_intermediate_size", "moe_inter_dim",
    "num_shared_experts", "n_shared_experts", "q_lora_rank", "kv_lora_rank",
    "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "o_lora_rank",
    "o_groups", "index_topk", "index_head_dim", "index_n_heads",
    "compress_ratio", "sliding_window", "mla_use_nope", "quantization_config",
})
_MLA_HF_FIELDS = (
    "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
    "v_head_dim",
)
#: ModelSpec outputs that are document bookkeeping, not declaration input.
#: ``to_declaration`` strips these so ``from_mapping`` can consume the result.
_DECLARATION_OMITTED_FIELDS = frozenset({
    "expert_routing_source", "state_bytes_per_request", "catalog_facts",
    "body_layers",
})
_HF_DTYPE_ALIASES = {
    "float16": "fp16", "half": "fp16", "bfloat16": "bf16",
    "float32": "fp32", "float": "fp32",
}


def _hf_dtype_text(value: Any) -> str:
    text = str(value).strip().lower()
    if text.startswith("torch."):
        text = text[len("torch."):]
    return _HF_DTYPE_ALIASES.get(text, text)

INDEXER_TYPE_ALIASES = {
    "": "none", "none": "none", "disabled": "none",
    "per_layer": "full", "per-layer": "full", "perlayer": "full",
    "full": "full", "shared": "shared", "c4": "c4",
}
INDEXER_TYPES = frozenset({"none", "c4", "full", "shared"})
Q_OUTPUT_GATE_KINDS = frozenset({"none", "elementwise", "headwise"})
Q_GATE_PROJECTIONS = frozenset({"packed_q", "separate"})
KV_CACHE_PLANES = 2
DEFAULT_NORM_EPS = 1e-6
ACCOUNTING_SCOPES = frozenset({"text_backbone", "full_checkpoint"})


@dataclass(frozen=True)
class LayerPlan:
    """One declared layer's attention/FFN geometry.

    Defaults preserve a plain GQA dense layer.  Every field is a declaration:
    no field selects a vendor kernel or a latency.
    """

    index: int
    attention: str = "gqa"
    ffn: str = "dense"
    compress_ratio: int = 0
    indexer: bool = False
    window: int = 0
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0
    intermediate_size: int = 0
    num_experts: int = 0
    top_k: int = 0
    moe_intermediate_size: int = 0
    num_shared_experts: int = 0
    linear_heads: int = 0
    linear_head_dim: int = 0
    conv_kernel: int = 0
    state_bytes: float = 0.0
    mtp: bool = False
    architecture: str = "gqa"
    indexer_type: str = "none"
    candidate_filter: bool = False
    o_lora_rank: int = 0
    o_groups: int = 0
    mla_variant: str = "none"
    mla_output_gate: bool = False
    mla_qkv_a_gate_fused: bool = False
    mla_use_nope: bool = False
    index_share_for_mtp_iteration: bool = False
    q_output_gate: bool = False
    q_output_gate_kind: str | None = None
    q_gate_projection: str = "packed_q"
    noncausal_attention: bool = False
    expert_latent_size: int = 0
    expert_latent_norm_position: str = "pre"
    router_input_size: int = 0
    router_mode: str = "softmax"
    router_dtype: str = ""
    router_output_dtype: str = ""
    router_precast_weight_copy: bool = False
    router_norm_topk: bool = False
    router_groups: int = 0
    router_group_topk: int = 0
    shared_intermediate_size: int = 0
    shared_expert_gate: bool = False
    linear_key_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_heads: int = 0
    packed_input_projection: bool = False
    gate_rank: int = 0
    projection_dtype: str = ""
    conv_width: int = 0
    recurrent_state_elements: int = 0
    recurrent_state_dtype: str = "fp32"
    kda_gate_lower_bound: float | None = None
    conv_state_elements: int = 0
    conv_state_dtype: str = "bf16"
    kv_cache_elements: int = 0
    kv_owner_layer_id: int = -1
    owns_long_kv: bool = False
    index_k_owner_layer_id: int = -1
    owns_index_k: bool = False
    topk_owner_layer_id: int = -1
    owns_topk: bool = False
    owns_candidate_blocks: bool = False
    candidate_source_layer_id: int = -1
    index_source_layer_id: int = -1
    index_source_status: str = "exact"
    hyper_connections: bool = False
    hc_mult: int = 0
    hc_sinkhorn_iters: int = 0
    hc_lowrank: int = ZERO
    residual_block_size: int = 0
    native_layer_id: int = -1
    scope: str = "body"
    cache_kind: str = "dense"
    compressor_kind: str = "none"
    compressor_width: int = 1
    compressor_state_rows: int = 0
    compressor_norm_dtype: str = "bf16"
    index_input: str = "hidden"
    index_query_per_layer: bool = False
    index_heads: int = 0
    index_dim: int = 0
    index_topk: int = 0
    index_kpool: int = 1
    index_kpool_compress: bool = False
    index_kpool_always_select_tail: bool = False
    candidate_block_size: int = 1
    candidate_topk_blocks: int = 0
    qk_norm: bool = False
    ffn_activation: str = "silu"
    swiglu_limit: float = 0.0
    swiglu_shared_limit: float = 0.0
    swiglu_alpha: float = 1.0
    swiglu_beta: float = 0.0
    activation_situ_beta: float = 1.0
    activation_situ_linear_beta: float | None = None
    routed_scaling_factor: float = 1.0
    router_noaux_tc: bool = False
    k_eq_v: bool = False
    kda_batch_chunk_norm: bool = False

    def __post_init__(self) -> None:
        raw = str(self.indexer_type if self.indexer_type is not None else "").strip().lower()
        role = INDEXER_TYPE_ALIASES.get(raw)
        if role is None:
            raise ModelingError(f"layer_plan_indexer_type_unknown:{raw}")
        if role != self.indexer_type:
            object.__setattr__(self, "indexer_type", role)
        kind = self.q_output_gate_kind
        if kind is None or (kind == "none" and self.q_output_gate):
            kind = "headwise" if self.q_output_gate else "none"
        if kind not in Q_OUTPUT_GATE_KINDS:
            raise ModelingError(f"layer_plan_q_output_gate_kind_unknown:{kind}")
        projection = str(self.q_gate_projection or "packed_q")
        if projection not in Q_GATE_PROJECTIONS:
            raise ModelingError(
                f"layer_plan_q_gate_projection_unknown:{projection}")
        if kind == "none" and projection != "packed_q":
            raise ModelingError("layer_plan_q_gate_projection_requires_gate")
        object.__setattr__(self, "q_output_gate_kind", kind)
        object.__setattr__(self, "q_gate_projection", projection)
        object.__setattr__(self, "q_output_gate", kind != "none")

    @property
    def q_gate_separate(self) -> bool:
        return bool(self.q_output_gate and self.q_gate_projection == "separate")

    @property
    def indexer_executes(self) -> bool:
        return bool(self.indexer)

    @property
    def mla_do_rope(self) -> bool:
        return bool(self.qk_rope_head_dim > 0 and not self.mla_use_nope)

    @property
    def cache_row_elements(self) -> int:
        if self.kv_cache_elements:
            return int(self.kv_cache_elements)
        if self.attention == "mla":
            return int(self.kv_lora_rank + self.qk_rope_head_dim)
        return int(KV_CACHE_PLANES * self.num_kv_heads * self.head_dim)

    @property
    def state_bytes_total(self) -> float:
        return (float(self.recurrent_state_elements)
                * float(dtype_bytes(self.recurrent_state_dtype))
                + float(self.conv_state_elements)
                * float(dtype_bytes(self.conv_state_dtype)))

    def to_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in self.__dataclass_fields__}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    layers: int
    hidden_size: int
    num_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    attention: str = "gqa"
    ffn: str = "dense"
    num_kv_heads: int = 0
    activation_dtype: str = "bf16"
    weight_dtype: str = "bf16"
    kv_dtype: str = "bf16"
    compute_dtype: str = "bf16"
    norm_eps: float = DEFAULT_NORM_EPS
    quantization: str = "none"
    num_experts: int = 0
    top_k: int = 0
    moe_intermediate_size: int = 0
    num_shared_experts: int = 0
    expert_routing: tuple[float, ...] = ()
    expert_routing_source: str = "declared"
    mla: MlaSpec | None = None
    tie_word_embeddings: bool = False
    layer_plans: tuple[LayerPlan, ...] = ()
    state_bytes_per_request: float = 0.0
    catalog_facts: tuple[tuple[str, Any], ...] = ()
    metadata: tuple[tuple[str, Any], ...] = ()
    quant: QuantSpec | None = None
    body_layers: int = 0
    accounting_scope: str = "text_backbone"

    def __post_init__(self) -> None:
        scope = str(self.accounting_scope or "text_backbone")
        if scope not in ACCOUNTING_SCOPES:
            raise ModelingError(f"model_accounting_scope_unknown:{scope}")
        if scope != self.accounting_scope:
            object.__setattr__(self, "accounting_scope", scope)
        if self.layers < 1 or self.hidden_size < 1 or self.num_heads < 1 \
                or self.head_dim < 1 or self.intermediate_size < 1 \
                or self.vocab_size < 1:
            raise ModelingError("model_core_geometry_must_be_positive")
        if self.attention not in {"gqa", "mla", "mha", "mqa"}:
            raise ModelingError(f"model.attention_unsupported:{self.attention}")
        if self.ffn not in {"dense", "moe"}:
            raise ModelingError(f"model.ffn_unsupported:{self.ffn}")
        if self.ffn == "moe":
            if self.num_experts < 2 or not (1 <= self.top_k <= self.num_experts) \
                    or self.moe_intermediate_size < 1:
                raise ModelingError("model.moe_configuration_invalid")
        if self.attention == "mla" and self.mla is None:
            raise ModelingError("model.mla_required")

    @staticmethod
    def canonical_fields(value: Any) -> dict:
        raw = _mapping(value, "model_invalid")
        aliases = {
            "n_layers": "layers", "num_hidden_layers": "layers",
            "d_model": "hidden_size", "hidden_dim": "hidden_size",
            "n_heads": "num_heads", "num_attention_heads": "num_heads",
            "n_kv_heads": "num_kv_heads", "num_key_value_heads": "num_kv_heads",
            "d_head": "head_dim", "ffn_dim": "intermediate_size",
            "ffn_intermediate_size": "intermediate_size", "n_experts": "num_experts",
            "n_routed_experts": "num_experts", "num_experts_per_tok": "top_k",
            "moe_inter_dim": "moe_intermediate_size", "dtype": "activation_dtype",
            "attention_type": "attention", "ffn_type": "ffn",
            "rms_norm_eps": "norm_eps",
        }
        result = {}
        for key, item in raw.items():
            name = aliases.get(key, key)
            if name in result and result[name] != item:
                raise ModelingError(f"model_field_alias_conflict:{name}")
            result[name] = item
        return result

    @classmethod
    def from_mapping(cls, value: Any) -> "ModelSpec":
        value = _mapping(value, "model_invalid")
        if "hf_config" in value or "model_type" in value or "architectures" in value:
            raise ModelingError("model_hf_config_requires_catalog_adapter")
        raw = dict(cls.canonical_fields(value))
        if "catalog_key" in raw or "model_catalog_key" in raw or "preset" in raw:
            raise ModelingError("model_catalog_key_requires_catalog_adapter")
        if not raw.get("layer_plans"):
            # A declaration-shaped ``to_dict`` carries an empty layer_plans
            # list; it means "derive the plans", not "explicit plans absent".
            raw.pop("layer_plans", None)
        if "layer_plans" in raw:
            from .serialization import explicit_model
            return explicit_model(raw)
        allowed = {
            "name", "layers", "hidden_size", "num_heads", "num_attention_heads",
            "head_dim", "num_kv_heads", "num_key_value_heads",
            "intermediate_size", "ffn_intermediate_size", "vocab_size",
            "attention", "ffn", "architecture", "activation_dtype",
            "weight_dtype", "kv_dtype", "compute_dtype", "quantization",
            "num_experts", "n_routed_experts", "top_k",
            "moe_intermediate_size", "num_shared_experts", "expert_routing",
            "expert_routing_histogram", "expert_routing_distribution", "mla",
            "tie_word_embeddings", "metadata", "accounting_scope",
            "n_layers", "num_hidden_layers", "d_model", "hidden_dim",
            "n_heads", "n_kv_heads", "d_head", "ffn_dim", "n_experts",
            "num_experts_per_tok", "moe_inter_dim", "dtype", "attention_type",
            "ffn_type", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim",
            "qk_rope_head_dim", "v_head_dim", "o_lora_rank", "o_groups",
            "index_topk", "index_head_dim", "index_n_heads", "compress_ratio",
            "sliding_window", "norm_eps", "layer_plans", "layer_overrides",
            "quant", "expert_routing_source", "state_bytes_per_request",
            "catalog_facts", "body_layers",
        }
        _unknown(raw, allowed, "model")
        architecture = str(raw.get("architecture", "")).strip().lower()
        attention = str(raw.get("attention", "")).strip().lower()
        ffn = str(raw.get("ffn", "")).strip().lower()
        if architecture == "mla+moe":
            attention, ffn = "mla", "moe"
        elif architecture in {"dense", "gqa", "mla", "moe"}:
            if architecture == "mla":
                attention = "mla"
            elif architecture == "moe":
                ffn = "moe"
            elif architecture in {"dense", "gqa"}:
                attention = attention or "gqa"
        elif architecture:
            raise ModelingError(f"architecture_requires_layer_plans:{architecture}")
        attention = attention or "gqa"
        ffn = ffn or ("moe" if raw.get("num_experts") else "dense")
        if attention not in {"gqa", "mla", "mha", "mqa"}:
            raise ModelingError(f"model.attention_unsupported:{attention}")
        if ffn not in {"dense", "moe"}:
            raise ModelingError(f"model.ffn_unsupported:{ffn}")
        hidden = _int(raw.get("hidden_size"), "model.hidden_size_required", minimum=1)
        heads = _int(raw.get("num_heads", raw.get("num_attention_heads")),
                     "model.num_heads_required", minimum=1)
        head_default = hidden // heads if hidden % heads == 0 else 0
        head_dim = _int(raw.get("head_dim", head_default),
                        "model.head_dim_required", minimum=1)
        num_kv_heads = _int(
            raw.get("num_kv_heads", raw.get("num_key_value_heads", heads)),
            "model.num_kv_heads_invalid", minimum=1)
        if attention == "gqa" and heads % num_kv_heads != 0:
            raise ModelingError(
                f"model.gqa_group_not_integral:{heads}%{num_kv_heads}")
        mla_raw = raw.get("mla")
        if mla_raw is None and any(
                key in raw for key in ("q_lora_rank", "kv_lora_rank",
                                       "qk_nope_head_dim", "v_head_dim")):
            mla_raw = {key: raw[key] for key in (
                "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim",
                "qk_rope_head_dim", "v_head_dim", "o_lora_rank", "o_groups",
                "index_topk", "index_head_dim", "index_n_heads",
                "compress_ratio", "sliding_window") if key in raw}
        mla = MlaSpec.from_mapping(mla_raw) if mla_raw is not None else None
        if attention == "mla" and mla is None:
            raise ModelingError("model.mla_required")
        quantization_raw = raw.get("quantization", "none")
        if isinstance(quantization_raw, Mapping):
            quantization = str(
                quantization_raw.get("weight",
                                     quantization_raw.get("name", "none"))).strip().lower()
        else:
            quantization = str(quantization_raw).strip().lower()
        quant = parse_quant(raw["quant"]) if raw.get("quant") else None
        if quant is None and quantization not in {"none", ""}:
            quant = parse_quant(quantization)
        weight_default = quant.weight_format if quant else _quant_weight_dtype(quantization)
        activation_default = quant.activation_format if quant else _quant_activation_dtype(quantization)
        weight_dtype = _normalize_dtype(
            raw.get("weight_dtype", weight_default), "model.weight_dtype_invalid")
        activation_dtype = _normalize_dtype(
            raw.get("activation_dtype", activation_default),
            "model.activation_dtype_invalid")
        kv_dtype = _normalize_dtype(
            raw.get("kv_dtype", quant.kv_dtype if quant else "bf16"),
            "model.kv_dtype_invalid")
        compute_dtype = _normalize_dtype(
            raw.get("compute_dtype", activation_dtype), "model.compute_dtype_invalid")
        layers = _int(raw.get("layers"), "model.layers_required", minimum=1)
        intermediate = _int(
            raw.get("intermediate_size", raw.get("ffn_intermediate_size")),
            "model.intermediate_size_required", minimum=1)
        vocab = _int(raw.get("vocab_size"), "model.vocab_size_required", minimum=1)
        experts = _int(raw.get("num_experts", raw.get("n_routed_experts", 0)),
                       "model.num_experts_invalid")
        top_k = _int(raw.get("top_k", 0), "model.top_k_invalid")
        moe_intermediate = _int(raw.get("moe_intermediate_size", 0),
                                "model.moe_intermediate_invalid")
        shared = _int(raw.get("num_shared_experts", 0),
                      "model.shared_experts_invalid")
        if ffn == "moe" and (experts < 2 or top_k < 1 or top_k > experts
                             or moe_intermediate < 1):
            raise ModelingError("model.moe_configuration_invalid")
        routing, routing_source = _parse_routing(raw, experts)
        catalog_facts_raw = raw.get("catalog_facts") or {}
        if isinstance(catalog_facts_raw, Mapping):
            catalog_facts = tuple(sorted(
                ((str(key), item) for key, item in catalog_facts_raw.items()),
                key=lambda item: item[0]))
        elif isinstance(catalog_facts_raw, Sequence) and not isinstance(
                catalog_facts_raw, (str, bytes)):
            catalog_facts = tuple(sorted(
                ((str(key), item) for key, item in catalog_facts_raw),
                key=lambda item: item[0]))
        else:
            raise ModelingError("model.catalog_facts_invalid")
        state_bytes = raw.get("state_bytes_per_request", 0.0)
        if isinstance(state_bytes, bool) or not isinstance(
                state_bytes, (int, float)) or not math.isfinite(
                    float(state_bytes)) or float(state_bytes) < 0:
            raise ModelingError("model.state_bytes_per_request_invalid")
        body_layers = _int(raw.get("body_layers", 0),
                           "model.body_layers_invalid", minimum=0)
        return cls(
            name=str(raw.get("name", "model")).strip(), layers=layers,
            hidden_size=hidden, num_heads=heads, head_dim=head_dim,
            intermediate_size=intermediate, vocab_size=vocab,
            attention=attention, ffn=ffn, num_kv_heads=num_kv_heads,
            activation_dtype=activation_dtype, weight_dtype=weight_dtype,
            kv_dtype=kv_dtype, compute_dtype=compute_dtype,
            quantization=quantization, num_experts=experts, top_k=top_k,
            moe_intermediate_size=moe_intermediate, num_shared_experts=shared,
            expert_routing=routing,
            expert_routing_source=str(raw.get(
                "expert_routing_source", routing_source)),
            mla=mla, norm_eps=float(raw.get("norm_eps", DEFAULT_NORM_EPS)),
            quant=quant,
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            metadata=_metadata(raw),
            state_bytes_per_request=float(state_bytes),
            catalog_facts=catalog_facts,
            body_layers=body_layers,
            accounting_scope=str(raw.get("accounting_scope", "text_backbone")),
        )

    @classmethod
    def from_hf_config(cls, value: Any, *, name: str | None = None,
                       quant: str | Mapping[str, Any] | None = None
                       ) -> "ModelSpec":
        """Adapt a declared HuggingFace ``config.json`` into a model declaration.

        Only the semantic geometry fields listed in
        :data:`HF_CONFIG_SEMANTIC_FIELDS` are read; non-geometry HF metadata is
        not inferred into the model.  Attention/FFN families are derived from
        declared fields (MLA latent widths, routed-expert counts, KV heads),
        never from a model name.  A quantized HF config requires an explicit
        ``quant`` declaration because the HF block does not carry MACA kernel
        formats; it is refused rather than silently treated as bf16.
        """
        raw = _mapping(value, "hf_config_invalid")
        if "hf_config" in raw:
            raw = _mapping(raw["hf_config"], "hf_config_invalid")
        selected = {key: raw[key] for key in HF_CONFIG_SEMANTIC_FIELDS
                    if key in raw}
        canonical = cls.canonical_fields(selected)
        # Fields whose HF spelling differs from the sim declaration spelling
        # are handled here and must not reach ``from_mapping`` as unknowns.
        if "n_shared_experts" in raw:
            canonical.setdefault("num_shared_experts", raw["n_shared_experts"])
        quant_config = raw.get("quantization_config")
        if quant_config is not None and quant is None:
            raise ModelingError(
                "hf_config_quantization_requires_quant_override")
        if quant is not None:
            canonical["quant"] = quant
        declared_dtype = selected.get("torch_dtype", selected.get("dtype"))
        if declared_dtype is not None:
            dtype = _hf_dtype_text(declared_dtype)
            existing = canonical.get("activation_dtype")
            if existing is not None and _hf_dtype_text(existing) != dtype:
                raise ModelingError(
                    f"hf_config_dtype_conflict:{existing}!={dtype}")
            canonical["activation_dtype"] = dtype
            if quant is None:
                # torch_dtype is the storage/activation precision only when
                # no explicit quant format supplies the weight precision.
                canonical.setdefault("weight_dtype", dtype)
            canonical.setdefault("compute_dtype", dtype)
            canonical.setdefault("kv_dtype", dtype)
        for key in ("torch_dtype", "quantization_config", "n_shared_experts"):
            canonical.pop(key, None)
        experts = canonical.get("num_experts", 0)
        try:
            experts = int(experts or 0)
        except (TypeError, ValueError) as exc:
            raise ModelingError("hf_config_experts_invalid") from exc
        canonical.setdefault("ffn", "moe" if experts > 1 else "dense")
        heads = canonical.get("num_heads")
        kv_heads = canonical.get("num_kv_heads")
        try:
            heads = None if heads is None else int(heads)
            kv_heads = None if kv_heads is None else int(kv_heads)
        except (TypeError, ValueError) as exc:
            raise ModelingError("hf_config_head_count_invalid") from exc
        if any(key in raw for key in _MLA_HF_FIELDS):
            attention = "mla"
        elif heads is not None and kv_heads is not None:
            attention = ("mqa" if kv_heads == 1 and heads > 1
                         else "gqa" if kv_heads < heads else "mha")
        else:
            attention = "mha"
        canonical.setdefault("attention", attention)
        canonical.setdefault(
            "name", str(name or raw.get("model_type") or "model"))
        model = cls.from_mapping(canonical)
        architectures = raw.get("architectures")
        if isinstance(architectures, str):
            architectures = (architectures,)
        elif architectures is not None:
            if not isinstance(architectures, Sequence) or isinstance(
                    architectures, (bytes, bytearray)):
                raise ModelingError("hf_config_architectures_invalid")
            architectures = tuple(str(item) for item in architectures)
        facts: list[tuple[str, Any]] = []
        if architectures:
            facts.append(("hf.architectures", architectures))
        if raw.get("model_type") is not None:
            facts.append(("hf.model_type", str(raw["model_type"])))
        return replace(model, catalog_facts=tuple(facts))

    @property
    def attention_label(self) -> str:
        return self.attention

    def to_declaration(self) -> dict[str, Any]:
        """Return the declaration-shaped mapping ``from_mapping`` consumes.

        ``to_dict`` is the round-trip document form (it carries document-only
        bookkeeping and an empty ``layer_plans`` list).  This projection keeps
        non-empty explicit layer plans and drops only the bookkeeping fields.
        """
        data = self.to_dict()
        for key in _DECLARATION_OMITTED_FIELDS:
            data.pop(key, None)
        if not data.get("layer_plans"):
            data.pop("layer_plans", None)
        return data

    def to_dict(self) -> dict[str, Any]:
        data = {item.name: getattr(self, item.name) for item in fields(self)}
        data["metadata"] = {key: deepcopy(value) for key, value in self.metadata}
        data["catalog_facts"] = {key: deepcopy(value) for key, value in self.catalog_facts}
        data["layer_plans"] = [plan.to_dict() for plan in self.layer_plans]
        data["mla"] = None if self.mla is None else self.mla.to_dict()
        data["quant"] = None if self.quant is None else self.quant.to_dict()
        return data


@dataclass(frozen=True)
class SloSpec:
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    itl_ms: float | None = None
    e2e_ms: float | None = None

    @classmethod
    def from_mapping(cls, value: Any) -> "SloSpec":
        if value is None:
            return cls()
        raw = _mapping(value, "slo_invalid")
        _unknown(raw, {"ttft_ms", "tpot_ms", "itl_ms", "e2e_ms"}, "slo")
        return cls(
            ttft_ms=_optional_positive(raw.get("ttft_ms"), "slo.ttft_invalid"),
            tpot_ms=_optional_positive(raw.get("tpot_ms"), "slo.tpot_invalid"),
            itl_ms=_optional_positive(raw.get("itl_ms"), "slo.itl_invalid"),
            e2e_ms=_optional_positive(raw.get("e2e_ms"), "slo.e2e_invalid"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"ttft_ms": self.ttft_ms, "tpot_ms": self.tpot_ms,
                "itl_ms": self.itl_ms, "e2e_ms": self.e2e_ms}


def _optional_positive(value: Any, reason: str) -> float | None:
    if value is None:
        return None
    return _positive_float(value, reason)


@dataclass(frozen=True)
class RequestSpec:
    request_id: str
    arrival_ms: float
    prompt_tokens: int
    output_tokens: int
    prefix_tokens: int = 0
    priority: int = 0
    text_prompt_tokens: int = 0
    media_tokens: int = 0
    media_encoded: bool = False
    chain_id: int = 0
    gap_ms: float = 0.0
    prefix_cache_key: str = ""

    def __post_init__(self) -> None:
        arrival, gap = _validate_request(self)
        object.__setattr__(self, "arrival_ms", arrival)
        object.__setattr__(self, "gap_ms", gap)

    @classmethod
    def from_mapping(cls, value: Any, index: int) -> "RequestSpec":
        raw = _mapping(value, f"workload.requests[{index}]_invalid")
        _unknown(raw, {
            "id", "request_id", "arrival_ms", "prompt_tokens", "prompt_len",
            "text_tokens", "media_tokens", "media_encoded", "output_tokens",
            "output_len", "prefix_tokens", "prefix_len", "priority",
            "chain_id", "gap_ms", "text_prompt_tokens", "prefix_cache_key",
        }, "workload.request")
        request_id = raw.get("request_id", raw.get("id", f"r{index}"))
        text_prompt = _request_int(
            "prompt_tokens",
            raw.get("text_prompt_tokens",
                    raw.get("text_tokens",
                            raw.get("prompt_tokens", raw.get("prompt_len")))),
            reason="workload", minimum=0)
        media_tokens = _request_int("media_tokens",
                                    raw.get("media_tokens", 0), reason="workload")
        prompt = text_prompt + media_tokens
        if ("text_prompt_tokens" in raw or "text_tokens" in raw) \
                and "prompt_tokens" in raw:
            if _request_int("prompt_tokens", raw["prompt_tokens"],
                            minimum=1, reason="workload") != prompt:
                raise ModelingError("workload.text_media_prompt_mismatch")
        return cls(
            request_id=request_id,
            arrival_ms=raw.get("arrival_ms", ZERO_FLOAT), prompt_tokens=prompt,
            output_tokens=raw.get("output_tokens", raw.get("output_len")),
            prefix_tokens=raw.get("prefix_tokens", raw.get("prefix_len", ZERO)),
            priority=raw.get("priority", ZERO),
            text_prompt_tokens=text_prompt, media_tokens=media_tokens,
            media_encoded=raw.get("media_encoded", False),
            chain_id=raw.get("chain_id", ZERO), gap_ms=raw.get("gap_ms", ZERO_FLOAT),
            prefix_cache_key=raw.get("prefix_cache_key", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id, "arrival_ms": self.arrival_ms,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "prefix_tokens": self.prefix_tokens, "priority": self.priority,
            "text_prompt_tokens": self.prompt_tokens - self.media_tokens,
            "media_tokens": self.media_tokens,
            "media_encoded": self.media_encoded,
            "chain_id": self.chain_id, "gap_ms": self.gap_ms,
            "prefix_cache_key": self.prefix_cache_key,
        }


@dataclass(frozen=True)
class WorkloadSpec:
    requests: tuple[RequestSpec, ...]
    synthetic: bool = False
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        requests, metadata = _validate_workload(self)
        object.__setattr__(self, "requests", requests)
        object.__setattr__(self, "metadata", metadata)

    @classmethod
    def _pure_model_sentinel(cls) -> "WorkloadSpec":
        """Represent absent workload geometry only for pure-model parsing."""
        sentinel = object.__new__(cls)
        object.__setattr__(sentinel, "requests", ())
        object.__setattr__(sentinel, "synthetic", False)
        object.__setattr__(sentinel, "metadata", ())
        return sentinel

    @classmethod
    def from_mapping(cls, value: Any) -> "WorkloadSpec":
        raw = _mapping(value, "workload_invalid")
        _unknown(raw, {
            "requests", "num_requests", "prompt_tokens", "prompt_len",
            "output_tokens", "output_len", "arrival_interval_ms",
            "prefix_tokens", "synthetic",
        }, "workload")
        if raw.get("requests") is not None:
            items = raw["requests"]
            if not isinstance(items, Sequence) or isinstance(items, (str, bytes)) \
                    or not items:
                raise ModelingError("workload.requests_invalid")
            requests = tuple(RequestSpec.from_mapping(item, i)
                             for i, item in enumerate(items))
            synthetic = bool(raw.get("synthetic", False))
        else:
            count = _int(raw.get("num_requests"),
                         "workload.num_requests_required", minimum=1)
            prompts = _lengths(raw.get("prompt_tokens", raw.get("prompt_len")),
                               count, "workload.prompt_tokens_invalid")
            outputs = _lengths(raw.get("output_tokens", raw.get("output_len")),
                               count, "workload.output_tokens_invalid")
            prefixes = _lengths(raw.get("prefix_tokens", 0), count,
                                "workload.prefix_tokens_invalid", minimum=0)
            interval = _positive_float(raw.get("arrival_interval_ms", 0.0),
                                       "workload.arrival_interval_invalid",
                                       allow_zero=True)
            requests = tuple(
                RequestSpec(f"r{i}", i * interval, prompts[i], outputs[i], prefixes[i])
                for i in range(count))
            synthetic = bool(raw.get("synthetic", True))
        return cls(requests=requests, synthetic=synthetic, metadata=_metadata(raw))

    def to_dict(self) -> dict[str, Any]:
        return {
            "requests": [request.to_dict() for request in self.requests],
            "num_requests": len(self.requests),
            "synthetic": self.synthetic,
            "metadata": dict(self.metadata),
        }


def _lengths(value: Any, count: int, reason: str, *, minimum: int = 1) -> list[int]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != count:
            raise ModelingError(f"{reason}:length")
        return [_int(item, reason, minimum=minimum) for item in value]
    return [_int(value, reason, minimum=minimum)] * count


def _quant_weight_dtype(quantization: str) -> str:
    q = str(quantization or "").lower()
    if q in {"fp8", "w8a8_fp8", "fp8_e4m3"}:
        return "fp8"
    if q in {"int8", "w8a8"}:
        return "int8"
    if q in {"int4", "awq", "gptq"}:
        return "int4"
    if q in {"mxfp8", "mxfp4", "mx_fp8", "mx_fp4"}:
        return q
    return "bf16"


def _quant_activation_dtype(quantization: str) -> str:
    q = str(quantization or "").lower()
    if "mxfp8" in q:
        return "mxfp8"
    if "fp8" in q:
        return "fp8"
    if "int8" in q or q == "w8a8":
        return "int8"
    return "bf16"


def _parse_routing(raw: Mapping[str, Any], experts: int) -> tuple[tuple[float, ...], str]:
    value = raw.get("expert_routing", raw.get("expert_routing_histogram"))
    if value is None:
        return (), "uniform"
    if isinstance(value, Mapping):
        entries = [float(value.get(str(i), value.get(i, 0.0)))
                   for i in range(experts)]
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        entries = [float(item) for item in value]
    else:
        raise ModelingError("model.expert_routing_invalid")
    if len(entries) != experts or any(
            not math.isfinite(value) or value < 0 for value in entries):
        raise ModelingError("model.expert_routing_invalid")
    total = sum(entries)
    if total <= 0:
        return (), "uniform"
    return tuple(value / total for value in entries), "declared_histogram"


__all__ = [
    "ACCOUNTING_SCOPES", "DEFAULT_NORM_EPS", "INDEXER_TYPES",
    "KV_CACHE_PLANES", "LayerPlan", "MlaSpec", "ModelSpec", "RequestSpec",
    "SloSpec", "WorkloadSpec",
]
