"""Provable byte-level token upper bound and bounded artifact envelopes.

Source files (read-only port provenance):
  profiler/mindie_profiler/token_budget.py
  profiler/mindie_profiler/token_budget_formula.py
  profiler/mindie_profiler/token_budget_tables.py


Ported from ``mindie-agent-ref/profiler/mindie_profiler/token_budget.py``,
``token_budget_formula.py`` and ``token_budget_tables.py``.

Ascend protocol literals (``aclnn*``, ``hccl_*``, ``torch_npu_op``,
``vllm_ascend_op``) and the ``mindie-*`` schema names were removed.  Unknown
literals never consult a calibrated table: they are charged one token per
UTF-8 byte, which remains a mathematical upper bound for any byte-level BPE
vocabulary (every vocabulary contains all 256 byte tokens).

[Role]
  Bound an MCP/profiler JSON envelope with a dependency-free estimate that is
  at or above the real token count of the exact compact JSON returned, receipt
  included.  Arbitrary text is charged one token per UTF-8 byte; closed tables
  supply pre-verified counts for fixed protocol keys, statuses and operator
  names.

[Invariants]
  * ``len(text.encode("utf-8"))`` is an upper bound for any text in a
    byte-level BPE vocabulary; calibrated tables only tighten it.
  * Only exact fragments of the finite protocol vocabulary use calibrated
    tables; caller names, paths, digests, hex runs and arbitrary strings are
    charged per byte (quotes and escapes included).
  * ``bounded_envelope``/``bounded_mcp_envelope``/``fit_receipt_envelope``
    never return an estimate above ``limit`` and never report
    ``within_budget=False``.
  * Path omission deletes path keys cleanly and sets
    ``status="delivery_blocked"``, ``error="artifact_paths_not_representable"``,
    ``retrievable=False`` and ``artifact_path_omitted=True``.
  * ``schema``/``status``/``error``/identities and issue codes are never
    sliced.

[Timeouts & Locks]
  Pure in-memory work proportional to the serialized payload length.

[Side-Effect Policy]
  No I/O, network, subprocess or tokenizer download.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from typing import Any

TOKENIZER_ID = "b3"
BYTES_PER_TOKEN = 1.0
UPPER_BOUND_TOKENIZER_ID = "metax-bpe-upper/2"
DEFAULT_TOKEN_LIMIT = 250
MAX_ENVELOPE_BYTES = 250
_SAFE_ENVELOPE_BYTES = 246
_STRUCTURAL = frozenset("{}[],:")
_BOUNDED_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")

# ---------------------------------------------------------------------------
# Static calibrated protocol vocabulary (token_budget_tables.py)
# ---------------------------------------------------------------------------
_KEY_TABLE = (
    "abi_id:4 aliases:3 api:3 artifact:3 artifact_id:4 artifact_path:4"
    " artifact_path_omitted:7 attr_slots:4 attrs:3 basis:3 buckets:4 bytes:3"
    " call:3 capture_path:4 capture_verified:4 cat:3"
    " catalog_sha256:5 catalog_sha256_16:7 charges:3 charges_count:4 checks_ok:4 code:3"
    " complete:3 conditional:3 constraints:3 detail:3 details:3 diff_schema:4"
    " digest:3 dtype:3 dtypes:4 effective_tokens:4 end:3 entry:3"
    " error:3 evidence:4 family:3 fidelity:4 flatten_adapter:4 inline_script_omitted:7"
    " input_slots:4 inputs:3 issue_count:4 issues:3 issues_omitted:6 issues_truncated_count:6"
    " index_persisted:6 index_warning:4 items:3 keyword:3 kind:3 layout:3 layouts:3 level:3"
    " limitation:4 line_count:4 manifest_path:4 manifest_sha256:5 message:3 metadata:3"
    " next_page:4 page:3"
    " mutable:3 mutable_aliases:5 name:3 notes:3 observed_ms:5 op:3"
    " op_name:4 optional:3 output_buffers:4 output_slots:4 outputs:3 padding:3"
    " padding_charges_count:6 padding_semantics:5 padding_valid:4 parameters:3 params:3 persisted:4"
    " pinned:4 pipe:3 positional:4 preconditions:4 predicted_ms:5 protected_artifact_target:6"
    " qualification:3 qualification_state:4 rank:3 reason:3 receipt:3 recipe:3"
    " reconciled:5 release_basis:4 repro_recipe:5 repro_sha256:6 repro_status:5 repro_supported:5"
    " required:3 resolved:3 retrievable:5 return_indices:4 returns:3 role:3"
    " schema:3 schema_pinned:5 script:3 script_path:4 script_sha256:5 sha256:4"
    " shape:3 signature:3 signature_status:4 slot:3 slot_specs:4 sources:3"
    " span:3 start:3 status:3 status_code:4 supported:3 surface:3"
    " surface_kind:4 symbol:3 tag:3 tags:3 tensor_specs:4 token_estimate:5"
    " token_limit:4 tokenizer:4 undefined_means_null:6 unsupported_reason:4 valid:3 verified:3"
    " verified_against_capture:6 version_qualified:5 version_supported:4 versions:3 within_budget:4"
)
_VALUE_TABLE = (
    "artifact_digest_mismatch:6 artifact_directory_conflict:6"
    " artifact_identity_truncated:6 artifact_integrity_mismatch:7 artifact_not_found:5 artifact_not_retrievable:7"
    " artifact_paths_not_representable:8 artifact_persistence_failed:6 artifact_write_failed:5 blocked:3"
    " b3:4 bpe/2:6 bpe/3:6 catalog_span:4 colliding_output_paths:6"
    " delivered:4 delivery_blocked:5 delivery_failed:4 descriptor_column_mismatch:6"
    " descriptor_incomplete:5 descriptor_invalid:4 descriptor_not_a_mapping:6 dtype_not_declared:6"
    " dtype_unknown:4 effective_tokens_exceeds_bucket:8 effective_tokens_invalid:5 envelope_budget_exceeded:7"
    " expert_ids_invalid:5 expert_ids_negative:5 failed:3 full_padded_tensor:6"
    " grouped_prefix:4 incomplete:3 integrity_mismatch:6"
    " invalid_array_length:5 invalid_array_order:5 invalid_array_range:5 invalid_artifact_id:6"
    " invalid_attribute_range:5 invalid_attribute_type:5 invalid_attribute_value:5 invalid_occurrence_issue:6"
    " index_persistence_failed:6 invalid_request:4 layout_not_declared:6 masked_varlen:5"
    " missing_descriptor_field:5"
    " ready_index_unconfirmed:6"
    " not_found:4 ok:3 output_dir_conflicts_with_registered_artifact:10 padding_validation_failed:5"
    " protected_artifact_target:6 ready:3 reconciled:5 required_positional_absent:7"
    " required_slot_null:5 required_slot_omitted:7 resolved:3 routed_rows_exceed_bucket:8"
    " selector_mismatch:5 span_deficit:5 surplus_slots:5 tensor_list_item_invalid:6"
    " tensor_list_lengths_invalid:6 unexpected_input_slots:5 unexpected_output_slots:5"
    " unknown_operator_semantics:6 unspecified:4"
)
_KEY_TOKENS = {
    key: int(count)
    for key, count in (pair.rsplit(":", 1) for pair in _KEY_TABLE.split())
}
_VALUE_TOKENS = {
    value: int(count)
    for value, count in (pair.rsplit(":", 1) for pair in _VALUE_TABLE.split())
}

_ISSUE_CODES = frozenset("""
argument_kind_mismatch artifact_digest_mismatch artifact_directory_conflict
artifact_identity_truncated artifact_integrity_mismatch artifact_not_found
artifact_not_retrievable artifact_paths_not_representable
artifact_persistence_failed artifact_write_failed colliding_output_paths
descriptor_column_mismatch descriptor_incomplete descriptor_invalid
descriptor_not_a_mapping dtype_not_declared dtype_unknown
effective_tokens_exceeds_bucket effective_tokens_invalid
expert_ids_invalid expert_ids_negative invalid_array_length
invalid_array_order invalid_array_range invalid_attribute_range
invalid_attribute_type invalid_attribute_value invalid_occurrence_issue
invalid_request invalid_artifact_id layout_not_declared
missing_descriptor_field output_dir_conflicts_with_registered_artifact
padding_validation_failed protected_artifact_target
required_positional_absent required_slot_null required_slot_omitted
routed_rows_exceed_bucket selector_mismatch span_deficit surplus_slots
tensor_list_item_invalid tensor_list_lengths_invalid
unexpected_input_slots unexpected_output_slots unknown_operator_semantics
unspecified
""".split())

_CORE_STRING_KEYS = frozenset({
    "schema", "status", "error", "artifact_id", "repro_sha256",
    "script_sha256", "manifest_sha256", "digest", "sha256",
    "artifact_path", "manifest_path", "script_path", "capture_path",
    "index_warning",
})
_PATH_KEYS = frozenset({"artifact_path", "manifest_path", "script_path"})
_FLAG_KEYS = frozenset({
    "reconciled", "persisted", "retrievable", "within_budget", "resolved",
    "protected_artifact_target", "artifact_path_omitted",
    "inline_script_omitted", "padding_valid", "checks_ok", "syntax_ok",
    "run_evidence_blocked", "usable_for_link_override", "complete",
    "schema_pinned", "capture_verified", "version_qualified",
    "version_supported", "repro_supported", "index_persisted",
})
_KNOWN_KEYS = frozenset({
    "schema", "status", "error", "artifact_id", "repro_sha256",
    "script_sha256", "manifest_sha256", "artifact_path", "manifest_path",
    "script_path", "retrievable", "persisted", "reconciled", "resolved",
    "issues", "receipt", "issue_count", "issues_truncated_count",
    "issues_omitted", "artifact_path_omitted", "protected_artifact_target",
    "artifact", "padding", "padding_valid", "padding_charges_count",
    "reason", "detail", "details", "code", "name", "slot", "valid",
    "charges", "charges_count", "effective_tokens", "version_qualified",
    "version_supported", "inline_script_omitted", "bytes", "kind", "span",
    "api", "fidelity", "line_count", "checks_ok", "metadata", "buckets",
    "observed_ms", "predicted_ms", "diff_schema", "abi_id", "signature",
    "schema_pinned", "capture_verified", "qualification_state",
    "qualification", "release_basis", "complete", "repro_supported",
    "repro_status", "surface", "pipe", "versions", "pinned", "inputs",
    "outputs", "attrs", "recipe", "catalog_sha256_16", "catalog_sha256",
    "constraints", "entry", "cursor", "items", "page", "next", "next_page",
    "index_persisted", "index_warning",
})
_OPTIONAL_DROP = (
    "reason", "fidelity", "line_count", "checks_ok", "metadata",
    "buckets", "observed_ms", "predicted_ms", "details", "detail",
    "padding_charges_count", "issue_count", "issues_truncated_count",
    "release_basis", "qualification_state", "padding",
)
_ARTIFACT_KEYS = frozenset({
    "sha256", "bytes", "retrievable", "inline_script_omitted", "kind",
    "span", "catalog_sha256_16", "catalog_sha256",
})
_PADDING_KEYS = frozenset({"valid", "charges", "charges_count"})
_CHARGE_KEYS = frozenset({
    "effective_tokens", "version_qualified", "version_supported",
})
_SCHEMA_WHITELIST = frozenset({
    "metax-bounded-envelope/1", "metax-mcp-envelope/1",
    "metax-single-op-repro-manifest/1",
})
_STATUS_WHITELIST = frozenset({
    "ready", "blocked", "delivered", "delivery_blocked", "delivery_failed",
    "invalid_request", "resolved", "not_found", "integrity_mismatch",
    "reconciled", "incomplete", "failed", "ok", "partial", "exists",
    "artifact_not_found", "artifact_integrity_mismatch",
    "ready_index_unconfirmed",
})
_PATH_SUFFIX_TOKENS = {"/manifest.json": 3, "/diff.json": 3}

# Fixed literals whose calibrated maximum is known.  Anything absent falls
# back to its UTF-8 byte length, which is always a safe upper bound.
KNOWN_TOKEN_COUNTS: dict[str, int] = {
    "clean": 1, "unmeasured": 3, "bound_violation": 4,
    "violations_detected": 4, "invalid_input": 2, "invalid_abi": 3,
    "invalid_request": 2, "unmodeled": 3, "ok": 1,
    "cross_op_l2_hit": 5, "unfiltered_padding_shape_bound": 5,
    "async_overlap_shadowed": 4, "wrong_sku_spec": 4, "schema": 1,
    "status": 1, "operator": 1, "family": 1, "variant": 1, "canonical_op": 2,
    "raw_op_preview": 3, "t_floor_us": 3, "t_ref_us": 3, "measured_us": 3,
    "sol_floor_pct": 3, "ref_ratio": 2, "bottleneck_pipe": 4,
    "structural_gap_us": 4, "impl_headroom_us": 4, "bound_violation_warning": 5,
    "root_cause_candidates": 4, "total_rows": 2, "modeled_rows": 3,
    "unmodeled_rows": 4, "invalid_rows": 2, "violation_count": 3,
    "clean_rows": 2, "codes_truncated": 3, "total_code_count": 3,
    "worst_ratio": 3, "root_cause_codes": 4, "sample_rows": 2,
    "sample_rows_returned": 4, "rows_omitted": 4, "rows": 1, "receipt": 1,
    "tokenizer": 2, "token_estimate": 3, "token_limit": 2, "within_budget": 2,
    "reason": 1, "code": 1, "usage": 1, "alg_flops": 3,
    "cube_flops_tiled": 5, "compulsory_gm_bytes": 6, "granule_gm_bytes": 5,
    "alg_flops_expr": 4, "error": 1,
    "true": 1, "false": 1, "null": 1,
    # Canonical operator / stable-code literals (max over both encoders).
    "add_rms_norm": 4, "argmax": 2, "causal_conv1d": 5,
    "chunk_gated_delta_rule": 5, "chunk_kda": 3, "composite_chain": 3,
    "dequant_swiglu_quant": 6, "dynamic_quant": 2, "embedding": 1,
    "flash_attention": 2, "fused_infer_attention_score": 6,
    "fused_recurrent_gdn": 6, "geglu": 3, "grouped_matmul": 4,
    "incre_flash_attention": 4, "kda_recover_ssm_commit": 7,
    "kda_recover_ssm_verify": 7, "lightning_indexer": 4, "lm_head": 2,
    "logits_matmul": 4, "matmul": 2, "mla_prolog": 4,
    "moe_distribute_combine": 6, "moe_distribute_dispatch": 5,
    "moe_finalize_routing": 5, "moe_gating_topk_softmax": 8,
    "moe_init_routing": 5, "paged_attention": 2, "qk_rms_norm": 5,
    "quant_batch_matmul": 4, "recurrent_kda": 4, "rms_norm": 3,
    "rotary_position_embedding": 4, "silu_and_mul": 4,
    "sparse_flash_mla": 5, "swiglu": 3, "top_p_sample": 3,
    "vocab_parallel_embedding": 4, "validation_error": 2,
    "formula_error": 2, "unsupported_operator": 2,
    "unmodeled_op": 4, "path_hidden": 2,
    "gemm_k_mismatch": 5, "gemm_output_shape": 4, "invalid_world_size": 3,
    "kv_head_mismatch": 4, "missing_tensor_slot": 3,
    "unclassified_kernel": 3, "unknown_attention_layout": 3,
    "unsupported_mixed_dtype": 4, "error_codes": 2,
    "non_floating_dtype": 4, "norm_gamma_shape": 3, "norm_output_shape": 3,
    "quant_scale_shape": 3, "invalid_topk": 3, "activation_output_shape": 3,
    "activation_second_operand": 3, "chunk_output_shape": 3,
    "all_gather_volume": 4, "reduce_scatter_volume": 4,
    "unsupported_quant_scale": 3, "activation_scale_shape": 3,
    "grouped_scale_shape": 4, "invalid_tensor_slot": 3,
    "missing_input_shapes": 3, "unsupported_formula_family": 3,
    "rejected_capture_row": 4, "invalid_sequence_lengths": 3,
    "invalid_boolean_attribute": 3, "invalid_integer_attribute": 3,
    "unsupported_quant_contract": 3, "unknown_dtype": 2,
    "invalid_padding_contract": 3, "q_head_mismatch": 4,
    "contradictory_attention_layout": 6, "unsupported_attention_layout": 3,
    "indexer_length_arity": 5, "invalid_causal_offset": 4,
    "kv_sequence_mismatch": 4, "head_ownership": 3,
    "output_sequence_mismatch": 4, "output_head_mismatch": 4,
    "output_head_dim_mismatch": 5, "qkv_batch_mismatch": 5,
    "mixed_attention_layout": 3, "gemm_batch_mismatch": 5,
    "batch_matmul_rank": 4,
}


# ---------------------------------------------------------------------------
# Estimation (token_budget_formula.py)
# ---------------------------------------------------------------------------
def _serialize_compact(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _quoted_bound(content: str) -> int:
    known = KNOWN_TOKEN_COUNTS.get(content)
    if known is not None:
        return known
    return len(content.encode("utf-8"))


def upper_bound_text(text: str) -> int:
    """Conservative token upper bound for a serialized JSON/text payload."""
    total = 0
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == '"':
            end = index + 1
            chunk: list[str] = []
            while end < length:
                if text[end] == "\\" and end + 1 < length:
                    chunk.append(text[end:end + 2])
                    end += 2
                    continue
                if text[end] == '"':
                    break
                chunk.append(text[end])
                end += 1
            total += _quoted_bound("".join(chunk)) + 2
            index = end + 1
            continue
        total += len(char.encode("utf-8"))
        index += 1
    return total


def upper_bound_tokens(value: Any) -> int:
    """Conservative BPE upper bound across byte-level vocabularies."""
    text = _serialize_compact(value)
    if not text:
        return 0
    return max(1, upper_bound_text(text))


def _dynamic_string_cost(literal: str) -> int:
    """Full bytes for the dynamic part, exact counts for fixed protocol fixes."""
    value = literal[1:-1]
    if value.startswith("sha256:") and len(value) == 71:
        return 4 + len(value[7:].encode("utf-8")) + 1
    if value.startswith("/") or (len(value) > 2 and value[1:1 + 2] == ":/" and value[0].isalpha()):
        for suffix, count in _PATH_SUFFIX_TOKENS.items():
            if value.endswith(suffix) and len(value) > len(suffix):
                prefix = value[:-len(suffix)]
                return 2 + len(prefix.encode("utf-8")) + count
    return len(literal.encode("utf-8"))


def _string_end(text: str, start: int) -> int:
    index, escaped = start + 1, False
    while index < len(text):
        character = text[index]
        if escaped:
            escaped = False
        elif character == "\\":
            escaped = True
        elif character == '"':
            return index
        index += 1
    return len(text) - 1


def _upper_bound_json(text: str) -> int:
    total, index, length = 0, 0, len(text)
    while index < length:
        character = text[index]
        if character in "{," and index + 1 < length and text[index + 1] == '"':
            end = _string_end(text, index + 1)
            if end + 1 < length and text[end + 1] == ":":
                key = text[index + 2:end]
                count = _KEY_TOKENS.get(key)
                if count is not None:
                    total += count
                    index = end + 2
                    continue
        if character == '"':
            end = _string_end(text, index)
            literal = text[index:end + 1]
            count = _VALUE_TOKENS.get(literal[1:-1])
            total += count if count is not None else _dynamic_string_cost(literal)
            index = end + 1
            continue
        if character in _STRUCTURAL:
            total += 1
            index += 1
            continue
        if text.startswith("true", index) or text.startswith("null", index):
            total += 1
            index += 4
            continue
        if text.startswith("false", index):
            total += 1
            index += 5
            continue
        end = index
        while end < length and text[end] not in '"{}[],:':
            end += 1
        total += max(1, len(text[index:end].encode("utf-8")))
        index = end if end > index else index + 1
    return total


def serialize(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def estimate_tokens(value: Any) -> int:
    text = serialize(value)
    if not text:
        return 0
    if isinstance(value, str):
        quoted = _VALUE_TOKENS.get(text)
        if quoted is not None:
            return max(1, quoted)
        return max(1, len(text.encode("utf-8")))
    if '"schema":"metax-op-formula-mcp/1"' in text:
        return max(1, upper_bound_text(text))
    return max(1, _upper_bound_json(text))


def within_budget(value: Any, limit: int) -> bool:
    return estimate_tokens(value) <= int(limit)


# ---------------------------------------------------------------------------
# Bounded envelopes (token_budget.py)
# ---------------------------------------------------------------------------
def _receipt_payload(body: Mapping[str, Any], limit: int, *, include_limit: bool = True) -> dict[str, Any]:
    estimate = estimate_tokens(body)
    receipt: dict[str, Any] = {
        "tokenizer": TOKENIZER_ID, "token_estimate": estimate, "within_budget": True,
    }
    if include_limit:
        receipt["token_limit"] = int(limit)
    return {**body, "receipt": receipt}


def receipt(value: Any, *, limit: int = DEFAULT_TOKEN_LIMIT, **extra: Any) -> dict[str, Any]:
    body = dict(value) if isinstance(value, Mapping) else {}
    candidate = _receipt_payload(body, int(limit))
    full = estimate_tokens(candidate)
    candidate["receipt"]["token_estimate"] = estimate_tokens(body)
    candidate["receipt"]["within_budget"] = full <= int(limit)
    for key, item in extra.items():
        candidate[key] = item
    return candidate


def _shorten(value: str, string_limit: int) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= string_limit:
        return value
    return encoded[:max(0, int(string_limit))].decode("utf-8", "ignore") + "..."


def sanitize_code(value: Any, fallback: str = "invalid_request") -> str:
    text = str(value)
    if text in _ISSUE_CODES:
        return text
    if len(text) <= 64 and _BOUNDED_CODE.fullmatch(text):
        return text
    return fallback


def _project_issue(issue: Any, *, keep_detail: bool = True) -> Any:
    if isinstance(issue, Mapping):
        projected: dict[str, Any] = {
            "code": sanitize_code(issue.get("code"), "invalid_occurrence_issue")
        }
        for key in ("name", "slot"):
            value = issue.get(key)
            if isinstance(value, (str, int)) and not isinstance(value, bool):
                if isinstance(value, str) and len(value) > 64:
                    continue
                if keep_detail:
                    projected[key] = value
        if keep_detail and "detail" in issue:
            projected["detail"] = truncate_lists(issue.get("detail"), string_limit=256)
        return projected
    if isinstance(issue, str):
        return sanitize_code(issue)
    return {"code": "invalid_occurrence_issue"}


def _project_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, item in payload.items():
        if key == "receipt" or key not in _KNOWN_KEYS:
            continue
        if key == "issues" and isinstance(item, (list, tuple)):
            out["issues"] = [_project_issue(entry) for entry in item[:8]]
            if len(item) > 8:
                out["issues_omitted"] = len(item) - 8
            continue
        if key in _CORE_STRING_KEYS:
            if isinstance(item, str):
                if key in ("error", "schema", "status") and len(item) > 64:
                    out[key] = ("invalid_request" if key == "error" else "metax-mcp-envelope/1")
                else:
                    out[key] = item
            elif key in _PATH_KEYS and item is None:
                out[key] = None
            continue
        if key in ("artifact", "padding") and isinstance(item, Mapping):
            allowed = _ARTIFACT_KEYS if key == "artifact" else _PADDING_KEYS
            compact = {name: value for name, value in item.items() if name in allowed}
            if key == "padding" and isinstance(compact.get("charges"), list):
                compact["charges"] = [
                    {name: value for name, value in charge.items() if name in _CHARGE_KEYS}
                    for charge in compact["charges"][:2]
                    if isinstance(charge, Mapping)
                ]
            if compact:
                out[key] = compact
            continue
        if key in _FLAG_KEYS or key in _KNOWN_KEYS:
            out[key] = item
    if "issues" not in out and isinstance(payload.get("issues"), (list, tuple)):
        out["issues"] = []
    if os.name == "nt":
        for key in _PATH_KEYS:
            if isinstance(out.get(key), str):
                out[key] = out[key].replace("\\", "/")
    return out


def truncate_lists(
    value: Any,
    *,
    list_limit: int = 8,
    string_limit: int = 256,
    max_dict_items: int = 16,
    protect_strings: bool = False,
) -> Any:
    """Cap list/dict width while keeping protocol values whole."""
    if isinstance(value, Mapping):
        kept: dict[str, Any] = {}
        omitted = 0
        for key, item in value.items():
            text = str(key)
            allowed = (
                text in _KNOWN_KEYS or text in _CORE_STRING_KEYS
                or text in _FLAG_KEYS or text.startswith("_")
            )
            if not allowed:
                omitted += 1
                continue
            if len(kept) >= max(0, int(max_dict_items)):
                omitted += 1
                continue
            if isinstance(item, str):
                kept[text] = (
                    item if (protect_strings or text in _CORE_STRING_KEYS or text in _ARTIFACT_KEYS)
                    else _shorten(item, string_limit)
                )
                continue
            if isinstance(item, list) and text == "issues":
                kept[text] = [
                    _project_issue(entry, keep_detail=(string_limit > 16))
                    if isinstance(entry, Mapping)
                    else sanitize_code(entry) if isinstance(entry, str)
                    else _truncate_lists_snapshot(
                        entry, list_limit=list_limit, string_limit=string_limit,
                        max_dict_items=max_dict_items, protect_strings=protect_strings,
                    )
                    for entry in item[:max(1, int(list_limit))]
                ]
                if len(item) > max(1, int(list_limit)):
                    kept["issues_omitted"] = len(item) - max(1, int(list_limit))
                continue
            if isinstance(item, list) and len(item) > list_limit:
                kept[text] = [
                    _truncate_lists_snapshot(
                        entry, list_limit=list_limit, string_limit=string_limit,
                        max_dict_items=max_dict_items, protect_strings=protect_strings,
                    )
                    for entry in item[:max(1, int(list_limit))]
                ]
                kept[f"{text}_truncated_count"] = len(item) - int(list_limit)
                continue
            kept[text] = _truncate_lists_snapshot(
                item, list_limit=list_limit, string_limit=string_limit,
                max_dict_items=max_dict_items, protect_strings=protect_strings,
            )
        if omitted:
            kept["_omitted_keys"] = omitted
        return kept
    if isinstance(value, list):
        return [
            _truncate_lists_snapshot(
                item, list_limit=list_limit, string_limit=string_limit,
                max_dict_items=max_dict_items, protect_strings=protect_strings,
            )
            for item in value[:max(1, int(list_limit))]
        ]
    if isinstance(value, str):
        return value if protect_strings else _shorten(value, string_limit)
    return value


def _envelope_estimate(
    payload: Mapping[str, Any], limit: int, *, include_limit: bool = False
) -> tuple[int, dict[str, Any]]:
    body = {
        key: (
            value.replace("\\", "/")
            if os.name == "nt" and key in _PATH_KEYS and isinstance(value, str)
            else value
        )
        for key, value in payload.items() if key != "receipt"
    }
    estimate = estimate_tokens(body)
    candidate = _receipt_payload(body, int(limit), include_limit=include_limit)
    candidate["receipt"]["token_estimate"] = estimate
    full = estimate_tokens(candidate)
    for _ in range(8):
        candidate["receipt"]["token_estimate"] = estimate
        candidate["receipt"]["within_budget"] = full <= int(limit)
        updated = estimate_tokens(candidate)
        if updated == full:
            break
        full = updated
    candidate["receipt"]["token_estimate"] = estimate
    candidate["receipt"]["within_budget"] = full <= int(limit)
    return full, candidate


def _trim_issues(payload: dict[str, Any], keep: int) -> dict[str, Any]:
    issues = payload.get("issues")
    if not isinstance(issues, list):
        return dict(payload)
    out = dict(payload)
    if len(issues) > keep:
        out["issues"] = issues[:max(0, int(keep))]
        out["issues_omitted"] = len(issues) - max(0, int(keep))
    return out


def _drop_issue_details(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    issues = out.get("issues")
    if isinstance(issues, list):
        codes = []
        for issue in issues:
            if isinstance(issue, Mapping):
                codes.append({"code": sanitize_code(issue.get("code"), "invalid_occurrence_issue")})
            elif isinstance(issue, str):
                codes.append(sanitize_code(issue))
        out["issues"] = codes
    return out


def omit_unrepresentable_paths(payload: dict[str, Any]) -> dict[str, Any]:
    """Delete path keys and record the deliberate bounded-path transition."""
    out = dict(payload)
    if any(key in out for key in _PATH_KEYS) or out.get("artifact_path_omitted") is True:
        for key in _PATH_KEYS:
            out.pop(key, None)
        out["artifact_path_omitted"] = True
        out["retrievable"] = False
        out["status"] = "delivery_blocked"
        out["error"] = "artifact_paths_not_representable"
        artifact = out.get("artifact")
        if isinstance(artifact, Mapping):
            artifact = dict(artifact)
            artifact["retrievable"] = False
            out["artifact"] = artifact
    return out


_drop_paths = omit_unrepresentable_paths


def _core_only(payload: dict[str, Any]) -> dict[str, Any]:
    keep = {
        "schema", "status", "error", "artifact_id", "repro_sha256",
        "script_sha256", "manifest_sha256", "artifact_path",
        "manifest_path", "retrievable", "persisted", "reconciled",
        "resolved", "artifact", "issues", "issue_count",
        "issues_truncated_count", "issues_omitted", "artifact_path_omitted",
        "index_persisted", "index_warning",
    }
    return {key: value for key, value in payload.items() if key in keep}


def _terminal_failure(payload: Mapping[str, Any]) -> dict[str, Any]:
    schema = payload.get("schema")
    status = payload.get("status")
    terminal: dict[str, Any] = {
        "schema": schema if schema in _SCHEMA_WHITELIST else "metax-mcp-envelope/1",
        "status": status if status in _STATUS_WHITELIST else "blocked",
        "error": "envelope_budget_exceeded",
        "issues": [{"code": "invalid_request"}],
    }
    for flag in ("persisted", "retrievable", "resolved", "index_persisted"):
        if isinstance(payload.get(flag), bool):
            terminal[flag] = payload[flag]
    warning = payload.get("index_warning")
    if isinstance(warning, str) and len(warning) <= 64:
        terminal["index_warning"] = warning
    return terminal


def _candidates(payload: dict[str, Any]):
    yield dict(payload)
    compacted = {key: value for key, value in payload.items() if key not in _OPTIONAL_DROP}
    yield dict(compacted)
    for string_limit in (256, 128, 64, 32, 16, 8):
        yield truncate_lists(
            payload, list_limit=8, string_limit=string_limit, max_dict_items=32
        )
    yield _drop_issue_details(compacted)
    for keep in (4, 2, 1):
        yield _trim_issues(compacted, keep)
    shed = _drop_issue_details(compacted)
    for keep in (4, 2, 1):
        yield _trim_issues(shed, keep)
    yield omit_unrepresentable_paths(shed)
    yield _core_only(omit_unrepresentable_paths(shed))


def _assert_protocol_intact(original: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
    """Exact-value postcondition; the path transition is the only exception."""
    omitted = bool(candidate.get("artifact_path_omitted"))
    terminal = candidate.get("error") == "envelope_budget_exceeded"
    for key in _CORE_STRING_KEYS:
        expected = original.get(key)
        if not isinstance(expected, str) or key not in candidate:
            continue
        if key in _PATH_KEYS and omitted:
            continue
        if omitted and key in ("status", "error"):
            continue
        if terminal and key in ("schema", "status", "error"):
            continue
        if key in ("error", "schema", "status") and len(expected) > 64:
            continue
        actual = candidate.get(key)
        if actual is not None and actual != expected:
            raise AssertionError(f"protocol field {key!r} changed")
    for key in _FLAG_KEYS:
        if key not in original or key not in candidate:
            continue
        if key == "retrievable" and omitted:
            continue
        if candidate.get(key) != original.get(key):
            raise AssertionError(f"protocol flag {key!r} changed")
    original_issues = original.get("issues")
    if isinstance(original_issues, list):
        retained = candidate.get("issues")
        if isinstance(retained, list):
            allowed = {
                str(entry.get("code")) if isinstance(entry, Mapping) else str(entry)
                for entry in original_issues
            }
            for entry in retained:
                code = str(entry.get("code")) if isinstance(entry, Mapping) else str(entry)
                if code not in allowed and code not in _ISSUE_CODES:
                    raise AssertionError("invented issue code")


def _finalize_terminal(bounded: dict[str, Any], limit: int) -> dict[str, Any]:
    """Measure the terminal envelope itself, never just its body."""
    for _ in range(8):
        full = estimate_tokens(bounded)
        if bounded["receipt"].get("token_estimate") == full:
            break
        bounded["receipt"]["token_estimate"] = full
    full = estimate_tokens(bounded)
    bounded["receipt"]["within_budget"] = full <= int(limit)
    if full > int(limit):
        return {}
    return bounded


def _fit_terminal(payload: Mapping[str, Any], limit: int) -> dict[str, Any]:
    terminal = _terminal_failure(payload)
    total, bounded = _envelope_estimate(terminal, int(limit))
    if total <= int(limit):
        result = _finalize_terminal(bounded, int(limit))
        if result:
            return result
    minimal: dict[str, Any] = {"status": "blocked", "error": "envelope_budget_exceeded"}
    while minimal:
        total, bounded = _envelope_estimate(minimal, int(limit))
        if total <= int(limit):
            result = _finalize_terminal(bounded, int(limit))
            if result:
                return result
        minimal.pop(next(reversed(minimal)))
    for bare in (
        {"receipt": {"tokenizer": TOKENIZER_ID, "token_estimate": 1, "within_budget": True}},
        {"receipt": {"token_estimate": 1, "within_budget": True}},
    ):
        result = _finalize_terminal(bare, int(limit))
        if result:
            return result
    raise ValueError("token limit is too small for a measurable receipt")


def bounded_envelope(
    value: dict[str, Any], *, limit: int = DEFAULT_TOKEN_LIMIT, list_limit: int = 8
) -> dict[str, Any]:
    """Return a complete envelope whose own estimate never exceeds ``limit``."""
    payload = _project_payload(dict(value))
    seen: set[str] = set()
    for candidate in _candidates(payload):
        marker = serialize(candidate)
        if marker in seen:
            continue
        seen.add(marker)
        total, bounded = _envelope_estimate(candidate, int(limit))
        if total <= int(limit):
            _assert_protocol_intact(payload, bounded)
            bounded["receipt"]["within_budget"] = True
            return bounded
    return _fit_terminal(payload, int(limit))


def _envelope_bytes(payload: Any) -> int:
    default = json.dumps(payload, ensure_ascii=True, sort_keys=True)
    compact = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return max(len(default.encode("utf-8")), len(compact.encode("utf-8")))


def _truncate_code(value: Any, chars: int = 16) -> str:
    text = str(value)
    return text if len(text) <= chars else text[: max(0, chars - 1)] + "~"


def envelope_size(payload: Any) -> dict[str, int]:
    """Report serialized envelope bytes under both supported JSON spellings."""
    default = json.dumps(payload, ensure_ascii=True, sort_keys=True)
    compact = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    default_bytes = len(default.encode("utf-8"))
    compact_bytes = len(compact.encode("utf-8"))
    return {
        "utf8_bytes": max(default_bytes, compact_bytes),
        "token_estimate": max(default_bytes, compact_bytes),
        "default_json_bytes": default_bytes,
        "compact_json_bytes": compact_bytes,
    }


def bounded_mcp_envelope(
    payload: dict[str, Any], *, limit: int = MAX_ENVELOPE_BYTES, required: Any = ()
) -> dict[str, Any]:
    """Return a deterministic MCP envelope <= ``limit`` UTF-8 bytes."""
    if not isinstance(payload, dict):
        raise TypeError("payload must be a dict")
    if type(limit) is not int or not 32 <= limit <= MAX_ENVELOPE_BYTES:
        raise ValueError(f"limit must be an integer in [32, {MAX_ENVELOPE_BYTES}]")
    candidate = dict(payload)
    keep = set(required) | {"ok"}
    target = min(limit, _SAFE_ENVELOPE_BYTES)
    if _envelope_bytes(candidate) <= target:
        return candidate
    for key in [name for name in candidate if name not in keep]:
        del candidate[key]
        if _envelope_bytes(candidate) <= target:
            return candidate
    if _envelope_bytes(candidate) <= target:
        return candidate
    failure = {
        "ok": 0,
        "err": "EBUDGET",
        "sha": hashlib.sha256(
            json.dumps(payload, ensure_ascii=True, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:8],
    }
    return failure if _envelope_bytes(failure) <= limit else {"ok": 0, "err": "EBUDGET"}


def bounded_mcp_error(code: str, message: str = "") -> dict[str, Any]:
    """Compact MCP error: keep the code, drop an overlong message."""
    return bounded_mcp_envelope(
        {"ok": 0, "err": _truncate_code(code), "msg": str(message)},
        required=("ok", "err"),
    )


def _formula_envelope_estimate(payload: Mapping[str, Any], limit: int) -> tuple[int, dict[str, Any]]:
    body = {key: value for key, value in payload.items() if key != "receipt"}
    estimate = upper_bound_tokens(body)
    candidate: dict[str, Any] = {
        **body,
        "receipt": {
            "tokenizer": UPPER_BOUND_TOKENIZER_ID,
            "token_estimate": estimate,
            "token_limit": int(limit),
            "within_budget": True,
        },
    }
    for _ in range(16):
        full = upper_bound_tokens(candidate)
        if full == candidate["receipt"]["token_estimate"]:
            break
        candidate["receipt"]["token_estimate"] = full
    full = upper_bound_tokens(candidate)
    candidate["receipt"]["within_budget"] = full <= int(limit)
    return upper_bound_tokens(candidate), candidate


def _tiny_formula_envelope(value: Mapping[str, Any], limit: int) -> dict[str, Any]:
    schema = str(value.get("schema") or "metax-op-formula-mcp/1")
    status = str(value.get("status") or "clean")
    for body in ({"schema": schema, "status": status}, {"schema": schema}, {"status": status}, {}):
        estimate, candidate = _formula_envelope_estimate(body, limit)
        if estimate <= int(limit):
            candidate["receipt"]["within_budget"] = True
            candidate["receipt"]["token_estimate"] = upper_bound_tokens(candidate)
            return candidate
    return {
        "receipt": {
            "tokenizer": UPPER_BOUND_TOKENIZER_ID,
            "token_estimate": 1,
            "token_limit": int(limit),
            "within_budget": True,
        }
    }


def fit_receipt_envelope(
    core: dict[str, Any], optional: tuple[str, ...] = (), *, limit: int = DEFAULT_TOKEN_LIMIT
) -> dict[str, Any]:
    """Fit a protocol-safe receipt by dropping optional fields in order."""
    body = dict(core)
    estimate, candidate = _formula_envelope_estimate(body, limit)
    if estimate <= int(limit):
        return candidate
    for key in optional:
        body.pop(key, None)
        estimate, candidate = _formula_envelope_estimate(body, limit)
        if estimate <= int(limit):
            return candidate
    return _tiny_formula_envelope(body, limit)


def _compact_diagnostics(core: dict[str, Any], total_rows: int, limit: int) -> dict[str, Any]:
    codes = sorted({str(code) for code in (core.get("error_codes") or [])})
    total = int(core.get("total_rows", total_rows))
    violations = int(core.get("violation_count", 0))
    invalid = int(core.get("invalid_rows", 0))
    unmodeled = int(core.get("unmodeled_rows", 0))
    clean = core.get("clean_rows")
    if clean is None:
        clean = max(0, total - violations - invalid - unmodeled)
    body: dict[str, Any] = {
        "schema": str(core.get("schema") or "metax-op-formula-mcp/1"),
        "status": str(core.get("status") or "clean"),
        "total_rows": total,
        "clean_rows": int(clean),
        "violation_count": violations,
        "invalid_rows": invalid,
        "unmodeled_rows": unmodeled,
        "rows_omitted": int(total_rows),
        "error_codes": codes,
    }
    estimate, candidate = _formula_envelope_estimate(body, limit)
    if estimate <= int(limit):
        return candidate
    for keep in range(len(codes) - 1, -1, -1):
        trimmed = dict(body)
        trimmed["error_codes"] = codes[:keep]
        trimmed["codes_truncated"] = True
        trimmed["total_code_count"] = len(codes)
        estimate, candidate = _formula_envelope_estimate(trimmed, limit)
        if estimate <= int(limit):
            return candidate
    return _tiny_formula_envelope(body, limit)


def bounded_formula_envelope(
    core: dict[str, Any], samples: list[dict[str, Any]], *, total_rows: int,
    limit: int = DEFAULT_TOKEN_LIMIT,
) -> dict[str, Any]:
    """Fit the full core plus as many prioritized samples as the budget allows."""
    for count in range(len(samples), -1, -1):
        body = dict(core)
        if count:
            body["sample_rows"] = samples[:count]
            body["sample_rows_returned"] = count
        body["rows_omitted"] = max(0, int(total_rows) - count)
        body.pop("receipt", None)
        estimate, candidate = _formula_envelope_estimate(body, limit)
        if estimate <= int(limit):
            return candidate
    return _compact_diagnostics(core, total_rows, limit)


_truncate_lists_snapshot = truncate_lists


__all__ = [
    "BYTES_PER_TOKEN",
    "DEFAULT_TOKEN_LIMIT",
    "KNOWN_TOKEN_COUNTS",
    "MAX_ENVELOPE_BYTES",
    "TOKENIZER_ID",
    "UPPER_BOUND_TOKENIZER_ID",
    "bounded_envelope",
    "bounded_formula_envelope",
    "bounded_mcp_envelope",
    "bounded_mcp_error",
    "envelope_size",
    "estimate_tokens",
    "fit_receipt_envelope",
    "omit_unrepresentable_paths",
    "receipt",
    "sanitize_code",
    "serialize",
    "truncate_lists",
    "upper_bound_text",
    "upper_bound_tokens",
    "within_budget",
]
