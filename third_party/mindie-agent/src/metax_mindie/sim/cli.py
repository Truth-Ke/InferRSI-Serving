"""``metax-sim`` command line.

[Role] Expose the MACA profile registry, operator families, calibration fit,
  declared structure export, case composition, topology sweep and validation
  to humans and scripts with one JSON-first interface.
[Invariants] Every command reads the runtime profile registry; an unknown SKU
  is reported as N/A with a reason, never guessed.  Calibration never mixes
  train and heldout rows, and writing a calibrated document is an explicit,
  non-destructive local file operation.  Structure export requires a declared
  structure or a declared case; without one it reports
  ``structure_provider_required`` instead of an empty graph.  Sweep metric rows
  are declared inputs, never predictions.
[Timeouts & Locks] Each command is a bounded local computation; live
  ``mx-smi`` is invoked only when the caller asks for discovery.
[Side-Effect Policy] Read-only unless ``--output`` is given, which writes one
  new file and refuses to overwrite without ``--force``.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

from metax_mindie.contracts import (
    MODEL_STRUCTURE, SIM_CASE, Case as ContractCase, ModelStructure,
    ReasonCode, find_timing_keys,
)

from .cohorts import compare_cohorts
from .errors import CapabilityGap
from .backends.maca import MacaBackend, ProfileNotCalibrated, discover
from .compose import compose_case
from .families.common import OperatorRequest
from .observations import (
    ObservationIndex, accuracy_report, profiler_rows,
)
from .providers import (
    DeclaredBatchEvaluator, DeclaredStructureProvider, DeclaredStudyEvaluator,
    DeclaredSweepEvaluator, read_document,
)
from .schema.case import parse_case
from .schema.common import ModelingError
from .schema.model import ModelSpec
from .solvers.efficiency import extract_hardware_peaks, network_efficiency
from .solvers.sla import solve_sla_sizing
from .solvers.study import case_fingerprint, case_with_overrides, study
from .solvers.sweep import sweep_topologies
from .structure import (
    export_structure, parse_case_document, structure_from_case_file,
)
from .subgraph_math import attach_subgraph_math

PREDICT_SCHEMA = "metax-sim.predict-report/1"
STRUCTURE_GAP_SCHEMA = "metax-sim.structure-export/1"
VALIDATION_SCHEMA = "metax-sim.validation/1"


def _coerce(value: str) -> Any:
    text = value.strip()
    lowered = text.lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    return text


def _params(items: list[str]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for item in items or ():
        if "=" not in item:
            raise ModelingError(f"param_requires_key_value:{item}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ModelingError(f"param_requires_key:{item}")
        params[key] = _coerce(value)
    return params


def _request_from_mapping(raw: Mapping[str, Any], *, sku: str,
                          dtype: str) -> OperatorRequest:
    if not isinstance(raw, Mapping):
        raise ModelingError("case_operator_mapping_required")
    return OperatorRequest(
        op=str(raw.get("op") or raw.get("name") or ""),
        sku=str(raw.get("sku") or sku),
        family=str(raw.get("family") or ""),
        dtype=str(raw.get("dtype") or dtype),
        params=dict(raw.get("params") or raw.get("parameters") or {}),
        shape=raw.get("shape"),
        phase=raw.get("phase"),
        world_size=int(raw.get("world_size") or 1),
        tensor_parallel=int(raw.get("tensor_parallel") or 1),
    )


def _case_requests(path: str, *, dtype: str) -> tuple[str, list[OperatorRequest]]:
    try:
        with Path(path).open(encoding="utf-8") as stream:
            case = json.load(stream)
    except OSError as exc:
        raise ModelingError(
            f"case_file_unreadable:{path}:{exc.strerror or exc}") from exc
    if not isinstance(case, Mapping):
        raise ModelingError("case_mapping_required")
    machine = case.get("machine") if isinstance(case.get("machine"), Mapping) else {}
    sku = str(machine.get("sku") or case.get("sku") or "")
    operators = case.get("operators")
    if operators is None:
        extra = ((case.get("workload") or {}).get("extra") or {})
        operators = extra.get("operators")
    requests = []
    for item in operators or ():
        requests.append(_request_from_mapping(item, sku=sku, dtype=dtype))
    return sku, requests


def _missing_prediction(op: str, *, sku: str | None, reason: str,
                        detail: str) -> dict[str, Any]:
    return {
        "schema": "metax-sim.operator-prediction/1",
        "op": op, "sku": sku, "calibrated": False,
        "timing": {
            "measured_ns": None, "measured_reason": reason,
            "ideal_ns": None, "ideal_reason": reason,
            "predicted_ns": None, "predicted_reason": reason,
            "bound": None, "basis": "not_calibrated", "qualified": False,
            "components": {}, "detail": detail,
        },
        "status": "not_calibrated",
        "reason": reason,
        "detail": detail,
    }


def _with_sku(request: OperatorRequest, sku: str) -> OperatorRequest:
    if request.sku == sku:
        return request
    return OperatorRequest(
        op=request.op, sku=sku, family=request.family, dtype=request.dtype,
        params=request.params, shape=request.shape, phase=request.phase,
        world_size=request.world_size,
        tensor_parallel=request.tensor_parallel)


def _gap_record(error: CapabilityGap) -> dict[str, Any]:
    record = error.to_dict()
    record["status"] = "gap"
    # A boundary reason must be a declared ReasonCode; the component code
    # survives in ``code`` for the agent-facing gap payload.
    record["reason"] = ReasonCode.CAPABILITY_GAP.value
    return record


def _predict(args: argparse.Namespace) -> int:
    backend = MacaBackend(profile_dir=args.profile_dir,
                          source_root=args.source_root)
    discovery = None
    case_sku = ""
    sku = args.sku
    requests: list[OperatorRequest] = []
    if args.case:
        case_sku, requests = _case_requests(args.case, dtype=args.dtype)
        sku = sku or case_sku
    if args.discover or args.mx_smi_output:
        discovery = discover(output=args.mx_smi_output,
                             profile_dir=args.profile_dir)
        # Discovery is authoritative: an unknown/mixed inventory is N/A even
        # when the caller also supplied a SKU, so no manual fallback applies.
        sku = discovery.get("sku")
    requests = [_with_sku(request, str(sku or "")) for request in requests]
    if args.op:
        requests.append(OperatorRequest(
            op=args.op, sku=str(sku or ""), family=args.family or "",
            dtype=args.dtype, params=_params(args.param),
            shape=args.shape, phase=args.phase,
            world_size=args.world_size,
            tensor_parallel=args.tensor_parallel,
        ))
    payload: dict[str, Any] = {
        "schema": PREDICT_SCHEMA, "backend": "maca",
        "sku": sku, "discovery": discovery, "profile": None,
        "predictions": [],
    }
    if not sku:
        reason = ReasonCode.UNSUPPORTED_SKU
        detail = "no SKU supplied or discovered"
        if discovery is not None:
            # Keep a tool/input failure distinct from an unknown SKU; both
            # are N/A for prediction, but the reason must stay truthful.
            if discovery.get("reason") in {
                    ReasonCode.TOOL_UNAVAILABLE.value,
                    ReasonCode.INVALID_INPUT.value}:
                reason = ReasonCode(discovery["reason"])
            detail = discovery.get("detail") or (
                f"discovery:{discovery.get('reason') or 'unknown'}")
        payload["status"] = "not_calibrated"
        payload["reason"] = reason.value
        payload["detail"] = detail
        payload["predictions"] = [
            _missing_prediction(request.op, sku=None,
                                reason=reason.value, detail=detail)
            for request in requests]
        return _emit(payload, args.format,
                     3 if args.strict else 0)
    try:
        profile = backend.profile(sku)
    except ProfileNotCalibrated as exc:
        # The shared boundary vocabulary is UNSUPPORTED_SKU; the component
        # code (``sku_not_registered``/``sku_required``) stays in ``detail``.
        detail = f"{exc.code}: {exc.message}" if exc.code else exc.message
        payload["status"] = "not_calibrated"
        payload["reason"] = ReasonCode.UNSUPPORTED_SKU.value
        payload["detail"] = detail
        payload["predictions"] = [
            _missing_prediction(request.op, sku=sku,
                                reason=ReasonCode.UNSUPPORTED_SKU.value,
                                detail=detail)
            for request in requests]
        return _emit(payload, args.format, 3 if args.strict else 0)
    payload["profile"] = {
        "sku": profile.get("sku"),
        "display_name": profile.get("display_name"),
        "calibration_status": backend.registry.calibration_status(profile),
        "calibration_gap": profile.get("calibration_gap"),
    }
    payload["profile_status"] = backend.registry.calibration_status(profile)
    if not requests:
        # An empty work set is not a successful prediction.  A shared Case
        # without ``workload.extra.operators`` reaches here; reporting
        # ``calibrated`` over zero predictions would be a vacuous truth.
        payload["status"] = "not_calibrated"
        payload["reason"] = ReasonCode.INVALID_INPUT.value
        payload["detail"] = (
            "case declares no operators; provide case.operators or "
            "workload.extra.operators, or pass --op"
        )
        payload["all_calibrated"] = False
        return _emit(payload, args.format, 3 if args.strict else 0)
    for request in requests:
        try:
            payload["predictions"].append(backend.predict(request).to_dict())
        except CapabilityGap as exc:
            payload["predictions"].append(_gap_record(exc))
        except ModelingError as exc:
            payload["predictions"].append(
                _missing_prediction(request.op, sku=str(sku),
                                    reason=ReasonCode.INVALID_INPUT.value,
                                    detail=str(exc)))
    all_calibrated = bool(payload["predictions"]) and all(
        item.get("calibrated") for item in payload["predictions"])
    payload["all_calibrated"] = all_calibrated
    statuses = [item.get("status") for item in payload["predictions"]]
    if payload["predictions"] and all_calibrated:
        payload["status"] = "calibrated"
    elif any(status in {"calibrated", "measured_only", "ideal_only"}
             for status in statuses):
        payload["status"] = "partial"
    elif payload["predictions"]:
        payload["status"] = "not_calibrated"
    else:
        payload["status"] = payload["profile_status"]
    return _emit(payload, args.format, 3 if args.strict and not all_calibrated else 0)


def _operators(args: argparse.Namespace) -> int:
    backend = MacaBackend(profile_dir=args.profile_dir,
                          source_root=args.source_root)
    data = backend.operators(family=args.family, sku=args.sku)
    if args.format == "json":
        return _emit(data, "json")
    lines = [f"# MACA operator catalog ({len(data['families'])} families)", ""]
    for row in data["families"]:
        measured = row.get("measured_rows")
        lines.append(f"## {row['family']}")
        lines.append("")
        lines.append(f"- ops: {', '.join(row['ops'])}")
        lines.append(f"- memory dominant: {row.get('memory_dominant')}")
        if measured is not None:
            lines.append(f"- measured rows for {args.sku}: {measured}")
        elif row.get("measured_reason"):
            lines.append(
                f"- measured rows for {args.sku}: N/A "
                f"({row['measured_reason']})")
        lines.append("")
    print("\n".join(lines).rstrip())
    return 0


def _calibrated_peaks(fit: Mapping[str, Any], profile: Mapping[str, Any],
                      policy: Mapping[str, Any]) -> dict[str, Any]:
    """Measured floors promoted only for a declared dense peak group."""
    compute = fit.get("compute") or {}
    section = profile.get("compute") or {}
    fit_group = compute.get("group")
    declared_group = (section.get("calibrated_peak_group")
                      if isinstance(section, Mapping) else None)
    dense_groups = {str(item) for item in
                    ((policy.get("fit") or {}).get("dense_compute_groups")
                     or ())}
    # A measured floor from a quantized inference group is not a dense tensor
    # peak.  Promotion requires both an explicit per-SKU declaration and a
    # policy that classifies that group as dense.
    if (not declared_group or fit_group != declared_group
            or declared_group not in dense_groups):
        return {}
    source = compute.get("source")
    percentile = compute.get("percentile")
    result: dict[str, Any] = {}
    by_dtype = compute.get("by_dtype") or {}
    if not isinstance(by_dtype, Mapping):
        by_dtype = {}
    for dtype, entry in by_dtype.items():
        if not isinstance(entry, Mapping):
            continue
        value = entry.get("measured_floor_tflops")
        if value is None:
            continue
        result[str(dtype)] = {
            "value": value,
            "basis": (f"measured_floor_p{float(percentile):g}_"
                      "2MNK_over_gpu_time"
                      if percentile is not None else
                      "measured_floor_2MNK_over_gpu_time"),
            "method": compute.get("method"),
            "group": fit_group,
            "n": entry.get("n"),
            "min_m": compute.get("min_m"),
            "provenance": [source] if source else [],
            "note": ("measured sustained dense compute floor for this dtype "
                     "from the SKU's declared dense compute-floor GEMM rows; "
                     "not a datasheet peak"),
        }
    return result


def _calibrated_document(backend: MacaBackend,
                         results: Mapping[str, Any]) -> dict[str, Any]:
    registry = backend.registry
    out = json.loads(json.dumps(registry.document))
    out.setdefault("skus", {})
    out.setdefault("catalog", dict(registry.catalog))
    out.setdefault("calibration_policy", dict(registry.policy))
    for sku, fit in (results.get("skus") or {}).items():
        source_profile = registry.profiles.get(sku)
        if not isinstance(source_profile, Mapping):
            continue
        profile = json.loads(json.dumps(source_profile))
        out["skus"][sku] = profile
        # A SKU loaded from a document with a different catalog/policy keeps
        # that scoped document: write the override into the SKU entry so the
        # combined output remains self-contained.
        catalog = registry.catalog_for(sku)
        policy = registry.policy_for(sku)
        if catalog and catalog != out.get("catalog"):
            profile["catalog"] = dict(catalog)
        if policy and policy != out.get("calibration_policy"):
            profile["calibration_policy"] = dict(policy)
        profile.setdefault("calibration", {})["fit"] = fit
        if fit.get("status") == "ok":
            hbm = profile.setdefault("hbm", {})
            hbm["measured_bw_gbps"] = (fit.get("hbm") or {}).get(
                "measured_bw_gbps")
            hbm["measured_bw_label"] = (fit.get("hbm") or {}).get("label")
            hbm["quality_bw_ceiling_gbps"] = (
                (fit.get("quality") or {}).get("bw_ceiling_gbps"))
            launch = (fit.get("launch") or {}).get("floor_us")
            if launch is not None:
                profile["runtime"] = {
                    "launch_us": {
                        "value": launch,
                        "method": (fit.get("launch") or {}).get("method"),
                        "n": (fit.get("launch") or {}).get("n"),
                        "source": (fit.get("launch") or {}).get("source"),
                    }}
            compute = profile.setdefault("compute", {})
            fit_group = (fit.get("compute") or {}).get("group")
            dense_groups = {str(item) for item in
                            ((policy.get("fit") or {}).get(
                                "dense_compute_groups") or ())}
            if fit_group in dense_groups:
                # The calibration output is self-contained: record why a
                # measured group may be used as a dense peak.
                compute["calibrated_peak_group"] = fit_group
            else:
                # The fit no longer supports a dense peak; do not leave a
                # stale selector behind.
                compute.pop("calibrated_peak_group", None)
            peaks = _calibrated_peaks(fit, profile, policy)
            # Replace, never merge: a recalibration that no longer yields a
            # dense floor must not leave stale promoted keys behind.
            compute["calibrated_peaks_tflops"] = peaks
            profile["calibration_status"] = "calibrated"
    return out


def _calibrate(args: argparse.Namespace) -> int:
    backend = MacaBackend(profile_dir=args.profile_dir,
                          source_root=args.source_root)
    results = backend.calibrate_many(args.sku or None)
    if args.output:
        out_path = Path(args.output).expanduser()
        if out_path.exists() and not args.force:
            print(f"metax-sim: refusing to overwrite {out_path} without --force",
                  file=sys.stderr)
            return 2
        out_path.parent.mkdir(parents=True, exist_ok=True)
        calibrated = _calibrated_document(backend, results)
        temporary = out_path.with_suffix(out_path.suffix + ".tmp")
        temporary.write_text(json.dumps(calibrated, indent=2,
                                        ensure_ascii=False) + "\n",
                             encoding="utf-8")
        os.replace(temporary, out_path)
        results["written"] = str(out_path)
    if args.format == "json":
        return _emit(results, "json")
    lines = ["# MACA calibration", ""]
    for sku, fit in (results.get("skus") or {}).items():
        lines.append(f"## {sku}: {fit.get('status')}")
        if fit.get("reason"):
            lines.append(f"- reason: {fit.get('reason')} ({fit.get('detail', '')})")
        hbm = fit.get("hbm") or {}
        if hbm.get("measured_bw_gbps") is not None:
            lines.append(
                f"- HBM measured: {hbm['measured_bw_gbps']:.1f} GB/s "
                f"(theoretical {hbm.get('theoretical_bw_gbps')})")
        launch = (fit.get("launch") or {}).get("floor_us")
        if launch is not None:
            lines.append(f"- launch floor: {launch:.2f} us")
        lines.append(f"- groups: {', '.join((fit.get('groups') or {}).keys())}")
        holdout = fit.get("holdout") or {}
        lines.append(f"- heldout: {holdout.get('verdict')} "
                     f"(<= {holdout.get('tolerance_relative')} relative)")
        lines.append("")
    print("\n".join(lines).rstrip())
    return 0


def _report(args: argparse.Namespace) -> int:
    backend = MacaBackend(profile_dir=args.profile_dir,
                          source_root=args.source_root)
    report = backend.report()
    if args.format == "json":
        return _emit(report, "json")
    lines = ["# MetaX MACA Sim profile report", ""]
    lines.append(f"profile dir: `{report['profile_dir']}`")
    lines.append("")
    lines.append("| SKU | status | HBM measured GB/s | HBM theoretical GB/s | "
                 "AP | HBM GB | measured rows | groups |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for sku in report["skus"]:
        hbm = sku.get("hbm") or {}
        geometry = sku.get("geometry") or {}
        lines.append(
            f"| {sku['sku']} | {sku['calibration_status']} "
            f"| {_fmt(hbm.get('measured_bw_gbps'))} "
            f"| {_fmt(hbm.get('theoretical_bw_gbps'))} "
            f"| {geometry.get('ap_count')} | {geometry.get('hbm_gb')} "
            f"| {sku.get('measured_rows')} "
            f"| {', '.join(sku.get('calibrated_groups') or [])} |")
    lines.append("")
    lines.append("## Sources and gaps")
    lines.append("")
    for sku in report["skus"]:
        lines.append(f"### {sku['sku']}")
        for item in sku.get("provenance") or ():
            lines.append(f"- {item['repository']}@{item['revision']}:"
                         f"{item['relative_path']}")
        for gap in sku.get("gaps") or ():
            lines.append(f"- GAP: {gap}")
        lines.append("")
    print("\n".join(lines).rstrip())
    return 0


def _structure_document(args: argparse.Namespace) -> dict[str, Any] | None:
    """Export a timing-free structure from a declared case or declaration."""
    if not args.case and not args.structure:
        return None
    if not args.structure:
        return structure_from_case_file(
            args.case, phase=args.phase, tokens=args.tokens)
    provider = DeclaredStructureProvider.from_file(args.structure)
    if not args.case:
        return provider.export(phase=args.phase, tokens=args.tokens)
    case_document, case_digest = read_document(args.case)
    if not isinstance(case_document, Mapping):
        raise ModelingError("case_mapping_required")
    source = dict(provider.source or {})
    source["case_sha256"] = case_digest
    phase = args.phase or provider.declared_phase
    if phase is None:
        raise ModelingError("structure_phase_required")
    tokens = (args.tokens if args.tokens is not None
              else provider.declared_tokens)
    if tokens is None:
        raise ModelingError("structure_tokens_required")
    return export_structure(
        parse_case_document(case_document), phase=phase, tokens=tokens,
        context=provider.declared_context or 0,
        sequences=provider.declared_sequences or 1,
        provider=provider, source=source)


def _structure_gap(detail: str) -> dict[str, Any]:
    return {
        "schema": STRUCTURE_GAP_SCHEMA,
        "status": "not_available",
        "reason": "structure_provider_required",
        "detail": detail,
        "structure": None,
    }


def _structure(args: argparse.Namespace) -> int:
    document = _structure_document(args)
    if document is None:
        return _emit(_structure_gap(
            "no structure declaration supplied; pass --structure "
            "<metax-model-structure/1 JSON/YAML> (optionally with --case "
            "to bind it) or --case <metax-sim.case/1 JSON> for the "
            "declared case-geometry projection"), args.format)
    return _emit(document, args.format)


def _graph(args: argparse.Namespace) -> int:
    """Return a timing-free graph view of a declared structure or case."""
    document = _structure_document(args)
    if document is None:
        return _emit(_structure_gap(
            "no structure declaration supplied; pass --structure or --case "
            "to export the declared graph"), args.format)
    attach_subgraph_math(document)
    nodes = [{
        key: node.get(key) for key in (
            "node_id", "op", "family", "role", "layer", "stage", "deps",
            "subgraph", "physical_signature")
    } for node in document.get("nodes") or ()]
    subgraphs = [{
        key: group.get(key) for key in (
            "subgraph_id", "node_ids", "role", "family", "replica", "stage",
            "phase")
    } for group in document.get("subgraphs") or ()]
    result = {
        "schema": "metax-sim.graph/1",
        "graph_id": document.get("graph_id"),
        "model": document.get("model"),
        "execution": document.get("execution"),
        "timing_free": True,
        "node_count": len(nodes),
        "subgraph_count": len(subgraphs),
        "nodes": nodes,
        "subgraphs": subgraphs,
        "subgraph_math_by_family": document.get("subgraph_math_by_family"),
        "source": document.get("source"),
    }
    leaked = find_timing_keys(result)
    if leaked:
        raise ModelingError(f"graph_view_carries_timing:{leaked[0]}")
    return _emit(result, args.format)


def _read_mapping(path: str, kind: str) -> tuple[dict[str, Any], str]:
    payload, digest = read_document(path)
    if not isinstance(payload, Mapping):
        raise ModelingError(f"{kind}_mapping_required")
    return dict(payload), digest


def _write_document(path: str, payload: Mapping[str, Any],
                    force: bool) -> str:
    out_path = Path(path).expanduser()
    if out_path.exists() and not force:
        raise ModelingError(f"refusing_to_overwrite:{out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_suffix(out_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False)
                         + "\n", encoding="utf-8")
    os.replace(temporary, out_path)
    return str(out_path)


def _compose(args: argparse.Namespace) -> int:
    """Compose a five-key Case from a declared model and hardware source."""
    model, model_digest = _read_mapping(args.model, "model")
    materializer = None
    hardware_digest = None
    hardware: Any = args.hardware
    if Path(args.hardware).is_file():
        hardware, hardware_digest = _read_mapping(args.hardware, "hardware")
    elif args.hardware.endswith((".json", ".yaml", ".yml")) \
            or os.sep in args.hardware:
        raise ModelingError(f"hardware_file_not_found:{args.hardware}")
    else:
        materializer = MacaBackend(profile_dir=args.profile_dir,
                                   source_root=args.source_root)
    provenance = {"model_sha256": model_digest}
    if hardware_digest:
        provenance["hardware_sha256"] = hardware_digest
    try:
        case = compose_case(
            model, hardware, tp=args.tp, dp=args.dp, ep=args.ep, pp=args.pp,
            pcp=args.pcp, cp=args.cp, num_devices=args.num_devices,
            ranks_per_node=args.ranks_per_node, materializer=materializer,
            quant=args.quant, layers=args.layers, num_experts=args.num_experts,
            top_k=args.top_k, prompt_tokens=args.prompt_tokens,
            output_tokens=args.output_tokens, prefix_tokens=args.prefix_tokens,
            concurrency=args.concurrency, arrival_gap_ms=args.arrival_gap_ms,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_model_len=args.max_model_len, block_size=args.block_size,
            graph_capture_mode=args.graph_capture_mode,
            ttft_slo_ms=args.ttft_slo_ms, tpot_slo_ms=args.tpot_slo_ms,
            runtime_metadata={"compose": provenance})
    except ProfileNotCalibrated as exc:
        detail = f"{exc.code}: {exc.message}" if exc.code else exc.message
        raise ModelingError(f"hardware_profile_unavailable:{detail}") from exc
    payload = case.to_dict()
    if args.output:
        payload["output"] = _write_document(args.output, payload, args.force)
    return _emit(payload, args.format)


def _catalog(args: argparse.Namespace) -> int:
    """Adapt one declared HuggingFace config into a sim model declaration."""
    payload, digest = read_document(args.hf_config)
    if not isinstance(payload, Mapping):
        raise ModelingError("hf_config_mapping_required")
    model = ModelSpec.from_hf_config(payload, name=args.name, quant=args.quant)
    declaration = model.to_declaration()
    result = {
        "schema": "metax-sim.model-catalog/1",
        "kind": "hf_config",
        "source": {"kind": "hf_config_file", "sha256": digest},
        "models": [{
            "name": model.name,
            "attention": model.attention,
            "ffn": model.ffn,
            "catalog_facts": dict(model.catalog_facts),
            "declaration": declaration,
        }],
    }
    if args.output:
        result["output"] = _write_document(
            args.output, declaration, args.force)
    return _emit(result, args.format)


def _sweep(args: argparse.Namespace) -> int:
    """Rank declared topologies with a declared metric table."""
    case_document, _ = read_document(args.case)
    if not isinstance(case_document, Mapping):
        raise ModelingError("case_mapping_required")
    evaluator = DeclaredSweepEvaluator.from_file(args.evaluations)
    result = sweep_topologies(
        parse_case_document(case_document), evaluator,
        num_devices=args.num_devices,
        allow_dp=not args.no_dp, allow_ep=not args.no_ep,
        allow_pp=not args.no_pp, allow_pcp=args.allow_pcp,
        sla_ms=args.sla_ms, max_sequences=args.max_sequences,
        max_candidates=args.max_candidates)
    result["evaluator"] = dict(evaluator.source)
    result["evaluation_basis"] = (
        "declared_metrics_joined_by_topology; not a prediction or a "
        "measurement")
    return _emit(result, args.format)


_SIM_MACHINE_FIELDS = frozenset({
    "name", "num_devices", "dies", "links", "ranks_per_node",
    "dies_per_package", "hardware_key", "assumptions", "architecture",
})


def _is_shared_case_document(payload: Mapping[str, Any]) -> bool:
    """True for the shared five-key ``contracts.Case`` shape.

    The profiler exporter emits ``machine`` as ``contracts.Machine``: device
    indices (or no device list), never materialized device records.  A Sim Case
    always has the ``metax-sim.case/1`` schema and materialized hardware.
    """
    if payload.get("schema") == SIM_CASE:
        return False
    keys = set(payload) - {"schema"}
    if not keys or not keys <= {"machine", "model", "workload", "runtime", "slo"}:
        return False
    machine = payload.get("machine")
    if not isinstance(machine, Mapping):
        return False
    if set(machine) & _SIM_MACHINE_FIELDS:
        return False
    # The shared Machine field set may grow (for example a new version key);
    # detection is based on the shape Sim owns: no materialized device records
    # or Sim hardware keys, and contract device indices when present.
    devices = machine.get("devices")
    if devices is None:
        return bool(set(machine) & {
            "sku", "device_count", "xcore_arch", "driver_version",
            "maca_version", "topology"})
    return isinstance(devices, (list, tuple)) and all(
        isinstance(item, int) and not isinstance(item, bool)
        for item in devices)


def _validate(args: argparse.Namespace) -> int:
    """Validate one declared structure document or one sim Case."""
    if bool(args.structure) == bool(args.case):
        raise ModelingError(
            "validate_requires_exactly_one_of_structure_or_case")
    if args.structure:
        payload, digest = read_document(args.structure)
        problems: list[str] = []
        contract = None
        declared_schema = None
        if not isinstance(payload, Mapping):
            problems.append("structure_document_mapping_required")
        else:
            declared_schema = payload.get("schema")
            if declared_schema != MODEL_STRUCTURE:
                problems.append(f"schema_invalid:{declared_schema!r}")
            # The contract validator checks node records; the document as a
            # whole must stay timing-free too (for example a duration under
            # ``model`` must not pass validation unnoticed).
            for key in find_timing_keys(payload):
                problems.append(f"structure_carries_timing:{key}")
            try:
                contract = ModelStructure.from_dict(dict(payload))
                problems.extend(contract.validate())
            except (AttributeError, KeyError, TypeError, ValueError,
                    ModelingError) as exc:
                problems.append(f"structure_parse_failed:{exc}")
        result = {
            "schema": VALIDATION_SCHEMA, "kind": "structure",
            "valid": not problems, "problems": problems,
            "declared_schema": declared_schema,
            "graph_id": contract.graph_id if contract is not None else None,
            "node_count": len(contract.nodes) if contract is not None else 0,
            "subgraph_count": (len(contract.subgraphs)
                               if contract is not None else 0),
            "source": {"kind": "structure_file", "sha256": digest},
        }
        return _emit(result, args.format, 0 if not problems else 1)
    payload, digest = read_document(args.case)
    problems = []
    if isinstance(payload, Mapping) and _is_shared_case_document(payload):
        # F2-R10-15: the Profiler exports the shared five-key Case whose
        # ``machine.devices`` are device indices (or absent).  Validate that
        # contract at the boundary instead of feeding it to the sim hardware
        # parser, which requires materialized device records.
        declared_schema = payload.get("schema")
        device_count = None
        try:
            contract = ContractCase.from_dict(dict(payload))
            problems.extend(contract.validate())
            device_count = (len(contract.machine.devices)
                            if contract.machine.devices is not None
                            else contract.machine.device_count)
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"case_contract_parse_failed:{exc}")
        result = {
            "schema": VALIDATION_SCHEMA, "kind": "case_contract",
            "valid": not problems, "problems": problems,
            "declared_schema": declared_schema,
            "device_count": device_count,
            "source": {"kind": "case_file", "sha256": digest},
        }
        return _emit(result, args.format, 0 if not problems else 1)
    try:
        case = parse_case_document(payload)
        problems.extend(case.validate())
    except (ModelingError, ValueError) as exc:
        problems.append(str(exc))
    result = {
        "schema": VALIDATION_SCHEMA, "kind": "case",
        "valid": not problems, "problems": problems,
        "source": {"kind": "case_file", "sha256": digest},
    }
    return _emit(result, args.format, 0 if not problems else 1)


def _observations(args: argparse.Namespace) -> int:
    """Index declared observation files; no profiler private store is read."""
    index_path = Path(args.index).expanduser()
    index_path.parent.mkdir(parents=True, exist_ok=True)
    scanned = []
    with ObservationIndex(index_path) as index:
        for directory in args.scan or ():
            scanned.append({"root": str(directory), "inventory":
                            index.scan(directory)})
        inventory = index.inventory()
        sources = index.find_sources(args.find) if args.find else None
    payload = {
        "schema": "metax-sim.observations/1",
        "index": str(index_path),
        "scanned": scanned,
        "inventory": inventory,
        "sources": sources,
    }
    if args.output:
        payload["output"] = _write_document(args.output, payload, args.force)
    return _emit(payload, args.format)


def _accuracy(args: argparse.Namespace) -> int:
    payload, digest = read_document(args.packet)
    if not isinstance(payload, Mapping):
        raise ModelingError("accuracy_campaign_mapping_required")
    report = accuracy_report(dict(payload))
    report["source"] = {"kind": "accuracy_campaign", "sha256": digest}
    return _emit(report, args.format)


def _profiler_rows_cmd(args: argparse.Namespace) -> int:
    result = profiler_rows(args.source, limit=args.limit,
                           row_kind=args.kind)
    return _emit(result, args.format)


def _compare_cohorts(args: argparse.Namespace) -> int:
    source = args.input or getattr(args, "source", None)
    if source is None:
        raise ModelingError("cohort_comparison_source_required")
    result = compare_cohorts(source, structure=args.structure)
    return _emit(result, args.format)


def _compare_skus(args: argparse.Namespace) -> int:
    backend = MacaBackend(profile_dir=args.profile_dir,
                          source_root=args.source_root)
    requests: list[OperatorRequest] = []
    if args.case:
        _, case_requests = _case_requests(args.case, dtype=args.dtype)
        requests.extend(case_requests)
    if args.op:
        requests.append(OperatorRequest(
            op=args.op, sku="", family=args.family or "", dtype=args.dtype,
            params=_params(args.param), shape=args.shape, phase=args.phase,
            world_size=args.world_size,
            tensor_parallel=args.tensor_parallel))
    if not requests:
        raise ModelingError("sku_comparison_requires_case_or_op")
    rows = []
    for sku in args.sku:
        try:
            profile = backend.profile(sku)
        except ProfileNotCalibrated as exc:
            rows.append({
                "sku": sku, "calibration_status": "unknown",
                "profile": None, "status": "not_calibrated",
                "reason": ReasonCode.UNSUPPORTED_SKU.value,
                "detail": f"{exc.code}: {exc.message}",
                "predictions": [],
            })
            continue
        status = backend.registry.calibration_status(profile)
        predictions = []
        for request in requests:
            try:
                predictions.append(
                    backend.predict(_with_sku(request, sku)).to_dict())
            except CapabilityGap as exc:
                predictions.append(_gap_record(exc))
            except ModelingError as exc:
                predictions.append(_missing_prediction(
                    request.op, sku=sku,
                    reason=ReasonCode.INVALID_INPUT.value, detail=str(exc)))
        rows.append({
            "sku": sku,
            "display_name": profile.get("display_name"),
            "calibration_status": status,
            "calibration_gap": profile.get("calibration_gap"),
            "profile": {
                "sku": profile.get("sku"),
                "arch_family": profile.get("arch_family"),
                "geometry": deepcopy(profile.get("geometry")),
                "hbm": {
                    "measured_bw_gbps": (profile.get("hbm") or {}).get(
                        "measured_bw_gbps"),
                    "theoretical_bw_gbps": (profile.get("hbm") or {}).get(
                        "theoretical_bw_gbps"),
                },
            },
            "status": ("calibrated"
                       if predictions and all(
                           item.get("calibrated") for item in predictions)
                       else "partial" if any(
                           item.get("calibrated") for item in predictions)
                       else "not_calibrated"),
            "predictions": predictions,
        })
    result = {
        "schema": "metax-sim.sku-comparison/1",
        "basis": ("same declared requests evaluated per SKU; each prediction "
                  "keeps its own measured/ideal/predicted separation"),
        "request_count": len(requests),
        "skus": rows,
    }
    return _emit(result, args.format)


def _doctor(args: argparse.Namespace) -> int:
    backend = MacaBackend(profile_dir=args.profile_dir,
                          source_root=args.source_root)
    registry = backend.registry
    sku_rows = []
    for sku in registry.skus():
        profile = registry.get(sku)
        unavailable = backend.store_for(sku).unavailable_reason(sku)
        sku_rows.append({
            "sku": sku,
            "calibration_status": registry.calibration_status(profile),
            "display_name": profile.get("display_name"),
            "calibration_source": (
                "available" if unavailable is None else unavailable[0].value),
            "calibration_source_detail": (
                None if unavailable is None else unavailable[1]),
        })
    optional = {}
    for name in ("ijson", "yaml"):
        try:
            __import__(name)
        except ImportError:
            optional[name] = False
        else:
            optional[name] = True
    checks = [{
        "name": "profile_registry",
        "status": "ok" if sku_rows else "gap",
        "detail": (f"{len(sku_rows)} SKU row(s) loaded from "
                   f"{registry.profile_dir}"),
    }, {
        "name": "calibration_sources",
        "status": "ok",
        "detail": {
            "available": sum(row["calibration_source"] == "available"
                             for row in sku_rows),
            "unavailable": sum(row["calibration_source"] != "available"
                               for row in sku_rows),
        },
    }, {
        "name": "optional_json_dependencies",
        "status": "ok" if all(optional.values()) else "degraded",
        "detail": optional,
    }, {
        "name": "c11_accel",
        "status": "deferred",
        "detail": "pure-Python runtime; build_accel is a documented no-op",
    }]
    result = {
        "schema": "metax-sim.doctor/1",
        "command": "doctor",
        "status": "ok",
        "device_context_created": False,
        "profile_dir": str(registry.profile_dir),
        "skus": sku_rows,
        "checks": checks,
        "notes": [
            "Read-only readiness probe. It does not run mx-smi, load a device "
            "context, start the Engine or call a remote host.",
            "A missing calibration source is reported as N/A; it never "
            "borrows another SKU's values.",
        ],
    }
    return _emit(result, args.format)


def _remote_guide(args: argparse.Namespace) -> int:
    result = {
        "schema": "metax-sim.remote-guide/1",
        "command": "remote-guide",
        "kind": "read_only_guide",
        "device_context_created": False,
        "preconditions": [
            "Copy the repository to the target host or mount it read-only.",
            "Use the caller's existing SSH configuration; this guide embeds "
            "no credential, host and writes no remote path.",
        ],
        "commands": [
            {
                "purpose": "readiness probe (no device context)",
                "command": "PYTHONPATH=src python -m metax_mindie sim doctor",
            },
            {
                "purpose": "fit a measured SKU from its declared CSV",
                "command": (
                    "PYTHONPATH=src python -m metax_mindie sim calibrate "
                    "--profile-dir <profiles> --source-root <source-tree> "
                    "--sku <SKU> --output <calibrated.json>"),
            },
            {
                "purpose": "price one declared operator",
                "command": (
                    "PYTHONPATH=src python -m metax_mindie sim predict "
                    "--profile-dir <profiles> --sku <SKU> --op gemm "
                    "--dtype bf16 --param M=4096 --param N=4096 --param K=4096"),
            },
            {
                "purpose": "validate a profiler-exported Case",
                "command": (
                    "PYTHONPATH=src python -m metax_mindie sim validate "
                    "--case exported_case.json"),
            },
        ],
        "environment": {
            "METAX_MINDIE_PROFILE_DIR": (
                "optional default profile directory; an explicit "
                "--profile-dir wins"),
            "METAX_MINDIE_MX_SMI": (
                "optional mx-smi executable name; only discovery reads it"),
        },
        "limitations": [
            "The guide is static documentation. It performs no remote call.",
            "Remote execution, container setup and credential handling belong "
            "to external tooling, not Sim.",
        ],
    }
    return _emit(result, args.format)


def _sla(args: argparse.Namespace) -> int:
    case_path = args.case or getattr(args, "case_arg", None)
    if case_path is None:
        raise ModelingError("sla_requires_case")
    case_document, case_digest = read_document(case_path)
    if not isinstance(case_document, Mapping):
        raise ModelingError("case_mapping_required")
    evaluator = DeclaredBatchEvaluator.from_file(args.evaluations)
    result = solve_sla_sizing(
        dict(case_document), evaluator,
        sla_ms=args.sla_ms, max_sequences=args.max_sequences,
        tokens_per_seq=args.tokens_per_seq,
        emitted_tokens_per_seq=args.emitted_tokens_per_seq,
        phase=args.phase, require_monotone=not args.no_monotone)
    result["case_source"] = {"kind": "case_file", "sha256": case_digest}
    result["evaluator"] = dict(evaluator.source)
    result["evaluation_basis"] = (
        "declared_batch_rows; not a physical full-model evaluation")
    return _emit(result, args.format)


def _efficiency(args: argparse.Namespace) -> int:
    case_path = args.case or getattr(args, "case_arg", None)
    if case_path is None:
        raise ModelingError("efficiency_requires_case")
    case_document, case_digest = read_document(case_path)
    if not isinstance(case_document, Mapping):
        raise ModelingError("case_mapping_required")
    peaks = extract_hardware_peaks(dict(case_document))
    rows_payload, rows_digest = read_document(args.rows)
    if isinstance(rows_payload, Mapping):
        raw_rows = rows_payload.get("rows")
    else:
        raw_rows = rows_payload
    if not isinstance(raw_rows, (list, tuple)) or not raw_rows:
        raise ModelingError("efficiency_requires_declared_rows")
    rows = [dict(row) for row in raw_rows if isinstance(row, Mapping)]
    if not rows:
        raise ModelingError("efficiency_requires_declared_rows")
    result = network_efficiency(
        rows, duration_ms=args.duration_ms, peaks=peaks)
    result["case_source"] = {"kind": "case_file", "sha256": case_digest}
    result["rows_source"] = {"kind": "declared_rows", "sha256": rows_digest}
    result["hardware_peaks"] = {
        key: peaks.get(key) for key in (
            "compute_peaks", "default_dtype", "vector_peak_ops_per_s",
            "hbm_peak_bytes_per_s", "read_peak_bytes_per_s",
            "write_peak_bytes_per_s", "link_peak_bytes_per_s",
            "link_peak_reason", "intra_package_link_bytes_per_s",
            "inter_package_link_bytes_per_s", "inter_package_link_reason")
    }
    result["evaluation_basis"] = (
        "declared physical work over the caller-supplied span; nominal "
        "peak-relative metrics, not a prediction")
    return _emit(result, args.format)


def _study(args: argparse.Namespace) -> int:
    manifest_path_value = args.manifest or getattr(args, "manifest_arg", None)
    if manifest_path_value is None:
        raise ModelingError("study_requires_manifest")
    manifest, manifest_digest = read_document(manifest_path_value)
    if not isinstance(manifest, Mapping):
        raise ModelingError("study_manifest_mapping_required")
    manifest_path = Path(manifest_path_value).expanduser().resolve()
    root = manifest_path.parent
    options = dict(manifest.get("options") or {})
    if options.get("serving"):
        raise ModelingError(
            "study_serving_requires_a_physical_serve_evaluator")
    candidates = []
    for row in manifest.get("candidates") or ():
        if not isinstance(row, Mapping):
            raise ModelingError("study_candidate_mapping_required")
        case = row.get("case")
        if isinstance(case, str):
            payload, _ = read_document(root / case)
            case = payload
        if not isinstance(case, Mapping):
            raise ModelingError(
                f"study_candidate_case_required:{row.get('id')}")
        candidates.append({**dict(row), "case": dict(case)})
    probes = [dict(row) for row in manifest.get("probes") or ()
              if isinstance(row, Mapping)]
    candidate_keys = {}
    for candidate in candidates:
        raw = candidate["case"]
        if candidate.get("overrides"):
            raw = case_with_overrides(raw, candidate["overrides"])
        candidate_keys[str(candidate["id"])] = case_fingerprint(
            parse_case(raw).to_dict())
    declared_rows = manifest.get("evaluations") or ()
    if isinstance(declared_rows, Mapping):
        declared_rows = [
            {**dict(row), "candidate": key.split("|", 1)[0],
             "probe": key.split("|", 1)[1]}
            for key, row in declared_rows.items() if isinstance(row, Mapping)
            and "|" in str(key)
        ]
    evaluator_rows = {}
    for row in declared_rows:
        if not isinstance(row, Mapping):
            continue
        candidate = str(row.get("candidate"))
        probe = str(row.get("probe"))
        case_key = candidate_keys.get(candidate)
        if case_key is None:
            raise ModelingError(
                f"study_evaluation_unknown_candidate:{candidate}")
        evaluator_rows[(case_key, probe)] = {
            key: value for key, value in row.items()
            if key not in {"candidate", "probe"}}
    evaluator = DeclaredStudyEvaluator(
        evaluator_rows,
        source={"kind": "declared_study_rows",
                "manifest_sha256": manifest_digest})
    result = study(candidates, probes, evaluator, **options)
    result["manifest_source"] = {
        "kind": "study_manifest", "sha256": manifest_digest}
    result["evaluator"] = dict(evaluator.source)
    result["evaluation_basis"] = (
        "declared (candidate, probe) rows joined by exact case fingerprint; "
        "not a physical full-model evaluation")
    return _emit(result, args.format,
                 0 if result.get("status") == "completed" else 2)


def _build_accel(args: argparse.Namespace) -> int:
    result = {
        "schema": "metax-sim.build-accel/1",
        "status": "deferred",
        "ok": True,
        "backend": "python",
        "built": False,
        "c11_available": False,
        "reason": "c11_accel_optional_deferred",
        "detail": (
            "The delivered Sim runtime is pure Python. There is no C/CUDA "
            "engine source in this repository, so this command reports the "
            "explicit no-op instead of pretending to compile an artifact."),
    }
    return _emit(result, args.format)


def _fmt(value: Any) -> str:
    return "-" if value is None else f"{float(value):.1f}"


def _emit(payload: Mapping[str, Any], fmt: str, code: int = 0) -> int:
    if fmt == "json":
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"# {payload.get('schema', 'metax-sim')}")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metax-sim",
        description="MetaX MACA simulator: profiles, operator families, "
                    "calibration and reports",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--profile-dir", default=None,
            help="directory of profiles/*.json; add a new measured SKU by "
                 "placing a profile document there")
        p.add_argument(
            "--source-root", default=None,
            help="root of the measured source tree; measured_ops.path is "
                 "relative to this root (default: the profile-declared "
                 "measured_ops.source_root under the repository). Pass the "
                 "measured tree root itself, not the enclosing monorepo root.")

    predict = sub.add_parser("predict", help="price one operator or a case")
    common(predict)
    predict.add_argument("--case", default=None)
    predict.add_argument("--op", default=None)
    predict.add_argument("--family", default=None)
    predict.add_argument("--sku", default=None)
    predict.add_argument("--dtype", default="bf16")
    predict.add_argument("--param", action="append", default=[],
                         help="k=v operator geometry, repeatable")
    predict.add_argument("--shape", default=None)
    predict.add_argument("--phase", default=None)
    predict.add_argument("--world-size", type=int, default=1)
    predict.add_argument("--tensor-parallel", type=int, default=1)
    predict.add_argument("--discover", action="store_true")
    predict.add_argument("--mx-smi-output", default=None,
                         help="parse this inventory text instead of running mx-smi")
    predict.add_argument("--format", choices=("json", "md"), default="json")
    predict.add_argument("--strict", action="store_true",
                         help="return 3 when any prediction is not calibrated")
    predict.set_defaults(func=_predict)

    operators = sub.add_parser("operators", help="list the operator catalog")
    common(operators)
    operators.add_argument("--family", default=None)
    operators.add_argument("--sku", default=None)
    operators.add_argument("--format", choices=("json", "md"), default="json")
    operators.set_defaults(func=_operators)

    calibrate = sub.add_parser("calibrate", help="fit SKU calibration from CSVs")
    common(calibrate)
    calibrate.add_argument("--sku", action="append", default=[])
    calibrate.add_argument("--format", choices=("json", "md"), default="json")
    calibrate.add_argument(
        "--output", default=None,
        help="write a calibrated profile document here; new measured SKUs "
             "can then be kept as their own profiles/<sku>.json with "
             "calibration.measured_ops.source_root and .path")
    calibrate.epilog = (
        "measured source contract: measured_ops.path is relative to "
        "measured_ops.source_root (repository-relative unless absolute); "
        "--source-root overrides that tree root for every SKU. To add a "
        "measured SKU, create a profile entry with aliases, geometry, hbm, "
        "capabilities and calibration.measured_ops, then run "
        "`metax-sim calibrate --sku <SKU>` to fit and record the calibration. "
        "A profile document may declare its own catalog/calibration_policy; "
        "those are scoped to the SKUs in that document, so a measured SKU can "
        "sit next to the bundled maca.json without replacing it.")
    calibrate.add_argument("--force", action="store_true")
    calibrate.set_defaults(func=_calibrate)

    report = sub.add_parser("report", help="profile/calibration status report")
    common(report)
    report.add_argument("--format", choices=("json", "md"), default="md")
    report.set_defaults(func=_report)

    structure = sub.add_parser(
        "structure",
        help="export a metax-model-structure/1 document from a declared "
             "structure or case")
    structure.add_argument(
        "--structure", default=None,
        help="declared metax-model-structure/1 document (JSON/YAML); with "
             "--case it is exported through export_structure()")
    structure.add_argument(
        "--case", default=None,
        help="metax-sim.case/1 JSON document path; without --structure this "
             "exports the coarse declared case-geometry projection")
    structure.add_argument("--phase", choices=("prefill", "decode"), default=None,
                           help="declared execution phase (default: declared "
                                "phase; case projection defaults to the case)")
    structure.add_argument("--tokens", type=int, default=None,
                           help="declared token count for tensor contracts")
    structure.add_argument("--format", choices=("json", "md"), default="json")
    structure.set_defaults(func=_structure)

    compose = sub.add_parser(
        "compose", help="compose a five-key sim Case from declarations")
    common(compose)
    compose.add_argument("--model", required=True,
                         help="model declaration JSON/YAML path")
    compose.add_argument(
        "--hardware", required=True,
        help="hardware declaration JSON/YAML path, or a SKU resolved through "
             "the MACA profile registry")
    compose.add_argument("--tp", type=int, default=1)
    compose.add_argument("--dp", type=int, default=1)
    compose.add_argument("--ep", type=int, default=1)
    compose.add_argument("--pp", type=int, default=1)
    compose.add_argument("--pcp", type=int, default=1)
    compose.add_argument("--cp", type=int, default=1)
    compose.add_argument("--num-devices", type=int, default=None)
    compose.add_argument("--ranks-per-node", type=int, default=None)
    compose.add_argument("--quant", default=None)
    compose.add_argument("--layers", type=int, default=None)
    compose.add_argument("--num-experts", type=int, default=None)
    compose.add_argument("--top-k", type=int, default=None)
    compose.add_argument("--prompt-tokens", type=int, default=1024)
    compose.add_argument("--output-tokens", type=int, default=256)
    compose.add_argument("--prefix-tokens", type=int, default=0)
    compose.add_argument("--concurrency", type=int, default=1)
    compose.add_argument("--arrival-gap-ms", type=float, default=0.0)
    compose.add_argument("--max-num-seqs", type=int, default=256)
    compose.add_argument("--max-num-batched-tokens", type=int, default=8192)
    compose.add_argument("--max-model-len", type=int, default=None)
    compose.add_argument("--block-size", type=int, default=16)
    compose.add_argument("--graph-capture-mode", default="none",
                         choices=("none", "piecewise", "full"))
    compose.add_argument("--ttft-slo-ms", type=float, default=None)
    compose.add_argument("--tpot-slo-ms", type=float, default=None)
    compose.add_argument("--output", default=None,
                         help="write the composed Case JSON here")
    compose.add_argument("--force", action="store_true")
    compose.add_argument("--format", choices=("json", "md"), default="json")
    compose.set_defaults(func=_compose)

    catalog = sub.add_parser(
        "catalog",
        help="adapt a declared HuggingFace config.json into a sim model "
             "declaration")
    catalog.add_argument(
        "--hf-config", required=True,
        help="HuggingFace config.json path; only declared geometry fields are "
             "read (no model-name inference)")
    catalog.add_argument("--name", default=None,
                         help="declaration name (default: the HF model_type)")
    catalog.add_argument(
        "--quant", default=None,
        help="explicit quant preset (for example fp8, w8a8, mxfp4) when the "
             "HF config declares quantization_config; HF quantization is "
             "never guessed")
    catalog.add_argument("--output", default=None,
                         help="write the model declaration consumed by "
                              "`sim compose --model`")
    catalog.add_argument("--force", action="store_true")
    catalog.add_argument("--format", choices=("json", "md"), default="json")
    catalog.set_defaults(func=_catalog)

    sweep = sub.add_parser(
        "sweep", help="rank declared parallel topologies against a declared "
                      "metric table")
    sweep.add_argument("--case", required=True,
                       help="metax-sim.case/1 JSON document path")
    sweep.add_argument(
        "--evaluations", required=True,
        help="metax-sim.sweep-evaluations/1 JSON/YAML declared metric table "
             "(by_candidate, by_parallel or default)")
    sweep.add_argument("--num-devices", type=int, default=None)
    sweep.add_argument("--no-dp", action="store_true")
    sweep.add_argument("--no-ep", action="store_true")
    sweep.add_argument("--no-pp", action="store_true")
    sweep.add_argument("--allow-pcp", action="store_true")
    sweep.add_argument("--sla-ms", type=float, default=None)
    sweep.add_argument("--max-sequences", type=int, default=256)
    sweep.add_argument("--max-candidates", type=int, default=512)
    sweep.add_argument("--format", choices=("json", "md"), default="json")
    sweep.set_defaults(func=_sweep)

    validate = sub.add_parser(
        "validate", help="validate a declared structure or a sim Case")
    validate.add_argument("--structure", default=None,
                          help="metax-model-structure/1 JSON/YAML path")
    validate.add_argument("--case", default=None,
                          help="metax-sim.case/1 JSON path or the shared "
                               "five-key Case exported by Profiler")
    validate.add_argument("--format", choices=("json", "md"), default="json")
    validate.set_defaults(func=_validate)

    graph = sub.add_parser(
        "graph", help="timing-free graph view of a declared structure/case")
    graph.add_argument("--structure", default=None,
                       help="declared metax-model-structure/1 document")
    graph.add_argument("--case", default=None,
                       help="metax-sim.case/1 JSON document path")
    graph.add_argument("--phase", choices=("prefill", "decode"), default=None)
    graph.add_argument("--tokens", type=int, default=None)
    graph.add_argument("--format", choices=("json", "md"), default="json")
    graph.set_defaults(func=_graph)

    observations = sub.add_parser(
        "observations", help="index declared observation files and report "
                             "the bounded inventory")
    observations.add_argument("index", help="local observation index path")
    observations.add_argument("--scan", action="append", default=[],
                              help="directory to index; repeatable")
    observations.add_argument("--find", default=None,
                              help="substring filter over registered sources")
    observations.add_argument("--output", default=None)
    observations.add_argument("--force", action="store_true")
    observations.add_argument("--format", choices=("json", "md"),
                              default="json")
    observations.set_defaults(func=_observations)

    accuracy = sub.add_parser(
        "accuracy", help="independent heldout accuracy/report over a declared "
                         "campaign packet")
    accuracy.add_argument("packet",
                          help="metax-sim.accuracy campaign JSON")
    accuracy.add_argument("--format", choices=("json", "md"), default="json")
    accuracy.set_defaults(func=_accuracy)

    rows = sub.add_parser(
        "profiler-rows", help="read rows from a published profiler analysis "
                              "report (JSON)")
    rows.add_argument("source", help="metax-profile-report/1 analysis JSON")
    rows.add_argument("--limit", type=int, default=1000)
    rows.add_argument("--kind",
                      choices=("observation", "category", "kernel"),
                      default=None)
    rows.add_argument("--format", choices=("json", "md"), default="json")
    rows.set_defaults(func=_profiler_rows_cmd)

    cohorts = sub.add_parser(
        "compare-cohorts",
        help="compare profiler cohort aggregates with a declared structure")
    cohorts.add_argument("source", nargs="?", default=None,
                         help="metax-profile-report/1 or "
                              "metax-profile-structure-mapping-report/1 JSON")
    cohorts.add_argument("--input", default=None,
                         help="same as the positional source")
    cohorts.add_argument("--structure", default=None,
                         help="optional declared metax-model-structure/1 JSON")
    cohorts.add_argument("--format", choices=("json", "md"), default="json")
    cohorts.set_defaults(func=_compare_cohorts)

    skus = sub.add_parser(
        "compare-skus",
        help="evaluate one declared request set across two or more SKUs")
    common(skus)
    skus.add_argument("--sku", action="append", default=[], required=True,
                      help="SKU name or alias; repeatable")
    skus.add_argument("--case", default=None,
                      help="metax-sim.case/1 JSON with operators")
    skus.add_argument("--op", default=None)
    skus.add_argument("--family", default=None)
    skus.add_argument("--dtype", default="bf16")
    skus.add_argument("--param", action="append", default=[],
                      help="k=v operator geometry, repeatable")
    skus.add_argument("--shape", default=None)
    skus.add_argument("--phase", default=None)
    skus.add_argument("--world-size", type=int, default=1)
    skus.add_argument("--tensor-parallel", type=int, default=1)
    skus.add_argument("--format", choices=("json", "md"), default="json")
    skus.set_defaults(func=_compare_skus)

    doctor = sub.add_parser(
        "doctor", help="read-only Sim readiness report (no device context)")
    common(doctor)
    doctor.add_argument("--format", choices=("json", "md"), default="json")
    doctor.set_defaults(func=_doctor)

    guide = sub.add_parser(
        "remote-guide", help="read-only command guide for on-host Sim runs")
    guide.add_argument("--format", choices=("json", "md"), default="json")
    guide.set_defaults(func=_remote_guide)

    sla = sub.add_parser(
        "sla", help="solve SLA-constrained concurrency from declared batch "
                    "rows")
    sla.add_argument("case_arg", nargs="?", default=None,
                     help="metax-sim.case/1 JSON document path")
    sla.add_argument("--case", default=None,
                     help="same as the positional case")
    sla.add_argument("--evaluations", required=True,
                     help="metax-sim.sla-evaluations/1 declared batch rows")
    sla.add_argument("--sla-ms", type=float, default=30.0)
    sla.add_argument("--max-sequences", type=int, default=256)
    sla.add_argument("--tokens-per-seq", type=int, default=1)
    sla.add_argument("--emitted-tokens-per-seq", type=float, default=None)
    sla.add_argument("--phase", choices=("prefill", "decode"),
                     default="decode")
    sla.add_argument("--no-monotone", action="store_true",
                     help="skip the monotonicity verification")
    sla.add_argument("--format", choices=("json", "md"), default="json")
    sla.set_defaults(func=_sla)

    efficiency = sub.add_parser(
        "efficiency", help="nominal MFU/MBU/link utilization from declared "
                           "work and a declared span")
    efficiency.add_argument("case_arg", nargs="?", default=None,
                            help="metax-sim.case/1 JSON document path")
    efficiency.add_argument("--case", default=None,
                            help="same as the positional case")
    efficiency.add_argument("--rows", required=True,
                            help="JSON work/duration rows (or a mapping with "
                                 "'rows')")
    efficiency.add_argument("--duration-ms", type=float, required=True,
                            help="real or declared span for those rows")
    efficiency.add_argument("--format", choices=("json", "md"),
                            default="json")
    efficiency.set_defaults(func=_efficiency)

    study_cmd = sub.add_parser(
        "study", help="rank explicit cases/probes over declared evaluation "
                      "rows")
    study_cmd.add_argument("manifest_arg", nargs="?", default=None,
                           help="study manifest with candidates, probes and "
                                "declared evaluations")
    study_cmd.add_argument("--manifest", default=None,
                           help="same as the positional manifest")
    study_cmd.add_argument("--format", choices=("json", "md"), default="json")
    study_cmd.set_defaults(func=_study)

    accel = sub.add_parser(
        "build-accel", help="report the optional C11 accelerator status")
    accel.add_argument("--format", choices=("json", "md"), default="json")
    accel.set_defaults(func=_build_accel)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ProfileNotCalibrated as exc:
        # No command produced its own report.  Emit the shared capability-gap
        # record and the boundary reason instead of a predict-report shell on
        # an unrelated command (for example ``operators --sku C999``).
        record = exc.to_dict()
        record["reason"] = ReasonCode.UNSUPPORTED_SKU.value
        record["detail"] = (
            f"{exc.code}: {exc.message}" if exc.code else exc.message)
        print(json.dumps(record, indent=2, ensure_ascii=False))
        return 0
    except (ModelingError, TypeError, ValueError) as exc:
        print(f"metax-sim: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
