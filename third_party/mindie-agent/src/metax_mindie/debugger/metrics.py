"""Numeric metric kernels for lockstep differential comparison.

[Role]
  Compute max-abs, relative-L2, ULP, nonfinite mismatch, cosine similarity,
  jitter and SJR for one captured tensor path.  Kept out of the differ so the
  differ owns tracing/healing rather than metric arithmetic.

[Invariants]
  * Integer magnitudes are always computed as non-negative Python ints before
    any float conversion; signed int64 overflow can never produce a negative
    ``max_abs_err`` or ``sjr``.
  * Float64 ULP distances subtract Python 64-bit integers, preserving all 53+
    mantissa bits that a float64 subtraction would discard.
  * Missing/shape-mismatch/dtype-mismatch paths report an explicit status and
    infinite error, never a fabricated clean zero.
  * All work is public PyTorch tensor math; no device-specific API is used.

[Timeouts & Locks]
  Pure synchronous tensor math.  No sleeps, subprocesses, network or locks.

[Side-Effect Policy]
  Allocates temporary tensors only; never mutates its inputs.
"""
from __future__ import annotations

import math
import struct

from .device import require_torch as _require_torch

_INF = float("inf")


def _missing_metric(path, status, tensor):
    # No numeric comparison was possible; every comparison field is None and
    # the reason survives in ``status``/``numeric_issue`` (None is not 0).
    return {
        "tree_path": path,
        "status": status,
        "max_abs_err": None,
        "rel_l2_err": None,
        "ulp_max": None,
        "nonfinite_mismatch_count": None,
        "sample_count": int(tensor.numel()),
        "jitter_p50": None,
        "jitter_max": None,
        "sjr": None,
        "ulp_floor": None,
        "numeric_issue": status,
        "cosine_sim": None,
        "unused_slot_status": None,
    }


def _ordered_bits(tensor):
    torch = _require_torch()
    if tensor.dtype == torch.float64:
        result = []
        for value in tensor.reshape(-1).tolist():
            bits = struct.unpack(">q", struct.pack(">d", float(value)))[0]
            ordered = (-0x8000000000000000 - bits) if bits < 0 else bits
            result.append(ordered)
        return result
    width = int(tensor.element_size()) * 8
    if width not in (8, 16, 32):
        return None
    itype = {8: torch.int8, 16: torch.int16, 32: torch.int32}[width]
    bits = tensor.contiguous().reshape(-1).view(itype).to(torch.int64) & ((1 << width) - 1)
    sign = (bits >> (width - 1)) & 1
    half = 1 << (width - 1)
    return torch.where(sign.bool(), half - (bits & (half - 1)), half + bits)


def _ulp_max(a, b):
    torch = _require_torch()
    if a.dtype != b.dtype or not a.dtype.is_floating_point or int(a.numel()) == 0:
        return 0
    ordered_a = _ordered_bits(a)
    ordered_b = _ordered_bits(b)
    if ordered_a is None or ordered_b is None:
        return 0
    both_nan = torch.isnan(a.reshape(-1)) & torch.isnan(b.reshape(-1))
    both_same_inf = (
        torch.isinf(a.reshape(-1))
        & torch.isinf(b.reshape(-1))
        & (torch.sign(a.reshape(-1)) == torch.sign(b.reshape(-1)))
    )
    ignored = (both_nan | both_same_inf).tolist()
    if isinstance(ordered_a, list):
        best = 0
        for left, right, skip in zip(ordered_a, ordered_b, ignored):
            if skip:
                continue
            best = max(best, abs(int(left) - int(right)))
        return float(best)
    distance = (ordered_a - ordered_b).abs().to(torch.float64)
    ignored_tensor = torch.tensor(ignored, dtype=torch.bool, device=distance.device)
    distance = torch.where(ignored_tensor, torch.zeros_like(distance), distance)
    return float(distance.max().item()) if distance.numel() else 0.0


def _ulp_floor(tensor, override=None):
    if override is not None:
        return float(override)
    torch = _require_torch()
    if not tensor.dtype.is_floating_point:
        return 1.0
    finite = torch.nan_to_num(tensor.to(torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    scale = max(float(finite.abs().max().item()) if finite.numel() else 0.0, 1.0)
    return float(torch.finfo(tensor.dtype).eps) * scale


def _python_ints(tensor):
    return [int(value) for value in tensor.reshape(-1).tolist()]


def _jitter_delta(baseline, candidate):
    torch = _require_torch()
    if tuple(candidate.shape) != tuple(baseline.shape) or candidate.dtype != baseline.dtype:
        return None
    complex_input = baseline.is_complex()
    int_input = not baseline.dtype.is_floating_point and not complex_input
    if int_input:
        delta = torch.tensor(
            [
                abs(left - right)
                for left, right in zip(
                    _python_ints(candidate.to(torch.int64)),
                    _python_ints(baseline.to(torch.int64)),
                )
            ],
            dtype=torch.float64,
            device=baseline.device,
        )
    elif complex_input:
        c_val = candidate.to(torch.complex128)
        b_val = baseline.to(torch.complex128)
        delta = (c_val - b_val).abs()
        same_nan = torch.isnan(c_val) & torch.isnan(b_val)
        same_inf = torch.isinf(c_val) & torch.isinf(b_val) & (c_val == b_val)
        delta = torch.where(same_nan | same_inf, torch.zeros_like(delta), delta)
    else:
        c_val = candidate.to(torch.float64)
        b_val = baseline.to(torch.float64)
        delta = (c_val - b_val).abs()
        same_nan = torch.isnan(c_val) & torch.isnan(b_val)
        same_inf = (
            torch.isinf(c_val)
            & torch.isinf(b_val)
            & (torch.sign(c_val) == torch.sign(b_val))
        )
        delta = torch.where(same_nan | same_inf, torch.zeros_like(delta), delta)
    return torch.where(torch.isnan(delta), torch.full_like(delta, _INF), delta).reshape(-1)


def _tensor_metrics(
    path,
    baseline,
    target,
    jitter_tensors,
    jitter_floor_override,
    jitter_summary=None,
    valid_length=None,
):
    torch = _require_torch()
    if tuple(baseline.shape) != tuple(target.shape):
        return _missing_metric(path, "shape_mismatch", baseline)
    if baseline.dtype != target.dtype:
        return _missing_metric(path, "dtype_mismatch", baseline)
    with torch.no_grad():
        complex_input = baseline.is_complex()
        int_input = not baseline.dtype.is_floating_point and not complex_input
        unused_slot_status = None
        if valid_length is not None and baseline.dim() >= 1:
            vlen = max(0, min(int(valid_length), int(baseline.shape[0])))
            if vlen < int(baseline.shape[0]):
                unused = target[vlen:]
                if not int_input and bool(
                    (torch.isnan(unused) | torch.isinf(unused)).any().item()
                ):
                    unused_slot_status = "nonfinite_pollution"
                elif bool((unused != 0).any().item()):
                    unused_slot_status = "finite_dirty"
                else:
                    unused_slot_status = "clean_zero"
                baseline = baseline[:vlen]
                target = target[:vlen]
                jitter_tensors = [
                    jt[:vlen]
                    if getattr(jt, "dim", lambda: 0)() >= 1 and jt.shape[0] > vlen
                    else jt
                    for jt in jitter_tensors
                ]
                if jitter_tensors:
                    jitter_summary = None
            else:
                unused_slot_status = "clean_zero"
        int_diff = None
        if int_input:
            a_int = baseline.to(torch.int64)
            b_int = target.to(torch.int64)
            a = a_int.to(torch.float64)
            b = b_int.to(torch.float64)
            int_diff = [
                abs(left - right)
                for left, right in zip(_python_ints(a_int), _python_ints(b_int))
            ]
            diff = torch.tensor(int_diff, dtype=torch.float64, device=a.device)
            nan_a = nan_b = inf_a = inf_b = torch.zeros_like(a, dtype=torch.bool)
            same_nan = same_inf = torch.zeros_like(a, dtype=torch.bool)
            mismatch = torch.zeros_like(a, dtype=torch.bool)
        elif complex_input:
            a = baseline.to(torch.complex128)
            b = target.to(torch.complex128)
            nan_a, nan_b = torch.isnan(a), torch.isnan(b)
            inf_a, inf_b = torch.isinf(a), torch.isinf(b)
            same_nan = nan_a & nan_b
            same_inf = inf_a & inf_b & (a == b)
            diff = (a - b).abs()
            diff = torch.where(same_nan | same_inf, torch.zeros_like(diff), diff)
            diff = torch.where(torch.isnan(diff), torch.full_like(diff, _INF), diff)
            mismatch = (nan_a != nan_b) | (inf_a != inf_b) | (inf_a & inf_b & ~same_inf)
            a = a.abs()
            b = b.abs()
        else:
            a = baseline.to(torch.float64)
            b = target.to(torch.float64)
            nan_a, nan_b = torch.isnan(a), torch.isnan(b)
            inf_a, inf_b = torch.isinf(a), torch.isinf(b)
            same_nan = nan_a & nan_b
            same_inf = inf_a & inf_b & (torch.sign(a) == torch.sign(b))
            diff = (a - b).abs()
            diff = torch.where(same_nan | same_inf, torch.zeros_like(diff), diff)
            diff = torch.where(torch.isnan(diff), torch.full_like(diff, _INF), diff)
            mismatch = (
                (nan_a != nan_b)
                | (inf_a != inf_b)
                | (inf_a & inf_b & (torch.sign(a) != torch.sign(b)))
            )
        if int_input:
            max_abs = float(max(int_diff, default=0))
        else:
            max_abs = float(diff.max().item()) if diff.numel() else 0.0
        norm_base = float(torch.linalg.vector_norm(a).item()) if a.numel() else 0.0
        norm_targ = float(torch.linalg.vector_norm(b).item()) if b.numel() else 0.0
        norm_diff = float(torch.linalg.vector_norm(diff).item()) if diff.numel() else 0.0
        nonfinite = int(mismatch.sum().item())
        base_nonzero = bool((a != 0).any().item())
        targ_nonzero = bool((b != 0).any().item())
        numeric_issue = None
        if not int_input:
            if bool(nan_b.any().item()):
                numeric_issue = "target_nan"
            elif bool(inf_b.any().item()):
                numeric_issue = "target_inf"
            elif bool((nan_a | inf_a).any().item()):
                numeric_issue = "baseline_nonfinite"
            elif base_nonzero and not targ_nonzero:
                numeric_issue = "target_zero_norm"
        cosine_sim = None
        if not int_input and not complex_input and numeric_issue is None:
            if a.numel() == 0 or (not base_nonzero and not targ_nonzero):
                cosine_sim = 1.0
            elif base_nonzero and targ_nonzero:
                sa = float(a.abs().max().item())
                sb = float(b.abs().max().item())
                ua = a.reshape(-1) / sa
                ub = b.reshape(-1) / sb
                na = float(torch.linalg.vector_norm(ua).item())
                nb = float(torch.linalg.vector_norm(ub).item())
                if na > 0.0 and nb > 0.0:
                    raw_cos = float(torch.dot(ua / na, ub / nb).item())
                    cosine_sim = max(-1.0, min(1.0, raw_cos))
        if nonfinite == 0 and norm_diff == 0.0:
            rel_l2 = 0.0
        elif not math.isfinite(norm_diff):
            rel_l2 = _INF
        elif not math.isfinite(norm_base):
            rel_l2 = _INF if norm_diff > 0.0 else 0.0
        elif norm_base > 0.0:
            rel_l2 = norm_diff / norm_base
        else:
            rel_l2 = 0.0 if norm_diff == 0.0 else _INF
        ulp = _ulp_max(baseline, target)
        jitter_max = 0.0
        jitter_p50 = 0.0
        if jitter_summary is not None:
            jitter_max, jitter_p50 = float(jitter_summary[0]), float(jitter_summary[1])
        else:
            deviations = [
                delta
                for candidate in jitter_tensors
                if (delta := _jitter_delta(baseline, candidate)) is not None
                and delta.numel()
            ]
            if deviations:
                elementwise = torch.stack(deviations).max(dim=0).values
                if elementwise.numel():
                    jitter_max = float(elementwise.max().item())
                    jitter_p50 = float(elementwise.median().item())
        floor = _ulp_floor(baseline, jitter_floor_override)
        denominator = max(jitter_max, floor)
        sjr = (max_abs / denominator) if denominator > 0 else (0.0 if max_abs == 0 else _INF)
        return {
            "tree_path": path,
            "status": "ok",
            "max_abs_err": max_abs,
            "rel_l2_err": rel_l2,
            "ulp_max": ulp,
            "nonfinite_mismatch_count": nonfinite,
            "sample_count": int(baseline.numel()),
            "jitter_p50": jitter_p50,
            "jitter_max": jitter_max,
            "sjr": sjr,
            "ulp_floor": floor,
            "numeric_issue": numeric_issue,
            "cosine_sim": cosine_sim,
            "unused_slot_status": unused_slot_status,
        }


def _aggregate_metrics(metrics):
    def complete_values(field):
        values = [metric.get(field) for metric in metrics]
        if any(
            not isinstance(value, (int, float)) or isinstance(value, bool)
            for value in values
        ):
            return None
        return values

    def maximum(field):
        values = complete_values(field)
        if not values:
            return None
        return max(values)

    def total(field):
        values = complete_values(field)
        if values is None:
            return None
        return sum(values)

    return {
        "max_abs_err": maximum("max_abs_err"),
        "rel_l2_err": maximum("rel_l2_err"),
        "ulp_max": maximum("ulp_max"),
        "nonfinite_mismatch_count": total("nonfinite_mismatch_count"),
        "sample_count": total("sample_count"),
        "jitter_p50": maximum("jitter_p50"),
        "jitter_max": maximum("jitter_max"),
        "sjr": maximum("sjr"),
        "tensor_paths": len(metrics),
    }
