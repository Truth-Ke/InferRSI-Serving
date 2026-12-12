"""``metax-mindie debugger precision`` subcommand entry point.

[Role]
  Thin, JSON-emitting CLI over the precision primitives: inspect a capsule,
  replay a captured call, run a capture+FP32-reference check, compare two
  lockstep trace documents, slim a routed-expert checkpoint, and inspect an
  exported watch record file.

[Invariants]
  * Importing this module imports only the standard library; ``torch`` and the
    precision primitives are resolved lazily inside a command.
  * A missing capability is reported as ``status="N/A"`` with a stable reason
    code and exit code 0.  It is never replaced by a fabricated result.
  * An absent optional file/capability is ``N/A`` exit 0; malformed JSON, a
    wrong document schema/type, a directory or an unreadable capsule/trace is
    an input error (``status="error"``, exit 2) and is never disguised as N/A.
  * A metadata-only capsule cannot be replayed; that is ``N/A`` with reason
    ``full_tensor_dump_required`` (the default capture policy intentionally
    omits tensor bytes).
  * ``check-call`` is the explicit investigation path: it captures with
    ``full_tensor_dump=True`` before requesting the automatic FP32 reference.
  * Watch inspection is an offline inspector for an exported JSON record file;
    it does not provide or imply a live capture producer.
  * User input errors (missing required arguments, missing/unreadable/malformed
    watch record files, malformed/unreadable capsule or trace files) exit 2;
    unsupported capabilities, metadata-only replay and absent optional files
    exit 0 as ``N/A``.

[Timeouts & Locks]
  Single-process synchronous dispatch.  No sleeps, subprocesses or locks.

[Side-Effect Policy]
  Read-only except explicit ``--save-output`` / ``--output`` paths, which
  write JSON or ``torch.save`` output under the caller-supplied filename.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

_METRIC_FIELDS = (
    "max_abs_err",
    "rel_l2_err",
    "ulp_max",
    "sjr",
    "jitter_max",
    "nonfinite_mismatch_count",
    "sample_count",
)

#: JSON-safe encodings emitted by ``_json_scalar`` for non-finite values.
_NONFINITE_MARKERS = {
    "nan": math.nan,
    "inf": math.inf,
    "+inf": math.inf,
    "-inf": -math.inf,
    "infinity": math.inf,
    "+infinity": math.inf,
    "-infinity": -math.inf,
}


def _metric_number(value):
    """Return a float for numeric metric evidence, else ``None``."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return _NONFINITE_MARKERS.get(value.strip().lower())
    return None


class _Unavailable(Exception):
    """A capability or tensor source is unavailable: report N/A, never guess."""

    def __init__(self, reason: str, detail: str | None = None):
        super().__init__(detail or reason)
        self.reason = str(reason)
        self.detail = detail


class _InvalidInput(Exception):
    """User-supplied evidence is malformed: report an error and exit 2."""

    def __init__(self, reason: str, detail: str | None = None):
        super().__init__(detail or reason)
        self.reason = str(reason)
        self.detail = detail


def _require_torch():
    try:
        import torch  # noqa: WPS433 - lazy, command-scoped
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise _Unavailable("torch_unavailable", str(exc)) from exc
    return torch


def _read_json(path: str) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        # Absent optional evidence is N/A; malformed/unreadable evidence is an
        # input error and must not masquerade as an unavailable capability.
        raise _Unavailable("file_unavailable", str(exc)) from exc
    except json.JSONDecodeError as exc:
        raise _InvalidInput("file_invalid", f"{path}: {exc}") from exc
    except OSError as exc:
        raise _InvalidInput("file_unreadable", str(exc)) from exc


def _load_capsule_input(path: str):
    from .call_repro import _load_capsule

    try:
        return _load_capsule(path)
    except FileNotFoundError as exc:
        raise _Unavailable("file_unavailable", str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - file boundary
        raise _InvalidInput(
            "capsule_invalid", f"{type(exc).__name__}: {exc}"
        ) from exc


def _import_callable(spec: str | None):
    if not spec:
        return None
    module_name, separator, qualname = str(spec).partition(":")
    if not separator or not module_name or not qualname:
        raise _Unavailable("callable_spec_invalid", f"expected module:qualname, got {spec!r}")
    try:
        target = __import__(module_name, fromlist=[qualname.split(".")[0]])
        for part in qualname.split("."):
            target = getattr(target, part)
    except (ImportError, AttributeError) as exc:
        raise _Unavailable("callable_unavailable", f"{spec}: {exc}") from exc
    if not callable(target):
        raise _Unavailable("callable_unavailable", f"{spec} is not callable")
    return target


def _json_scalar(value):
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "nan"
        return "inf" if value > 0 else "-inf"
    return value


def _jsonable(value):
    """JSON-safe view; tensors become metadata, never payload dumps."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (float, complex)):
        return _json_scalar(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else value
        return [_jsonable(item) for item in items]
    if hasattr(value, "detach") and hasattr(value, "shape") and hasattr(value, "dtype"):
        return {
            "tensor": {
                "dtype": str(value.dtype),
                "shape": [int(item) for item in value.shape],
                "device": str(value.device),
            }
        }
    return str(value)


def _unsupported_as_na(payload: dict) -> dict:
    if payload.get("status") != "unsupported":
        return payload
    mapped = {key: value for key, value in payload.items() if key != "status"}
    mapped["status"] = "N/A"
    return mapped


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metax-mindie debugger precision",
        description="Storage-graph precision debugging primitives.",
    )
    actions = parser.add_subparsers(dest="action", required=True)

    inspect_capsule = actions.add_parser(
        "inspect-capsule",
        aliases=["inspect_capsule"],
        help="print a saved call capsule summary or capsule document",
    )
    inspect_capsule.add_argument("capsule", nargs="?")
    inspect_capsule.add_argument(
        "--capsule", "--capsule-path", "--path", dest="capsule_opt"
    )

    replay = actions.add_parser(
        "replay-call",
        aliases=["replay_call", "call-repro"],
        help="replay one captured call from its pre-call state",
    )
    replay.add_argument("capsule", nargs="?")
    replay.add_argument("--capsule", "--capsule-path", dest="capsule_opt")
    replay.add_argument("--callable", help="explicit module:qualname callable")
    replay.add_argument("--repeat", type=int, default=1)
    replay.add_argument("--det-lock", action="store_true")
    replay.add_argument("--reference", help="explicit reference module:qualname")
    replay.add_argument("--reference-atol", type=float, default=1e-3)
    replay.add_argument("--reference-rtol", type=float, default=1e-3)
    replay.add_argument("--save-output")

    check_call = actions.add_parser(
        "check-call",
        aliases=["check_call"],
        help="capture and run FP32 reference_check on a callable",
    )
    check_call.add_argument(
        "--callable",
        required=True,
        help="module:qualname returning (fn, args, kwargs) or a zero-arg callable",
    )
    check_call.add_argument("--reference-atol", type=float, default=1e-3)
    check_call.add_argument("--reference-rtol", type=float, default=1e-3)

    compare = actions.add_parser(
        "compare-traces",
        aliases=["compare_traces", "lockstep-diff"],
        help="compare two lockstep JSON trace documents",
    )
    compare.add_argument("baseline", nargs="?")
    compare.add_argument("target", nargs="?")
    compare.add_argument("--baseline", "--baseline-file", dest="baseline_opt")
    compare.add_argument("--target", "--target-file", dest="target_opt")
    compare.add_argument("--output")

    slim = actions.add_parser(
        "slim-moe",
        aliases=["slim_moe"],
        help="slice routed experts in a safetensors MoE checkpoint",
    )
    slim.add_argument("input_dir", nargs="?")
    slim.add_argument("output_dir", nargs="?")
    slim.add_argument("target", nargs="?", type=int)
    slim.add_argument("--input-dir", "--input", dest="input_dir_opt")
    slim.add_argument("--output-dir", "--output", dest="output_dir_opt")
    slim.add_argument("--target-routed-experts", dest="target_opt", type=int)

    watch = actions.add_parser(
        "watch", help="inspect an offline exported watch JSON record file"
    )
    watch.add_argument("records", nargs="?", help="path to an exported watch JSON record file")
    watch.add_argument(
        "--records",
        "--file",
        dest="records_opt",
        help="path to an exported watch JSON record file",
    )
    watch.add_argument("--latch", action="store_true")

    return parser


def _ensure_path(path: str | None, reason: str) -> str:
    if not path:
        raise ValueError(reason)
    if not Path(path).exists():
        raise FileNotFoundError(path)
    return str(path)


def _command_inspect_capsule(args) -> tuple[dict, int]:
    path = _ensure_path(
        getattr(args, "capsule", None) or args.capsule_opt, "capsule_required"
    )
    if path.lower().endswith(".json"):
        document = _read_json(path)
        from ...contracts import validate_debug_capsule

        if not isinstance(document, dict):
            raise _InvalidInput(
                "capsule_document_invalid", f"{path} is not a JSON object"
            )
        problems = validate_debug_capsule(document)
        if problems:
            raise _InvalidInput(
                "capsule_document_invalid", f"{path}: {'; '.join(problems)}"
            )
        return document, 0
    _require_torch()
    _load_capsule_input(path)
    from .call_repro import capsule_document

    try:
        return capsule_document(path), 0
    except Exception as exc:  # noqa: BLE001 - file boundary
        raise _InvalidInput(
            "capsule_invalid", f"{type(exc).__name__}: {exc}"
        ) from exc


def _command_replay_call(args) -> tuple[dict, int]:
    path = _ensure_path(
        getattr(args, "capsule", None) or args.capsule_opt, "capsule_required"
    )
    torch = _require_torch()
    capsule = _load_capsule_input(path)
    fn = _import_callable(args.callable)
    reference = _import_callable(args.reference)
    from .call_repro import replay_call

    try:
        result = replay_call(
            capsule,
            fn,
            repeat=args.repeat,
            det_lock=args.det_lock,
            reference_fn=reference,
            reference_atol=args.reference_atol,
            reference_rtol=args.reference_rtol,
        )
    except ValueError as exc:
        if "callable reconstruction requires" in str(exc):
            raise _Unavailable("callable_unavailable", str(exc)) from exc
        raise
    if args.save_output and result.get("outputs") is not None:
        torch.save(result["outputs"], args.save_output)
        result = dict(result)
        result["saved_output"] = str(args.save_output)
    payload = _unsupported_as_na(result)
    return payload, 0 if payload.get("status") in {"ok", "N/A"} else 1


def _command_check_call(args) -> tuple[dict, int]:
    _require_torch()
    target = _import_callable(args.callable)
    spec = target()
    if isinstance(spec, tuple) and len(spec) >= 2 and callable(spec[0]):
        fn = spec[0]
        call_args = spec[1] if isinstance(spec[1], (list, tuple)) else (spec[1],)
        call_kwargs = spec[2] if len(spec) >= 3 and isinstance(spec[2], dict) else {}
    elif callable(spec):
        fn, call_args, call_kwargs = spec, (), {}
    else:
        raise _InvalidInput(
            "check_call_spec_invalid",
            "check-call target must return (fn, args, kwargs) or be callable",
        )
    from .call_repro import capture_call, replay_call

    capsule = capture_call(fn, *call_args, **call_kwargs, full_tensor_dump=True)
    result = replay_call(
        capsule,
        fn,
        mode="reference_check",
        reference_atol=args.reference_atol,
        reference_rtol=args.reference_rtol,
    )
    payload = _unsupported_as_na(result)
    return payload, 0 if payload.get("status") in {"ok", "N/A"} else 1


def _index_metrics(payload) -> dict | None:
    rows = payload.get("metrics") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        return None
    indexed = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = (
            row.get("module_path", ""),
            row.get("invocation_ordinal", 0),
            row.get("tree_path", row.get("path", "")),
            row.get("rank", 0),
        )
        indexed[str(key)] = row
    return indexed


def _compare_documents(baseline, target) -> dict:
    left, right = _index_metrics(baseline), _index_metrics(target)
    if left is None or right is None:
        raise _InvalidInput("metric_rows_required", "trace document has no metric rows")
    baseline_status = baseline.get("status") if isinstance(baseline, dict) else None
    target_status = target.get("status") if isinstance(target, dict) else None
    if baseline_status not in (None, "ok") or target_status not in (None, "ok"):
        return {
            "status": "N/A",
            "reason": "trace_status_not_ok",
            "baseline_status": baseline_status,
            "target_status": target_status,
        }
    if set(left) != set(right) or not left:
        return {
            "status": "diverged",
            "reason": "metric_keys_mismatch",
            "baseline_metrics": len(left),
            "target_metrics": len(right),
            "compared": len(set(left) & set(right)),
        }
    deltas = {}
    nonfinite = []
    non_numeric = 0
    for key in sorted(set(left) & set(right)):
        for field in _METRIC_FIELDS:
            before, after = left[key].get(field), right[key].get(field)
            before_number, after_number = _metric_number(before), _metric_number(after)
            if before_number is None or after_number is None:
                if before is not None or after is not None:
                    non_numeric += 1
                continue
            if not (
                math.isfinite(before_number) and math.isfinite(after_number)
            ):
                nonfinite.append(
                    {"field": field, "baseline": before, "target": after}
                )
                continue
            deltas.setdefault(field, []).append(after_number - before_number)
    summary = {}
    for field, values in deltas.items():
        values = sorted(values)
        summary[field] = {
            "count": len(values),
            "max_delta": max(abs(item) for item in values),
            "median_delta": values[len(values) // 2],
        }
    result = {
        "status": "ok",
        "compared": len(set(left) & set(right)),
        "baseline_metrics": len(left),
        "target_metrics": len(right),
        "deltas": summary,
    }
    if nonfinite:
        # A non-finite metric is divergence evidence, not a clean comparison;
        # dropping it would turn 0 vs inf into an "ok" with no deltas.
        result["status"] = "diverged"
        result["reason"] = "nonfinite_metric_value"
        result["nonfinite_metrics"] = nonfinite
    elif not summary:
        # No finite pair was comparable: either one side supplied a
        # non-numeric value or both sides left every metric empty. Reporting
        # ``ok`` with empty deltas would present an unscorable comparison as a
        # clean one.
        result["status"] = "N/A"
        result["reason"] = "no_comparable_metrics"
    if non_numeric:
        result["non_numeric_fields"] = non_numeric
    return result


def _command_compare_traces(args) -> tuple[dict, int]:
    baseline_path = getattr(args, "baseline", None) or args.baseline_opt
    target_path = getattr(args, "target", None) or args.target_opt
    if not baseline_path or not target_path:
        raise ValueError("baseline_and_target_required")
    baseline = _read_json(baseline_path)
    target = _read_json(target_path)
    result = _compare_documents(baseline, target)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(_jsonable(result), handle, ensure_ascii=False)
            handle.write("\n")
    return result, 0 if result.get("status") in {"ok", "N/A"} else 1


def _command_slim_moe(args) -> tuple[dict, int]:
    input_dir = getattr(args, "input_dir", None) or args.input_dir_opt
    output_dir = getattr(args, "output_dir", None) or args.output_dir_opt
    target = getattr(args, "target", None) or args.target_opt
    if not input_dir or not output_dir or not target:
        raise ValueError("input_output_target_required")
    from ..stimulus import slim_moe_checkpoint

    return slim_moe_checkpoint(input_dir, output_dir, int(target)), 0


def _command_watch(args) -> tuple[dict, int]:
    records = getattr(args, "records", None) or args.records_opt
    if not records:
        raise _InvalidInput(
            "watch_records_required",
            "watch requires an exported JSON record file via --records or a positional path",
        )
    if not Path(records).is_file():
        raise _InvalidInput(
            "watch_records_unavailable",
            f"watch record file is not readable: {records}",
        )
    payload = _read_json(records)
    if not isinstance(payload, dict):
        raise _InvalidInput("watch_records_invalid", records)
    if not args.latch:
        return payload, 0
    latch = payload.get("latch")
    if latch is None and "latch_triggered" in payload:
        latch = payload
    if latch is None:
        raise _Unavailable("latch_not_recorded", records)
    return latch, 0


def _dispatch(action: str, args) -> tuple[dict, int]:
    if action == "inspect-capsule":
        return _command_inspect_capsule(args)
    if action == "replay-call":
        return _command_replay_call(args)
    if action == "check-call":
        return _command_check_call(args)
    if action == "compare-traces":
        return _command_compare_traces(args)
    if action == "slim-moe":
        return _command_slim_moe(args)
    if action == "watch":
        return _command_watch(args)
    raise ValueError(f"unknown precision action {action!r}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    action = str(args.action).replace("_", "-")
    if action == "call-repro":
        action = "replay-call"
    if action == "lockstep-diff":
        action = "compare-traces"
    try:
        payload, code = _dispatch(action, args)
    except _Unavailable as exc:
        payload = {
            "status": "N/A",
            "reason": exc.reason,
            "detail": exc.detail,
        }
        code = 0
    except _InvalidInput as exc:
        payload = {
            "status": "error",
            "reason": exc.reason,
            "detail": exc.detail,
        }
        code = 2
    except FileNotFoundError as exc:
        payload = {"status": "N/A", "reason": "file_unavailable", "detail": str(exc)}
        code = 0
    except ValueError as exc:
        payload = {"status": "error", "reason": str(exc), "detail": str(exc)}
        code = 2
    except OSError as exc:
        payload = {
            "status": "error",
            "reason": "io_error",
            "detail": f"{type(exc).__name__}: {exc}",
        }
        code = 2
    print(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2))
    return int(code)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
