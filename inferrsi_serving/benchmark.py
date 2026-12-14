"""Run the target SGLang client and normalize its result."""

import hashlib
import json
from pathlib import Path

from ._metrics import validate_metric


def last_result(path: Path) -> dict:
    rows = [row for row in path.read_text().splitlines() if row.strip()]
    if not rows:
        raise ValueError("SGLang benchmark did not write a result")
    return json.loads(rows[-1])


def benchmark_command(python, model, url, scenario, output):
    args = [
        python, "-m", "sglang.benchmark.serving",
        "--backend", scenario.get("backend", "sglang"),
        "--base-url", url, "--tokenizer", model,
        "--num-prompts", str(scenario["requests"]),
        "--max-concurrency", str(scenario["concurrency"]),
        "--seed", str(scenario.get("seed", 42)),
        "--warmup-requests", str(scenario.get("warmup", 0)),
        *scenario["dataset_args"],
        "--output-file", str(output), "--output-details",
    ]
    if scenario.get("request_rate") is not None:
        args.extend(["--request-rate", str(scenario["request_rate"])])
    return args


def with_functional_checks(task, scenarios, *, baseline=False):
    """Merge task-level mandatory L1 checks into a trial's named scenarios."""
    by_name = {point["name"]: point for point in scenarios}
    if len(by_name) != len(scenarios):
        raise ValueError("scenario names must be unique")
    checks = task.get("functional_scenarios", [])
    if baseline or any(point["level"] == "L3" for point in scenarios):
        checks = checks + task.get("verification_checks", [])
    for point in checks:
        if point["level"] != "L1" or not point.get("acceptance"):
            raise ValueError("functional and verification checks must be required L1 scenarios")
        if by_name.setdefault(point["name"], point) != point:
            raise ValueError(f"conflicting scenario definition: {point['name']}")
    return list(by_name.values())


def normalize(raw, scenario, sla):
    requested = scenario["requests"]
    completed = raw.get("completed")
    if type(completed) is not int or completed != requested or raw.get("failed_requests", 0):
        raise ValueError(f"benchmark completed {completed!r} of {requested} requests")
    for field, raw_field, label in (
        ("min_input_tokens", "input_lens", "input"),
        ("min_output_tokens", "output_lens", "output"),
    ):
        expected = scenario.get(field)
        if expected is not None:
            lengths = raw.get(raw_field)
            if not isinstance(lengths, list) or len(lengths) != requested or min(lengths) < expected:
                raise ValueError(f"cannot confirm {expected} {label} tokens for every request")
    exact_input = scenario.get("exact_input_tokens")
    if exact_input is not None and raw.get("input_lens") != [exact_input] * requested:
        raise ValueError(f"expected exactly {exact_input} input tokens per request")
    if any(raw.get("errors") or []):
        raise ValueError("benchmark reported per-request errors")
    result = {"completed": completed}
    texts = raw.get("generated_texts")
    if (scenario["level"] == "L1" and isinstance(texts, list) and len(texts) == requested
            and all(isinstance(text, str) and text for text in texts)):
        result["output_sha256"] = hashlib.sha256(json.dumps(texts).encode()).hexdigest()
    for key in ("input_lens", "output_lens"):
        lengths = raw.get(key)
        if lengths:
            result[key] = {"min": min(lengths), "max": max(lengths)}
    if scenario["level"] != "L1":
        for key in ("median_ttft_ms", "median_tpot_ms", "output_throughput"):
            result[key] = validate_metric(key, raw.get(key))
        limits = sla | scenario.get("sla", {})
        result["latency_headroom_ms"] = {
            "ttft": limits["ttft_ms"] - result["median_ttft_ms"],
            "tpot": limits["tpot_ms"] - result["median_tpot_ms"],
        }
        if scenario.get("acceptance"):
            result["sla_passed"] = all(value > 0 for value in result["latency_headroom_ms"].values())
    return result


def recommend(task, trials):
    """Choose the highest-throughput trial with complete, comparable L3 evidence."""
    required = task["acceptance_scenarios"]
    names = [scenario["name"] for scenario in required]
    if len(set(names)) != len(names) or task["throughput_scenario"] not in names:
        raise ValueError("use unique acceptance scenarios and name one as the throughput scenario")
    checks = [point for point in with_functional_checks(task, required) if point["level"] == "L1"]
    eligible = []
    for trial in trials:
        if trial.get("task") != task or trial["failure"] or not trial["cleanup_ok"]:
            continue
        if any(row["level"] == "L2" for row in trial["rows"]):
            continue
        if any(row["level"] == "L1" and row.get("acceptance") and row["status"] != "ok"
               for row in trial["rows"]):
            continue
        passed_l1 = [row["workload"] for row in trial["rows"]
                     if row["level"] == "L1" and row["status"] == "ok"]
        if any(point not in passed_l1 for point in checks):
            continue
        passed = {
            row["scenario"]: row["metrics"]
            for row in trial["rows"]
            if row["level"] == "L3" and row["status"] == "ok"
            and row["metrics"].get("sla_passed") and row["workload"] in required
        }
        if all(name in passed for name in names):
            eligible.append({
                "candidate": trial["candidate"],
                "deployment": str(Path(trial["path"]).with_name("deployment.json")),
                "scenarios": passed,
                "throughput": passed[task["throughput_scenario"]]["output_throughput"],
            })
    best = max(eligible, key=lambda row: row["throughput"], default=None)
    return {"best": best, "status": "selected" if best else "no_sla_passing_l3_trial", "trials": trials}
