"""Run the target SGLang client and normalize its result."""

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


def normalize(raw, scenario, sla):
    requested = scenario["requests"]
    completed = raw.get("completed")
    if type(completed) is not int or completed != requested or raw.get("failed_requests", 0):
        raise ValueError(f"benchmark completed {completed!r} of {requested} requests")
    expected = scenario.get("min_input_tokens")
    if expected is not None:
        lengths = raw.get("input_lens")
        if not isinstance(lengths, list) or len(lengths) != requested or min(lengths) < expected:
            raise ValueError(f"cannot confirm {expected} input tokens for every request")
    result = {"completed": completed}
    if scenario["level"] != "L1":
        for key in ("median_ttft_ms", "median_tpot_ms", "output_throughput"):
            result[key] = validate_metric(key, raw.get(key))
        if scenario.get("acceptance"):
            limits = sla | scenario.get("sla", {})
            result["sla_passed"] = (
                result["median_ttft_ms"] < limits["ttft_ms"]
                and result["median_tpot_ms"] < limits["tpot_ms"]
            )
    return result


def recommend(task, trials):
    """Choose the highest-throughput trial with complete, comparable L3 evidence."""
    required = task["acceptance_scenarios"]
    names = [scenario["name"] for scenario in required]
    if len(set(names)) != len(names) or task["throughput_scenario"] not in names:
        raise ValueError("use unique acceptance scenarios and name one as the throughput scenario")
    eligible = []
    for trial in trials:
        if trial.get("task") != task or trial["failure"] or not trial["cleanup_ok"]:
            continue
        passed = {
            row["scenario"]: row["metrics"]
            for row in trial["rows"]
            if row["status"] == "ok" and row["metrics"].get("sla_passed")
            and row["workload"] in required
            and row["level"] == "L3"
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

