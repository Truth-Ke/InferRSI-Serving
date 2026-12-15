"""Run the target SGLang client and normalize its result."""

import hashlib
import json
from pathlib import Path
from statistics import median

from .accuracy import accepted, compare
from .coverage import STAGES, coverage, identity, observed_configuration, search_gaps

from ._metrics import validate_metric


def last_result(path: Path) -> dict:
    rows = [row for row in path.read_text().splitlines() if row.strip()]
    if not rows:
        raise ValueError("SGLang benchmark did not write a result")
    return json.loads(rows[-1])


def timing_policy(point):
    if point["level"] == "L1":
        return {"warmup": point.get("warmup", 0), "cache": "functional"}
    mode = point.get("cache_mode", "warm")
    count = point.get("warmup", 3)
    if mode not in {"warm", "cold"} or count < 1:
        raise ValueError("timing requires positive warmup and cache_mode warm or cold")
    if {"--flush-cache", "--warmup-requests"} & {arg.split("=")[0] for arg in point["dataset_args"]}:
        raise ValueError("set cache_mode and warmup outside dataset_args")
    return {"cache": mode, "warmup": count,
            "load": "burst" if point.get("request_rate") is None else "fixed_rate",
            "short_window": point["requests"] <= 5 * point["concurrency"]}


def benchmark_command(python, model, url, scenario, output):
    policy = timing_policy(scenario)
    args = [
        python, "-m", "sglang.benchmark.serving",
        "--backend", scenario.get("backend", "sglang"),
        "--base-url", url, "--tokenizer", model,
        "--num-prompts", str(scenario["requests"]),
        "--max-concurrency", str(scenario["concurrency"]),
        "--seed", str(scenario.get("seed", 42)),
        "--warmup-requests", str(policy["warmup"]),
        *scenario["dataset_args"],
        "--output-file", str(output), "--output-details",
    ]
    if policy["cache"] == "cold":
        args.append("--flush-cache")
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


def _formal_metrics(trial, required, checks, anchor):
    if not accepted(trial):
        return None
    verdict = compare(anchor, trial["accuracy"], pair=trial.get("accuracy_pair"))
    if verdict["status"] not in {"pass", "improved"}:
        return None
    rows = trial["rows"]
    if any(r["status"] != "ok" and r.get("acceptance") for r in rows):
        return None
    passed = [r["workload"] for r in rows if r["level"] == "L1" and r["status"] == "ok"]
    if any(point not in passed for point in checks):
        return None
    timed = [r for r in rows if r["level"] != "L1"]
    if [r["workload"] for r in timed] != required:
        return None
    if any(r["status"] != "ok" or not r["metrics"].get("sla_passed")
           or r.get("timing") != timing_policy(r["workload"]) for r in timed):
        return None
    return {r["scenario"]: r["metrics"] for r in timed}


def recommend(task, trials):
    """One vote per deployment. Never select the luckiest repeat."""
    required = task["acceptance_scenarios"]
    names = [point["name"] for point in required]
    if len(set(names)) != len(names) or task["throughput_scenario"] not in names:
        raise ValueError("use unique acceptance scenarios and name one as the throughput scenario")
    checks = [point for point in with_functional_checks(task, required) if point["level"] == "L1"]
    relevant = [t for t in trials if t.get("task") == task]
    report = {"best": None, "trials": trials, "coverage": coverage(relevant, task), "repeats": []}
    base = next((t for t in relevant if t.get("stage") == "baseline" and accepted(t)), None)
    if not base or "baseline_l2" in report["coverage"]["shortfalls"]:
        return dict(report, status="missing_baseline")
    anchor = base["accuracy"]
    if any(t.get("source_info") != base.get("source_info") for t in relevant if accepted(t)):
        return dict(report, status="source_changed")
    for phase in STAGES:
        winners = [t for t in relevant if t.get("stage") == phase]
        if not winners or not accepted(winners[-1]) or compare(
                anchor, winners[-1]["accuracy"], pair=winners[-1].get("accuracy_pair")
        )["status"] not in {"pass", "improved"}:
            return dict(report, status="accuracy_unresolved", stage=phase)

        gaps = search_gaps(phase, relevant, task)
        if gaps and not winners[-1].get("limited_reason"):
            return dict(report, status="needs_research", stage=phase, gaps=gaps)

    groups = {}
    reference = identity(base["configuration"])
    baseline_settings = identity(observed_configuration(base))
    for trial in relevant:
        if trial.get("stage") not in {"final-baseline", "final-candidate"}:
            continue
        key = identity(trial["configuration"])
        if (key == reference) != (trial["stage"] == "final-baseline"):
            continue
        groups.setdefault(key, []).append(trial)
    if reference not in groups:
        return dict(report, status="missing_final_baseline")
    eligible = []
    challenger = False
    for key, group in groups.items():
        first = group[0]
        samples = [_formal_metrics(t, required, checks, anchor) for t in group]
        record = {"candidate": first["candidate"], "attempts": len(group),
                  "passed": sum(s is not None for s in samples),
                  "paths": [t["path"] for t in group]}
        report["repeats"].append(record)
        settings = {identity(observed_configuration(t)) for t in group if accepted(t)}
        if key != reference:
            if baseline_settings in settings:
                record["excluded"] = "same effective settings as baseline"
                continue
            challenger |= bool(settings)
        if None in samples:
            record["excluded"] = "required measurement, accuracy or SLA failed"
            continue
        record["short_windows"] = [p["name"] for p in required if timing_policy(p)["short_window"]]
        if any(t.get("startup_evidence") != first.get("startup_evidence") for t in group):
            record["excluded"] = "runtime backend changed"
            continue
        scenarios = {}
        for name in names:
            point = dict(samples[0][name])
            for metric in ("output_throughput", "median_ttft_ms", "median_tpot_ms"):
                values = [s[name][metric] for s in samples]
                point[metric] = median(values)
                point[metric + "_range"] = [min(values), max(values)]
            if "latency_headroom_ms" in point:
                point["latency_headroom_ms"] = {
                    k: median(s[name]["latency_headroom_ms"][k] for s in samples)
                    for k in point["latency_headroom_ms"]}
            scenarios[name] = point
        record.update(scenarios=scenarios, throughput=scenarios[task["throughput_scenario"]]["output_throughput"],
                      deployment=str(Path(first["path"]).with_name("deployment.json")))
        eligible.append(record)
    if not all(accepted(t) for t in groups[reference]):
        return dict(report, status="accuracy_unresolved", stage="final-baseline")
    if not challenger:
        return dict(report, status="missing_challenger", reference=next(iter(eligible), None))
    best = max(eligible, key=lambda row: row["throughput"], default=None)
    status = "selected" if report["coverage"]["status"] == "complete" else "selected_limited"
    return dict(report, best=best, status=status if best else "no_sla_passing_l3_trial")
