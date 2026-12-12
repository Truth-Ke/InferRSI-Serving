"""Run a staged list of Agent proposals from baseline through formal selection."""

import copy
import time

from ._records import atomic_write_json
from .benchmark import recommend
from .workflow import run_trial

STAGES = ("topology", "environment", "cli")


def _score(trial, probes, throughput_point):
    observed = {row["scenario"]: row for row in trial["rows"]}
    required = [point for point in probes if point["level"] == "L2" and point.get("acceptance")]
    successful = [observed.get(point["name"], {}) for point in required]
    passed = all(row.get("metrics", {}).get("sla_passed") for row in successful)
    metrics = observed.get(throughput_point, {}).get("metrics", {})
    return passed, metrics.get("output_throughput", 0.0)


def optimize(task, plan, root, *, measure=run_trial):
    """Measure valid proposals in order, keep stage winners, and repeat L3 independently."""
    probes = plan["probes"]
    points = [point["name"] for point in probes if point["level"] == "L2"]
    throughput_point = task.get("search_throughput_scenario") or next(iter(points), None)
    if throughput_point not in points:
        raise ValueError("search_throughput_scenario must name an L2 probe")
    if any(point["level"] == "L3" for point in probes):
        raise ValueError("search probes are L1/L2; reserve L3 for final trials")
    formal = task["acceptance_scenarios"]
    if (not all(point["level"] == "L3" and point.get("acceptance") for point in formal)
            or task["throughput_scenario"] not in {point["name"] for point in formal}):
        raise ValueError("acceptance_scenarios must contain the named L3 throughput scenario")
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input.json", {"task": task, "plan": plan})
    started = time.monotonic()
    search_seconds = plan.get("search_seconds", float("inf"))
    trials = []
    progress = []
    failed = set()
    configurations = {}
    baseline = plan["baseline"]

    def handoff(stage, target, reason):
        progress.append({"stage": stage, "candidate": target["id"], "reason": reason})
        atomic_write_json(root / "progress.json", progress)

    def trial(candidate, scenarios, phase):
        output = root / f"{len(trials):02d}-{phase}"
        try:
            result = measure(task, candidate, scenarios, output)
        except ValueError as exc:
            # Rejected launch configuration reserves no processes.
            output.mkdir(exist_ok=True)
            result = {"task": task, "candidate": candidate["id"], "rows": [],
                      "cleanup_ok": True, "failure": str(exc)}
            atomic_write_json(output / "trial.json", result)
        trials.append({"path": str(output / "trial.json"), **result})
        if not result["cleanup_ok"] or result["failure"] == "KeyboardInterrupt":
            raise RuntimeError(f"optimization interrupted at {output}")
        observed = {r["scenario"]: r["status"] for r in result["rows"]}
        usable = not result["failure"] and all(
            observed.get(s["name"]) == "ok" for s in scenarios
            if s["level"] == "L1" and s.get("acceptance")
        )
        if not usable:
            failed.add(candidate["id"])
        return result, usable

    result, usable = trial(baseline, probes, "baseline")
    if not usable:
        handoff("baseline", baseline, "no usable baseline")
        return {"status": "baseline_failed", "trials": trials}
    configurations[baseline["id"]] = baseline
    best = baseline
    best_score = _score(result, probes, throughput_point)
    ranked = []
    handoff("baseline", best, "measured")

    for phase in STAGES:
        for proposal in plan.get(phase, []):
            if time.monotonic() - started >= search_seconds:
                break
            parent = proposal.get("parent", best["id"])
            name = proposal["id"]
            if name in configurations or name in failed:
                raise ValueError(f"duplicate candidate ID: {name}")
            if parent in failed:
                failed.add(name)
                handoff(phase, proposal, "parent configuration failed")
                continue
            if phase == "topology":
                candidate = proposal
            else:
                candidate = copy.deepcopy(configurations[parent])
                candidate["id"] = name
                candidate["env"] = candidate.get("env", {}) | proposal.get("env", {})
                for worker in candidate["workers"]:
                    worker.setdefault("args", []).extend(proposal.get("worker_args", []))
            configurations[name] = candidate
            result, usable = trial(candidate, probes, phase)
            if usable:
                score = _score(result, probes, throughput_point)
                if score[1] > 0:
                    ranked.append((score, candidate))
                if score > best_score:
                    best, best_score = candidate, score
        handoff(phase, best, "stage complete")

    def passes_final(result, usable):
        return usable and len(result["rows"]) == len(formal) and all(
            row.get("metrics", {}).get("sla_passed") for row in result["rows"]
        )

    baseline_final, usable = trial(baseline, formal, "final-baseline")
    ranked.sort(key=lambda entry: entry[0], reverse=True)
    if best["id"] != baseline["id"] or not passes_final(baseline_final, usable):
        for _, candidate in ranked[:plan.get("final_candidates", 2)]:
            final_trial, usable = trial(candidate, formal, "final-candidate")
            if passes_final(final_trial, usable):
                break
    result = recommend(task, trials)
    handoff("final", best, result["status"])
    return result
