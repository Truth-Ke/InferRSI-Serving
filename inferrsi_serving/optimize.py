"""Run a staged list of Agent proposals from baseline through formal selection."""

import copy
import time

from ._records import atomic_write_json
from .benchmark import recommend, with_functional_checks
from .workflow import run_trial

STAGES = ("topology", "environment", "cli")


def _throughput_probe(task, probes):
    """Prefer the formal load shape, allowing a cheaper L2 sample count."""
    points = [point for point in probes if point["level"] == "L2"]
    explicit = task.get("search_throughput_scenario")
    if explicit is not None:
        if not any(point["name"] == explicit for point in points):
            raise ValueError("search_throughput_scenario must name an L2 probe")
        return explicit
    if not points:
        raise ValueError("provide an L2 probe")
    target = next(point for point in task["acceptance_scenarios"]
                  if point["name"] == task["throughput_scenario"])
    for point in points:
        if (point.get("backend", "sglang") == target.get("backend", "sglang")
                and point.get("concurrency") == target.get("concurrency")
                and point.get("request_rate") == target.get("request_rate")
                and point.get("dataset_args") == target.get("dataset_args")):
            return point["name"]
    return points[0]["name"]


def _score(trial, probes, throughput_point):
    observed = {row["scenario"]: row for row in trial["rows"]}
    required = [point for point in probes if point["level"] == "L2" and point.get("acceptance")]
    successful = [observed.get(point["name"], {}) for point in required]
    passed = all(row.get("metrics", {}).get("sla_passed") for row in successful)
    metrics = observed.get(throughput_point, {}).get("metrics", {})
    return passed, metrics.get("output_throughput", 0.0)


def environment_batches(proposals):
    """Coalesce Agent-approved, compatible changes into one launch per batch ID.

    An ungrouped proposal remains a complete trial. Children refer to the batch ID.
    The Agent has the source evidence for compatibility; Python only merges values.
    """
    batches = {}
    ordered = []
    for item in proposals:
        batch = item.get("batch")
        if not batch:
            ordered.append(item)
            continue
        if batch not in batches:
            batches[batch] = dict(item, id=batch, env={})
            ordered.append(batches[batch])
        combined = batches[batch]
        for field in ("parent", "role", "worker_args"):
            if combined.get(field) != item.get(field):
                raise ValueError(f"environment batch {batch} has inconsistent {field}")
        for key, value in item["env"].items():
            if key in combined["env"] and combined["env"][key] != value:
                raise ValueError(f"environment batch {batch} conflicts on {key}")
            combined["env"][key] = value
    return ordered


def _increment(parent, proposal):
    """Apply overrides only to the intended workers, preserving the measured parent."""
    candidate = copy.deepcopy(parent)
    candidate["id"] = proposal["id"]
    role = proposal.get("role")
    workers = [worker for worker in candidate["workers"]
               if role is None or worker.get("role", "worker") == role]
    if not workers:
        raise ValueError(f"no deployment worker matches role {role!r}")
    for worker in workers:
        if proposal.get("env"):
            worker["env"] = worker.get("env", {}) | proposal["env"]
        args = proposal.get("worker_args", [])
        if args:
            worker.setdefault("args", []).extend(args)
    return candidate


def optimize(task, plan, root, *, measure=run_trial):
    """Measure valid proposals in order, keep stage winners, and repeat L3 independently."""
    probes = with_functional_checks(task, plan["probes"])
    if any(point["level"] == "L3" for point in probes):
        raise ValueError("search probes are L1/L2; reserve L3 for final trials")
    formal = task["acceptance_scenarios"]
    if (not all(point["level"] == "L3" and point.get("acceptance") for point in formal)
            or task["throughput_scenario"] not in {point["name"] for point in formal}):
        raise ValueError("acceptance_scenarios must contain the named L3 throughput scenario")
    throughput_point = _throughput_probe(task, probes)
    required_l1 = [point for point in probes if point["level"] == "L1" and point.get("acceptance")]
    final_points = required_l1 + formal
    if len({point["name"] for point in final_points}) != len(final_points):
        raise ValueError("required L1 and formal L3 scenarios must have unique names")
    final_points = with_functional_checks(task, final_points)
    baseline_points = with_functional_checks(task, plan["probes"], baseline=True)
    batches = environment_batches(plan.get("environment", []))
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input.json", {"task": task, "plan": plan})
    started = time.monotonic()
    search_seconds = plan.get("search_seconds", float("inf"))
    trials = []
    progress = []
    failed = set()
    configurations = {}
    baseline = plan["baseline"]

    def handoff(stage, candidate_id, reason):
        progress.append({"stage": stage, "candidate": candidate_id, "reason": reason})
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

    result, usable = trial(baseline, baseline_points, "baseline")
    if not usable:
        handoff("baseline", baseline["id"], "no usable baseline")
        return {"status": "baseline_failed", "trials": trials}
    configurations[baseline["id"]] = baseline
    best = baseline
    best_score = _score(result, probes, throughput_point)
    ranked = []
    handoff("baseline", best["id"], f"measured using {throughput_point}")

    for phase in STAGES:
        before = len(trials)
        proposals = batches if phase == "environment" else plan.get(phase, [])
        reason = "proposals exhausted" if proposals else "no proposals"
        for proposal in proposals:
            if time.monotonic() - started >= search_seconds:
                reason = "search budget reached"
                break
            parent = proposal.get("parent", best["id"])
            name = proposal["id"]
            if name in configurations or name in failed:
                raise ValueError(f"duplicate candidate ID: {name}")
            if parent in failed:
                failed.add(name)
                handoff(phase, name, "parent configuration failed")
                continue
            if phase == "topology":
                candidate = proposal
            else:
                candidate = _increment(configurations[parent], proposal)
            configurations[name] = candidate
            result, usable = trial(candidate, probes, phase)
            if usable:
                score = _score(result, probes, throughput_point)
                if score[1] > 0:
                    ranked.append((score, candidate))
                if score > best_score:
                    best, best_score = candidate, score
        handoff(phase, best["id"], f"{len(trials) - before} attempts, {reason}")

    trial(baseline, final_points, "final-baseline")
    ranked.sort(key=lambda entry: entry[0], reverse=True)
    for _, candidate in ranked[:plan.get("final_candidates", 2)]:
        _, usable = trial(candidate, final_points, "final-candidate")
        if usable and recommend(task, [trials[-1]])["best"]:
            break
    result = recommend(task, trials)
    selection = result["best"]
    handoff("final", selection["candidate"] if selection else None, result["status"])
    return result
