"""Run a staged list of Agent proposals from baseline through formal selection."""

import copy
import time

from ._records import atomic_write_json
from .benchmark import recommend, with_functional_checks
from .accuracy import accepted, assess
from .coverage import (
    STAGES, can_checkpoint, check_cli, coverage, env_evidence, flags, identity,
    observed_configuration, search_gaps,
)
from .workflow import run_trial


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
                and point.get("cache_mode", "warm") == target.get("cache_mode", "warm")
                and point.get("warmup", 3) == target.get("warmup", 3)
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
    for item in proposals:
        name = item.get("batch") or item["id"]
        if name in batches and not item.get("batch"):
            raise ValueError(f"duplicate environment candidate: {name}")
        batch = batches.setdefault(name, {"id": name, "changes": [], "evidence": []})
        if item.get("worker_args"):
            raise ValueError("keep server arguments fixed in Phase 2")
        if batch["changes"] and batch.get("parent") != item.get("parent"):
            raise ValueError(f"environment batch {name} has inconsistent parents")
        if "parent" in item:
            batch["parent"] = item["parent"]
        if item.get("effective") is False:
            batch["effective"] = False
        if item.get("correctness") in {"failed", "unresolved"}:
            batch["correctness"] = item["correctness"]
        role = item.get("role")
        for other_role, other_env in batch["changes"]:
            if role is not None and other_role is not None and role != other_role:
                continue
            for key, value in item["env"].items():
                if key in other_env and other_env[key] != value:
                    raise ValueError(f"environment batch {name} conflicts on {key}")
        batch["changes"].append((role, item["env"]))
        batch["evidence"].extend(item.get("evidence", []))
    return list(batches.values())


def _increment(parent, proposal):
    """Apply the full role-specific delta to a copy of the working parent."""
    candidate = copy.deepcopy(parent)
    candidate["id"] = proposal["id"]
    candidate["parent"] = parent["id"]
    candidate["evidence"] = proposal.get("evidence", [])
    if "correctness" in proposal:
        candidate["correctness"] = proposal["correctness"]
    if "changes" not in proposal and proposal.get("env"):
        raise ValueError("keep environment fixed in Phase 3")
    for role, changes in proposal.get("changes", [(proposal.get("role"), {})]):
        targets = [w for w in candidate["workers"] if role is None or w.get("role", "worker") == role]
        if not targets:
            raise ValueError(f"no deployment worker matches role {role!r}")
        for worker in targets:
            if changes:
                worker["env"] = worker.get("env", {}) | changes
            if proposal.get("worker_args"):
                merged = flags(worker.get("args", [])) | flags(proposal["worker_args"])
                worker["args"] = [part for key, values in merged.items() for part in (key, *values)]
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
    repeats = plan.get("final_repeats", 1)
    if repeats < 1:
        raise ValueError("final_repeats must be positive")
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
        progress.append({"stage": stage, "candidate": candidate_id, "reason": reason,
                         "coverage": coverage(trials, task)})
        atomic_write_json(root / "progress.json", progress)

    def trial(candidate, scenarios, phase, checkpoint=False, directions=None, limited_reason=None):
        output = root / f"{len(trials):02d}-{phase}"
        try:
            result = measure(task, candidate, scenarios, output, stage=phase, checkpoint=checkpoint)
        except ValueError as exc:
            output.mkdir(exist_ok=True)
            result = {"task": task, "candidate": candidate["id"], "stage": phase, "rows": [],
                      "configuration": candidate, "cleanup_ok": True, "failure": str(exc)}
        output.mkdir(exist_ok=True)
        result["directions"] = directions or []
        if limited_reason and result.get("checkpoint"):
            result["limited_reason"] = limited_reason
        if not result["cleanup_ok"] or result["failure"] == "KeyboardInterrupt":
            raise RuntimeError(f"optimization interrupted at {output}")
        assess(result, trials, output, measure)
        atomic_write_json(output / "trial.json", result)
        trials.append({"path": str(output / "trial.json"), **result})
        observed = {r["scenario"]: r["status"] for r in result["rows"]}
        usable = not result["failure"] and all(
            observed.get(s["name"]) == "ok" for s in scenarios
            if s["level"] == "L1" and s.get("acceptance")
        )
        if candidate.get("correctness") in {"failed", "unresolved"}:
            usable = False
        if not usable or (result.get("checkpoint") and not accepted(result)):
            failed.add(candidate["id"])
            usable = False
        return result, usable

    result, usable = trial(baseline, baseline_points, "baseline", True)
    if not usable or not accepted(result) or _score(result, probes, throughput_point)[1] <= 0:
        handoff("baseline", baseline["id"], "baseline needs L1, comparable L2 and complete GSM8K")
        return {"status": "baseline_failed", "trials": trials}
    configurations[baseline["id"]] = baseline
    best = baseline
    best_score = _score(result, probes, throughput_point)
    seen = {identity(baseline)}
    paths = {identity(baseline, path_only=True)}
    measured = {identity(observed_configuration(result))}
    ranked = []
    handoff("baseline", best["id"], f"measured using {throughput_point}")

    # Estimate from wall time for a full deployment, never sum concurrent PD workers.
    accuracy_cost = result["accuracy"]["seconds"]
    launch_cost = max(0, result.get("elapsed_seconds", 0) - accuracy_cost)
    for stage_index, phase in enumerate(STAGES):
        before = len(trials)
        previous, previous_score = best, best_score
        if phase == "environment":
            frozen = best
            frozen_source = trials[-1].get("source_info")
        proposals = batches if phase == "environment" else plan.get(phase, [])
        reason = "proposals exhausted" if proposals else "no proposals"
        checked = None
        limited = plan.get("limited_reasons", {}).get(phase, "").strip()
        for index, proposal in enumerate(proposals):
            elapsed = time.monotonic() - started
            reserve = (len(STAGES) - stage_index) * accuracy_cost + 2 * repeats * (launch_cost + accuracy_cost)
            if elapsed + reserve + launch_cost >= search_seconds:
                reason = "remaining budget reserved for checkpoints and Final"
                limited = f"{reason}: {search_seconds-elapsed:.1f}s remaining, {reserve:.1f}s reserved, {launch_cost:.1f}s per trial"
                break
            parent = proposal.get("parent", best["id"])
            name = proposal["id"]
            if name in configurations or name in failed:
                raise ValueError(f"duplicate candidate ID: {name}")
            if proposal.get("correctness") in {"failed", "unresolved"}:
                failed.add(name)
                handoff(phase, name, "correctness failed or unresolved")
                continue
            if parent in failed:
                failed.add(name)
                handoff(phase, name, "parent configuration failed")
                continue
            origin = configurations[parent]
            candidate = proposal if phase == "topology" else _increment(origin, proposal)
            directions = None
            if phase == "environment":
                try:
                    directions = env_evidence(task, candidate, origin, frozen, frozen_source)
                except (OSError, KeyError, ValueError) as exc:
                    failed.add(name)
                    handoff(phase, name, f"excluded before launch: {exc}")
                    continue
            if phase == "cli":
                check_cli(previous, candidate)
            key = identity(candidate)
            same_path = phase == "topology" and identity(candidate, path_only=True) in paths
            if key in seen or same_path or proposal.get("effective") is False:
                failed.add(name)
                handoff(phase, name, "duplicate or ineffective deployment")
                continue
            seen.add(key)
            if phase == "topology":
                paths.add(identity(candidate, path_only=True))
            configurations[name] = candidate
            # Keep the service up if the last probe wins, otherwise restore the winner once.
            def wins(rows, startup=None):
                score = _score({"rows": rows}, probes, throughput_point)
                return (score[1] > 0 and score > best_score
                        and can_checkpoint(phase, trials, task, candidate, rows, directions, limited, startup))

            checkpoint = wins if index + 1 == len(proposals) else False
            result, usable = trial(candidate, probes, phase, checkpoint, directions, limited)
            if usable:
                score = _score(result, probes, throughput_point)
                actual = identity(observed_configuration(result))
                if actual in measured:
                    handoff(phase, name, "same effective settings as a measured deployment")
                    continue
                if score[1] > 0:
                    measured.add(actual)
                    ranked.append((score, candidate))
                    launch_cost = max(launch_cost, result.get("elapsed_seconds", 0)
                                      - (result.get("accuracy") or {}).get("seconds", 0))
                if score[1] > 0 and score > best_score:
                    best, best_score = candidate, score
                    checked = result if accepted(result) else None
        attempts = len(trials) - before
        if attempts == 0 and proposals and reason == "proposals exhausted":
            reason = "no eligible changes, see candidate exclusions"
        gaps = search_gaps(phase, trials, task)
        if gaps and not limited:
            handoff(phase, best["id"], f"continue research: {gaps}")
            return {"status": "needs_research", "stage": phase, "gaps": gaps,
                    "candidate": best, "best": None, "coverage": coverage(trials, task), "trials": trials}
        if gaps:
            reason = f"limited: {limited}"
        if checked is None:
            checked, _ = trial(best, [], phase, True, limited_reason=limited if gaps else None)
        if not accepted(checked):
            if best is previous:
                handoff(phase, best["id"], "winner accuracy unresolved")
                return {"status": "accuracy_unresolved", "trials": trials}
            best, best_score = previous, previous_score
            reason = "accuracy rollback"
            checked, _ = trial(best, [], phase, True, limited_reason=limited if gaps else None)
            if not accepted(checked):
                handoff(phase, best["id"], "rollback accuracy unresolved")
                return {"status": "accuracy_unresolved", "trials": trials}
        accuracy_cost = max(accuracy_cost, checked["accuracy"]["seconds"])
        handoff(phase, best["id"], f"{attempts} attempts, {reason}")

    ranked.sort(key=lambda entry: entry[0], reverse=True)
    finalists = [candidate for _, candidate in ranked if candidate["id"] not in failed]
    # Use AB, BA for repeat pairs. Keep unsuccessful attempts in the report.
    trial(baseline, final_points, "final-baseline", True)
    selected = None
    for candidate in finalists[:plan.get("final_candidates")]:
        result, usable = trial(candidate, final_points, "final-candidate", True)
        if usable and all(row["metrics"].get("sla_passed") for row in result["rows"] if row["level"] == "L3"):
            selected = candidate
            break
        if time.monotonic() - started + (2 * repeats - 1) * (launch_cost + accuracy_cost) > search_seconds:
            break
    pair = [(baseline, "final-baseline")]
    if selected:
        pair.append((selected, "final-candidate"))
    for index in range(1, repeats):
        for candidate, stage in (reversed(pair) if index % 2 else pair):
            trial(candidate, final_points, stage, True)
    result = recommend(task, trials)
    selection = result["best"]
    handoff("final", selection["candidate"] if selection else None, result["status"])
    return result
