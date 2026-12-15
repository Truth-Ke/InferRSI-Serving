"""Compare effective deployments and account for measured search coverage."""

import json
from pathlib import Path

from .accuracy import accepted
from .eager.scripts.parse_trace import load_inventory
from .eager.scripts.scan_env_gates import eligible
from .eager.scripts.make_report import check_attribution, by_id

STAGES = ("topology", "environment", "cli")
SCHEDULING = {"--max-running-requests", "--chunked-prefill-size", "--max-prefill-tokens",
              "--max-total-tokens", "--max-queued-requests", "--schedule-policy",
              "--schedule-conservativeness", "--mem-fraction-static", "--max-num-seqs"}


def workers(candidate):
    for index, worker in enumerate(candidate.get("workers", [])):
        role = worker.get("role", "worker")
        yield f"{role}-{index}", worker, candidate.get("env", {}) | worker.get("env", {})


def identity(candidate, *, omit_env=False, path_only=False):
    """Exclude labels and ephemeral ports, retain placement, router and launch settings."""
    parts = []
    ports = {}
    for name, worker, env in workers(candidate):
        args = _path_args(worker) if path_only else flags(worker.get("args", []))
        for alias in ("--tp", "--tensor-parallel-size"):
            if alias in args:
                args["--tp-size"] = args.pop(alias)
        args.setdefault("--tp-size", [str(len(worker.get("gpus", [])))])
        parts.append([name, list(map(str, worker.get("gpus", []))), args,
                      {} if omit_env else env])
        if "port" in worker:
            ports[str(worker["port"])] = name
    router = candidate.get("router", {})
    if router:
        ports[str(router["port"])] = "router"
    argv = []
    for arg in router.get("argv", []):
        host, sep, port = arg.rpartition(":")
        argv.append(host + sep + ports.get(port, port))
    return json.dumps([candidate.get("kind"), parts, argv, router.get("env", {})], sort_keys=True)


def observed_configuration(trial):
    """Compare explicit settings with logged defaults, retaining the original launch for replay."""
    config = trial["configuration"]
    services = []
    for name, worker, _ in workers(config):
        args = flags(worker.get("args", []))
        for key, value in trial.get("startup_evidence", {}).get(name, {}).items():
            if key != "communication_notices" and value not in ("auto", "None"):
                args["--" + key.replace("_", "-")] = [value]
        services.append(dict(worker, args=[part for key, values in args.items() for part in (key, *values)]))
    return dict(config, workers=services)


def reviewed_sites(folder):
    """Use the same whole-inventory reconciliation as the human-readable report."""
    rows = load_inventory(folder / "op_inventory.json")
    groups = [group for path in sorted((folder / "attribution").glob("*.json"))
              for group in json.loads(path.read_text())]
    unresolved = set(check_attribution(rows, groups))
    for filename in ("peer.json", "lead.json"):
        findings = json.loads((folder / filename).read_text())
        check_attribution(rows, findings, review=True, previous=groups)
        groups = findings
        if filename == "peer.json":
            peer = by_id(findings)
    lead = by_id(groups)
    return {r["id"]: (r, set(lead[r["id"]].get("env", [])) & set(peer[r["id"]].get("env", []))) for r in rows
            if r["id"] not in unresolved and r["worker"] == folder.name and eligible(r)}


def env_evidence(task, candidate, parent, frozen, source_info=None):
    """Link every changed worker setting to measured steady work on the chosen path."""
    if any(identity(c, omit_env=True) != identity(frozen, omit_env=True) for c in (candidate, parent)):
        raise ValueError("environment search cannot change the selected deployment path")
    old = {name: env for name, _, env in workers(parent)}
    changes = {(name, key) for name, _, env in workers(candidate)
               for key in old[name].keys() | env.keys() if old[name].get(key) != env.get(key)}
    linked = set()
    directions = {}
    inventory = {}
    by_name = {name: worker for name, worker, _ in workers(frozen)}
    for group in candidate.get("evidence", []):
        root = Path(group["profile"])
        name = group["worker"]
        if name not in by_name or not group.get("source") or not group.get("ids"):
            raise ValueError("evidence needs a worker, source and Eager IDs")
        if (root, name) not in inventory:
            meta = json.loads((root / "capture.json").read_text())
            if (meta["mode"] != "eager" or meta.get("failure") or not meta["cleanup_ok"]
                    or meta["model"] != task["model"] or meta.get("sglang_source") != task.get("sglang_source")
                    or (source_info and meta.get("source_info") != source_info)
                    or identity(meta["deployment_candidate"]) != identity(frozen)):
                raise ValueError("capture does not match the selected Eager path")
            inventory[root, name] = reviewed_sites(root / "inventory" / name)
        observed = inventory[root, name]
        if not all(i in observed for i in group["ids"]):
            raise ValueError(f"{name} evidence includes unknown or non-steady Eager IDs")
        sites = [observed[i] for i in group["ids"]]
        if len({row["phase"] for row, _ in sites}) != 1:
            raise ValueError("split Eager evidence by phase")
        if any(not set(group["env"]) <= set(allowed) for _, allowed in sites):
            raise ValueError("env lacks a reviewed reader on the cited Eager path")
        targets = {name}
        if frozen["kind"] == "replicas":
            _, ref, ref_env = next(part for part in workers(frozen) if part[0] == name)
            targets.update(n for n, w, e in workers(frozen)
                           if w.get("args") == ref.get("args") and len(w["gpus"]) == len(ref["gpus"])
                           and ref_env == e)
        relevant = changes & {(w, key) for w in targets for key in group["env"]}
        if relevant:
            linked.update(relevant)
            # One switch used in both phases is one change. Synonyms at a site
            # share its identity even when their names differ.
            for _, key in relevant:
                target = directions.setdefault((name.split("-")[0], key), set())
                target.update((row["phase"], row["gpu_kernel"], row.get("code_leaf", ""))
                              for row, _ in sites)
    if not changes or changes - linked:
        raise ValueError(f"missing Eager evidence or no effective change: {sorted(changes - linked)}")
    return sorted({(role, tuple(sorted(sites))) for (role, _), sites in directions.items()})


def path_gaps(paths, task):
    """Check researched switches on one layout at a time, including interactions."""
    gaps = {}
    for axis in task.get("path_comparisons", []):
        # Each entry lists one or two actual target-version CLI switches.
        settings = {}
        for candidate in paths:
            parts, values = [], []
            for name, worker, env in workers(candidate):
                args = flags(worker.get("args", []))
                values.append(tuple(tuple(args.pop(key)) if key in args else None for key in axis))
                parts.append((name, worker["gpus"], args, env))
            group = json.dumps([candidate["kind"], parts], sort_keys=True)
            settings.setdefault(group, set()).add(tuple(zip(*values)))
        if not any(covers_switches(points, len(axis)) for points in settings.values()):
            gaps.setdefault("path_comparisons", []).append(axis)
    for role in task.get("pd_path_roles", []):
        variants = {}
        for candidate in paths:
            if candidate["kind"] != "pd":
                continue
            fixed, changed = [], []
            for name, worker, env in workers(candidate):
                side = changed if worker["role"] == role else fixed
                side.append((name, worker["gpus"], _path_args(worker), env))
            variants.setdefault(json.dumps(fixed, sort_keys=True), set()).add(json.dumps(changed, sort_keys=True))
        if not any(len(values) >= 2 for values in variants.values()):
            gaps.setdefault("pd_path_roles", []).append(role)
    return gaps


def covers_switches(points, size):
    if size == 1:
        return len(points) >= 2
    if size != 2:
        raise ValueError("a path comparison takes one flag or a pair")
    # A true pair has two settings for each flag and all four corners.
    return any(a != c and b != d and (a, d) in points and (c, b) in points
               for a, b in points for c, d in points)


def coverage(trials, task):
    """Only new deployments with matching, successful L2 observations earn credit."""
    actual = {stage: set() for stage in STAGES}
    directions = set()
    forms = set()
    roles = set()
    seen = set()
    probes = []
    paths = []
    path_keys = set()
    for trial in trials:
        stage = trial.get("stage")
        if stage not in (*STAGES, "baseline") or trial["failure"] or not trial["cleanup_ok"]:
            continue
        config = observed_configuration(trial)
        rows = [r["workload"] for r in trial["rows"] if r["level"] == "L2" and r["status"] == "ok"]
        if not rows or any(r["level"] == "L1" and r.get("acceptance") and r["status"] != "ok"
                           for r in trial["rows"]):
            continue
        if config.get("correctness") in {"failed", "unresolved"}:
            continue
        if stage == "baseline" and not probes and accepted(trial):
            probes = rows
        if not any(point in probes for point in rows) or config.get("effective") is False:
            continue
        key = identity(config)
        if key in seen:
            continue
        seen.add(key)
        if stage in ("baseline", "topology"):
            effective_path = identity(config, path_only=True)
            if effective_path in path_keys:
                continue
            path_keys.add(effective_path)
            forms.add(config["kind"])
            paths.append(config)
        if stage == "baseline":
            continue
        if stage == "environment":
            if not trial.get("directions"):
                continue
            for role, sites in trial["directions"]:
                roles.add(role)
                directions.add(json.dumps([role, sites]))
        actual[stage].add(key)
    counts = {k: len(v) for k, v in actual.items()}
    gaps = {k: 2-n for k, n in (counts | {"environment": len(directions)}).items() if n < 2}
    if not probes:
        gaps["baseline_l2"] = 1
    gaps.update(path_gaps(paths, task))
    missing = sorted(set(task.get("feasible_kinds", [])) - forms)
    winner = next((t for t in reversed(trials) if t.get("stage") == "topology" and accepted(t)), None)
    pd_selected = winner and winner["configuration"]["kind"] == "pd"
    required_roles = task.get("tunable_roles", ["prefill", "decode"] if pd_selected else [])
    missing_roles = sorted(set(required_roles) - roles)
    if missing:
        gaps["unmeasured_kinds"] = missing
    if missing_roles:
        gaps["unmeasured_roles"] = missing_roles
    for stage in ("baseline", *STAGES, "final-baseline", "final-candidate"):
        checkpoints = [t for t in trials if t.get("stage") == stage and t.get("checkpoint")]
        if not checkpoints or not accepted(checkpoints[-1]):
            gaps[f"{stage}_acceptance"] = 1
    limitations = {t["stage"]: t["limited_reason"] for t in trials if t.get("limited_reason")}
    return {"status": "limited" if gaps else "complete", "shortfalls": gaps, "limitations": limitations,
            "distinct_l2": counts,
            "env_directions": len(directions), "kinds": sorted(forms), "env_roles": sorted(roles)}


def search_gaps(stage, trials, task):
    """Only the current phase's measured search counts, before spending 200 questions."""
    keys = {"topology": ("topology", "unmeasured_kinds", "path_comparisons", "pd_path_roles"),
            "environment": ("environment", "unmeasured_roles"), "cli": ("cli",)}
    gaps = coverage(trials, task)["shortfalls"]
    return {key: gaps[key] for key in keys[stage] if key in gaps}


def can_checkpoint(stage, trials, task, candidate, rows, directions, limited_reason, startup=None):
    current = dict(stage=stage, configuration=candidate, rows=rows, directions=directions, startup_evidence=startup or {},
                   failure=None, cleanup_ok=True)
    key = identity(observed_configuration(current), path_only=stage == "topology")
    if any(t.get("stage") in ("baseline", *STAGES) and not t["failure"]
           and any(r["level"] == "L2" and r["status"] == "ok" for r in t["rows"])
           and identity(observed_configuration(t), path_only=stage == "topology") == key for t in trials):
        return False
    return bool(limited_reason) or not search_gaps(stage, [*trials, current], task)


def check_cli(parent, candidate):
    """Phase 3 may change scheduling, not worker placement or operator selection."""
    if parent["kind"] != candidate["kind"] or parent.get("router") != candidate.get("router"):
        raise ValueError("select topology in Phase 1")
    if len(parent["workers"]) != len(candidate["workers"]):
        raise ValueError("worker count changed in Phase 3")
    for (name, old, env), (other, new, overrides) in zip(workers(parent), workers(candidate)):
        if name != other or env != overrides or old["gpus"] != new["gpus"]:
            raise ValueError("Phase 3 must preserve roles, environment and GPU placement")
        if _path_args(old) != _path_args(new):
            raise ValueError("select execution paths including Graph and MTP in Phase 1")


def flags(args):
    """Normalize --key=value and --key value for comparison and replacement."""
    result = {}
    for token in args:
        if token.startswith("--"):
            key, sep, value = token.partition("=")
            result[key] = [value] if sep else []
        elif not result:
            raise ValueError(f"expected a server flag before {token}")
        else:
            result[key].append(token)
    return result


def _path_args(worker):
    return {k: v for k, v in flags(worker.get("args", [])).items() if k not in SCHEDULING}


def validate_stage(stage, task, candidate, history, accuracy_only):
    """Resolve the same frozen deployment when the Agent runs one trial at a time."""
    prior = [t for t in history if t.get("task") == task and t.get("stage")]
    if candidate.get("effective") is False:
        raise ValueError("exclude an ineffective candidate")
    if candidate.get("correctness") in {"failed", "unresolved"}:
        raise ValueError("resolve correctness before promotion")
    if stage == "baseline":
        if any(t["stage"] == "baseline" and accepted(t)
               and identity(t["configuration"]) != identity(candidate) for t in prior):
            raise ValueError("keep the original Phase 0 anchor")
        return []
    previous = {"topology": "baseline", "environment": "topology", "cli": "environment",
                "final-baseline": "cli", "final-candidate": "cli"}[stage]
    winner = next((t for t in reversed(prior) if t["stage"] == previous), None)
    if not winner or not accepted(winner):
        raise ValueError(f"complete {previous} accuracy before {stage}")
    if previous in STAGES:
        gaps = search_gaps(previous, prior, task)
        if gaps and not winner.get("limited_reason"):
            raise ValueError(f"continue {previous} research: {gaps}")
    frozen = winner["configuration"]
    valid = [t["configuration"] for t in prior if not t["failure"] and t["cleanup_ok"]
             and any(r["level"] == "L2" and r["status"] == "ok" for r in t["rows"])
             and (not t.get("checkpoint") or accepted(t))]
    if stage == "topology" and not accuracy_only:
        if identity(candidate, path_only=True) == identity(frozen, path_only=True):
            raise ValueError("Phase 1 needs a distinct execution path")
    if accuracy_only or stage.startswith("final-"):
        key = identity(candidate)
        base = next(identity(t["configuration"]) for t in prior if t["stage"] == "baseline" and accepted(t))
        if any(t.get("accuracy_check", {}).get("status") == "regression"
               and identity(t["configuration"]) == key for t in prior):
            raise ValueError("deployment failed its paired accuracy check")
        if not any(identity(c) == key for c in valid):
            raise ValueError("restore a deployment measured at L2")
        if stage.startswith("final-") and (key == base) != (stage == "final-baseline"):
            raise ValueError("Final needs the original baseline and a distinct challenger")
        if accuracy_only and key != identity(frozen) and not any(
                t["stage"] == stage and identity(t["configuration"]) == key for t in prior):
            raise ValueError("restore the previous winner or a measured candidate from this stage")
    elif stage == "environment":
        parent = frozen
        if candidate.get("parent", frozen["id"]) != frozen["id"]:
            parent = next((t["configuration"] for t in reversed(prior)
                           if t["stage"] == stage and t["candidate"] == candidate["parent"]
                           and t["configuration"] in valid), None)
            if parent is None:
                raise ValueError("environment parent has no usable L2")
        return env_evidence(task, candidate, parent, frozen, winner.get("source_info"))
    elif stage == "cli":
        check_cli(frozen, candidate)
    return []
