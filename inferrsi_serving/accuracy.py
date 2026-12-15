"""Judge full GSM8K checkpoints against the first measured baseline."""

from pathlib import Path

from ._records import atomic_write_json


def complete(score):
    return bool(score and score.get("complete") and score.get("total") == 200
                and score.get("protocol") and score.get("correct") == len(set(score["correct_ids"])))


def compare(anchor, current, previous=None, pair=None):
    """Two answers are one percentage point. Never select the best of retests."""
    if not complete(anchor) or not complete(current):
        return {"status": "incomplete"}
    if anchor["protocol"] != current["protocol"]:
        return {"status": "protocol_changed"}
    delta = current["correct"] - anchor["correct"]
    before, after = set(anchor["correct_ids"]), set(current["correct_ids"])
    result = {"baseline_correct": anchor["correct"], "delta_correct": delta, "delta_pp": delta / 2, "lost": sorted(before - after), "gained": sorted(after - before)}
    if previous:
        result["from_previous_pp"] = (current["correct"] - previous["correct"]) / 2
    if abs(delta) <= 2:
        return dict(result, status="pass")
    if not pair:
        return dict(result, status="recheck")
    if not all(complete(r) and r["protocol"] == anchor["protocol"] for r in pair):
        return dict(result, status="incomplete")
    control, repeat = pair
    second = repeat["correct"] - control["correct"]
    result["paired_delta_pp"] = second / 2
    status = "unresolved"
    if abs(control["correct"] - anchor["correct"]) <= 2:
        if delta < -2 and second < -2 and repeat["correct"] < anchor["correct"] - 2:
            status = "regression"
        elif delta > 2 and second > 2 and repeat["correct"] > anchor["correct"] + 2:
            status = "improved"
    return dict(result, status=status)


def accepted(trial):
    return (trial.get("checkpoint") and not trial["failure"] and trial["cleanup_ok"] and complete(trial.get("accuracy"))
            and trial.get("configuration", {}).get("correctness") not in {"failed", "unresolved"}
            and trial.get("accuracy_check", {}).get("status") in {"pass", "improved"})


def assess(trial, history, output: Path, measure):
    """Persist a paired check below the original trial, outside the L3 ranking."""
    if not trial.get("checkpoint") or trial["failure"] or not trial["cleanup_ok"]:
        return
    prior = [t for t in history if t["task"] == trial["task"] and accepted(t)]
    base = next((t for t in prior if t["stage"] == "baseline"), None)
    if base is None and trial["stage"] == "baseline":
        base = trial
    reference = base.get("accuracy") if base else None
    previous = prior[-1]["accuracy"] if prior else None
    verdict = compare(reference, trial.get("accuracy"), previous)
    if verdict["status"] == "recheck":
        pair = []
        for name, target in [("control", base), ("repeat", trial)]:
            check = measure(trial["task"], target["configuration"], [], output / name,
                            stage="recheck", checkpoint=True)
            if not check["cleanup_ok"] or check["failure"] == "KeyboardInterrupt":
                raise RuntimeError(f"interrupted accuracy recheck: {output / name}")
            same_source = check.get("source_info") == base.get("source_info")
            pair.append(check.get("accuracy") if same_source and not check["failure"] else None)
        trial["accuracy_pair"] = pair
        verdict = compare(reference, trial["accuracy"], previous, pair)
    trial["accuracy_check"] = verdict
    atomic_write_json(output / "trial.json", trial)
