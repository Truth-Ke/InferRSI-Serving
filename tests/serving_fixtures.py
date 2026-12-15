"""In-memory serving client for staged workflow tests."""
import json

from inferrsi_serving.benchmark import timing_policy


def score(n=190):
    return {"total": 200, "correct": n, "correct_ids": list(range(n)), "protocol": "fixed",
            "complete": True, "seconds": 1}


def deployment(name):
    return {"id": name, "kind": "single", "workers": [{"gpus": ["0"], "args": ["--attention-backend", name]}]}


def profile(root, plan, task):
    frozen = plan["baseline"]
    task["model"] = "/model"
    (root / "capture.json").write_text(json.dumps(dict(
        mode="eager", failure=None, cleanup_ok=True, model="/model", deployment_candidate=frozen)))
    for i, worker in enumerate(frozen["workers"]):
        role = worker.get("role", "worker")
        name = f"{role}-{i}"
        folder = root / "inventory" / name
        folder.mkdir(parents=True)
        rows = [{"id": 1, "phase": "decode" if role == "decode" else "prefill",
                 "gpu_kernel": "gemm", "code_leaf": "model.py:1"},
                {"id": 2, "phase": "prefill", "gpu_kernel": "test", "work_kind": "autotune"}]
        (folder / "op_inventory.json").write_text(json.dumps(rows))
        (folder / "attribution").mkdir()
        (folder / "attribution/ops.json").write_text(json.dumps([
            {"ids": [1], "source": "model.py:1", "evidence": "dispatch"},
            {"ids": [2], "unresolved": "tuning"}]))
        keys = [key for item in plan["environment"] if item.get("role", role) == role for key in item["env"]]
        for reviewer in ("peer", "lead"):
            (folder / (reviewer + ".json")).write_text(json.dumps([
                {"ids": [1], "review": reviewer + " checked dispatch", "env": keys},
                {"ids": [2], "review": reviewer + " excluded tuning"}]))
        for item in plan["environment"]:
            if item.get("role", role) == role:
                item.setdefault("evidence", []).append(dict(profile=str(root), worker=name, ids=[1],
                                                            env=list(item["env"]), source="model.py:1"))


def measured(client):
    def invoke(task, candidate, points, output, *, stage, checkpoint):
        result = client(task, candidate, points, output) if points else {
            "task": task, "candidate": candidate["id"], "rows": [], "failure": None, "cleanup_ok": True}
        if not result["rows"] and not result["failure"]:
            result["rows"] = [dict(scenario=p["name"], workload=p, level=p["level"], status="ok",
                                   metrics={"sla_passed": True, "output_throughput": 1}) for p in points]
        for row in result["rows"]:
            if row["status"] == "ok" and row["level"] != "L1":
                row["timing"] = timing_policy(row["workload"])
                row["metrics"].update(median_tpot_ms=8, median_ttft_ms=12)
        if callable(checkpoint):
            checkpoint = checkpoint(result["rows"])
        result.update(configuration=candidate, stage=stage, checkpoint=checkpoint,
                      accuracy=score() if checkpoint else None)
        return result
    return invoke
