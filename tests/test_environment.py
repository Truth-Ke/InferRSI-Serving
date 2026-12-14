import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from inferrsi_serving.optimize import optimize


class EnvironmentTests(unittest.TestCase):
    def test_history_keeps_failed_batches_and_separates_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, model, env in [
                ("baseline", "/model", {}),
                ("failed", "/model", {"A": "1", "B": "1"}),
                ("other", "/other", {"A": "1"}),
            ]:
                path = root / name
                path.mkdir()
                worker = {"name": "worker-0", "argv": ["serve", "--tp-size", "2"],
                          "overrides": {"MACA_VISIBLE_DEVICES": "6,7", **env}}
                deployment = {"kind": "single", "services": [worker]}
                trial = {"candidate": name, "task": {"model": model, "gpus": ["6", "7"]},
                         "failure": "worker exited" if name == "failed" else None,
                         "rows": [{"scenario": "high", "level": "L2", "status": "failed"}]}
                (path / "deployment.json").write_text(json.dumps(deployment))
                (path / "trial.json").write_text(json.dumps(trial))
            result = subprocess.check_output([
                sys.executable, "-m", "inferrsi_serving", "env-history",
                "--runs", str(root), "--model", "/model",
            ], text=True)
        history = json.loads(result)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["failure"], "worker exited")
        self.assertEqual(history[0]["overrides"], {"worker-0": {"A": "1", "B": "1"}})
        self.assertEqual(history[0]["points"][0]["status"], "failed")

    def test_failed_env_batch_leaves_independent_direction_available(self):
        formal = {"level": "L3", "name": "formal", "acceptance": True}
        task = {"throughput_scenario": "formal", "acceptance_scenarios": [formal]}
        plan = {"baseline": {"id": "base", "workers": [{}]},
                "probes": [{"name": "load", "level": "L2"}],
                "environment": [
                    {"id": "graph", "env": {"A": "1"}},
                    {"id": "dependent", "parent": "graph", "env": {"B": "1"}},
                    {"id": "communication", "env": {"C": "1"}},
                ]}
        calls = []

        def measure(task, candidate, scenarios, output):
            name = candidate["id"]
            calls.append(name)
            if name == "communication":
                self.assertEqual(candidate["workers"][0]["env"], {"C": "1"})
            return {"task": task, "candidate": name, "cleanup_ok": True,
                    "failure": "worker exited" if name == "graph" else None, "rows": []}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            optimize(task, plan, root, measure=measure)
            events = json.loads((root / "progress.json").read_text())
        self.assertEqual(calls, ["base", "graph", "communication", "base"])
        self.assertIn("exhausted", events[-3]["reason"])
