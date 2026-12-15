import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from inferrsi_serving.__main__ import environment_summary
from inferrsi_serving.optimize import optimize
from serving_fixtures import deployment, measured, profile, score


class EnvironmentTests(unittest.TestCase):
    def test_summary_distinguishes_attempts_from_l2_and_excludes_final(self):
        first = {"trial": "first", "kind": "single", "gpus": ["0"], "overrides": {"worker-0": {"A": "1", "B": "1"}},
                 "points": [], "failure": "startup"}
        second = dict(first, trial="second", failure=None, overrides={"worker-0": {"C": "1"}},
                      points=[{"level": "L2", "status": "ok"}])
        final = dict(second, trial="final", points=[{"level": "L3", "status": "ok"}])
        summary = environment_summary([first, second, dict(second, trial="repeat"), final])
        self.assertEqual(summary["variables"], ["A", "B", "C"])
        self.assertEqual(summary["distinct_override_sets"], 2)
        self.assertEqual(summary["sets_with_l2"], 1)
        self.assertEqual(summary["sets"][1]["trials"], ["second", "repeat"])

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

    def test_compatible_env_changes_share_one_trial_and_one_restart(self):
        task = {"acceptance_scenarios": [{"name": "formal", "level": "L3", "acceptance": True, "requests": 10, "concurrency": 1, "dataset_args": []}],
                "throughput_scenario": "formal"}
        plan = {"baseline": deployment("base"),
                "probes": [{"name": "load", "level": "L2", "requests": 3, "concurrency": 1, "dataset_args": []}],
                "environment": [
                    {"batch": "combined", "env": {"A": "1"}},
                    {"batch": "combined", "env": {"B": "2"}},
                    {"id": "independent", "parent": "base", "env": {"C": "3"}},
                ]}
        plan["limited_reasons"] = {"topology": "only base works with this fixture",
                                   "environment": "one observed GEMM site", "cli": "fixed schedule"}
        calls = []

        def measure(task, candidate, scenarios, output):
            calls.append((candidate["id"], candidate["workers"][0].get("env", {})))
            return {"task": task, "candidate": candidate["id"], "cleanup_ok": True,
                    "failure": None, "rows": []}

        with tempfile.TemporaryDirectory() as directory:
            profile(Path(directory), plan, task)
            optimize(task, plan, Path(directory) / "run", measure=measured(measure))
        self.assertEqual(calls, [("base", {}), ("combined", {"A": "1", "B": "2"}),
                                 ("independent", {"C": "3"}), ("base", {}), ("combined", {"A": "1", "B": "2"})])
        plan["environment"][1]["env"] = {"A": "2"}
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "conflicts"):
            profile(Path(directory), plan, task)
            optimize(task, plan, Path(directory) / "run", measure=measured(measure))

    def test_failed_env_batch_leaves_independent_direction_available(self):
        formal = {"name": "formal", "level": "L3", "acceptance": True, "requests": 10, "concurrency": 1, "dataset_args": []}
        task = {"throughput_scenario": "formal", "acceptance_scenarios": [formal]}
        plan = {"baseline": deployment("base"),
                "probes": [{"name": "load", "level": "L2", "requests": 3, "concurrency": 1, "dataset_args": []}],
                "environment": [
                    {"id": "graph", "env": {"A": "1"}},
                    {"id": "dependent", "parent": "graph", "env": {"B": "1"}},
                    {"id": "communication", "env": {"C": "1"}},
                ]}
        plan["limited_reasons"] = {"topology": "only base works with this fixture",
                                   "environment": "one observed GEMM site", "cli": "fixed schedule"}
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
            profile(Path(directory), plan, task)
            optimize(task, plan, root, measure=measured(measure))
            events = json.loads((root / "progress.json").read_text())
        self.assertEqual(calls, ["base", "graph", "communication", "base", "communication"])
        self.assertIn("limited: one observed GEMM site", events[-3]["reason"])
        self.assertEqual(events[-3]["coverage"]["shortfalls"]["environment"], 1)
