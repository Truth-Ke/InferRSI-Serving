import contextlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inferrsi_serving import workflow
from inferrsi_serving.benchmark import normalize, recommend, with_functional_checks
from inferrsi_serving.optimize import optimize


def scenario(name, level, acceptance=True):
    return {
        "name": name, "level": level, "acceptance": acceptance, "requests": 1,
        "concurrency": 1, "dataset_args": [],
    }


class TrialTests(unittest.TestCase):
    def test_required_l1_runs_first_and_failure_prevents_timing(self):
        task = {"python": "python", "model": "/model", "gpus": ["6"]}
        candidate = {"id": "candidate", "kind": "single", "workers": [{"gpus": ["6"], "port": 29162}]}

        @contextlib.contextmanager
        def deployment(*args):
            yield

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(workflow, "deployment", deployment),
            patch.object(workflow, "verify_target_python", return_value="/source"),
            patch.object(workflow.subprocess, "run") as run,
        ):
            def write_partial(argv, **kwargs):
                path = Path(argv[argv.index("--output-file") + 1])
                path.write_text('{"completed":0}\n')

            run.side_effect = write_partial
            result = workflow.run_trial(
                task, candidate,
                [scenario("formal", "L3"), scenario("long", "L1")],
                Path(directory) / "trial",
            )

        self.assertEqual([(row["scenario"], row["status"]) for row in result["rows"]], [("long", "failed")])
        self.assertEqual(run.call_count, 1)

    def test_startup_failure_includes_saved_exception(self):
        task = {"python": "python", "model": "/model", "gpus": ["6"]}
        candidate = {"id": "candidate", "kind": "single", "workers": [{"gpus": ["6"], "port": 29162}]}

        @contextlib.contextmanager
        def deployment(processes, output, timeout, cleanup):
            (output / "worker-0.log").write_text(
                "Traceback (most recent call last):\nImportError: backend package missing\n"
            )
            raise SystemExit("service exited before ready (rc=-9)")
            yield

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(workflow, "deployment", deployment),
            patch.object(workflow, "verify_target_python", return_value="/source"),
        ):
            result = workflow.run_trial(task, candidate, [scenario("basic", "L1")], Path(directory) / "trial")

        self.assertEqual(result["failure"], "service exited before ready (rc=-9)")
        self.assertEqual(result["failure_logs"], [
            {"log": "worker-0.log", "exception": "ImportError: backend package missing"},
        ])


    def test_unreadable_log_does_not_erase_startup_failure(self):
        task = {"python": "python", "model": "/model", "gpus": ["6"]}
        candidate = {"id": "candidate", "kind": "single", "workers": [{"gpus": ["6"], "port": 29162}]}

        @contextlib.contextmanager
        def deployment(processes, output, timeout, cleanup):
            (output / "worker-0.log").mkdir()
            raise SystemExit("service exited before ready")
            yield

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(workflow, "deployment", deployment),
            patch.object(workflow, "verify_target_python", return_value="/source"),
        ):
            output = Path(directory) / "trial"
            workflow.run_trial(task, candidate, [scenario("basic", "L1")], output)
            result = json.loads((output / "trial.json").read_text())

        self.assertEqual(result["failure"], "service exited before ready")
        self.assertEqual(result["failure_logs"], [])


    def test_busy_card_stops_before_deployment(self):
        task = {"python": "python", "model": "/model", "gpus": ["6"], "require_idle_gpus": True}
        candidate = {"id": "candidate", "kind": "single", "workers": [{"gpus": ["6"], "port": 29162}]}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(workflow, "verify_target_python", return_value="/source"),
            patch.object(workflow, "probe_command", return_value={"returncode": 0, "stdout": "worker"}),
            patch.object(workflow, "deployment") as deployment,
        ):
            with self.assertRaisesRegex(RuntimeError, "GPU 6 is in use"):
                workflow.run_trial(task, candidate, [scenario("basic", "L1")], Path(directory) / "trial")
            deployment.assert_not_called()


class BenchmarkTests(unittest.TestCase):
    def test_long_check_only_on_baseline_and_fresh_final(self):
        long = scenario("long", "L1") | {"exact_input_tokens": 200000,
                                          "dataset_args": ["--dataset-name", "random-ids"]}
        task = {"verification_checks": [long]}
        probe = scenario("probe", "L2")
        formal = scenario("formal", "L3")
        self.assertEqual(with_functional_checks(task, [probe]), [probe])
        self.assertIn(long, with_functional_checks(task, [probe], baseline=True))
        self.assertIn(long, with_functional_checks(task, [formal]))

    def test_exact_length_uses_request_detail(self):
        raw = {"completed": 1, "total_input_tokens": 200000, "input_lens": [213464]}
        point = scenario("long", "L1")
        with self.assertRaisesRegex(ValueError, "exactly"):
            normalize(raw, point | {"exact_input_tokens": 200000}, {})
        result = normalize(raw, point | {"min_input_tokens": 200000}, {})
        self.assertEqual(result["input_lens"]["min"], 213464)

    def test_tuning_and_final_need_distinct_processes(self):
        with self.assertRaisesRegex(ValueError, "fresh deployment"):
            workflow.run_trial({}, {}, [scenario("search", "L2"), scenario("final", "L3")], None)

    def test_required_generation_floor_rejects_truncated_output(self):
        point = scenario("long", "L1") | {"min_input_tokens": 200000, "min_output_tokens": 16}
        raw = {"completed": 1, "input_lens": [200000], "output_lens": [1]}
        with self.assertRaisesRegex(ValueError, "16 output tokens"):
            normalize(raw, point, {})

    def test_formal_result_requires_declared_l1_evidence(self):
        functional = scenario("long", "L1")
        formal = scenario("formal", "L3")
        task = {"acceptance_scenarios": [formal], "throughput_scenario": "formal",
                "functional_scenarios": [functional]}
        row = {"scenario": "formal", "level": "L3", "status": "ok", "workload": formal,
               "metrics": {"sla_passed": True, "output_throughput": 100}}
        trial = {"task": task, "candidate": "fast", "rows": [row], "cleanup_ok": True,
                 "failure": None, "path": "run/trial.json"}
        self.assertIsNone(recommend(task, [trial])["best"])
        trial["rows"].insert(0, {"level": "L1", "status": "ok", "workload": functional})
        self.assertEqual(recommend(task, [trial])["best"]["candidate"], "fast")


class OptimizationTests(unittest.TestCase):
    def test_final_name_collision_is_rejected_before_search(self):
        task = {"acceptance_scenarios": [scenario("shared", "L3")],
                "throughput_scenario": "shared"}
        plan = {"baseline": {"id": "baseline"},
                "probes": [scenario("shared", "L1"), scenario("quick", "L2")]}
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "unique names"):
            optimize(task, plan, Path(directory) / "run",
                     measure=lambda *args: self.fail("no trial should start"))

    def test_final_rechecks_required_function_and_tries_next_candidate(self):
        long = scenario("long", "L1")
        performance = scenario("probe", "L2", False)
        final = scenario("formal", "L3")
        task = {"acceptance_scenarios": [final], "throughput_scenario": "formal",
                "functional_scenarios": [long]}
        plan = {"baseline": {"id": "baseline"}, "probes": [performance],
                "topology": [{"id": "fast"}, {"id": "second"}]}
        calls = []

        def measure(task, candidate, points, output):
            name = candidate["id"]
            is_final = any(point["level"] == "L3" for point in points)
            calls.append((name, [point["name"] for point in points]))
            rows = []
            for point in points:
                if name == "fast" and is_final and point["level"] == "L1":
                    rows.append({"scenario": point["name"], "level": "L1", "acceptance": True,
                                 "status": "failed", "workload": point})
                    break
                rows.append({"scenario": point["name"], "level": point["level"],
                             "status": "ok", "workload": point,
                             "metrics": {"sla_passed": True, "output_throughput":
                                         {"baseline": 80, "fast": 130, "second": 120}[name]}})
            return {"task": task, "candidate": name, "rows": rows, "failure": None, "cleanup_ok": True}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            result = optimize(task, plan, root, measure=measure)
            handoff = json.loads((root / "progress.json").read_text())[-1]

        self.assertEqual(handoff["candidate"], "second")
        self.assertEqual(calls[-3:], [(name, ["long", "formal"]) for name in ("baseline", "fast", "second")])
        self.assertEqual(result["best"]["candidate"], "second")


if __name__ == "__main__":
    unittest.main()
