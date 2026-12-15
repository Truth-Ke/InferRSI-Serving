import contextlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inferrsi_serving import workflow
from inferrsi_serving.benchmark import normalize, recommend, with_functional_checks
from inferrsi_serving.optimize import optimize
from serving_fixtures import deployment, measured, profile, score


def scenario(name, level, acceptance=True):
    return {
        "name": name, "level": level, "acceptance": acceptance, "requests": 1,
        "concurrency": 1, "dataset_args": [],
    }


class TrialTests(unittest.TestCase):
    def test_startup_records_backend_choices_and_fallback_without_dumping_all_args(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "worker.log"
            log.write_text("server_args={'moe_runner_backend': 'auto', 'api_key': 'private'}\n"
                           "[TP0] Setup Custom allreduce failed\n"
                           "[TP1] Setup Custom allreduce failed\n")
            self.assertEqual(workflow.startup_evidence(log), {
                "moe_runner_backend": "auto",
                "communication_notices": ["Setup Custom allreduce failed"],
            })

    def test_l1_fingerprint_compares_outputs_without_storing_text_in_summary(self):
        check = scenario("probe", "L1")
        def digest(text):
            return normalize({"completed": 1, "generated_texts": [text]}, check, {})
        self.assertNotEqual(digest("one"), digest("two"))
        self.assertNotIn("output_sha256", digest(""))

    def test_flush_each_worker_once_before_warmup(self):
        task = {"model": "/m", "gpus": ["6", "7"], "python": "python",
                "baseline_id": "base", "verification_checks": [scenario("long", "L1")]}
        candidate = {"id": "base", "kind": "replicas",
                     "workers": [{"port": 29101, "gpus": ["6"]}, {"port": 29102, "gpus": ["7"]}],
                     "router": {"port": 29103, "argv": ["route"]}}
        calls = []
        def run(argv, **kwargs):
            calls.append(argv[argv.index("--output-file") + 1].split("/")[-1])
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(workflow, "deployment", lambda *a: contextlib.nullcontext()),
              patch.object(workflow, "verify_target_python", return_value="/sglang"),
              patch.object(workflow.subprocess, "run", side_effect=run),
              patch.object(workflow, "last_result", return_value={}),
              patch.object(workflow, "normalize", return_value={}),
              patch.object(workflow._OPENER, "open") as send):
            send.return_value.__enter__.return_value.status = 200
            def flush(req, timeout):
                self.assertEqual(req.get_method(), "POST")
                calls.append(req.full_url)
                return send.return_value
            send.side_effect = flush
            points = [scenario("low", "L2"), scenario("high", "L2")]
            result = workflow.run_trial(task, candidate, points, Path(tmp)/"cold")
            self.assertEqual(calls, ["benchmark-0.jsonl", "http://127.0.0.1:29101/flush_cache?timeout=30",
                                     "http://127.0.0.1:29102/flush_cache?timeout=30",
                                     "benchmark-1.jsonl", "benchmark-2.jsonl"])
            self.assertEqual(result["flushed_after_l1"], {"worker-0": 200, "worker-1": 200})
            workflow.run_trial(dict(task, flush_after_l1=False), candidate, points, Path(tmp)/"warm")
            self.assertEqual(send.call_count, 2)
            calls.clear()
            send.side_effect = OSError("cache busy")
            failed = workflow.run_trial(task, candidate, points, Path(tmp)/"failed")
            self.assertIn("worker-0 /flush_cache failed", failed["failure"])
            self.assertEqual(calls, ["benchmark-0.jsonl"])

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

    def test_exploratory_overload_is_an_observation(self):
        raw = {"completed": 1, "median_ttft_ms": 20, "median_tpot_ms": 26,
               "output_throughput": 100}
        metrics = normalize(raw, scenario("probe", "L2", False), {"ttft_ms": 100, "tpot_ms": 24})
        self.assertEqual(metrics["latency_headroom_ms"]["tpot"], -2)
        self.assertNotIn("sla_passed", metrics)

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
        from inferrsi_serving.benchmark import timing_policy
        trial.update(configuration=deployment("fast"), accuracy=score(), checkpoint=True,
                     accuracy_check={"status": "pass"}, stage="final-baseline")
        row.update(timing=timing_policy(formal))
        row["metrics"].update(median_ttft_ms=10, median_tpot_ms=5)
        history = [dict(trial, stage=stage, rows=[], limited_reason="fixed test layout")
                   for stage in ("baseline", "topology", "environment", "cli")]
        history[0]["rows"] = [dict(level="L2", status="ok", workload=scenario("probe", "L2"))]
        history.append(dict(trial, stage="final-candidate", candidate="other", configuration=deployment("other"),
                            rows=[row], path="other/trial.json"))
        self.assertIsNone(recommend(task, history + [trial])["best"])
        trial["rows"].insert(0, {"level": "L1", "status": "ok", "workload": functional})
        self.assertEqual(recommend(task, history + [trial])["best"]["candidate"], "fast")


class OptimizationTests(unittest.TestCase):
    def test_l2_leading_baseline_still_faces_a_challenger_at_the_formal_load(self):
        low = scenario("low", "L2", False)
        high = scenario("high", "L2", False) | {"concurrency": 8}
        final = scenario("final", "L3") | {"concurrency": 8, "requests": 8}
        task = {"acceptance_scenarios": [final], "throughput_scenario": "final"}
        plan = {"baseline": deployment("base"), "probes": [low, high],
                "topology": [deployment("replicas"), deployment("other")]}
        scores = {"base": [10, 23, 20], "replicas": [11, 22, 25], "other": [12, 19, 18]}

        def measure(task, candidate, points, output):
            name = candidate["id"]
            rows = []
            for point in points:
                index = ["low", "high", "final"].index(point["name"])
                rows.append({"scenario": point["name"], "level": point["level"],
                             "workload": point, "status": "ok",
                             "metrics": {"output_throughput": scores[name][index],
                                         "sla_passed": point["level"] == "L3"}})
            return {"task": task, "candidate": name, "rows": rows,
                    "failure": None, "cleanup_ok": True}

        with tempfile.TemporaryDirectory() as directory:
            plan["limited_reasons"] = {"environment": "no observed adjustable site", "cli": "fixed schedule"}
            result = optimize(task, plan, Path(directory) / "run", measure=measured(measure))
        self.assertEqual(result["best"]["candidate"], "replicas")
        self.assertEqual(result["trials"][-1]["candidate"], "replicas")

    def test_failed_parent_prunes_descendants_and_role_change_keeps_sibling_intact(self):
        probe = scenario("probe", "L2", False)
        final = scenario("final", "L3")
        task = {"acceptance_scenarios": [final], "throughput_scenario": "final"}
        base = {"id": "base", "kind": "pd", "workers": [
            {"role": "prefill", "env": {"A": "0"}}, {"role": "decode", "env": {"A": "0"}},
        ]}
        plan = {"baseline": base, "probes": [probe], "environment": [
            {"id": "bad", "env": {"A": "1"}},
            {"id": "child", "parent": "bad", "env": {"X":"1"}},
            {"id": "grandchild", "parent": "child", "env": {"Y":"1"}},
            {"id": "good", "role": "decode", "env": {"A": "2"}},
        ]}
        visits = []

        def measure(task, candidate, points, output):
            visits.append(candidate["id"])
            if candidate["id"] == "good":
                self.assertEqual([w["env"]["A"] for w in candidate["workers"]], ["0", "2"])
            return {"task": task, "candidate": candidate["id"], "rows": [], "cleanup_ok": True,
                    "failure": "startup error" if candidate["id"] == "bad" else None}

        with tempfile.TemporaryDirectory() as directory:
            plan["limited_reasons"] = {"topology": "only one PD layout", "environment": "prefill crashed",
                                       "cli": "fixed schedule"}
            profile(Path(directory), plan, task)
            optimize(task, plan, Path(directory) / "run", measure=measured(measure))
        self.assertEqual(visits, ["base", "bad", "good", "base", "good"])
        self.assertEqual([w["env"]["A"] for w in base["workers"]], ["0", "0"])

    def test_final_name_collision_is_rejected_before_search(self):
        task = {"acceptance_scenarios": [scenario("shared", "L3")],
                "throughput_scenario": "shared"}
        plan = {"baseline": deployment("baseline"),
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
        plan = {"baseline": deployment("baseline"), "probes": [performance],
                "topology": [deployment("fast"), deployment("second")]}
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
            plan["limited_reasons"] = {"environment": "no observed adjustable site", "cli": "fixed schedule"}
            result = optimize(task, plan, root, measure=measured(measure))
            handoff = json.loads((root / "progress.json").read_text())[-1]

        self.assertEqual(handoff["candidate"], "second")
        self.assertEqual(calls[-3:], [(name, ["long", "formal"]) for name in ("baseline", "fast", "second")])
        self.assertEqual(result["best"]["candidate"], "second")


if __name__ == "__main__":
    unittest.main()
