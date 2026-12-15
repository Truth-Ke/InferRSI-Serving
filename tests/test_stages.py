import contextlib
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inferrsi_serving.accuracy import compare
from inferrsi_serving.benchmark import benchmark_command, recommend, timing_policy
from inferrsi_serving.coverage import check_cli, env_evidence, identity, validate_stage
from inferrsi_serving.eager.scripts import capture_eager
from inferrsi_serving.optimize import _increment, environment_batches, optimize
from serving_fixtures import deployment, measured, profile, score


class StageTests(unittest.TestCase):
    def test_absolute_tolerance_and_pairs(self):
        for n in (188, 192):
            self.assertEqual(compare(score(), score(n))["status"], "pass")
        for n, verdict in [(187, "regression"), (193, "improved")]:
            self.assertEqual(compare(score(), score(n))["status"], "recheck")
            self.assertEqual(compare(score(), score(n), pair=[score(), score(n)])["status"], verdict)
            self.assertEqual(compare(score(), score(n), pair=[score(), score()])["status"], "unresolved")
        self.assertEqual(compare(score(), dict(score(), protocol="other"))["status"], "protocol_changed")
        self.assertEqual(compare(score(), dict(score(), complete=False))["status"], "incomplete")
        flip = compare(score(), dict(score(), correct_ids=list(range(1, 191))))
        self.assertEqual((flip["lost"], flip["gained"]), ([0], [190]))

    def test_pd_overrides_and_eager_scope(self):
        parent = {"id": "pd", "kind": "pd", "workers": [
            {"role": "prefill", "gpus": [0]}, {"role": "decode", "gpus": [1]}]}
        plan = {"baseline": parent, "environment": [
            {"batch": "joint", "role": "prefill", "env": {"TILE": "16"}},
            {"batch": "joint", "role": "decode", "env": {"TILE": "8"}}]}
        task = {}
        with tempfile.TemporaryDirectory() as folder:
            profile(Path(folder), plan, task)
            joint = _increment(parent, environment_batches(plan["environment"])[0])
            self.assertEqual([w["env"]["TILE"] for w in joint["workers"]], ["16", "8"])
            self.assertEqual(len(env_evidence(task, joint, parent, parent)), 2)
            with self.assertRaisesRegex(ValueError, "missing Eager"):
                env_evidence(task, dict(joint, evidence=joint["evidence"][:1]), parent, parent)
            for ids in ([2], [404]):
                joint["evidence"][0]["ids"] = ids
                with self.assertRaisesRegex(ValueError, "non-steady"):
                    env_evidence(task, joint, parent, parent)
            joint["evidence"][0]["ids"] = [1]
            with self.assertRaisesRegex(ValueError, "capture"):
                env_evidence(dict(task, model="other"), joint, parent, parent)

    def test_cli_replaces_limits_and_keeps_graph_fixed(self):
        base = deployment("triton")
        base["workers"][0]["args"].extend(["--max-running-requests", "64"])
        tuned = _increment(base, {"id": "small", "worker_args": ["--max-running-requests=32"]})
        check_cli(base, tuned)
        self.assertNotIn("64", tuned["workers"][0]["args"])
        self.assertEqual(identity(dict(tuned, id="copy")), identity(tuned))
        tuned["workers"][0]["args"].append("--disable-cuda-graph")
        with self.assertRaisesRegex(ValueError, "Phase 1"):
            check_cli(base, tuned)

    def test_cold_and_warm_are_distinct_even_after_process_start(self):
        point = dict(level="L3", requests=60, concurrency=10, dataset_args=[], warmup=4)
        for mode in ("cold", "warm"):
            cmd = benchmark_command("py", "m", "url", dict(point, cache_mode=mode), "result")
            self.assertEqual(cmd[cmd.index("--warmup-requests")+1], "4")
            self.assertEqual("--flush-cache" in cmd, mode == "cold")
        self.assertTrue(timing_policy(dict(point, requests=50))["short_window"])
        with self.assertRaises(ValueError):
            timing_policy(dict(point, warmup=0))

    def test_joint_profile_warmup_is_outside_capture(self):
        calls = []
        def post(base, path, body, timeout):
            calls.append(path)
            if path == "/generate":
                return 200, json.dumps({"meta_info": {"prompt_tokens": 14, "cached_tokens": 0,
                    "completion_tokens": body["sampling_params"]["max_new_tokens"]}})
            if path == "/stop_profile":
                (Path(folder) / "test.trace.json").write_text("{}")
            return 200, ""
        with (tempfile.TemporaryDirectory() as folder, patch.object(capture_eager, "post", post),
              patch.object(capture_eager.time, "sleep"), contextlib.redirect_stdout(None),
              patch("sys.argv", ["capture", "--out-dir", folder, "--profile-id", "a"])):
            capture_eager.main()
            meta = json.loads((Path(folder) / "a.capture_meta.json").read_text())
        self.assertEqual(calls, ["/generate", "/flush_cache?timeout=30", "/start_profile",
                                 "/generate", "/stop_profile"])
        self.assertEqual(meta["warmup"]["steps"], 10)
        self.assertTrue(meta["warmup_shape_match"])

    def run_plan(self, regress=False):
        point = dict(requests=20, concurrency=2, dataset_args=[], cache_mode="cold")
        formal = dict(point, level="L3", name="formal", acceptance=True)
        task = dict(throughput_scenario="formal", acceptance_scenarios=[formal])
        plan = dict(baseline=deployment("base"), probes=[dict(point, level="L2", name="probe")],
                    topology=[deployment("a"), deployment("b"), dict(deployment("a"), id="duplicate")],
                    cli=[dict(id="first", worker_args=["--max-running-requests", "8"]),
                         dict(id="next", worker_args=["--max-running-requests", "16"])],
                    final_repeats=2, limited_reasons={"environment": "no reviewed alternatives"})
        visits = []
        def client(task, candidate, points, output):
            return dict(task=task, candidate=candidate["id"], cleanup_ok=True, failure=None, rows=[])
        def measure(task, candidate, points, output, **options):
            t = measured(client)(task, candidate, points, output, **options)
            name = candidate["id"]
            visits.append((t["stage"], name))
            if regress and name == "a" and t["checkpoint"]:
                t["accuracy"] = score(185)
            for row in t["rows"]:
                row["metrics"]["output_throughput"] = (
                    {"a": 150, "b": 115, "base": 90}.get(name, 80) if row["level"] == "L2"
                    else 100 if name == "base" else 130 if visits.count((t["stage"], name)) == 1 else 60)
            return t
        with tempfile.TemporaryDirectory() as directory:
            report = optimize(task, plan, Path(directory) / "run", measure=measure)
        return report, visits, task

    def test_abba_medians_and_missing_acceptance(self):
        report, visits, task = self.run_plan()
        self.assertEqual([name for stage, name in visits[-4:]], ["base", "a", "a", "base"])
        self.assertEqual(report["coverage"]["distinct_l2"], {"topology": 2, "environment": 0, "cli": 2})
        self.assertEqual(report["coverage"]["shortfalls"], {"environment": 2})
        self.assertEqual(report["best"]["candidate"], "base")
        self.assertEqual(report["repeats"][1]["throughput"], 95)
        history = report["trials"]
        self.assertIsNone(recommend(task, [t for t in history if t["stage"] != "environment"])["best"])
        wrong = copy.deepcopy(history)
        wrong[-1]["rows"][0]["timing"]["cache"] = "warm"
        self.assertNotIn("throughput", recommend(task, wrong)["repeats"][0])
        with self.assertRaisesRegex(ValueError, "complete topology"):
            validate_stage("environment", task, deployment("a"), history[:1], False)

    def test_rollback_does_not_resurrect_regressed_challenger(self):
        report, visits, _ = self.run_plan(regress=True)
        self.assertEqual([n for stage, n in visits if stage == "recheck"], ["base", "a"])
        self.assertNotIn(("final-candidate", "a"), visits)
        self.assertIn(("topology", "base"), visits)
        self.assertEqual(next(t for t in report["trials"] if t.get("accuracy_pair"))["accuracy_check"]["status"],
                         "regression")

    def test_graph_and_mtp_require_four_comparable_paths(self):
        from inferrsi_serving.coverage import path_gaps
        graph, draft = "--cuda-graph-backend-decode", "--speculative-algorithm"
        task = {"path_comparisons": [[graph], [draft], [graph, draft]]}
        candidates = []
        for args in ([], [graph, "disabled"], [draft, "draft"], [graph, "disabled", draft, "draft"]):
            c = deployment("triton")
            c["workers"][0]["args"].extend(args)
            candidates.append(c)
        self.assertEqual(path_gaps(candidates[:3], task), {"path_comparisons": [[graph, draft]]})
        self.assertEqual(path_gaps(candidates, task), {})
        candidates[-1]["workers"][0]["gpus"] = [1]
        self.assertIn("path_comparisons", path_gaps(candidates, task))

    def test_pd_control_holds_other_side_fixed(self):
        from inferrsi_serving.coverage import path_gaps
        task = {"pd_path_roles": ["prefill", "decode"]}
        def pd(p, d):
            return {"kind": "pd", "workers": [
                {"role": role, "gpus": [i], "args": ["--attention-backend", backend]}
                for i, (role, backend) in enumerate([("prefill", p), ("decode", d)])]}
        candidates = [pd("a", "b"), pd("c", "b")]
        self.assertEqual(path_gaps(candidates, task), {"pd_path_roles": ["decode"]})
        self.assertEqual(path_gaps(candidates + [pd("a", "d")], task), {})

    def test_real_ids_cannot_authorize_unreviewed_variable(self):
        parent = deployment("base")
        plan = dict(baseline=parent, environment=[dict(id="known", env={"A": "1"})])
        task = {}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            profile(folder, plan, task)
            joint = _increment(parent, environment_batches(plan["environment"])[0])
            joint["workers"][0]["env"] = {"B": "1"}
            joint["evidence"][0]["env"] = ["B"]
            with self.assertRaisesRegex(ValueError, "reviewed reader"):
                env_evidence(task, joint, parent, parent)
            (folder / "inventory/worker-0/lead.json").write_text('[{"ids":[1,2],"review":"all fine"}]')
            with self.assertRaisesRegex(ValueError, "crosses evidence groups"):
                env_evidence(task, joint, parent, parent)

    def test_disabled_path_changes_and_equivalent_tp_do_not_count(self):
        base = deployment("triton")
        tuned = _increment(base, {"id": "more", "worker_args": ["--max-running-requests", "8"]})
        self.assertEqual(identity(tuned, path_only=True), identity(base, path_only=True))
        explicit = _increment(base, {"id": "explicit", "worker_args": ["--tp=1"]})
        self.assertEqual(identity(explicit), identity(base))

    def test_source_drift_and_failed_repeats_prevent_promotion(self):
        report, _, task = self.run_plan()
        trials = report["trials"]
        trials[-1]["source_info"] = {"origin": "/other"}
        self.assertEqual(recommend(task, trials)["status"], "source_changed")
        del trials[-1]["source_info"]
        trials[-1]["rows"][0]["metrics"]["sla_passed"] = False
        result = recommend(task, trials)
        self.assertEqual(result["repeats"][0]["passed"], 1)
        self.assertEqual(result["best"]["candidate"], "a")

    def test_reviewed_profile_does_not_transfer_to_other_engine_revision(self):
        parent = deployment("base")
        plan = dict(baseline=parent, environment=[dict(id="known", env={"A": "1"})])
        task = {}
        with tempfile.TemporaryDirectory() as directory:
            profile(Path(directory), plan, task)
            joint = _increment(parent, environment_batches(plan["environment"])[0])
            with self.assertRaisesRegex(ValueError, "capture"):
                env_evidence(task, joint, parent, parent, {"revision": "other"})

    def test_missing_search_stops_before_checkpoint_and_final(self):
        point = dict(requests=20, concurrency=2, dataset_args=[])
        task = dict(throughput_scenario="formal", acceptance_scenarios=[
            dict(point, level="L3", name="formal", acceptance=True)])
        plan = dict(baseline=deployment("base"), probes=[dict(point, level="L2", name="probe")],
                    topology=[deployment("a"), dict(deployment("a"), id="alias"),
                              dict(deployment("b"), effective=False), deployment("failed")])
        def client(task, candidate, points, output):
            return dict(task=task, candidate=candidate["id"], cleanup_ok=True, rows=[],
                        failure="startup" if candidate["id"] == "failed" else None)
        with tempfile.TemporaryDirectory() as folder:
            result = optimize(task, plan, Path(folder) / "run", measure=measured(client))
            self.assertEqual(result["status"], "needs_research")
            self.assertEqual(result["gaps"], {"topology": 1})
            self.assertEqual([t["candidate"] for t in result["trials"]], ["base", "a", "failed"])
            self.assertEqual([t["stage"] for t in result["trials"] if t["accuracy"]], ["baseline"])
            plan["topology"].extend([deployment("c"), deployment("d")])
            result = optimize(task, plan, Path(folder) / "second", measure=measured(client))
            self.assertEqual(result["stage"], "environment")
            self.assertEqual(result["coverage"]["distinct_l2"]["topology"], 3)
            self.assertEqual(result["gaps"], {"environment": 2})

    def test_fixed_anchor_not_previous_stage(self):
        for n, verdict in [(183, "recheck"), (182, "pass"), (180, "pass"), (178, "pass"), (177, "recheck")]:
            result = compare(score(180), score(n), score(178))
            self.assertEqual(result["status"], verdict)
            self.assertEqual(result["delta_pp"], (n - 180) / 2)
            self.assertEqual(result["baseline_correct"], 180)

    def test_explicit_server_default_is_not_a_new_path(self):
        from inferrsi_serving.coverage import coverage, can_checkpoint
        rows = [dict(level="L2", status="ok", workload={"name": "common"})]
        base = deployment("a")
        base["workers"][0]["args"] = []
        startup = {"worker-0": {"attention_backend": "triton", "max_running_requests": "64"}}
        anchor = dict(configuration=base, rows=rows, stage="baseline", cleanup_ok=True, failure=None,
                      checkpoint=True, startup_evidence=startup, accuracy=score(), accuracy_check={"status": "pass"})
        candidate = deployment("triton")
        trial = dict(anchor, configuration=candidate, stage="topology", checkpoint=False)
        self.assertFalse(can_checkpoint("topology", [anchor], {}, candidate, rows, [], "", startup))
        self.assertEqual(coverage([anchor, trial], {})["distinct_l2"]["topology"], 0)

    def test_peer_must_review_the_named_setting(self):
        parent = deployment("base")
        plan = dict(baseline=parent, environment=[dict(id="known", env={"A": "1"})])
        task = {}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            profile(folder, plan, task)
            joint = _increment(parent, environment_batches(plan["environment"])[0])
            peer = folder / "inventory/worker-0/peer.json"
            groups = json.loads(peer.read_text())
            groups[0]["env"] = []
            peer.write_text(json.dumps(groups))
            with self.assertRaisesRegex(ValueError, "reviewed reader"):
                env_evidence(task, joint, parent, parent)

    def test_same_run_continues_after_shortfall_and_checks_all_six_winners(self):
        from inferrsi_serving import __main__ as cli
        from io import StringIO
        point = dict(requests=20, concurrency=2, dataset_args=[])
        task = dict(throughput_scenario="formal", acceptance_scenarios=[
            dict(point, level="L3", name="formal", acceptance=True)])
        probes = [dict(point, level="L2", name="probe")]
        def client(task, candidate, points, output):
            return dict(task=task, candidate=candidate["id"], cleanup_ok=True, rows=[], failure=None)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = deployment("b")
            parent.update(kind="pd", workers=[{"role": "prefill", "gpus": [0]}, {"role": "decode", "gpus": [1]}])
            plan = {"baseline": parent, "environment": [
                {"batch": "joint", "role": "prefill", "env": {"TILE": "16"}},
                {"batch": "joint", "role": "decode", "env": {"TILE": "8"}}]}
            profile(root, plan, task)
            joint = _increment(parent, environment_batches(plan["environment"])[0])
            task["feasible_kinds"] = ["single", "pd"]
            for key, value in (("task", task), ("probes", probes)):
                (root / key).write_text(json.dumps(value))

            def run(stage, config, checkpoint=False):
                out = root / (stage + "-" + config["id"])
                (root / "candidate").write_text(json.dumps(config))
                argv = ["serving", "trial", "--stage", stage, "--candidate", str(root / "candidate"),
                        "--task", str(root / "task"), "--output", str(out)]
                if not stage.startswith("final"):
                    argv += ["--scenarios", str(root / "probes")]
                if checkpoint:
                    argv.append("--checkpoint")
                def measure(*args, **kwargs):
                    args[3].mkdir()
                    trial = measured(client)(*args, **kwargs)
                    trial["finished_at"] = len(list(root.glob("*/trial.json")))
                    for row in trial["rows"]:
                        row["acceptance"] = row["workload"].get("acceptance", False)
                    return trial
                buf = StringIO()
                with (patch("sys.argv", argv), patch.object(cli, "run_trial", measure),
                      contextlib.redirect_stdout(buf)):
                    code = cli.main()
                return code, json.loads(buf.getvalue())

            base = deployment("base")
            self.assertEqual(run("baseline", base)[0], 0)
            code, short = run("topology", deployment("a"), True)
            self.assertEqual((code, short["status"]), (1, "needs_research"))
            self.assertIsNone(short["accuracy"])
            self.assertEqual(run("topology", parent, True)[0], 0)
            self.assertEqual(run("environment", joint, True)[0], 0)
            for value in ("8", "16"):
                winner = _increment(joint, dict(id=value, worker_args=["--max-running-requests", value]))
                self.assertEqual(run("cli", winner, value == "16")[0], 0)
            self.assertEqual(run("final-baseline", base)[0], 0)
            self.assertEqual(cli.report(task, root)["status"], "missing_challenger")
            self.assertEqual(run("final-candidate", winner)[0], 0)
            report = cli.report(task, root)
            self.assertEqual(report["status"], "selected")
            self.assertEqual(report["coverage"]["env_directions"], 2)
            self.assertEqual(report["coverage"]["distinct_l2"]["environment"], 1)
            self.assertEqual(sum(t["accuracy"]["total"] for t in report["trials"] if t["checkpoint"]), 1200)
