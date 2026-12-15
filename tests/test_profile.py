import contextlib
import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from pathlib import Path

from inferrsi_serving.eager.scripts.parse_trace import activity_stats, is_steady, phase_of, work_kind
from inferrsi_serving.eager.scripts.make_report import check_attribution
from inferrsi_serving._metax_demo import wait_ready
from inferrsi_serving.profile import capture, eager_args, parse_capture
from inferrsi_serving.eager.scripts.scan_env_gates import discover_readers, patterns_for, symbol_pattern


class ProfileTests(unittest.TestCase):
    def test_untagged_pd_trace_requires_unambiguous_stage(self):
        path = "inventory-TP-0.trace.json.gz"
        frames = [{"cat": "python_function", "name": "attention.py(1320): forward_extend"}]
        self.assertEqual(phase_of(path, {}, frames), "prefill")
        frames.append({"cat": "python_function", "name": "attention.py(600): forward_decode"})
        self.assertEqual(phase_of(path, {}, frames), "unknown")
        self.assertEqual(phase_of(path, {}, []), "unknown")

    def test_pd_health_precedes_pair_registration(self):
        response = MagicMock()
        response.__enter__.return_value.status = 200
        process = MagicMock()
        process.poll.return_value = None
        unavailable = HTTPError("router", 503, "no decode workers", {}, None)
        with (patch("inferrsi_serving._metax_demo._OPENER.open",
                    side_effect=[response, unavailable, response, response]) as send,
              patch("inferrsi_serving._metax_demo.require_service"),
              patch("inferrsi_serving._metax_demo.time.sleep")):
            wait_ready("http://localhost:1234", 10, process, {}, 1234, pd_router=True)
        self.assertEqual(send.call_count, 4)
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost:1234/generate")
        self.assertEqual(json.loads(request.data)["sampling_params"]["max_new_tokens"], 1)

    def test_busy_time_unions_overlapping_copy_and_collective(self):
        stats = activity_stats([{"cat": "kernel", "name": "mcclKernel", "ts": 3, "dur": 5},
                                {"cat": "gpu_memcpy", "ts": 1, "dur": 4},
                                {"cat": "gpu_memset", "ts": 10, "dur": 1}])
        self.assertEqual(stats["devices"]["None"], {"busy_us": 8, "sum_us": 10})
        self.assertEqual(stats["activities"]["collective_kernel"], 1)

    def test_each_review_covers_resolved_and_unresolved_rows(self):
        rows = [{"id": 1}, {"id": 2}]
        findings = [{"ids": [1], "review": "reader verified"}, {"ids": [2], "review": "still missing stack"}]
        check_attribution(rows, findings, review=True)
        with self.assertRaisesRegex(ValueError, "missing="):
            check_attribution(rows, findings[:1], review=True)
        findings[1]["review"] = " "
        with self.assertRaisesRegex(ValueError, "missing review findings"):
            check_attribution(rows, findings, review=True)

    def test_attribution_covers_every_id_once_including_unresolved(self):
        rows = [{"id": i} for i in range(1, 4)]
        groups = [{"ids": [1, 2], "source": "example.py:3", "evidence": "runtime dispatch"},
                  {"ids": [3], "unresolved": "no stack"}]
        self.assertEqual(check_attribution(rows, groups), [3])
        groups[1]["ids"] = [1, 4]
        with self.assertRaisesRegex(ValueError, r"missing=\[3\], unknown=\[4\], duplicates=\[1\]"):
            check_attribution(rows, groups)

    def test_reviews_can_split_but_never_rejoin_groups(self):
        rows = [{"id": i, "phase": "decode", "stack": "a.py:1:f"} for i in range(1, 4)]
        attribution = [{"ids": [1, 2], "source": "a.py:1", "evidence": "gate"},
                       {"ids": [3], "unresolved": "unknown implementation"}]
        peer = [{"ids": [i], "review": "checked"} for i in range(1, 4)]
        check_attribution(rows, peer, review=True, previous=attribution)
        check_attribution(rows, peer, review=True, previous=peer)
        merged = [{"ids": [1, 2], "review": "ok"}, peer[2]]
        with self.assertRaisesRegex(ValueError, "crosses evidence groups"):
            check_attribution(rows, merged, review=True, previous=peer)
        with self.assertRaisesRegex(ValueError, "crosses evidence groups"):
            check_attribution(rows, [{"ids": [1, 2, 3], "review": "all ok"}], review=True, previous=attribution)
        for change in ({"phase": "prefill"}, {"stack": "a.py:2:g"}, {"worker": "other"}):
            with self.assertRaisesRegex(ValueError, "mixed"):
                check_attribution([rows[0], rows[1] | change, rows[2]], attribution)

    def test_capture_snapshots_formal_candidate_before_configuration(self):
        candidate = {"kind": "single", "id": "parent", "workers": [{"argv": ["formal"]}]}

        def prepare(task, current, output, profile_flags):
            current["workers"][0]["argv"].append("temporary")
            return {}, [{"name": "worker-0", "port": 1234}], "entry", {}

        with (tempfile.TemporaryDirectory() as tmp,
              patch("inferrsi_serving.profile.prepare_deployment", prepare),
              patch("inferrsi_serving.profile.deployment", return_value=contextlib.nullcontext()),
              patch("inferrsi_serving.profile.subprocess.run"),
              patch("inferrsi_serving.profile.parse_capture", return_value={})):
            capture({"model": "m", "gpus": [0]}, candidate, Path(tmp), {})
            result = json.loads((Path(tmp) / "capture.json").read_text())
            self.assertEqual(result["deployment_candidate"]["workers"][0]["argv"], ["formal"])
            self.assertEqual(result["candidate"], "parent")

    def test_hidden_bench_frame_splits_identical_kernels(self):
        common = ["ops.py:1:f"] * 10 + ["triton/runtime/autotuner.py(212): run"]
        bench = "/usr/lib/python3.12/triton/testing.py(176): do_bench"
        self.assertTrue(is_steady({"phase": "prefill", "stack": common[-1]}))
        self.assertEqual(work_kind({"stack": bench}), "autotune")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "traces" / "worker-0"
            folder.mkdir(parents=True)
            trace = folder / "inventory-TP-0-EXTEND.trace.json"
            events = []
            for i, stack in enumerate([common, common + [bench]]):
                events += [{"cat": "cpu_op", "name": "op", "ts": i, "args": {"stack": stack, "External id": i}},
                           {"cat": "kernel", "name": "k", "ts": i, "dur": i + 1, "args": {"External id": i}}]
            trace.write_text(json.dumps(events))
            (root / "traces" / "inventory.capture_meta.json").write_text(json.dumps({
                "workers": {"worker-0": {}, "decode-0": {}}, "trace_files_are_new": True,
                "trace_files": ["worker-0/" + trace.name]}))
            result = parse_capture(root)
            self.assertEqual(result["decode-0"]["missing"], ["decode"])
            rows = json.loads(Path(result["worker-0"]["path"]).read_text())
            self.assertEqual([r["work_kind"] for r in rows], ["autotune", "compute"])
            self.assertEqual(rows[0]["stack"], rows[1]["stack"])
            self.assertEqual(rows[0]["work_frame"], bench)
            self.assertEqual([r["id"] for r in rows if is_steady(r)], [2])

    def test_profile_isolated_from_deployment_and_replaces_both_selectors(self):
        args = ["serve", "--cuda-graph-backend-decode=auto", "--cuda-graph-backend-prefill",
                "auto", "--tp-size", "2"]
        self.assertEqual(eager_args(args, ["--disable-cuda-graph"]),
                         ["serve", "--tp-size", "2", "--disable-cuda-graph"])
        self.assertIn("--cuda-graph-backend-decode=auto", args)

    def test_batch_scan_separates_literal_and_accessor_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text('x = get_bool_env_var(\n    "A", "false")\ny = envs.B.get()\n')
            inv = root / "op_inventory.json"
            inv.write_text(json.dumps([{"id": 1, "phase": "decode", "stack": "a.py:1:f", "rank": 0}]))
            subprocess.run([sys.executable, "-m", "inferrsi_serving.eager.scripts.scan_env_gates",
                            "--inventory", str(inv), "--ids", "1",
                            "--source-root", tmp, "--out", tmp, "--env-var", "A", "--env-var", "B",
                            "--symbol", "get_bool_env_var"], check=True, stdout=subprocess.DEVNULL)
            results = json.loads((root / "env_gates.json").read_text())
            self.assertEqual(results["A"]["evidence"],
                             [{"worker": root.name, "phase": "decode", "rank": 0, "id": 1}])
            self.assertEqual({k: [h["line"] for h in v["hits"]] for k, v in results.items()},
                             {"A": [2], "B": [3], "symbol:get_bool_env_var": [1]})

    def test_discovery_only_binds_observed_eager_functions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sglang"
            root.mkdir()
            (root / "ops.py").write_text(
                'def f():\n    if envs.MX_FAST.get(): pass\n    return getenv(\n        "MX_ALT")\n'
                'def graph():\n    return envs.UNRELATED.get()\n')
            inv = root / "inv.json"
            rows = [{"id": 1, "phase": "decode", "rank": 1, "stack": "sglang/ops.py(2): f <- missing.py:2:x"},
                    {"id": 2, "phase": "decode", "stack": "ops.py:6:graph <- testing.py:1:do_bench"},
                    {"id": 3, "phase": "decode", "stack": "ops.py:6:graph", "mode": "normal"}]
            inv.write_text(json.dumps(rows))
            result = discover_readers([inv], [root])
            self.assertEqual(set(result["leads"]), {"MX_FAST", "MX_ALT"})
            self.assertEqual(result["leads"]["MX_FAST"][0]["evidence"],
                             [{"worker": root.name, "phase": "decode", "rank": 1, "id": 1}])
            self.assertEqual(result["missing"], ["missing.py"])
            self.assertTrue(symbol_pattern("_glue").search("self._glue.run(batch)"))
            self.assertFalse(symbol_pattern("_glue").search("self._glue_disabled"))

    def test_scan_multiline_string_reader(self):
        self.assertTrue(any(p.search('    "SGLANG_FLAG", "false"') for p in patterns_for("SGLANG_FLAG")))

    def test_replay_excludes_stale_traces_and_marks_missing_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traces = root / "traces"
            folder = traces / "worker-0"
            folder.mkdir(parents=True)
            name = "worker-0/inventory-TP-0-EXTEND.trace.json.gz"
            events = [
                {"cat": "python_function", "name": "models/demo.py(20): forward", "ts": 1,
                 "pid": 10, "tid": 1, "dur": 20, "args": {"Python id": 1}},
                {"cat": "cpu_op", "name": "op", "ts": 2, "dur": 10, "pid": 10, "tid": 1,
                 "args": {"External id": 40, "Input type": ["float"]}},
                {"cat": "cuda_runtime", "ts": 3, "pid": 10, "tid": 1,
                 "args": {"External id": 40, "correlation": 8}},
                {"cat": "kernel", "name": "opA", "ts": 40, "dur": 3, "args": {"correlation": 8}},
                {"cat": "kernel", "name": "opB", "ts": 41, "dur": 4, "args": {"External id": 40}},
                {"cat": "kernel", "name": "unknown", "ts": 45, "dur": 2},
            ]
            for path in [traces / name, folder / "stale-TP-0-DECODE.trace.json.gz"]:
                with gzip.open(path, "wt") as stream:
                    json.dump({"traceEvents": events}, stream)
            metadata = {"workers": {"worker-0": {}}, "trace_files_are_new": True, "trace_files": [name]}
            (traces / "inventory.capture_meta.json").write_text(json.dumps(metadata))
            summary = parse_capture(root)["worker-0"]
            self.assertEqual(summary["missing"], ["TP0:decode"])
            rows = json.loads(Path(summary["path"]).read_text())
            self.assertEqual(summary["calls"], 3)
            self.assertEqual(sum(row["cpu_us"] for row in rows), 10)
            self.assertEqual({row["link"] for row in rows}, {"direct", "extid", "none"})
            self.assertIn("forward", rows[0]["stack"] or rows[1]["stack"])
            (root / "deployment.json").write_text(json.dumps({
                "services": [{"name": "worker-0", "argv": ["serve", "--tp=2"]}]
            }))
            self.assertEqual(parse_capture(root)["worker-0"]["missing"],
                             ["TP0:decode", "TP1:decode", "TP1:prefill"])
            metadata["trace_files_are_new"] = False
            (traces / "inventory.capture_meta.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "no new trace"):
                parse_capture(root)
