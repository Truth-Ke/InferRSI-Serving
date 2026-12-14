import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from pathlib import Path

from inferrsi_serving.eager.scripts.parse_trace import activity_stats, phase_of
from inferrsi_serving.eager.scripts.make_report import check_attribution
from inferrsi_serving._metax_demo import wait_ready
from inferrsi_serving.profile import eager_args, parse_capture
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
            subprocess.run([sys.executable, "-m", "inferrsi_serving.eager.scripts.scan_env_gates",
                            "--source-root", tmp, "--out", tmp, "--env-var", "A", "--env-var", "B",
                            "--symbol", "get_bool_env_var"], check=True, stdout=subprocess.DEVNULL)
            results = json.loads((root / "env_gates.json").read_text())
            self.assertEqual({k: [h["line"] for h in v["hits"]] for k, v in results.items()},
                             {"A": [2], "B": [3], "symbol:get_bool_env_var": [1]})

    def test_discovery_links_real_stack_and_production_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"sglang"
            root.mkdir()
            (root/"ops.py").write_text("if envs.MX_FAST.get(): pass")
            (root/"other.py").write_text("envs.UNRELATED.get()")
            production = root/"graph.py"
            production.write_text('flag = getenv(\n "VENDOR_GRAPH")\nother = "NOT_AN_ENV"')
            inv = root/"inv.json"
            inv.write_text(json.dumps([{"id": 1, "stack": "sglang/ops.py(33): f <- missing.py:2:x"}]))
            result = discover_readers([inv], [root], [production])
            self.assertEqual(set(result["leads"]), {"MX_FAST", "VENDOR_GRAPH"})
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
