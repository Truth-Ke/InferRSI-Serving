import hashlib
import json
import random
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from inferrsi_serving import gsm8k


def response(content, reason="stop"):
    return {
        "choices": [{"message": {"content": content, "reasoning_content": "private #### 2280"},
                     "finish_reason": reason}],
        "usage": {"completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 0}},
        "meta_info": {"dp_rank": 2, "other": "private"},
    }


class GSM8KTests(unittest.TestCase):
    def test_manifest(self):
        rows = gsm8k._items()
        self.assertEqual([r["id"] for r in rows], random.Random(42).sample(range(1319), 200))
        self.assertEqual(rows[0]["answer"], "2280")
        for row in rows:
            self.assertEqual(hashlib.sha256(row["question"].encode()).hexdigest(), row["question_sha256"])
            self.assertRegex(row["answer"], r"^-?[0-9]+$")
            self.assertNotIn("####", row["question"])

    def test_visible_final_line_only(self):
        def status(text, answer="2280"):
            return gsm8k._score({"answer": answer}, response(text))["status"]

        self.assertEqual(status("<think>private\n#### 7</think>\n#### +2,280.00\n"), "correct")
        self.assertEqual(status("#### −2,280.0", "-2280"), "correct")
        self.assertEqual(status("#### 2280.0000000000000000001"), "wrong")
        for text in ("#### 22,80", "#### 2280\nend", "2280", "#### 2280 dollars", "x #### 2280"):
            self.assertEqual(status(text), "format_error")
        for text in (None, "", " ", "<think>private\n#### 2280", "<think>#### 2280</think>"):
            self.assertEqual(status(text), "empty")

    def test_request_restrictions(self):
        for key in ("model", "tools", "messages", "n", "stream", "concurrency", "timeout"):
            with self.assertRaises(ValueError):
                gsm8k.protocol_settings({"model": "m", "accuracy": {"request": {key: 1}}})

    def test_chat_entry(self):
        rows = gsm8k._items()
        prompts = {gsm8k.PROMPT.format(question=r["question"]): i for i, r in enumerate(rows)}
        requests = []
        barrier = threading.Barrier(2, timeout=5)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, body))
                if len(requests) <= 2:
                    barrier.wait()
                i = prompts[body["messages"][0]["content"]]
                reply = response("private\n#### " + rows[i]["answer"])
                if i == 0:
                    reply = response("private\n#### 2280", "length")
                elif i == 1:
                    reply = response(None)
                elif i == 2:
                    reply = response("private")
                elif i == 3:
                    reply = response("#### -1")
                elif i == 4:
                    reply = {"error": "private"}
                elif i == 5:
                    reply = response("private", "private")
                self.send_response(503 if i == 4 else 200)
                self.end_headers()
                self.wfile.write(json.dumps(reply).encode())

        params = {"temperature": 0.3, "seed": 17, "max_tokens": 2048,
                  "chat_template_kwargs": {"enable_thinking": True}}
        task = {"model": "path", "accuracy": {"model": "served", "concurrency": 2,
                                             "request": params, "timeout": 10}}
        with tempfile.TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            output = Path(directory)
            try:
                score = gsm8k.evaluate(task, f"http://127.0.0.1:{server.server_port}/", output)
            finally:
                server.shutdown()
                thread.join()
            for path in output.iterdir():
                self.assertNotIn("private", path.read_text())
            records = [json.loads(line) for line in (output / "gsm8k.jsonl").read_text().splitlines()]
            self.assertEqual(json.loads((output / "gsm8k.json").read_text()), score)
        self.assertEqual([r["id"] for r in records], [r["id"] for r in rows])
        self.assertEqual(records[0]["dp_rank"], 2)
        self.assertEqual(records[4]["http_status"], 503)
        self.assertEqual(len(requests), 200)
        seen = []
        for path, body in requests:
            self.assertEqual(path, "/v1/chat/completions")
            message, = body.pop("messages")
            self.assertEqual(body, dict(params, stream=False, n=1, model="served"))
            self.assertEqual(message["role"], "user")
            seen.append(message["content"])
        self.assertCountEqual(seen, prompts.keys())
        self.assertFalse(score["complete"])
        self.assertEqual(score["correct_ids"], [r["id"] for r in rows[6:]])
        self.assertEqual(score["correct"], 194)
        self.assertEqual(score["total"], 200)
        self.assertEqual(score["accuracy"], 194 / 200)
        self.assertEqual(score["request_failures"], 2)
        self.assertEqual(score["empty"], 1)
        self.assertEqual(score["truncated"], 1)
        self.assertEqual(score["format_errors"], 1)
        self.assertEqual(score["valid_answer_rate"], 195 / 200)
        self.assertEqual(score["request_success_rate"], 197 / 200)
        self.assertEqual(score["completion_tokens"], 199 * 20)
        self.assertEqual(score["reasoning_tokens"], 0)

    def test_protocol_and_normal_format_failures(self):
        task = {"model": "m", "accuracy": {"request": {"top_p": 0.9}}}
        with tempfile.TemporaryDirectory() as directory, patch.object(
            gsm8k, "_ask", return_value={"status": "format_error"}
        ):
            def run(entry):
                return gsm8k.evaluate(task, entry, Path(directory))

            first = run("a")
            self.assertTrue(first["complete"])
            self.assertEqual(first["format_errors"], 200)
            self.assertIsNone(first["reasoning_tokens"])
            self.assertEqual(first["protocol"], run("b")["protocol"])
            task["accuracy"]["request"]["top_p"] = 0.8
            self.assertNotEqual(first["protocol"], run("a")["protocol"])

    def test_stops_after_connection_refused(self):
        task = {"model": "m", "accuracy": {"concurrency": 1, "request": {}}}
        with tempfile.TemporaryDirectory() as directory, patch.object(
            gsm8k.OPENER, "open", side_effect=gsm8k.urllib.error.URLError(ConnectionRefusedError())
        ) as post:
            score = gsm8k.evaluate(task, "http://localhost", Path(directory))
            post.assert_called_once()
        self.assertFalse(score["complete"])
        self.assertEqual(score["request_failures"], 1)
        self.assertEqual(score["missing"], 199)
        self.assertEqual(score["request_success_rate"], 0)
