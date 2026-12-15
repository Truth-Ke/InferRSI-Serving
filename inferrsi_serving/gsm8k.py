"""One fixed, non-streaming GSM8K pass through the deployment's chat endpoint."""

import hashlib
import json
import math
import re
import time
from threading import Event
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from http.client import HTTPException
from pathlib import Path

from ._records import atomic_write_json


TOTAL = 200
DATA_SHA256 = "ce95b471941b22c57e1018b407b093679a4b0d8a4112cc3449fe890e4a9ee006"
PROMPT = "{question}\n\nEnd your response with a separate line containing exactly #### followed by a space and the numeric answer, with no units or other text on that line."
ENDPOINT = "/v1/chat/completions"
REQUEST_FIELDS = {
    "temperature", "top_p", "top_k", "min_p", "seed", "max_tokens", "max_completion_tokens",
    "frequency_penalty", "presence_penalty", "repetition_penalty", "stop", "stop_token_ids",
    "min_tokens", "ignore_eos", "reasoning_effort", "chat_template", "chat_template_kwargs",
    "separate_reasoning", "thinking_budget",
}
FINAL = re.compile(r"####[ \t]+([+−-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)")
THINK = re.compile(r"<(/?)(think|thinking|reasoning)>", re.I)
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _items():
    data = Path(__file__).with_name("data").joinpath("gsm8k.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != DATA_SHA256:
        raise ValueError("GSM8K manifest checksum mismatch")
    return json.loads(data)["items"]


def _visible(content):
    # Some templates prefill the opening tag. Never score an unterminated thought.
    stack = []
    start = 0
    for tag in THINK.finditer(content):
        if not tag[1]:
            stack.append(tag[2].lower())
        elif stack and stack.pop() != tag[2].lower():
            return ""
        start = tag.end()
    return "" if stack else content[start:].strip()


def _number(text):
    match = FINAL.fullmatch(text.splitlines()[-1])
    if match:
        return Decimal(match[1].replace(",", "").replace("−", "-"))
    return None


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _score(item, response):
    usage = _mapping(response.get("usage"))
    details = _mapping(usage.get("completion_tokens_details"))
    record = {
        "completion_tokens": _count(usage.get("completion_tokens")),
        "reasoning_tokens": _count(details.get("reasoning_tokens", usage.get("reasoning_tokens"))),
    }
    # Only retain explicit routing evidence. Never serialize free-form response metadata.
    for source in (response, _mapping(response.get("meta_info")), _mapping(response.get("sglext"))):
        for key in ("dp_rank", "routed_dp_rank", "disagg_prefill_dp_rank", "replica_id", "worker_id"):
            if _count(source.get(key)) is not None:
                record[key] = source[key]
        if source.get("role") in ("prefill", "decode", "replica"):
            record["role"] = source["role"]

    choices = response.get("choices")
    if "error" in response or not isinstance(choices, list) or len(choices) != 1:
        return dict(record, status="empty" if choices == [] and "error" not in response else "failed")
    choice = _mapping(choices[0])
    reason = choice.get("finish_reason")
    if reason not in ("length", "stop", "content_filter", "tool_calls", "abort", "error"):
        reason = "unknown"
    record["finish_reason"] = reason
    if reason == "length":
        return dict(record, status="truncated")
    if reason != "stop":
        return dict(record, status="failed")
    content = _mapping(choice.get("message")).get("content")
    visible = _visible(content) if isinstance(content, str) else ""
    if not visible:
        return dict(record, status="empty")
    number = _number(visible)
    if number is None:
        return dict(record, status="format_error")
    status = "correct" if number == Decimal(item["answer"]) else "wrong"
    return dict(record, status=status, answer=str(number))


def _ask(url, item, params, timeout):
    message = {"role": "user", "content": PROMPT.format(question=item["question"])}
    body = json.dumps(dict(params, messages=[message])).encode()
    request = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    try:
        with OPENER.open(request, timeout=timeout) as result:
            raw = result.read()
        if not raw.strip():
            return {"status": "empty"}
        return _score(item, _mapping(json.loads(raw)))
    except urllib.error.HTTPError as exc:
        exc.close()
        return {"status": "failed", "http_status": exc.code}
    except urllib.error.URLError as exc:
        return {"status": "failed", "error_type": type(exc.reason).__name__}
    except (OSError, HTTPException, ValueError, RecursionError) as exc:
        return {"status": "failed", "error_type": type(exc).__name__}


def protocol_settings(task):
    if "accuracy" not in task:
        raise ValueError("set task.accuracy before running stage acceptance")
    config = task["accuracy"]
    params = config.get("request", {})
    if not isinstance(params, dict) or params.keys() - REQUEST_FIELDS:
        raise ValueError("accuracy.request accepts only sampling and template settings")
    concurrency = config.get("concurrency", 8)
    timeout = config.get("timeout", 600)
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("accuracy.concurrency must be a positive integer")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("accuracy.timeout must be positive and finite")
    model = config.get("model") or task["model"]
    return {
        "dataset_sha256": DATA_SHA256, "scoring_version": 1, "prompt": PROMPT,
        "endpoint": ENDPOINT, "concurrency": concurrency, "timeout": float(timeout),
        "request": dict(params, model=model, stream=False, n=1),
    }


def evaluate(task, entry, output: Path) -> dict:
    """Write sanitized records in manifest order. Rates are fractions of all 200 rows."""
    items = _items()
    settings = protocol_settings(task)
    protocol = hashlib.sha256(json.dumps(settings, sort_keys=True, allow_nan=False).encode()).hexdigest()
    url = entry.rstrip("/") + ENDPOINT
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output / "gsm8k-protocol.json", settings)

    unavailable = Event()

    def run(item):
        if unavailable.is_set():
            return {"id": item["id"], "status": "missing", "seconds": 0.0}
        start = time.monotonic()
        result = _ask(url, item, settings["request"], settings["timeout"])
        if result.get("error_type") == "ConnectionRefusedError":
            unavailable.set()
        return dict(result, id=item["id"], seconds=time.monotonic() - start)

    started = time.monotonic()
    records = []
    with (output / "gsm8k.jsonl").open("w", encoding="utf-8") as file:
        with ThreadPoolExecutor(max_workers=settings["concurrency"]) as pool:
            for record in pool.map(run, items):
                records.append(record)
                print(json.dumps(record), file=file, flush=True)

    counts = Counter(row["status"] for row in records)
    correct_ids = [row["id"] for row in records if row["status"] == "correct"]
    valid = counts["correct"] + counts["wrong"]
    missing = TOTAL - len({row["id"] for row in records if row["status"] != "missing"})
    successful = valid + counts["format_error"] + counts["truncated"]
    summary = {
        "correct": len(correct_ids), "correct_ids": correct_ids, "total": TOTAL,
        "complete": valid + counts["format_error"] == TOTAL and missing == 0,
        "protocol": protocol, "seconds": time.monotonic() - started,
        "accuracy": len(correct_ids) / TOTAL, "valid_answers": valid,
        "valid_answer_rate": valid / TOTAL, "format_errors": counts["format_error"],
        "truncated": counts["truncated"], "truncation_rate": counts["truncated"] / TOTAL,
        "request_failures": counts["failed"], "empty": counts["empty"], "missing": missing,
        "request_success_rate": successful / TOTAL,
    }
    for key in ("completion_tokens", "reasoning_tokens"):
        values = [row[key] for row in records if row.get(key) is not None]
        summary[key] = sum(values) if values else None
        summary[key + "_reported"] = len(values)
    atomic_write_json(output / "gsm8k.json", summary)
    return summary
