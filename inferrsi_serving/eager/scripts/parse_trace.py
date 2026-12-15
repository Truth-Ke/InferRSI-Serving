#!/usr/bin/env python3
"""Build an operator -> source-site inventory from torch-profiler traces.

Two stack sources are supported, so the same script works on NVIDIA builds and
on the MACA build where `with_stack=True` does not fill `args.stack`:

  * per-op `args.stack` (classic Kineto layout), and
  * `python_function` events with `Python id` / `Python parent id`, which the
    MACA torch build emits instead; the call chain is rebuilt by time
    containment.

Input traces must come from an eager run (CUDA graphs disabled), ideally with
`profile_by_stage=true` so prefill and decode land in separate files.

Usage:
  python parse_trace.py traces/*.trace.json.gz --out-dir out
"""

from __future__ import annotations

import argparse
import bisect
import collections
import csv
import glob
import gzip
import json
import os
import re
from pathlib import Path
from typing import Any

DEFAULT_DROP = (
    r"(^<built-in|_get_tracing_state|runtime_context\.py|(^|/)torch/|"
    r"site-packages/torch/|contextlib\.py|typing\.py|enum\.py|/python3\.\d+/|"
    r"dataclasses\.py|functools\.py|inspect\.py|abc\.py|pybind11)"
)
_DYN_SUFFIX = re.compile(r"_\d+(?= <-|$)")
_LAYER_RE = re.compile(r"(?:DecoderLayer|DecoderBlock|Block|Layer)_(\d+)")


# Match actual work on the stack. Triton's autotuner.run also wraps cache hits.
_MARKERS = {
    "autotune": re.compile(r"\bdo_bench(?:_cudagraph)?\b|autotuner\.py.*:\s*(?:_bench|benchmark)\b"),
    "compile": re.compile(r"(?:triton/compiler/|torch/_inductor/).*:\s*(?:compile|compile_fx|compile_kernel)\b"),
    "init": re.compile(r":\s*(?:_lazy_init|init_process_group|initialize_model_parallel|load_weights)\b"),
}


def work_marker(chain):
    for kind, pattern in _MARKERS.items():
        for frame in chain:
            if pattern.search(frame):
                return kind, frame
    return "", ""


def work_kind(row):
    """Classify new and legacy inventory rows, without inferring from cost."""
    if row.get("work_kind"):
        return row["work_kind"]
    kind, _ = work_marker(row.get("stack", "").split(" <- "))
    if kind:
        return kind
    kernel = row.get("gpu_kernel", "")
    if re.search(r"mccl|nccl|rccl", kernel, re.I):
        return "communication"
    if re.search(r"memcpy|memset|copy_kernel", kernel, re.I):
        return "copy"
    if not (row.get("stack") or row.get("code_leaf")):
        return "unattributed"
    return "compute"


def is_steady(row):
    """Potential steady work, excluding unknown stages and explicit first-use work."""
    return (row.get("mode", "eager") == "eager" and row.get("phase") in {"prefill", "decode"}
            and work_kind(row) in {"compute", "communication", "copy"})


def load_inventory(path):
    """Standalone parser inputs are Eager by contract. Honor recorded capture mode."""
    path = Path(path)
    rows = json.loads(path.read_text())
    folder = path.parent
    capture = folder.parent.parent / "capture.json"
    if folder.parent.name == "inventory" and capture.is_file():
        mode = json.loads(capture.read_text())["mode"]
    else:
        mode = "eager"
    for row in rows:
        row.setdefault("worker", folder.name)
        if mode == "normal":
            row["mode"] = mode
        else:
            row.setdefault("mode", mode)
        row["work_kind"] = work_kind(row)
    return rows


def load_events(path: str) -> list[dict[str, Any]]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data.get("traceEvents", [])
    return data


class StackResolver:
    def __init__(self, events, drop_re: str = DEFAULT_DROP):
        self.drop = re.compile(drop_re)
        self.by_id: dict[Any, dict] = {}
        self.by_tid: dict[tuple, list] = collections.defaultdict(list)
        for e in events:
            if e.get("cat") != "python_function":
                continue
            pid = (e.get("args") or {}).get("Python id")
            if pid is not None:
                self.by_id[(e.get("pid"), pid)] = e
            self.by_tid[(e.get("pid"), e.get("tid"))].append(e)
        self.starts: dict[tuple, list] = {}
        for key, v in self.by_tid.items():
            v.sort(key=lambda x: x["ts"])
            self.starts[key] = [c["ts"] for c in v]

    def _innermost(self, e, max_scan: int = 400):
        key = (e.get("pid"), e.get("tid"))
        cands = self.by_tid.get(key)
        if not cands:
            return None
        starts = self.starts[key]
        i = bisect.bisect_right(starts, e["ts"]) - 1
        for j in range(i, max(-1, i - max_scan), -1):
            c = cands[j]
            if c["ts"] + c.get("dur", 0.0) >= e["ts"]:
                return c
        return None

    def _chain(self, pf) -> list[str]:
        out, seen = [], set()
        while pf is not None:
            pid = (pf.get("args") or {}).get("Python id")
            if pid in seen:
                break
            seen.add(pid)
            out.append(pf.get("name", ""))
            pf = self.by_id.get((pf.get("pid"), (pf.get("args") or {}).get("Python parent id")))
        return out

    def resolve(self, event) -> list[str]:
        """Return the raw Python chain for a CPU-side event, innermost first."""
        raw = self._per_op_stack(event)
        if raw:
            return raw
        pf = self._innermost(event)
        return self._chain(pf) if pf else []

    def _per_op_stack(self, event) -> list[str]:
        stack = (event.get("args") or {}).get("stack")
        if not stack:
            return []
        if isinstance(stack, str):
            stack = stack.splitlines()
        out = []
        for fr in stack:
            if isinstance(fr, dict):
                path = fr.get("file") or fr.get("filename") or ""
                line = fr.get("line") or fr.get("lineno") or ""
                func = fr.get("name") or fr.get("func") or ""
                out.append(f"{path}:{line}:{func}" if path else func)
            else:
                s = str(fr)
                m = re.match(r'File "(.*)", line (\d+), in (.*)', s)
                out.append(f"{m.group(1)}:{m.group(2)}:{m.group(3)}" if m else s)
        return out

    def frames(self, chain: list[str], limit: int = 8) -> dict:
        marker = work_marker(chain)
        keep = [f for f in chain if not self.drop.search(f)]
        model = next((f for f in keep if "/models/" in f), "")
        layer = next((f for f in keep if "/layers/" in f), "")
        joined = " <- ".join(keep)
        m = _LAYER_RE.search(joined)
        half = ""
        low = joined.lower()
        if "attention" in low or "self_attn" in low:
            half = "attn"
        elif "mlp" in low or "moe" in low:
            half = "ffn"
        return {
            "marker": marker,
            "code_leaf": keep[0] if keep else "",
            "code_model": model,
            "code_layer": layer,
            "stack": " <- ".join(keep[:limit]),
            "layer_id": int(m.group(1)) if m else -1,
            "half": half,
        }


def dims_str(e) -> str:
    dims = (e.get("args") or {}).get("Input Dims")
    if not dims:
        return ""
    parts = []
    for d in dims:
        parts.append("[" + ",".join(str(x) for x in d) + "]" if isinstance(d, list) else str(d))
    return "x".join(parts)[:240]


def norm_stack(stack: str) -> str:
    return _DYN_SUFFIX.sub("_#", stack)


def phase_of(path: str, phase_map: dict[str, str], events=()) -> str:
    name = os.path.basename(path).upper()
    for key, value in phase_map.items():
        if key.upper() in name:
            return value
    if "EXTEND" in name or "PREFILL" in name:
        return "prefill"
    if "DECODE" in name:
        return "decode"
    # An explicit stop on a PD worker can flush a trace without a stage suffix.
    stages = set()
    for event in events:
        if event.get("cat") != "python_function":
            continue
        frame = event.get("name", "")
        if frame.endswith((": forward_extend", ": forward_prefill")):
            stages.add("prefill")
        elif frame.endswith(": forward_decode"):
            stages.add("decode")
    return stages.pop() if len(stages) == 1 else "unknown"


def rank_of(path: str, tag: str = "TP") -> int:
    """Extract -<tag>-<n> from a trace filename; -1 when absent."""
    m = re.search(rf"-{re.escape(tag)}-(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


def build_links(events):
    by_ext = collections.defaultdict(list)
    rt_by_corr = {}
    for e in events:
        cat = e.get("cat")
        if cat == "cpu_op":
            ext = (e.get("args") or {}).get("External id")
            if ext is not None:
                by_ext[ext].append(e)
        elif cat == "cuda_runtime":
            corr = (e.get("args") or {}).get("correlation")
            if corr is not None:
                rt_by_corr[corr] = e if corr not in rt_by_corr else None
    return by_ext, rt_by_corr


def pick_cpu(k, by_ext, rt_by_corr, lanes):
    corr = (k.get("args") or {}).get("correlation")
    rt = rt_by_corr.get(corr) if corr is not None else None
    direct = (k.get("args") or {}).get("External id")
    if direct is not None:
        pool = by_ext.get(direct, [])
        if len(pool) == 1:
            return pool[0], "direct", rt
    if rt is None:
        return None, "ambiguous" if corr in rt_by_corr else "none", None
    anchor_ts = rt["ts"]
    lane = (rt.get("pid"), rt.get("tid"))
    ext = (rt.get("args") or {}).get("External id")
    pool = [c for c in by_ext.get(ext, []) if (c.get("pid"), c.get("tid")) == lane]
    if pool:
        inside = [c for c in pool if c["ts"] <= anchor_ts <= c["ts"] + c.get("dur", 0.0)]
        if len(inside) == 1:
            return inside[0], "extid", rt
        if len(pool) == 1:
            return pool[0], "extid-nearest", rt
        return None, "ambiguous", rt
    cands, starts, max_ends = lanes.get(lane, ([], [], []))
    i = bisect.bisect_right(starts, anchor_ts) - 1
    best = None
    while i >= 0 and max_ends[i] >= anchor_ts:
        c = cands[i]
        if c["ts"] + c.get("dur", 0.0) >= anchor_ts:
            best = c
            break
        i -= 1
    return (best, "contain", rt) if best is not None else (None, "none", rt)


def activity_stats(events):
    """Per trace, separate accumulated work from the union of device intervals."""
    categories = collections.Counter()
    intervals = collections.defaultdict(list)
    for event in events:
        category = event.get("cat")
        if category not in {"kernel", "gpu_memcpy", "gpu_memset"}:
            continue
        name = event.get("name", "")
        if category == "kernel" and re.search(r"(mccl|nccl|rccl)", name, re.I):
            category = "collective_kernel"
        categories[category] += 1
        start = event["ts"]
        device = (event.get("args") or {}).get("device", event.get("pid"))
        intervals[device].append((start, start + event.get("dur", 0)))
    devices = {}
    for device, spans in intervals.items():
        spans.sort()
        end = spans[0][0]
        busy = 0
        for left, right in spans:
            busy += max(0, right - max(left, end))
            end = max(end, right)
        devices[str(device)] = {"busy_us": round(busy, 3),
                                "sum_us": round(sum(b - a for a, b in spans), 3)}
    return {"activities": categories, "devices": devices}


def analyze(path: str, args, resolver_cls=StackResolver):
    events = load_events(path)
    phase = phase_of(path, args.phase_map, events)
    resolver = resolver_cls(events, args.drop_regex)
    cpu_events = sorted((e for e in events if e.get("cat") == "cpu_op"), key=lambda e: e["ts"])
    by_ext, rt_by_corr = build_links(events)

    lanes = collections.defaultdict(lambda: ([], [], []))
    meta = {}
    for c in cpu_events:
        lane, starts, max_ends = lanes[c.get("pid"), c.get("tid")]
        lane.append(c)
        starts.append(c["ts"])
        # A runtime launch between CPU ops need not scan every earlier event.
        end = c["ts"] + c.get("dur", 0)
        max_ends.append(max(end, max_ends[-1]) if max_ends else end)
        meta[id(c)] = resolver.frames(resolver.resolve(c))

    agg = collections.defaultdict(
        lambda: {"calls": 0, "cpu_us": 0.0, "gpu_us": 0.0, "stack": "",
                 "links": collections.Counter(), "layer_id": -1, "half": ""}
    )
    how = collections.Counter()
    counted_cpu = set()
    stats = activity_stats(events)
    source = collections.Counter()
    for k in (e for e in events if e.get("cat") == "kernel"):
        c, link, anchor = pick_cpu(k, by_ext, rt_by_corr, lanes)
        how[link] += 1
        if c is None:
            m = resolver.frames(resolver.resolve(anchor if anchor is not None else k))
            lid = m["layer_id"] if args.per_layer else -1
            key = ("<unmatched>", k.get("name", ""), "", m["code_leaf"], m["code_model"], m["code_layer"], norm_stack(m["stack"]), lid)
        else:
            m = meta[id(c)]
            lid = m["layer_id"] if args.per_layer else -1
            key = (c.get("name", ""), k.get("name", ""), dims_str(c), m["code_leaf"], m["code_model"], m["code_layer"], norm_stack(m["stack"]), lid)
        source[("cpu" if c else "no_cpu") + ("_with_site" if m["code_leaf"] else "_without_site")] += 1
        dtype = (c.get("args") or {}).get("Input type") if c else None
        marker = m["marker"]
        if c is not None and anchor is not None and not marker[0]:
            # A single outer CPU op may launch both benchmarks and the final kernel.
            marker = work_marker(resolver.resolve(anchor))
        key += (json.dumps(dtype) if dtype else "", marker)
        if c is not None and id(c) not in counted_cpu:
            counted_cpu.add(id(c))
            agg[key]["cpu_us"] += c.get("dur", 0.0)
        agg[key]["calls"] += 1
        agg[key]["gpu_us"] += k.get("dur", 0.0)
        agg[key]["links"][link] += 1
        if not agg[key]["stack"]:
            agg[key]["stack"] = m["stack"]
            agg[key]["layer_id"] = m.get("layer_id", -1)
            agg[key]["half"] = m.get("half", "")
    stats["kernel_sites"] = source
    return phase, agg, len(cpu_events), sum(how.values()), how, stats


_LAYER_RE = re.compile(r"(?:DecoderLayer|DecoderBlock|Block|Layer)_(\d+)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+", help="trace files or globs")
    ap.add_argument("--mode", choices=("eager", "normal"), default="eager")
    ap.add_argument("--worker")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--drop-regex", default=DEFAULT_DROP, help="frames to drop (regex)")
    ap.add_argument("--phase-map", default="{}", help='JSON, e.g. {"EXTEND":"prefill","DECODE":"decode"}')
    ap.add_argument("--rank", type=int, default=None,
                    help="keep only traces carrying -<rank-tag>-<rank>; default: all files")
    ap.add_argument("--rank-tag", default="TP", help="rank tag to filter on (TP/DP/EP/PP), default TP")
    ap.add_argument("--per-layer", action="store_true",
                    help="keep one row per layer (layer_id from nn.Module ..._<n> frames)")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()
    args.phase_map = json.loads(args.phase_map)
    paths = sorted({p for pat in args.traces for p in glob.glob(pat)})
    if not paths:
        raise SystemExit("no trace files matched")
    if args.rank is not None:
        tagged = [p for p in paths if rank_of(p, args.rank_tag) >= 0]
        if tagged:
            paths = [p for p in tagged if rank_of(p, args.rank_tag) == args.rank]
            if not paths:
                raise SystemExit(f"no trace with -{args.rank_tag}-{args.rank}")
        # untagged filenames (manual captures) are kept as-is
    os.makedirs(args.out_dir, exist_ok=True)

    rows = []
    link_stats = {}
    activities = {}
    for path in paths:
        phase, agg, n_cpu, n_kern, how, stats = analyze(path, args)
        activities[os.path.basename(path)] = stats
        link_stats[os.path.basename(path)] = dict(how)
        print(f"[{os.path.basename(path)}] phase={phase} cpu_ops={n_cpu} kernels={n_kern} link={dict(how)} groups={len(agg)}")
        for (cpu_op, kernel, dims, leaf, model, layer, _key, _lid, dtype, (kind, frame)), v in agg.items():
            rows.append({
                "mode": args.mode, "worker": args.worker or os.path.basename(os.path.abspath(args.out_dir)),
                "work_kind": kind, "work_frame": frame,
                "dtype": dtype, "link_counts": dict(v["links"]),
                "phase": phase, "rank": rank_of(path, args.rank_tag),
                "layer_id": v["layer_id"], "half": v["half"],
                "link": v["links"].most_common(1)[0][0] if v["links"] else "",
                "cpu_op": cpu_op, "gpu_kernel": kernel, "input_dims": dims,
                "calls": v["calls"], "cpu_us": round(v["cpu_us"], 2), "gpu_us": round(v["gpu_us"], 2),
                "gpu_us_avg": round(v["gpu_us"] / v["calls"], 3) if v["calls"] else 0.0,
                "code_leaf": leaf, "code_model": model, "code_layer": layer, "stack": v["stack"],
            })
            rows[-1]["work_kind"] = work_kind(rows[-1])
    with open(os.path.join(args.out_dir, "link_stats.json"), "w") as f:
        json.dump(link_stats, f, indent=1)
    with open(os.path.join(args.out_dir, "activity_stats.json"), "w") as f:
        json.dump(activities, f, indent=1)
    fields = ["phase", "rank", "layer_id", "half", "link", "cpu_op", "gpu_kernel",
              "input_dims", "calls", "cpu_us", "gpu_us", "gpu_us_avg",
              "code_leaf", "code_model", "code_layer", "stack", "id", "dtype", "link_counts",
              "work_kind", "work_frame", "worker", "mode"]
    if not rows:
        print(f"warning: no kernels in {paths}; writing empty inventory")
        with open(os.path.join(args.out_dir, "op_inventory.csv"), "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()
        with open(os.path.join(args.out_dir, "op_inventory.json"), "w") as f:
            json.dump([], f)
        return
    rows.sort(key=lambda r: (r["phase"], r["rank"], -r["gpu_us"], -r["calls"]))
    for index, row in enumerate(rows, 1):
        row["id"] = index
    with open(os.path.join(args.out_dir, "op_inventory.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out_dir, "op_inventory.json"), "w") as f:
        json.dump(rows, f, indent=1)
    print(f"wrote {len(rows)} rows to {args.out_dir}/op_inventory.{{csv,json}}")
    for phase in sorted({r["phase"] for r in rows}):
        print(f"\n=== {phase}: steady GPU time ===")
        steady = (x for x in rows if x["phase"] == phase and is_steady(x))
        for r in sorted(steady, key=lambda x: -x["gpu_us"])[:args.top]:
            print(f"{r['gpu_us']:>10.1f}us {r['calls']:>5}x {r['cpu_op']:<30} -> {r['gpu_kernel'][:58]:<58} | {r['code_leaf'][:70]}")


if __name__ == "__main__":
    main()