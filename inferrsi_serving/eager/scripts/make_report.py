#!/usr/bin/env python3
"""Render an experiment report from inventory / diff / env-gate artifacts.

Summarize observed links, device activity and available capture evidence.

Example:
  python make_report.py --inventory out/op_inventory.json \
      --diff diff_force_torch/diff.json \
      --env-report env_gates/env_gates.json \
      --title "Qwen3-8B eager op inventory (C550)" --out REPORT.md
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import shlex
import time
from pathlib import Path


def family(kernel: str) -> str:
    k = re.sub(r"^void\s+", "", kernel.strip()).split("<")[0]
    k = re.sub(r"\(.*$", "", k)
    return "mcblas" if k.startswith("mcblas__") else k


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x).replace("|", "\\|") for x in r) + " |")
    return "\n".join(out)


def check_attribution(rows, groups, *, review=False):
    """Reconcile independent investigations against one worker inventory."""
    counts = collections.Counter()
    unresolved = []
    for group in groups:
        ids = group["ids"]
        counts.update(ids)
        if review:
            if not group.get("review", "").strip():
                raise ValueError(f"missing review findings for {ids}")
        elif group.get("unresolved"):
            unresolved.extend(ids)
        elif not (group.get("source") and group.get("evidence")):
            raise ValueError(f"missing source evidence or unresolved reason for {ids}")
    expected = {row["id"] for row in rows}
    duplicates = [key for key, count in counts.items() if count > 1]
    if expected != counts.keys() or duplicates:
        raise ValueError(f"missing={sorted(expected - counts.keys())}, "
                         f"unknown={sorted(counts.keys() - expected)}, duplicates={duplicates}")
    return sorted(unresolved)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--attribution", nargs="+", help="JSON group files for this worker")
    ap.add_argument("--peer-review", help="full independent or reconciled mutual review JSON")
    ap.add_argument("--lead-review", help="full lead review JSON after merging peer findings")
    ap.add_argument("--diff", default=None)
    ap.add_argument("--env-report", action="append", default=[])
    ap.add_argument("--title", default="Eager operator inventory")
    ap.add_argument("--out", default="REPORT.md")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    if args.peer_review or args.lead_review:
        if not (args.attribution and args.peer_review and args.lead_review):
            ap.error("review coverage needs --attribution, --peer-review and --lead-review")
    rows = json.load(open(args.inventory))
    md = [f"# {args.title}", "", f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]

    if args.attribution:
        groups = []
        for path in args.attribution:
            with open(path) as stream:
                groups.extend(json.load(stream))
        unresolved = check_attribution(rows, groups)
        summary = f"Inventory IDs accounted for: {len(rows)}. Unresolved ({len(unresolved)}): {unresolved}"
        print(summary)
        md += [summary, ""]
    if args.peer_review:
        for label, path in [("Peer", args.peer_review), ("Lead", args.lead_review)]:
            with open(path) as stream:
                check_attribution(rows, json.load(stream), review=True)
            line = f"{label} review ID coverage: {len(rows)}/{len(rows)} ({path})"
            print(line)
            md += [line, ""]
    phases = collections.Counter(r["phase"] for r in rows)
    md += ["## 1. Capture summary", "",
           table(["phase", "inventory rows", "kernel calls"],
                 [[p, phases[p], sum(int(r["calls"]) for r in rows if r["phase"] == p)] for p in phases]),
           ""]
    folder = Path(args.inventory).parent
    links = collections.Counter()
    for row in rows:
        links.update(row.get("link_counts", {}))
    if links:
        md += [table(["CPU link", "kernel calls"], sorted(links.items())), ""]
    stats = folder / "activity_stats.json"
    if stats.is_file():
        activity = json.loads(stats.read_text())
        md += [table(["trace", "kernels", "copies", "memsets", "GPU busy us", "GPU summed us"],
                     [[name, sum(info["kernel_sites"].values()), info["activities"].get("gpu_memcpy", 0),
                       info["activities"].get("gpu_memset", 0),
                       {gpu: spans["busy_us"] for gpu, spans in info["devices"].items()},
                       {gpu: spans["sum_us"] for gpu, spans in info["devices"].items()}]
                      for name, info in activity.items()]), ""]
    families = collections.Counter()
    for r in rows:
        families[(r["phase"], family(r["gpu_kernel"]))] += int(r["calls"])
    md += ["Top kernel families by call count:", "",
           table(["phase", "kernel family", "calls"],
                 [[p, k, c] for (p, k), c in families.most_common(args.top)]), ""]

    md += ["## 2. Operators by phase", ""]
    for phase in phases:
        sel = [r for r in rows if r["phase"] == phase]
        sel.sort(key=lambda r: -float(r["gpu_us"]))
        md += [f"### {phase}", "",
               table(["GPU us", "calls", "cpu op", "kernel", "input dims", "code leaf", "code model"],
                     [[r["gpu_us"], r["calls"], f"`{r['cpu_op']}`", f"`{r['gpu_kernel'][:90]}`",
                       f"`{r['input_dims'][:70]}`", f"`{r['code_leaf']}`", f"`{r['code_model']}`"]
                      for r in sel[:args.top]]), ""]

    sites = collections.defaultdict(list)
    for r in rows:
        if r.get("code_leaf"):
            sites[(r["code_leaf"], r.get("code_model", ""), r.get("code_layer", ""))].append(
                (r["phase"], r["cpu_op"], r["gpu_kernel"].split("<")[0][:70]))
    md += ["## 3. Verified code-site index", "",
           table(["code leaf", "model frame", "layer frame", "ops"],
                 [[f"`{k[0]}`", f"`{k[1]}`", f"`{k[2]}`",
                   f"{len(v)} rows; e.g. `{v[0][1]}` / `{v[0][2]}`"] for k, v in sorted(sites.items())]),
           ""]

    if args.diff:
        diff = json.load(open(args.diff))
        md += ["## 4. A/B diff", ""]
        for kind in ("removed", "added", "changed"):
            sel = [d for d in diff if d["kind"] == kind]
            if not sel:
                continue
            md += [f"### {kind} ({len(sel)})", "",
                   table(["phase", "cpu op", "kernel", "baseline", "variant", "delta"],
                         [[d["phase"], f"`{d['cpu_op']}`", f"`{d['kernel'][:90]}`",
                           d["baseline_calls"], d["variant_calls"], f"{d['calls_delta']:+d}"]
                          for d in sel[:args.top]]), ""]

    if args.env_report:
        md += ["## 5. Environment-variable reads", ""]
        for path in args.env_report:
            data = json.load(open(path))
            for var, info in data.items():
                md += [f"### `{var}`", ""]
                if info.get("default"):
                    d = info["default"]
                    md += [f"Declared default: `{d['kind']}({d['value']})` (line {d['line']}).", ""]
                md += [table(["file:line", "kind", "code"],
                             [[f"`{h['file']}:{h['line']}`", h["kind"], f"`{h['code'][:120]}`"]
                              for h in info["hits"][:40]]), ""]

    md += ["## 6. Capture scope and limitations", ""]
    root = folder.parent.parent
    if folder.parent.name == "inventory" and (root / "capture.json").is_file():
        capture = json.loads((root / "capture.json").read_text())
        md += [f"Model `{capture.get('model')}`, mode `{capture.get('mode')}`, worker `{folder.name}`.",
               f"Capture command `{shlex.join(capture.get('command', []))}`", ""]
        if (root / "deployment.json").is_file():
            deployment = json.loads((root / "deployment.json").read_text())
            md += [f"SGLang source `{deployment.get('sglang_origin')}`", ""]
            for service in deployment["services"]:
                if service["name"] == folder.name:
                    md += [f"Worker command `{shlex.join(service['argv'])}`", ""]
    else:
        md += ["Standalone inventory. Capture settings and software versions require separate evidence.", ""]
    md += ["Consult the run's discovery record for software builds. A call site can be inferred without a CPU link. "
           "Device activity can overlap. This inventory alone cannot verify graph replay, output parity or serving latency.", ""]
    with open(args.out, "w") as f:
        f.write("\n".join(md))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()