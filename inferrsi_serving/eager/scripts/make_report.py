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

if __package__:
    from .parse_trace import is_steady, load_inventory, norm_stack, work_kind
    from .scan_env_gates import binding, eligible
else:
    from parse_trace import is_steady, load_inventory, norm_stack, work_kind
    from scan_env_gates import binding, eligible


def family(kernel: str) -> str:
    k = re.sub(r"^void\s+", "", kernel.strip()).split("<")[0]
    k = re.sub(r"\(.*$", "", k)
    return "mcblas" if k.startswith("mcblas__") else k


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x).replace("|", "\\|") for x in r) + " |")
    return "\n".join(out)


def by_id(groups):
    return {i: group for group in groups for i in group["ids"]}


def check_attribution(rows, groups, *, review=False, previous=None):
    """Reconcile independent investigations against one worker inventory."""
    counts = collections.Counter()
    unresolved = []
    for group in groups:
        ids = group["ids"]
        if not ids:
            raise ValueError("empty ID group")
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
    inventory = {row["id"]: row for row in rows}
    parents = by_id(previous) if previous is not None else None
    for group in groups:
        ids = group["ids"]
        if parents and any(parents[i] is not parents[ids[0]] for i in ids):
            raise ValueError(f"review crosses evidence groups at ID {ids[0]}, split the finding")
        sites = set()
        for i in ids:
            row = inventory[i]
            for key in ("worker", "phase"):
                if key in group and group[key] != row.get(key):
                    raise ValueError(f"{key} mismatch for ID {i}")
            sites.add((row.get("worker"), row.get("phase"), work_kind(row),
                       norm_stack(row.get("stack", "")), row.get("code_leaf"),
                       row.get("code_layer"), row.get("code_model")))
        if len(sites) > 1:
            raise ValueError(f"mixed worker, phase, work or caller in IDs {ids[:8]}, split the group")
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

    if args.lead_review and not args.peer_review:
        ap.error("lead review needs the complete peer review")
    if args.peer_review and not args.attribution:
        ap.error("peer review needs the complete attribution")
    rows = load_inventory(args.inventory)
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
        previous = groups
        reviews = []
        for label, path in [("Peer", args.peer_review), ("Lead", args.lead_review)]:
            if not path:
                break
            findings = json.loads(Path(path).read_text())
            check_attribution(rows, findings, review=True, previous=previous)
            previous = findings
            reviews.append(by_id(findings))
            line = f"{label} review ID coverage: {len(rows)}/{len(rows)} in {len(findings)} groups ({path})"
            print(line)
            md += [line, ""]
        original = by_id(groups)
        peer = reviews[0]
        lead = reviews[1] if args.lead_review else None
        merged = []
        for finding in findings:
            i = finding["ids"][0]
            source = original[i]
            merged.append([finding["ids"], source.get("source", ""),
                           source.get("unresolved") or source["evidence"], peer[i]["review"],
                           peer[i].get("env", []), lead[i]["review"] if lead else "pending",
                           lead[i].get("env", []) if lead else "pending"])
        md += [table(["IDs", "Source", "Evidence or gap", "Peer", "Reviewed env", "Lead", "Approved env"], merged), ""]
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
    steady = [r for r in rows if is_steady(r)]
    md += [f"Potential steady rows {len(steady)}/{len(rows)}. Explicit first-use work and unknowns "
           "remain in the full inventory. Only Eager stacks support environment research.", ""]
    families = collections.Counter()
    for r in steady:
        families[(r["phase"], family(r["gpu_kernel"]))] += int(r["calls"])
    md += ["Top steady kernel families by call count:", "",
           table(["phase", "kernel family", "calls"],
                 [[p, k, c] for (p, k), c in families.most_common(args.top)]), ""]

    md += ["## 2. Potential steady operators by phase", ""]
    for phase in phases:
        sel = [r for r in steady if r["phase"] == phase]
        sel.sort(key=lambda r: -float(r["gpu_us"]))
        md += [f"### {phase}", "",
               table(["ID", "rank", "GPU us", "calls", "cpu op", "kernel", "input dims", "code leaf", "code model"],
                     [[r["id"], r["rank"], r["gpu_us"], r["calls"], f"`{r['cpu_op']}`", f"`{r['gpu_kernel'][:90]}`",
                       f"`{r['input_dims'][:70]}`", f"`{r['code_leaf']}`", f"`{r['code_model']}`"]
                      for r in sel[:args.top]]), ""]

    md += ["### Full inventory", "",
           table(["worker", "phase", "rank", "ID", "work", "calls", "GPU us", "kernel", "dims", "stack", "marker"],
                 [[r["worker"], r["phase"], r["rank"], r["id"], r["work_kind"], r["calls"], r["gpu_us"],
                   r["gpu_kernel"], r["input_dims"], r["stack"], r.get("work_frame", "")] for r in rows]), ""]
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
        md += ["## 5. Named references to verify", ""]
        evidence = {r["id"]: binding(r) for r in rows if eligible(r)}
        for path in args.env_report:
            data = json.load(open(path))
            for var, info in data.items():
                refs = info.get("evidence")
                if not refs or any(evidence.get(ref["id"]) != ref for ref in refs):
                    ap.error(f"{var} lacks matching steady Eager evidence")
                md += [f"### `{var}`", "", f"Eager evidence `{refs}`", ""]
                if info.get("default"):
                    d = info["default"]
                    md += [f"Declared default: `{d['kind']}({d['value']})` (line {d['line']}).", ""]
                md += [table(["file:line", "kind", "code"],
                             [[f"`{h['file']}:{h['line']}`", h["kind"], f"`{h['code'][:120]}`"]
                              for h in info["hits"][:40]]), ""]

    md += ["## 6. Capture scope and limitations", ""]
    root = folder.parent.parent
    meta_path = root / "traces" / "inventory.capture_meta.json"
    if folder.parent.name == "inventory" and meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        md += [f"Warmup covers capture token lengths: {meta.get('warmup_shape_match', 'unknown')}. "
               f"Cached tokens: {meta.get('cached_tokens', 'unknown')}.", ""]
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