#!/usr/bin/env python3
"""Diff two op inventories (A/B of one env var, flag, or commit).

Compares at kernel-family level by default, because template instantiations and
per-shape specializations produce many distinct names for the same operator.
Use --level row for an exact-name diff.

Example:
  python diff_inventory.py --baseline out_base/op_inventory.csv \
      --variant out_variant/op_inventory.csv --out diff_force_torch
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re


def load(path: str) -> list[dict]:
    if path.endswith(".json"):
        with open(path) as f:
            return json.load(f)
    with open(path) as f:
        return list(csv.DictReader(f))


def family(kernel: str) -> str:
    k = kernel.strip()
    k = re.sub(r"^void\s+", "", k)
    k = k.split("<")[0]
    k = re.sub(r"\(.*$", "", k)
    if k.startswith("mcblas__"):
        return "mcblas"
    return k


def key_of(row: dict, level: str):
    if level == "row":
        return (row["phase"], row["cpu_op"], row["gpu_kernel"], row.get("input_dims", ""))
    if level == "code":
        return (row["phase"], row["cpu_op"], family(row["gpu_kernel"]), row.get("code_leaf", ""))
    return (row["phase"], row["cpu_op"], family(row["gpu_kernel"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", default="diff")
    ap.add_argument("--level", choices=["family", "code", "row"], default="family",
                    help="family: merge templates; code: also split by code_leaf; row: exact name+dims")
    ap.add_argument("--ignore-unmatched", action="store_true")
    ap.add_argument("--min-delta", type=int, default=0, help="only report abs(call delta) >= this")
    args = ap.parse_args()

    agg = {}
    for tag, path in (("baseline", args.baseline), ("variant", args.variant)):
        acc = collections.defaultdict(lambda: {"calls": 0, "gpu_us": 0.0})
        for r in load(path):
            if args.ignore_unmatched and r["cpu_op"] == "<unmatched>":
                continue
            k = key_of(r, args.level)
            acc[k]["calls"] += int(r["calls"])
            acc[k]["gpu_us"] += float(r["gpu_us"])
        agg[tag] = acc

    rows = []
    for k in sorted(set(agg["baseline"]) | set(agg["variant"])):
        b = agg["baseline"].get(k, {"calls": 0, "gpu_us": 0.0})
        v = agg["variant"].get(k, {"calls": 0, "gpu_us": 0.0})
        dc = v["calls"] - b["calls"]
        if abs(dc) < args.min_delta:
            continue
        if dc == 0:
            kind = "same"
        elif b["calls"] == 0:
            kind = "added"
        elif v["calls"] == 0:
            kind = "removed"
        else:
            kind = "changed"
        rows.append({
            "kind": kind, "phase": k[0], "cpu_op": k[1],
            "kernel": k[2],
            "dims": k[3] if args.level == "row" and len(k) > 3 else "",
            "code": k[3] if args.level == "code" and len(k) > 3 else "",
            "baseline_calls": b["calls"], "variant_calls": v["calls"], "calls_delta": dc,
            "baseline_gpu_us": round(b["gpu_us"], 2), "variant_gpu_us": round(v["gpu_us"], 2),
        })

    order = {"added": 0, "removed": 1, "changed": 2, "same": 3}
    rows.sort(key=lambda r: (r["phase"], order[r["kind"]], -abs(r["calls_delta"])))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "diff.json"), "w") as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(args.out, "diff.md"), "w") as f:
        f.write(f"# Op diff ({args.level})\n\n")
        f.write(f"- baseline: `{args.baseline}`\n- variant: `{args.variant}`\n\n")
        if args.level == "code":
            f.write("| phase | kind | cpu_op | kernel family | code leaf | baseline | variant | delta |\n")
            f.write("|---|---|---|---|---|---:|---:|---:|\n")
            for r in rows:
                f.write(f"| {r['phase']} | {r['kind']} | `{r['cpu_op']}` | `{r['kernel']}` | "
                        f"`{r['code']}` | {r['baseline_calls']} | {r['variant_calls']} | {r['calls_delta']:+d} |\n")
        else:
            f.write("| phase | kind | cpu_op | kernel family | baseline | variant | delta |\n")
            f.write("|---|---|---|---|---:|---:|---:|\n")
            for r in rows:
                f.write(f"| {r['phase']} | {r['kind']} | `{r['cpu_op']}` | `{r['kernel']}` | "
                        f"{r['baseline_calls']} | {r['variant_calls']} | {r['calls_delta']:+d} |\n")
    print(f"wrote {args.out}/diff.json and {args.out}/diff.md ({len(rows)} rows)")
    for kind in ("removed", "added", "changed"):
        sel = [r for r in rows if r["kind"] == kind]
        print(f"\n=== {kind}: {len(sel)} ===")
        for r in sel[:25]:
            print(f"{r['phase']:<8} {r['calls_delta']:+6d}  {r['cpu_op']:<32} -> {r['kernel'][:70]}")


if __name__ == "__main__":
    main()