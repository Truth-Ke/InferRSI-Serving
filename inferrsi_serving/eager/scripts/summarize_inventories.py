#!/usr/bin/env python3
"""Summarize a matrix run: one row per case, plus a kernel-family matrix.

Reads <out>/<case>/inventory/op_inventory.json and <out>/<case>/case.json
produced by matrix_test.py (or any directory with the same layout).

Usage:
  python summarize_inventories.py --root runs/matrix --out runs/matrix/summary
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re


def family(kernel: str) -> str:
    k = re.sub(r"^void\s+", "", kernel.strip()).split("<")[0]
    k = re.sub(r"\(.*$", "", k)
    return "mcblas" if k.startswith("mcblas__") else k


def load_case(case_dir: str):
    inv = os.path.join(case_dir, "inventory", "op_inventory.json")
    if not os.path.exists(inv):
        return None
    with open(inv) as f:
        rows = json.load(f)
    meta = {}
    cj = os.path.join(case_dir, "case.json")
    if os.path.exists(cj):
        try:
            meta = json.load(open(cj))
        except Exception:
            pass
    return rows, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(args.root, "summary")
    os.makedirs(out, exist_ok=True)

    cases = []
    for name in sorted(os.listdir(args.root)):
        d = os.path.join(args.root, name)
        if not os.path.isdir(d):
            continue
        loaded = load_case(d)
        if loaded:
            cases.append((name, *loaded))
    if not cases:
        raise SystemExit(f"no inventory found under {args.root}")

    summary = []
    family_matrix = collections.defaultdict(dict)
    for name, rows, meta in cases:
        case = meta.get("case", {})
        result = meta.get("result", {})
        phases = collections.Counter(r["phase"] for r in rows)
        calls = sum(int(r["calls"]) for r in rows)
        mapped = sum(1 for r in rows if r.get("code_leaf"))
        top = collections.Counter()
        for r in rows:
            top[(r["phase"], family(r["gpu_kernel"]))] += int(r["calls"])
        top_list = [f"{p}:{k}({c})" for (p, k), c in top.most_common(8)]
        summary.append({
            "name": name, "status": result.get("status", "?"),
            "model": case.get("model", ""), "dtype": case.get("dtype", ""),
            "quantization": case.get("quantization", ""), "tp": case.get("tp", 1),
            "phase_rows": f"prefill={phases.get('prefill', 0)};decode={phases.get('decode', 0)}",
            "inventory_rows": len(rows), "kernel_calls": calls,
            "rows_with_code": mapped,
            "code_coverage": f"{mapped / len(rows):.1%}" if rows else "0%",
            "top_families": " | ".join(top_list),
        })
        for (phase, fam), c in top.items():
            family_matrix[(phase, fam)][name] = c

    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("# Matrix summary\n\n")
        f.write("| case | status | model | dtype | quant | tp | rows | calls | coverage |\n")
        f.write("|---|---|---|---|---|---:|---:|---:|---:|\n")
        for s in summary:
            f.write(f"| {s['name']} | {s['status']} | `{os.path.basename(s['model'])}` | "
                    f"{s['dtype'] or '-'} | {s['quantization'] or '-'} | {s['tp']} | "
                    f"{s['inventory_rows']} | {s['kernel_calls']} | {s['code_coverage']} |\n")

    names = [s["name"] for s in summary]
    with open(os.path.join(out, "family_matrix.md"), "w") as f:
        f.write("# Kernel-family calls by case\n\n")
        f.write("| phase | kernel family | " + " | ".join(names) + " |\n")
        f.write("|---|---|" + "|".join("---:" for _ in names) + "|\n")
        for (phase, fam), vals in sorted(family_matrix.items(), key=lambda kv: (kv[0][0], -sum(kv[1].values()))):
            f.write(f"| {phase} | `{fam}` | " + " | ".join(str(vals.get(n, 0)) for n in names) + " |\n")

    print(f"wrote {out}/summary.csv, summary.md, family_matrix.md ({len(summary)} cases)")


if __name__ == "__main__":
    main()