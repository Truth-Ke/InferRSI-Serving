#!/usr/bin/env python3
"""Find every place an environment variable is actually read, and the default.

This is the "do not trust the comment" step: an env var whose comment says
"PD only" may be read on a path a single instance also executes.  The script
reports file:line, the surrounding predicate, and the declared default, so the
reader can decide from code rather than prose.

Examples:
  python scan_env_gates.py --env-var MX_ENABLE_FUSE_MHC_PRE \
      --source-root /path/to/site-packages/sglang \
      --defaults-file /path/to/site-packages/sglang/srt/environ.py
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re

SKIP_DIRS = {".git", "__pycache__", "build", "dist", ".mypy_cache", ".pytest_cache"}


def patterns_for(var: str):
    v = re.escape(var)
    return [
        re.compile(rf"""["']{v}["']"""),
        re.compile(rf"\benvs\.{v}\b"),
        re.compile(rf"get_(?:bool|int|str|float)_env_var\(\s*[\"']{v}[\"']"),
        re.compile(rf"os\.getenv\(\s*[\"']{v}[\"']"),
        re.compile(rf"os\.environ(?:\.get)?[\(\[]\s*[\"']{v}[\"']"),
    ]


def symbol_pattern(symbol: str):
    return re.compile(rf"\b{re.escape(symbol)}\s*\(")


def scan(root: str, matchers, context: int):
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dirpath, fn)
            try:
                with open(path, errors="replace") as f:
                    lines = f.read().splitlines()
            except OSError:
                continue
            for i, line in enumerate(lines):
                if line.lstrip().startswith("#"):
                    continue
                if not any(p.search(line) for p in matchers):
                    continue
                hits.append({
                    "file": os.path.relpath(path, root),
                    "abs_file": path,
                    "line": i + 1,
                    "kind": classify(lines, i),
                    "code": line.strip(),
                    "context": "\n".join(lines[max(0, i - context): i + context + 1]),
                })
    return hits


def declared_default(defaults_file: str, var: str):
    if not defaults_file or not os.path.exists(defaults_file):
        return None
    pat = re.compile(rf"^\s*{re.escape(var)}\s*=\s*(Env\w+)\((.*?)\)\s*(?:#.*)?$")
    with open(defaults_file, errors="replace") as f:
        for i, line in enumerate(f, 1):
            m = pat.match(line)
            if m:
                return {"line": i, "kind": m.group(1), "value": m.group(2).strip()}
    return None


def classify(lines: list[str], idx: int) -> str:
    line = lines[idx]
    if re.search(r"^\s*[\w.]+\s*=\s*Env\w+\(", line):
        return "declaration"
    if re.search(r"\b(if|elif|while|and|or|not|return)\b", line):
        return "gate"
    prev = lines[idx - 1] if idx > 0 else ""
    if re.search(r"(if|elif|while|and|or)\s*\(?\s*$", prev.strip()):
        return "gate"
    return "read"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-var", action="append", default=[])
    ap.add_argument("--symbol", action="append", default=[],
                    help="also locate call sites of a function, e.g. the accessor a gate uses")
    ap.add_argument("--source-root", action="append", required=True)
    ap.add_argument("--defaults-file", default=None)
    ap.add_argument("--context", type=int, default=2)
    ap.add_argument("--out", default="env_gates")
    args = ap.parse_args()
    if not args.env_var and not args.symbol:
        raise SystemExit("pass at least one --env-var or --symbol")

    # The installed source tree may be on shared storage. Read each file once.
    queries = {var: patterns_for(var) for var in args.env_var}
    queries.update({f"symbol:{sym}": [symbol_pattern(sym)] for sym in args.symbol})
    results = {key: {"default": declared_default(args.defaults_file, key) if key in args.env_var else None,
                     "hits": []}
               for key in queries}
    matchers = [pattern for patterns in queries.values() for pattern in patterns]
    for root in args.source_root:
        for hit in scan(root, matchers, args.context):
            for key, patterns in queries.items():
                if any(p.search(hit["code"]) for p in patterns):
                    results[key]["hits"].append(hit)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "env_gates.json"), "w") as f:
        json.dump(results, f, indent=1)

    md = ["# Environment-variable gate scan", ""]
    for var, data in results.items():
        md.append(f"## `{var}`")
        md.append("")
        if data["default"]:
            d = data["default"]
            md.append(f"Declared default: `{d['kind']}({d['value']})` at line {d['line']}.")
        else:
            md.append("Declared default: not found in the supplied defaults file.")
        md.append("")
        md.append("| file:line | kind | code |")
        md.append("|---|---|---|")
        for h in data["hits"]:
            md.append(f"| `{h['file']}:{h['line']}` | {h['kind']} | `{h['code'][:140]}` |")
        md.append("")
    with open(os.path.join(args.out, "env_gates.md"), "w") as f:
        f.write("\n".join(md))

    for var, data in results.items():
        print(f"=== {var}: {len(data['hits'])} hits, default={data['default']}")
        for h in data["hits"][:40]:
            print(f"  {h['kind']:<11} {h['file']}:{h['line']}: {h['code'][:120]}")
    print(f"wrote {args.out}/env_gates.{{json,md}}")


if __name__ == "__main__":
    main()