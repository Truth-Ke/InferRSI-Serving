#!/usr/bin/env python3
"""Find possible readers in observed Eager functions. Verify named gates separately.

  python scan_env_gates.py --inventory inventory/worker-0/op_inventory.json --source-root sglang
  python scan_env_gates.py --inventory inventory/worker-0/op_inventory.json --source-root sglang \
      --ids 210 337 --env-var MX_FAST --defaults-file sglang/srt/environ.py

Named lookups include alternative implementations. A text hit does not establish reachability.
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import os
import re
from pathlib import Path

if __package__:
    from .parse_trace import is_steady, load_inventory
else:
    from parse_trace import is_steady, load_inventory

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
    # Follow a cached value or decorator through references, not only calls.
    return re.compile(rf"\b{re.escape(symbol)}\b")


def binding(row):
    return {key: row.get(key) for key in ("worker", "phase", "rank", "id")}


def eligible(row):
    return (is_steady(row)
            and any(row.get(k) for k in ("stack", "code_leaf", "code_layer", "code_model")))


def discover_readers(inventories, roots):
    """Only bind reads inside a function represented by the observed frame."""
    files = collections.defaultdict(list)
    missing = set()
    for inventory in inventories:
        for row in load_inventory(inventory):
            if not eligible(row):
                continue
            frames = set(row.get("stack", "").split(" <- "))
            frames.update(row.get(key, "") for key in ("code_leaf", "code_layer", "code_model"))
            for frame in sorted(frames):
                match = re.match(r"(.+?\.py)(?:\((\d+)\)|:(\d+)):\s*(.*)", frame)
                if not match:
                    continue
                rel = Path(match[1])
                for root in roots:
                    base = Path(root).resolve()
                    path = (base / (Path(*rel.parts[1:]) if rel.parts[0] == base.name else rel)).resolve()
                    if path.is_relative_to(base) and path.is_file():
                        files[path].append((int(match[2] or match[3]), match[4], binding(row)))
                        break
                else:
                    missing.add(match[1])
    readers = collections.defaultdict(list)
    for path, sites in sorted(files.items()):
        try:
            tree = ast.parse(path.read_text(errors="replace"))
        except SyntaxError:
            missing.add(str(path))
            continue
        functions = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        scopes = collections.defaultdict(list)
        for line, name, evidence in sites:
            for fn in functions:
                if fn.lineno <= line <= fn.end_lineno and fn.name == name:
                    if evidence not in scopes[fn]:
                        scopes[fn].append(evidence)
        for node in ast.walk(tree):
            name = None
            if isinstance(node, ast.Attribute) and ast.unparse(node.value) == "envs":
                name = node.attr
            elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                if re.fullmatch(r"(?:os\.)?(?:getenv|environ\.get|get_(?:bool|int|str|float)_env_var)",
                                ast.unparse(node.func)):
                    name = node.args[0].value
            elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
                if ast.unparse(node.value) in {"os.environ", "environ"}:
                    name = node.slice.value
            if not isinstance(name, str) or not re.fullmatch("[A-Z][A-Z0-9_]*", name):
                continue
            owner = max((fn for fn in functions if fn.lineno <= node.lineno <= fn.end_lineno),
                        key=lambda fn: fn.lineno, default=None)
            if owner in scopes:
                readers[name].append({"file": str(path), "line": node.lineno,
                                      "function": owner.name, "evidence": scopes[owner]})
    return {"files": sorted(map(str, files)), "missing": sorted(missing), "leads": dict(sorted(readers.items()))}


def scan(root: str, matchers, context: int):
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if not fn.endswith((".py", ".cpp", ".cc", ".cu", ".h", ".hpp", ".cuh")):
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
                    help="follow symbol uses, including stored attributes and decorators")
    ap.add_argument("--inventory", action="append", required=True, help="find leads on observed stacks")
    ap.add_argument("--ids", nargs="+", type=int, help="one observed worker and phase for named lookups")
    ap.add_argument("--source-root", action="append", required=True)
    ap.add_argument("--defaults-file", default=None)
    ap.add_argument("--context", type=int, default=2)
    ap.add_argument("--out", default="env_gates")
    args = ap.parse_args()
    if not args.env_var and not args.symbol:
        if args.ids:
            ap.error("--ids is for --env-var or --symbol lookups")
        discovery = discover_readers(args.inventory, args.source_root)
        os.makedirs(args.out, exist_ok=True)
        Path(args.out, "env_leads.json").write_text(json.dumps(discovery, indent=1))
        print(f"{len(discovery['files'])} source files, {len(discovery['missing'])} missing paths, "
              f"{len(discovery['leads'])} potential settings. See {args.out}/env_leads.json")
        return
    if len(args.inventory) != 1 or not args.ids:
        ap.error("named lookups require one --inventory and --ids")
    rows = [r for r in load_inventory(args.inventory[0]) if r["id"] in args.ids and eligible(r)]
    if {r["id"] for r in rows} != set(args.ids) or len({(r["worker"], r["phase"]) for r in rows}) != 1:
        ap.error("--ids must identify steady Eager stacks in one worker and phase")
    evidence = [binding(r) for r in rows]

    # The installed source tree may be on shared storage. Read each file once.
    queries = {var: patterns_for(var) for var in args.env_var}
    queries.update({f"symbol:{sym}": [symbol_pattern(sym)] for sym in args.symbol})
    results = {key: {"default": declared_default(args.defaults_file, key) if key in args.env_var else None,
                     "evidence": evidence, "hits": []}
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

    md = ["# Named references to verify", "", f"Eager evidence `{evidence}`", ""]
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