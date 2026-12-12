"""Unified CLI: ``metax-mindie <module> <args>``.

Module entry points follow the contract ``metax_mindie.<module>.__main__:main``:
``main(argv: list[str] | None) -> int``.  The unified CLI only resolves the
module and passes the remaining arguments through unchanged; each module owns
its own parser and help text.
"""
from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Callable

from . import __version__

MODULES: dict[str, str] = {
    "profiler": "metax_mindie.profiler",
    "sim": "metax_mindie.sim",
    "debugger": "metax_mindie.debugger",
}

MODULE_SUMMARY: dict[str, str] = {
    "profiler": "collect, parse and attribute MACA performance observations",
    "sim": "model operator/graph/service cost and solve configurations",
    "debugger": "triage faults and localize numerical or runtime failures",
}

_MODULE_LINES = "\n".join(
    f"  {name:<10} {summary}" for name, summary in MODULE_SUMMARY.items()
)

EPILOG = (
    "examples:\n"
    "  metax-mindie profiler analyze --root tests/fixtures/remote_c550 --unit ms\n"
    "  metax-mindie sim predict --sku C500 --op gemm --param M=1024 --param N=1024 --param K=1024\n"
    "  metax-mindie debugger triage --latest\n"
    "\n"
    "modules:\n"
    f"{_MODULE_LINES}\n"
    "\n"
    "Each module's arguments are passed through unchanged; run\n"
    "``metax-mindie <module> --help`` for its own surface.\n"
)


def _load_module_main(module: str) -> Callable[[list[str] | None], int | None]:
    package = MODULES[module]
    try:
        entry = importlib.import_module(f"{package}.__main__")
    except ImportError as exc:
        raise RuntimeError(f"module {module!r} is not available: {exc}") from exc
    entry_main = getattr(entry, "main", None)
    if not callable(entry_main):
        raise RuntimeError(
            f"module {module!r} does not expose main(argv) in {package}.__main__"
        )
    return entry_main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metax-mindie",
        description="MetaX MindIE: profiler / sim / debugger",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "module",
        choices=sorted(MODULES),
        help="module to dispatch to",
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="arguments passed unchanged to the module main(argv)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ns = build_parser().parse_args(argv)
    try:
        module_main = _load_module_main(ns.module)
    except RuntimeError as exc:
        print(f"metax-mindie: {exc}", file=sys.stderr)
        return 2
    try:
        result = module_main(ns.args)
    except KeyboardInterrupt:
        return 130
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
