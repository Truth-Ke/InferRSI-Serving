"""MetaX debugger: MACA fault triage, Graph tooling and precision delegation."""

from __future__ import annotations


def main(argv=None):
    """Lazy entry point used by ``metax-mindie debugger ...``.

    Importing the package stays side-effect free; the CLI (and therefore the
    triage/graph imports) loads only when the unified CLI dispatches here.
    """

    from .cli import main as _main

    return _main(argv)


__all__ = ["main"]
