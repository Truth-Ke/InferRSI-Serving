"""Version-conditioned stack-source manifests (data, not timing).

[Role] Load the bundled vLLM-MetaX / SGLang-MACA stack rows so a caller can
  join a declared software version to its evidence locator and feature
  mechanism.
[Invariants] A version absent from a manifest is N/A; it is never mapped to a
  nearby release.  Rows carry provenance locators and contain no timings, so
  they can never become a latency multiplier.
[Timeouts & Locks] Bounded local JSON reads; no device or network access.
[Side-Effect Policy] Read-only.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Mapping

STACK_SOURCE_SCHEMA = "metax-sim-stack-source/1"
STACK_SOURCE_DIR = Path(__file__).resolve().parent
MANIFESTS = {
    "vllm-metax": "vllm_metax_maca.json",
    "sglang-maca": "sglang_maca.json",
}


@lru_cache(maxsize=None)
def load_stack_source(stack: str) -> dict[str, Any]:
    """Load one manifest by stack name (or an explicit manifest path)."""
    candidate = Path(str(stack)).expanduser()
    if candidate.is_file():
        path = candidate
    else:
        filename = MANIFESTS.get(str(stack))
        if filename is None:
            raise ValueError(
                f"stack_source_unknown:{stack}:"
                f"expected_one_of:{','.join(sorted(MANIFESTS))}")
        path = STACK_SOURCE_DIR / filename
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or payload.get(
            "schema") != STACK_SOURCE_SCHEMA:
        raise ValueError(f"stack_source_schema_invalid:{path.name}")
    document = dict(payload)
    document["manifest_path"] = str(path)
    return document


def stack_versions(stack: str) -> tuple[str, ...]:
    document = load_stack_source(stack)
    return tuple(str(row.get("stack_version")) for row in
                 document.get("releases") or ()
                 if isinstance(row, Mapping) and row.get("stack_version"))


def feature_mechanisms(stack: str, *, release: str | None = None,
                       ) -> tuple[dict[str, Any], ...]:
    """Return feature rows for one declared stack release.

    ``release=None`` returns every row.  A version not declared in the
    manifest returns an empty tuple; the caller must report N/A rather than
    substituting another release.
    """
    document = load_stack_source(stack)
    if release is not None and release not in stack_versions(stack):
        return ()
    rows = []
    for row in document.get("feature_mechanisms") or ():
        if not isinstance(row, Mapping):
            continue
        releases = row.get("releases") or ()
        if release is not None and release not in releases:
            continue
        rows.append(dict(row))
    return tuple(rows)


__all__ = [
    "MANIFESTS", "STACK_SOURCE_DIR", "STACK_SOURCE_SCHEMA",
    "feature_mechanisms", "load_stack_source", "stack_versions",
]
