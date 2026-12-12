"""Artifact inventory for the MetaX MindIE profiler.

Inventory is deliberately read-only and cheap: it probes every file under the
requested root with each source parser's ``detect`` and reports what is
present. It does not parse payloads, so it is safe to run against a large
profile tree.

A source with no artifacts gets an explicit ``tool_unavailable`` observation
rather than a zero count.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from metax_mindie.contracts import ProfileReport, ReasonCode

from .sources import (
    SOURCE_NAMES,
    detect_all,
    display_path,
    expand_source_filter,
    file_size,
    group_detections,
    local_provenance,
    make_observation,
    missing_observation,
)


def build_inventory(
    root: Path,
    *,
    source: str = "auto",
    max_files: int = 20000,
    category_patterns: Any = None,
) -> dict[str, Any]:
    """Return a ``metax-profile-report/1`` inventory document."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"inventory root does not exist: {root}")
    selected = expand_source_filter(source)
    detections, scan_warnings = detect_all(root, max_files=max_files)
    grouped = group_detections(detections)

    category_summary = None
    if category_patterns is not None:
        from .sources.torch_trace import compile_category_patterns

        pattern_warnings: list[str] = []
        compiled = compile_category_patterns(
            category_patterns, warnings=pattern_warnings
        )
        scan_warnings.extend(pattern_warnings)
        category_summary = {
            "source": str(category_patterns)
            if isinstance(category_patterns, (str, Path))
            else "inline",
            "count": len(compiled),
            "categories": [name for name, _pattern in compiled],
        }

    sources: list[dict[str, Any]] = []
    found_count = 0
    total_files = 0
    for name in selected:
        rows = grouped.get(name, [])
        files: list[dict[str, Any]] = []
        file_paths: list[Path] = []
        seen: set[str] = set()
        for detection in rows:
            path = display_path(detection.path, root)
            if path in seen:
                continue
            seen.add(path)
            file_paths.append(detection.path)
            files.append(
                {
                    "path": path,
                    "format": detection.format,
                    "detail": detection.detail,
                    "size_bytes": file_size(detection.path),
                }
            )
        if files:
            found_count += 1
            total_files += len(files)
            provenance = [local_provenance(path, root) for path in file_paths]
            observation = make_observation(
                f"{name}.file_count",
                "count",
                len(files),
                provenance=provenance,
            ).to_dict()
            if observation.get("qualified") is False:
                observation["qualification_reason"] = "inventory_source_unqualified"
            observations = [observation]
            status = "found"
        else:
            observation = missing_observation(
                f"{name}.available", "count", ReasonCode.TOOL_UNAVAILABLE
            ).to_dict()
            if observation.get("qualified") is False:
                observation["qualification_reason"] = str(
                    observation.get("reason") or "tool_unavailable"
                )
            observations = [observation]
            status = "not_found"
        sources.append(
            {
                "source": name,
                "status": status,
                "files": files,
                "observations": observations,
            }
        )

    return ProfileReport.create(
        "inventory",
        generated_at=datetime.now(timezone.utc).isoformat(),
        root=str(root),
        source_filter=source,
        options={
            "source": source,
            "max_files": max_files,
            "category_patterns": category_patterns
            if isinstance(category_patterns, (str, Path))
            else None,
        },
        category_patterns=category_summary,
        sources=sources,
        summary={
            "selected_sources": len(selected),
            "sources_found": found_count,
            "sources_missing": len(selected) - found_count,
            "file_count": total_files,
        },
        warnings=list(scan_warnings),
    )


__all__ = ["build_inventory", "SOURCE_NAMES"]
