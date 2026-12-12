"""MXMACA Graph availability probe.

[Role] Detect whether the installed MACA runtime exposes Graph construction
(``mcGraph_t`` family) and stream-capture entry points.
[Invariants] Importing this module creates no device context and imports no
torch. Detection resolves symbols from the runtime library only; it never
calls an ``mc*`` function. Missing runtime or symbols are reported as N/A with
a stable reason code, never guessed.
[Timeouts & Locks] No locks; one library load per probe.
[Side-Effect Policy] Read-only. ``probe_graph_availability`` loads a shared
library with RTLD_LAZY to inspect symbols.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from metax_mindie.contracts.schema import DEBUG_GRAPH, DEBUG_GRAPH_GUARD

GRAPH_SCHEMA = DEBUG_GRAPH
GRAPH_GUARD_SCHEMA = DEBUG_GRAPH_GUARD

RUNTIME_LIB_ENVS = ("MXMACA_RUNTIME_LIB", "MACA_RUNTIME_LIB")
MACA_PATH_ENV = "MACA_PATH"
LD_LIBRARY_PATH_ENV = "LD_LIBRARY_PATH"

# Graph construction path used by the MACA samples (mcGraph_t).
GRAPH_API_SYMBOLS = (
    "mcGraphCreate",
    "mcGraphAddMemcpyNode",
    "mcGraphAddMemcpyNode1D",
    "mcGraphAddKernelNode",
    "mcGraphGetNodes",
    "mcGraphInstantiate",
    "mcGraphLaunch",
    "mcGraphExecDestroy",
    "mcGraphDestroy",
)
GRAPH_CORE_SYMBOLS = ("mcGraphCreate", "mcGraphInstantiate", "mcGraphLaunch")

# Stream-capture path: mcStreamBeginCapture/EndCapture produced mcGraph_t.
STREAM_CAPTURE_SYMBOLS = (
    "mcStreamBeginCapture",
    "mcStreamEndCapture",
    "mcStreamCreate",
    "mcStreamSynchronize",
    "mcEventCreate",
    "mcEventRecord",
    "mcStreamWaitEvent",
    "mcMemcpyAsync",
)
CAPTURE_CORE_SYMBOLS = ("mcStreamBeginCapture", "mcStreamEndCapture")

ALL_SYMBOLS = GRAPH_API_SYMBOLS + STREAM_CAPTURE_SYMBOLS

STATUS_AVAILABLE = "AVAILABLE"
STATUS_PARTIAL = "PARTIAL"
STATUS_NA = "N/A"

REASON_AVAILABLE = "GRAPH_AVAILABLE"
REASON_CAPTURE_MISSING = "GRAPH_STREAM_CAPTURE_MISSING"
REASON_GRAPH_API_MISSING = "GRAPH_GRAPH_API_MISSING"
REASON_RUNTIME_NOT_FOUND = "GRAPH_RUNTIME_NOT_FOUND"
REASON_RUNTIME_LIB_INVALID = "GRAPH_RUNTIME_LIB_INVALID"
REASON_RUNTIME_LOAD_FAILED = "GRAPH_RUNTIME_LOAD_FAILED"
REASON_API_MISSING = "GRAPH_API_MISSING"

PROVENANCE = (
    {
        "source": "maca-samples@e6de14cc:0_Introduction/graph/UseGraphApi/vectorAddGraphFromScratch.cpp",
        "quote": "mcGraphCreate / mcGraphAddKernelNode / mcGraphInstantiate / mcGraphLaunch",
    },
    {
        "source": "maca-samples@e6de14cc:0_Introduction/graph/UseStreamCapture/vectorAddGraphOnExistingCode.cpp",
        "quote": "mcStreamBeginCapture(graphStream, mcStreamCaptureModeGlobal) ... mcStreamEndCapture(graphStream, &graph)",
    },
)


class RuntimeLibraryError(OSError):
    """Raised when an explicit runtime library path is unusable."""


@dataclass(frozen=True)
class GraphAvailability:
    status: str
    reason_code: str
    detail: str
    runtime_lib: str | None
    graph_api: bool
    stream_capture: bool
    present_symbols: tuple[str, ...]
    missing_symbols: tuple[str, ...]
    missing_optional_symbols: tuple[str, ...]
    provenance: tuple[Mapping[str, str], ...] = PROVENANCE

    @property
    def available(self) -> bool:
        return self.status == STATUS_AVAILABLE

    def to_dict(self) -> dict:
        return {
            "schema": GRAPH_SCHEMA,
            "status": self.status,
            "reason_code": self.reason_code,
            "detail": self.detail,
            "runtime_lib": self.runtime_lib,
            "capabilities": {
                "graph_api": self.graph_api,
                "stream_capture": self.stream_capture,
            },
            "symbols": {
                "present": list(self.present_symbols),
                "missing": list(self.missing_symbols),
                "missing_optional": list(self.missing_optional_symbols),
            },
            "provenance": [dict(item) for item in self.provenance],
        }


def _candidate_paths(root: Path) -> list[str]:
    candidates: list[str] = []
    for subdir in ("lib", "lib64"):
        base = root / subdir
        for name in ("libmc_runtime.so", "libmc_runtime.so.1"):
            candidates.append(str(base / name))
        try:
            candidates.extend(str(path) for path in sorted(base.glob("libmc_runtime.so*")))
        except OSError:
            continue
    return candidates


def _find_runtime_library(
    explicit: str | None = None, env: Mapping[str, str] | None = None
) -> str | None:
    """Locate the MACA runtime library without loading it.

    Discovery order: explicit argument, configured environment variables,
    ``MACA_PATH`` library directories, ``LD_LIBRARY_PATH`` and the dynamic
    loader cache. No path is assumed to be a fixed installation location.
    """

    environment = os.environ if env is None else env
    if explicit is not None:
        path = Path(explicit)
        try:
            if not path.is_file():
                raise RuntimeLibraryError(
                    f"explicit runtime library not found: {explicit}"
                )
            return str(path.resolve())
        except RuntimeLibraryError:
            raise
        except OSError as exc:
            raise RuntimeLibraryError(
                f"explicit runtime library is not readable: {explicit}: {exc}"
            ) from exc

    candidates: list[str] = []
    for key in RUNTIME_LIB_ENVS:
        value = environment.get(key)
        if value:
            candidates.append(value)
    maca_path = environment.get(MACA_PATH_ENV)
    if maca_path:
        candidates.extend(_candidate_paths(Path(maca_path)))
    for entry in environment.get(LD_LIBRARY_PATH_ENV, "").split(os.pathsep):
        if not entry:
            continue
        base = Path(entry)
        for name in ("libmc_runtime.so", "libmc_runtime.so.1"):
            candidates.append(str(base / name))
        try:
            candidates.extend(str(path) for path in sorted(base.glob("libmc_runtime.so.*")))
        except OSError:
            continue

    for candidate in candidates:
        path = Path(candidate)
        try:
            if path.is_file():
                return str(path.resolve())
        except OSError:
            continue

    # The dynamic loader may know the library by SONAME only; let CDLL resolve
    # that name at probe time rather than discarding the hit.
    located = ctypes.util.find_library("mc_runtime")
    if located:
        path = Path(located)
        try:
            if path.is_absolute() and path.is_file():
                return str(path.resolve())
        except OSError:
            pass
        return located
    return None


def _load_symbols(library_path: str) -> frozenset[str]:
    """Load the runtime and return the known Graph symbols it exports."""

    mode = getattr(ctypes, "RTLD_LAZY", 0) | getattr(ctypes, "RTLD_LOCAL", 0)
    library = ctypes.CDLL(library_path, mode=mode)
    present: set[str] = set()
    for symbol in ALL_SYMBOLS:
        try:
            getattr(library, symbol)
        except AttributeError:
            continue
        present.add(symbol)
    return frozenset(present)


def probe_graph_availability(
    runtime_lib: str | None = None, env: Mapping[str, str] | None = None
) -> GraphAvailability:
    """Probe MXMACA Graph support without creating a device context."""

    try:
        library_path = _find_runtime_library(explicit=runtime_lib, env=env)
    except RuntimeLibraryError as exc:
        return GraphAvailability(
            status=STATUS_NA,
            reason_code=REASON_RUNTIME_LIB_INVALID,
            detail=str(exc),
            runtime_lib=None,
            graph_api=False,
            stream_capture=False,
            present_symbols=(),
            missing_symbols=ALL_SYMBOLS,
            missing_optional_symbols=(),
        )
    except OSError as exc:
        return GraphAvailability(
            status=STATUS_NA,
            reason_code=REASON_RUNTIME_NOT_FOUND,
            detail=f"runtime library discovery failed: {exc}",
            runtime_lib=None,
            graph_api=False,
            stream_capture=False,
            present_symbols=(),
            missing_symbols=ALL_SYMBOLS,
            missing_optional_symbols=(),
        )
    if library_path is None:
        return GraphAvailability(
            status=STATUS_NA,
            reason_code=REASON_RUNTIME_NOT_FOUND,
            detail=(
                "libmc_runtime was not found; set MXMACA_RUNTIME_LIB or MACA_PATH, "
                "or pass --runtime-lib"
            ),
            runtime_lib=None,
            graph_api=False,
            stream_capture=False,
            present_symbols=(),
            missing_symbols=ALL_SYMBOLS,
            missing_optional_symbols=(),
        )

    try:
        present = _load_symbols(library_path)
    except (OSError, TypeError, ValueError) as exc:
        return GraphAvailability(
            status=STATUS_NA,
            reason_code=REASON_RUNTIME_LOAD_FAILED,
            detail=f"cannot load {library_path}: {exc}",
            runtime_lib=library_path,
            graph_api=False,
            stream_capture=False,
            present_symbols=(),
            missing_symbols=ALL_SYMBOLS,
            missing_optional_symbols=(),
        )

    graph_api = all(symbol in present for symbol in GRAPH_CORE_SYMBOLS)
    stream_capture = all(symbol in present for symbol in CAPTURE_CORE_SYMBOLS)
    missing = tuple(symbol for symbol in ALL_SYMBOLS if symbol not in present)
    missing_optional = tuple(
        symbol
        for symbol in missing
        if symbol not in GRAPH_CORE_SYMBOLS and symbol not in CAPTURE_CORE_SYMBOLS
    )

    if graph_api and stream_capture:
        status = STATUS_AVAILABLE
        reason = REASON_AVAILABLE
        detail = "MXMACA Graph construction and stream capture are available."
    elif graph_api:
        status = STATUS_PARTIAL
        reason = REASON_CAPTURE_MISSING
        detail = "MXMACA Graph construction is available; stream-capture symbols are missing."
    elif stream_capture:
        status = STATUS_PARTIAL
        reason = REASON_GRAPH_API_MISSING
        detail = "Stream capture is available; mcGraph_t instantiate/launch symbols are missing."
    else:
        status = STATUS_NA
        reason = REASON_API_MISSING
        detail = f"{library_path} does not export the MXMACA Graph core symbols."

    return GraphAvailability(
        status=status,
        reason_code=reason,
        detail=detail,
        runtime_lib=library_path,
        graph_api=graph_api,
        stream_capture=stream_capture,
        present_symbols=tuple(symbol for symbol in ALL_SYMBOLS if symbol in present),
        missing_symbols=missing,
        missing_optional_symbols=missing_optional,
    )


def inspect_graph(
    runtime_lib: str | None = None, env: Mapping[str, str] | None = None
) -> dict:
    """Return the JSON-ready Graph availability report."""

    return probe_graph_availability(runtime_lib=runtime_lib, env=env).to_dict()


def guard_graph(
    require_capture: bool = False,
    runtime_lib: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict:
    """Evaluate a Graph capability gate.

    ``PASS`` requires Graph construction and, when requested, stream capture.
    Missing runtime or capabilities report ``N/A``; a detected but insufficient
    capability reports ``FAIL``. The caller decides whether N/A blocks.
    """

    availability = probe_graph_availability(runtime_lib=runtime_lib, env=env)
    if availability.status == STATUS_NA:
        verdict = STATUS_NA
    elif availability.graph_api and (not require_capture or availability.stream_capture):
        verdict = "PASS"
    else:
        verdict = "FAIL"
    return {
        "schema": GRAPH_GUARD_SCHEMA,
        "verdict": verdict,
        "require_capture": bool(require_capture),
        "availability": availability.to_dict(),
    }


def format_availability(availability: GraphAvailability) -> str:
    lines = [
        f"{availability.status}: {availability.reason_code}",
        f"  {availability.detail}",
        f"  runtime_lib: {availability.runtime_lib or 'N/A'}",
        f"  graph_api: {availability.graph_api}",
        f"  stream_capture: {availability.stream_capture}",
    ]
    if availability.missing_symbols:
        lines.append(f"  missing symbols: {', '.join(availability.missing_symbols)}")
    return "\n".join(lines)


def format_guard(report: Mapping) -> str:
    availability = report["availability"]
    lines = [
        f"graph guard: {report['verdict']} (require_capture={report['require_capture']})",
        f"  status: {availability['status']} / {availability['reason_code']}",
        f"  detail: {availability['detail']}",
    ]
    return "\n".join(lines)


__all__ = [
    "ALL_SYMBOLS",
    "CAPTURE_CORE_SYMBOLS",
    "GRAPH_API_SYMBOLS",
    "GRAPH_CORE_SYMBOLS",
    "GRAPH_GUARD_SCHEMA",
    "GRAPH_SCHEMA",
    "GraphAvailability",
    "PROVENANCE",
    "REASON_API_MISSING",
    "REASON_AVAILABLE",
    "REASON_CAPTURE_MISSING",
    "REASON_GRAPH_API_MISSING",
    "REASON_RUNTIME_LIB_INVALID",
    "REASON_RUNTIME_LOAD_FAILED",
    "REASON_RUNTIME_NOT_FOUND",
    "RuntimeLibraryError",
    "STREAM_CAPTURE_SYMBOLS",
    "format_availability",
    "format_guard",
    "guard_graph",
    "inspect_graph",
    "probe_graph_availability",
]
