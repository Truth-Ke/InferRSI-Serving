"""Pure-text MACA fault decoder and log-source discovery.

[Role] Match decoded log text against the YAML triage tables and discover
candidate MACA/framework logs at runtime.
[Invariants] No device runtime, torch import or hardware context. The engine
only applies data-supplied regexes to text. Missing log sources are reported by
the caller as N/A, never fabricated.
[Timeouts & Locks] No locks; file reads are bounded by ``max_bytes`` and
directory walks by ``max_files``.
[Side-Effect Policy] Read-only. ``LogSourceError`` marks unusable external
inputs (explicit paths, PIDs); discovered paths that disappear are skipped.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Mapping

from .loader import Provenance, TriageEntry, TriageDataError, load_entries

LOG_DIRS_ENV = "METAX_MINDIE_DEBUGGER_LOG_DIRS"
MACA_PATH_ENV = "MACA_PATH"
LOG_SUFFIXES = (".log", ".out", ".txt", ".err")
DEFAULT_MAX_BYTES = 1_048_576
DEFAULT_MAX_HITS_PER_CODE = 50
DEFAULT_MAX_FILES = 2000
_TIMESTAMP_RE = re.compile(
    r"^\s*\[?(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})(?:[.,](\d{1,9}))?"
)


class LogSourceError(RuntimeError):
    """Raised for explicit log paths or PIDs that cannot be used."""


@dataclass(frozen=True)
class Finding:
    code: str
    title: str
    domain: str
    subsystem: str
    severity: str
    confidence: str
    source: str
    line: int
    excerpt: str
    matched_pattern: str
    workarounds: tuple[str, ...]
    provenance: tuple[Provenance, ...]
    conditions: Mapping[str, object] | None = None

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "title": self.title,
            "domain": self.domain,
            "subsystem": self.subsystem,
            "severity": self.severity,
            "confidence": self.confidence,
            "source": self.source,
            "line": self.line,
            "excerpt": self.excerpt,
            "matched_pattern": self.matched_pattern,
            "workarounds": list(self.workarounds),
            "provenance": [
                {
                    "source": item.source,
                    "quote": item.quote,
                    "source_sha256": item.source_sha256,
                }
                for item in self.provenance
            ],
            "conditions": dict(self.conditions) if self.conditions else None,
        }


@dataclass(frozen=True)
class LogSource:
    path: Path
    origin: str
    mtime: float

    def to_dict(self) -> dict:
        return {"path": str(self.path), "origin": self.origin, "mtime": self.mtime}


def entry_to_dict(entry: TriageEntry) -> dict:
    return {
        "code": entry.code,
        "title": entry.title,
        "domain": entry.domain,
        "subsystem": entry.subsystem,
        "severity": entry.severity,
        "confidence": entry.confidence,
        "triggers": [
            {"pattern": trigger.pattern, "description": trigger.description}
            for trigger in entry.triggers
        ],
        "workarounds": list(entry.workarounds),
        "provenance": [
            {
                "source": item.source,
                "quote": item.quote,
                "source_sha256": item.source_sha256,
            }
            for item in entry.provenance
        ],
        "conditions": entry.conditions.to_dict() if entry.conditions else None,
        "notes": entry.notes,
        "table": entry.table,
    }


def _excerpt(line: str, limit: int = 240) -> str:
    compact = " ".join(line.split())
    return compact if len(compact) <= limit else compact[: limit - 3] + "..."


class TriageEngine:
    """Decode text against an immutable table catalog."""

    def __init__(
        self,
        entries: Iterable[TriageEntry],
        max_hits_per_code: int = DEFAULT_MAX_HITS_PER_CODE,
        facts: Mapping[str, str] | None = None,
    ) -> None:
        if max_hits_per_code <= 0:
            raise ValueError("max_hits_per_code must be positive")
        normalized_facts: dict[str, str] = {}
        for raw_key, raw_value in (facts or {}).items():
            key = str(raw_key).strip()
            if not key:
                raise ValueError("stack fact keys must be non-empty")
            normalized_facts[key] = str(raw_value)
        self._entries = tuple(entries)
        if not self._entries:
            raise TriageDataError("triage catalog is empty")
        self._by_code = {entry.code: entry for entry in self._entries}
        if len(self._by_code) != len(self._entries):
            raise TriageDataError("triage catalog contains duplicate codes")
        self._max_hits_per_code = max_hits_per_code
        self._facts = normalized_facts

    @classmethod
    def from_tables(
        cls,
        table_dir: Path | str | None = None,
        max_hits_per_code: int = DEFAULT_MAX_HITS_PER_CODE,
        facts: Mapping[str, str] | None = None,
    ) -> "TriageEngine":
        return cls(
            load_entries(table_dir),
            max_hits_per_code=max_hits_per_code,
            facts=facts,
        )

    @property
    def entries(self) -> tuple[TriageEntry, ...]:
        return self._entries

    @property
    def facts(self) -> dict[str, str]:
        return dict(self._facts)

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(entry.code for entry in self._entries)

    def get(self, code: str) -> TriageEntry | None:
        return self._by_code.get(str(code).strip().upper())

    def decode_text(self, text: str, source: str = "<text>") -> list[Finding]:
        return self._decode(text.splitlines(), source=source, start_line=1)

    def decode_lines(
        self, lines: Iterable[str], source: str = "<lines>", start_line: int = 1
    ) -> list[Finding]:
        return self._decode(lines, source=source, start_line=start_line)

    def _decode(
        self, lines: Iterable[str], source: str, start_line: int
    ) -> list[Finding]:
        findings: list[Finding] = []
        counts: dict[str, int] = {}
        for offset, line in enumerate(lines):
            if not line:
                continue
            for entry in self._entries:
                if counts.get(entry.code, 0) >= self._max_hits_per_code:
                    continue
                if entry.conditions is not None and not entry.conditions.matches(self._facts):
                    continue
                matched = next(
                    (trigger for trigger in entry.triggers if trigger.matches(line)),
                    None,
                )
                if matched is None:
                    continue
                counts[entry.code] = counts.get(entry.code, 0) + 1
                findings.append(
                    Finding(
                        code=entry.code,
                        title=entry.title,
                        domain=entry.domain,
                        subsystem=entry.subsystem,
                        severity=entry.severity,
                        confidence=entry.confidence,
                        source=source,
                        line=start_line + offset,
                        excerpt=_excerpt(line),
                        matched_pattern=matched.pattern,
                        workarounds=entry.workarounds,
                        provenance=entry.provenance,
                        conditions=(
                            entry.conditions.to_dict() if entry.conditions is not None else None
                        ),
                    )
                )
        return findings


def _suffix_ok(path: Path) -> bool:
    return path.suffix.lower() in LOG_SUFFIXES


def _iter_log_dir(directory: Path, recursive: bool, max_files: int) -> list[Path]:
    found: list[Path] = []
    try:
        candidates = directory.rglob("*") if recursive else directory.iterdir()
        for candidate in candidates:
            if len(found) >= max_files:
                break
            try:
                if candidate.is_file() and _suffix_ok(candidate):
                    found.append(candidate)
            except OSError:
                continue
    except OSError as exc:
        raise LogSourceError(f"cannot scan log directory {directory}: {exc}") from exc
    return found


def _pid_log_files(pid: int, proc_root: Path, max_files: int) -> list[Path]:
    if pid <= 0:
        raise LogSourceError(f"invalid PID: {pid}")
    process_dir = proc_root / str(pid)
    if not process_dir.is_dir():
        raise LogSourceError(f"PID {pid} not found under {proc_root}")
    paths: dict[Path, None] = {}

    fd_dir = process_dir / "fd"
    if fd_dir.is_dir():
        try:
            descriptors = list(fd_dir.iterdir())
        except OSError:
            descriptors = []
        for descriptor in descriptors:
            if len(paths) >= max_files:
                break
            try:
                target = os.readlink(descriptor)
            except OSError:
                continue
            candidate = Path(target)
            if not candidate.is_absolute():
                continue
            try:
                if candidate.is_file():
                    paths.setdefault(candidate, None)
            except OSError:
                continue

    cwd_link = process_dir / "cwd"
    try:
        cwd = Path(os.readlink(cwd_link))
    except OSError:
        cwd = None
    if cwd is not None and cwd.is_dir():
        for candidate in _iter_log_dir(cwd, recursive=False, max_files=max_files):
            paths.setdefault(candidate, None)
    return list(paths)


def discover_log_sources(
    files: Iterable[str | Path] = (),
    dirs: Iterable[str | Path] = (),
    pid: int | None = None,
    *,
    include_env: bool = True,
    window_sec: float | None = None,
    now: float | None = None,
    proc_root: str | Path = "/proc",
    recursive: bool = False,
    max_files: int = DEFAULT_MAX_FILES,
    env: Mapping[str, str] | None = None,
) -> list[LogSource]:
    """Discover log files from explicit inputs, environment and a PID.

    ``window_sec`` filters auto-discovered files by modification time. Files
    passed explicitly with ``files`` are always kept; callers that want a
    content time window apply :func:`filter_window` to the decoded text.
    """

    if window_sec is not None and window_sec < 0:
        raise LogSourceError("window_sec must be non-negative")
    environment = os.environ if env is None else env
    current = time.time() if now is None else now
    cutoff = None if window_sec is None else current - window_sec

    sources: dict[Path, LogSource] = {}

    def add(path: Path, origin: str, explicit: bool = False) -> None:
        try:
            resolved = path.resolve()
            if not resolved.is_file():
                if explicit:
                    raise LogSourceError(f"log file not found: {path}")
                return
            mtime = resolved.stat().st_mtime
        except OSError as exc:
            if explicit:
                raise LogSourceError(f"cannot stat log file {path}: {exc}") from exc
            return
        if not explicit and cutoff is not None and mtime < cutoff:
            return
        sources.setdefault(resolved, LogSource(path=resolved, origin=origin, mtime=mtime))

    for raw_path in files:
        add(Path(raw_path), "file", explicit=True)

    for raw_dir in dirs:
        directory = Path(raw_dir)
        if not directory.is_dir():
            raise LogSourceError(f"log directory not found: {directory}")
        for candidate in _iter_log_dir(directory, recursive, max_files):
            add(candidate, "dir")

    auto_dirs: list[tuple[Path, str]] = []
    if include_env:
        raw_env_dirs = environment.get(LOG_DIRS_ENV, "")
        for item in raw_env_dirs.split(os.pathsep):
            if item.strip():
                auto_dirs.append((Path(item.strip()), "env"))
        maca_path = environment.get(MACA_PATH_ENV)
        if maca_path:
            for subdir in ("log", "logs"):
                auto_dirs.append((Path(maca_path) / subdir, "maca_path"))
    for directory, origin in auto_dirs:
        if directory.is_dir():
            for candidate in _iter_log_dir(directory, recursive, max_files):
                add(candidate, origin)

    if pid is not None:
        for candidate in _pid_log_files(pid, Path(proc_root), max_files):
            add(candidate, f"pid:{pid}")

    return sorted(sources.values(), key=lambda source: str(source.path))


def select_latest(sources: Iterable[LogSource]) -> LogSource | None:
    """Return the most recently modified source, or ``None`` for an empty set."""

    materialized = list(sources)
    if not materialized:
        return None
    return max(materialized, key=lambda source: (source.mtime, str(source.path)))


def read_log_tail(path: str | Path, max_bytes: int = DEFAULT_MAX_BYTES) -> str:
    """Read at most ``max_bytes`` from the end of a log file."""

    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    log_path = Path(path)
    with log_path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        start = max(0, size - max_bytes)
        handle.seek(start)
        data = handle.read()
    text = data.decode("utf-8", errors="replace")
    if start > 0:
        newline = text.find("\n")
        text = text[newline + 1 :] if newline >= 0 else ""
    return text


def _parse_timestamp(line: str) -> datetime | None:
    match = _TIMESTAMP_RE.match(line)
    if not match:
        return None
    date_part, time_part, fraction = match.groups()
    value = f"{date_part} {time_part}"
    fmt = "%Y-%m-%d %H:%M:%S"
    if fraction:
        value += "." + fraction[:6].ljust(6, "0")
        fmt += ".%f"
    try:
        return datetime.strptime(value, fmt)
    except ValueError:
        return None


def filter_window(text: str, window_sec: float | None) -> str:
    """Keep lines whose leading timestamp is within ``window_sec`` of the newest.

    Untimestamped lines immediately following an in-window timestamped line are
    kept so multi-line tracebacks survive. If the text has no parseable
    timestamps, the input is returned unchanged.
    """

    if window_sec is None:
        return text
    if window_sec < 0:
        raise ValueError("window_sec must be non-negative")
    lines = text.splitlines(keepends=True)
    stamps = [_parse_timestamp(line) for line in lines]
    known = [stamp for stamp in stamps if stamp is not None]
    if not known:
        return text
    newest = max(known)
    cutoff = newest - timedelta(seconds=window_sec)
    kept: list[str] = []
    keep_continuation = False
    for line, stamp in zip(lines, stamps):
        if stamp is None:
            if keep_continuation:
                kept.append(line)
            continue
        keep_continuation = stamp >= cutoff
        if keep_continuation:
            kept.append(line)
    return "".join(kept)


__all__ = [
    "DEFAULT_MAX_BYTES",
    "DEFAULT_MAX_FILES",
    "DEFAULT_MAX_HITS_PER_CODE",
    "LOG_DIRS_ENV",
    "LOG_SUFFIXES",
    "Finding",
    "LogSource",
    "LogSourceError",
    "TriageEngine",
    "discover_log_sources",
    "entry_to_dict",
    "filter_window",
    "read_log_tail",
    "select_latest",
]
