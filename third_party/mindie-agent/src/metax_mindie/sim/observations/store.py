"""Bounded, provenance-preserving access to old and new observations.

[Role] Index immutable source files and expose rows without copying captures.
[Invariants] A registered file is not automatically a calibration. Predictions,
  validation targets and primitive observations retain distinct kinds.
[Timeouts & Locks] WAL and busy_timeout=5000; streaming hashes/parsers and
  indexed bounded SQL queries. No whole-file reads.
[Side-Effect Policy] Writes only the requested local observation index.
"""
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import sqlite3

from metax_mindie.contracts import schema

try:
    import ijson
except ImportError:  # pragma: no cover - stdlib fallback when ijson is absent
    ijson = None


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_prefix(value, parts):
    if not parts:
        yield value
        return
    head, *tail = parts
    if head == "item":
        if isinstance(value, list):
            for item in value:
                yield from _iter_prefix(item, tail)
    elif isinstance(value, dict) and head in value:
        yield from _iter_prefix(value[head], tail)


def json_items(path, prefix=""):
    if ijson is not None:
        with Path(path).open("rb") as stream:
            yield from ijson.items(stream, prefix, use_float=True)
        return
    with Path(path).open("rb") as stream:
        doc = json.load(stream)
    parts = [part for part in prefix.split(".") if part] if prefix else []
    yield from _iter_prefix(doc, parts)


def json_kvitems(path, prefix=""):
    if ijson is not None:
        with Path(path).open("rb") as stream:
            yield from ijson.kvitems(stream, prefix, use_float=True)
        return
    parts = [part for part in prefix.split(".") if part] if prefix else []
    for item in json_items(path, ".".join(parts)):
        if isinstance(item, dict):
            yield from item.items()


def json_top_fields(path, wanted):
    if ijson is not None:
        from ijson.common import ObjectBuilder

        result, builder, selected, depth = {}, None, None, 0
        with Path(path).open("rb") as stream:
            for prefix, event, value in ijson.parse(stream, use_float=True):
                if builder is None:
                    if prefix not in wanted:
                        continue
                    if event not in {"start_map", "start_array"}:
                        result[prefix] = value
                        continue
                    selected, builder, depth = prefix, ObjectBuilder(), 0
                builder.event(event, value)
                if event in {"start_map", "start_array"}:
                    depth += 1
                elif event in {"end_map", "end_array"}:
                    depth -= 1
                    if not depth:
                        result[selected], builder = builder.value, None
        return result
    with Path(path).open("rb") as stream:
        doc = json.load(stream)
    if not isinstance(doc, dict):
        return {}
    return {key: doc[key] for key in wanted if key in doc}


def source_kind(path):
    path = Path(path)
    # Source role is a discovery aid. Neither this classification nor a
    # filename ever authorizes applying a timing to an operator.
    if path.name.endswith(".heldout.json"):
        return "validation"
    if path.suffix == ".csv":
        with path.open("rb") as stream:
            header = stream.readline(16384)
        if b"Duration(us)" in header or b"Task Duration(us)" in header:
            return "profiler"
    if "predict" in path.name:
        return "prediction"
    if path.suffix in {".json", ".jsonl", ".ndjson"}:
        return "structured_source"
    if path.suffix in {".sqlite", ".db"}:
        return "database"
    return "supporting_source"


class ObservationIndex:
    def __init__(self, path):
        self.connection = sqlite3.connect(path, timeout=5)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA busy_timeout=5000")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS sources(
              path TEXT PRIMARY KEY, bytes INTEGER, mtime_ns INTEGER,
              sha256 TEXT, kind TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS catalogues(
              path TEXT PRIMARY KEY, kind TEXT NOT NULL, schema_json TEXT NOT NULL);
        """)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.connection.close()

    def register(self, path, kind=None):
        path = Path(path).resolve()
        stat = path.stat()
        previous = self.connection.execute(
            "SELECT bytes,mtime_ns,sha256,kind FROM sources WHERE path=?", (str(path),)).fetchone()
        role = kind or source_kind(path)
        if previous and previous[:2] == (stat.st_size, stat.st_mtime_ns) and previous[3] == role:
            return
        self.connection.execute("INSERT OR REPLACE INTO sources VALUES(?,?,?,?,?)",
                                (str(path), stat.st_size, stat.st_mtime_ns, digest_file(path), role))

    def scan(self, root):
        count = 0
        for directory, names, files in os.walk(root):
            names[:] = sorted(name for name in names if name not in {".git", ".venv", "__pycache__"})
            for name in sorted(files):
                path = Path(directory, name)
                if path.is_file() and path.suffix not in {".pyc", ".pid", ".cpid", ".stop"}:
                    self.register(path)
                    count += 1
                    if count % 200 == 0:
                        self.connection.commit()
        self.connection.commit()
        return self.inventory()

    def inventory(self):
        return {kind: {"files": count, "bytes": size}
                for kind, count, size in self.connection.execute(
                    "SELECT kind,COUNT(*),SUM(bytes) FROM sources GROUP BY kind")}

    def find_sources(self, pattern, limit=50):
        return [dict(zip(("path", "bytes", "sha256", "kind"), row)) for row in
                self.connection.execute("SELECT path,bytes,sha256,kind FROM sources WHERE path LIKE ? LIMIT ?",
                                        ("%" + pattern + "%", min(limit, 1000)))]


PROFILER_ROWS_SCHEMA = "metax-sim.profiler-rows/1"
_PROFILER_REPORT_SCHEMA = schema.PROFILE_REPORT
_MAX_PROFILER_ROWS = 100_000


def _report_rows(report):
    """Rows from one already-validated ``metax-profile-report/1`` document."""
    rows = []
    observations = report.get("observations")
    if not isinstance(observations, list):
        observations = [
            row
            for source in report.get("sources") or ()
            if isinstance(source, Mapping)
            for row in source.get("observations") or ()
            if isinstance(row, Mapping)
        ]
    for row in observations:
        if not isinstance(row, Mapping):
            continue
        rows.append({
            "row_kind": "observation",
            "name": row.get("name"),
            "kind": row.get("kind"),
            "unit": row.get("unit"),
            "value": row.get("value"),
            "reason": row.get("reason"),
            "qualified": row.get("qualified"),
            "clock_operator": row.get("clock_operator"),
            "kv_len_contract": row.get("kv_len_contract"),
            "source": row.get("source"),
        })
    aggregates = report.get("aggregates")
    trace = aggregates.get("trace") if isinstance(aggregates, Mapping) else None
    categories = trace.get("categories") if isinstance(trace, Mapping) else None
    for row in categories or ():
        if not isinstance(row, Mapping):
            continue
        rows.append({
            "row_kind": "category",
            "name": row.get("category"),
            "category": row.get("category"),
            "unit": row.get("gpu_time_unit"),
            "value": row.get("gpu_time"),
            "calls": row.get("calls"),
            "qualified": row.get("qualified"),
            "traces": row.get("traces"),
        })
    kernels = trace.get("kernels") if isinstance(trace, Mapping) else None
    for row in kernels or ():
        if not isinstance(row, Mapping):
            continue
        rows.append({
            "row_kind": "kernel",
            "name": row.get("kernel"),
            "kernel": row.get("kernel"),
            "category": row.get("category"),
            "unit": row.get("gpu_time_unit"),
            "value": row.get("gpu_time"),
            "calls": row.get("calls"),
            "qualified": row.get("qualified"),
            "qualification_reason": row.get("qualification_reason"),
            "traces": row.get("traces"),
        })
    return rows


def profiler_rows(source, *, limit=1000, row_kind=None):
    """Read rows from a published profiler analysis report (JSON).

    Sim does not open the Profiler's private database and does not parse raw
    trace artifacts.  The only accepted input is the versioned
    ``metax-profile-report/1`` analysis export; a CSV or SQLite file is
    reported as an unsupported source instead of being reverse-engineered.
    """
    from metax_mindie.contracts import validate_profile_report

    if isinstance(source, Mapping):
        payload = dict(source)
        origin = {"kind": "in_memory", "label": "profiler_report"}
    else:
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"profiler_report_missing:{path}")
        if path.suffix.lower() not in {".json"}:
            raise ValueError(
                "profiler_rows_requires_published_json_report:"
                + path.suffix.lower()
                + ": profiler analyze --output <report.json>")
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"profiler_report_requires_utf8_json:{path.name}") from exc
        origin = {
            "kind": "profiler_report", "path": str(path),
            "sha256": digest_file(path),
        }
    if not isinstance(payload, Mapping):
        raise ValueError("profiler_report_requires_object")
    declared = payload.get("schema", payload.get("schema_version"))
    if declared != _PROFILER_REPORT_SCHEMA:
        raise ValueError(
            f"profiler_rows_requires_{_PROFILER_REPORT_SCHEMA}"
            f":got:{declared!r}")
    problems = validate_profile_report(dict(payload))
    if payload.get("kind") != "analysis":
        raise ValueError(
            "profiler_rows_requires_analysis_report:"
            f"got:{payload.get('kind')!r}")
    # A read-only row projection can still show rows from an older report that
    # predates the current envelope, but it must say so rather than silently
    # pretend the document validated.
    rows = _report_rows(payload)
    if row_kind is not None:
        rows = [row for row in rows if row["row_kind"] == row_kind]
    limit = max(0, min(int(limit), _MAX_PROFILER_ROWS))
    return {
        "schema": PROFILER_ROWS_SCHEMA,
        "source": origin,
        "report_schema": declared,
        "report_kind": payload.get("kind"),
        "contract_status": "valid" if not problems else "drift",
        "validation_problems": problems,
        "row_count": len(rows),
        "returned": min(len(rows), limit),
        "truncated": len(rows) > limit,
        "rows": rows[:limit],
    }


__all__ = [
    "ObservationIndex", "PROFILER_ROWS_SCHEMA", "digest_file", "json_items",
    "json_kvitems", "json_top_fields", "profiler_rows", "source_kind",
]
