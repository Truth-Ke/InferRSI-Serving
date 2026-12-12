"""Read-only bounded SQL access to a profiler SQLite capture.

Source files (read-only port provenance):
  profiler/mindie_profiler/sql.py


Ported from ``mindie-agent-ref/profiler/mindie_profiler/sql.py``.  The
triple read-only protection (``mode=ro`` URI, ``PRAGMA query_only=ON``, and a
SQLite authorizer) is preserved verbatim.  The Ascend-specific STRING_IDS table
name became a caller-configurable, case-insensitive lookup so any profiler
database can use the same primitive.

[Role]
  Provide the profiler ``sql`` primitive: open an existing DB with
  ``mode=ro``, force ``PRAGMA query_only=ON``, deny write/DDL/ATTACH/PRAGMA/
  extension-loading through a sqlite authorizer, and execute one bounded
  query with a progress-handler deadline and an explicit row limit.

[Invariants]
  * The database file is opened URI read-only and never modified.
  * Only one statement is executed; multiple statements raise.
  * A query exceeding ``limit`` rows raises ``ProfilerQueryError``.  It is
    never silently truncated and presented as a complete result.
  * A query exceeding ``timeout_s`` is interrupted by the sqlite progress
    handler and raises ``ProfilerQueryError``.
  * ``load_extension``/``writefile``/``readfile`` and other side-effecting
    functions are denied even if a future sqlite build exposes them.
  * String-id resolution is additive: the raw id column is preserved and a
    ``<column>_resolved`` companion is added only for string-id-like columns.
    Missing ids stay ``<unresolved:id>``.

[Timeouts & Locks]
  ``timeout_s`` defaults to 10s and is enforced by a progress handler checked
  every 20k VM instructions.  ``busy_timeout`` mirrors the deadline.  The
  connection is closed in ``finally``; no lock survives the call.

[Side-Effect Policy]
  Read-only filesystem access; no writes, no network, no subprocesses.
"""

from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import quote

from .events import ProfilerQueryError, ProfilerSchemaError

SQL_SCHEMA = "metax-profiler-sql/1"
_DEFAULT_TIMEOUT_S = 10.0
_DEFAULT_LIMIT = 50
_ALLOWED_START = re.compile(r"^\s*(select|with|explain|values)\b", re.IGNORECASE)
_COMMENT = re.compile(r"^\s*(?:--[^\n]*\n|/\*.*?\*/)\s*", re.DOTALL)
_DENIED_FUNCTIONS = {
    "load_extension",
    "writefile",
    "readfile",
    "edit",
    "fsdir",
    "zipfile",
    "sqlite_compileoption_used",
}
_STRING_ID_COLUMN = re.compile(
    r"(?:name|type|core|shapes|dtypes|formats|group|kernel|op|api)$", re.IGNORECASE
)
_DEFAULT_STRING_ID_TABLES: tuple[str, ...] = ("string_ids",)

_DENIED_ACTIONS = {
    sqlite3.SQLITE_INSERT,
    sqlite3.SQLITE_UPDATE,
    sqlite3.SQLITE_DELETE,
    sqlite3.SQLITE_CREATE_INDEX,
    sqlite3.SQLITE_CREATE_TABLE,
    sqlite3.SQLITE_CREATE_TEMP_INDEX,
    sqlite3.SQLITE_CREATE_TEMP_TABLE,
    sqlite3.SQLITE_CREATE_TEMP_TRIGGER,
    sqlite3.SQLITE_CREATE_TEMP_VIEW,
    sqlite3.SQLITE_CREATE_TRIGGER,
    sqlite3.SQLITE_CREATE_VIEW,
    sqlite3.SQLITE_CREATE_VTABLE,
    sqlite3.SQLITE_DROP_INDEX,
    sqlite3.SQLITE_DROP_TABLE,
    sqlite3.SQLITE_DROP_TEMP_INDEX,
    sqlite3.SQLITE_DROP_TEMP_TABLE,
    sqlite3.SQLITE_DROP_TEMP_TRIGGER,
    sqlite3.SQLITE_DROP_TEMP_VIEW,
    sqlite3.SQLITE_DROP_TRIGGER,
    sqlite3.SQLITE_DROP_VIEW,
    sqlite3.SQLITE_DROP_VTABLE,
    sqlite3.SQLITE_ALTER_TABLE,
    sqlite3.SQLITE_REINDEX,
    sqlite3.SQLITE_ANALYZE,
    sqlite3.SQLITE_ATTACH,
    sqlite3.SQLITE_DETACH,
    sqlite3.SQLITE_PRAGMA,
    sqlite3.SQLITE_TRANSACTION,
    sqlite3.SQLITE_SAVEPOINT,
}

_READONLY_SCHEMA_PRAGMAS = frozenset({
    "table_info",
    "table_xinfo",
    "index_list",
    "index_info",
    "index_xinfo",
    "foreign_key_list",
    "database_list",
})
_READONLY_QUERY_PRAGMAS = frozenset({
    "query_only",
    "busy_timeout",
    "schema_version",
    "user_version",
})


def _authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    _db: str | None,
    _trigger: str | None,
    *,
    allow_pragma: bool = False,
) -> int:
    if action == sqlite3.SQLITE_PRAGMA:
        if not allow_pragma:
            return sqlite3.SQLITE_DENY
        pragma_name = str(arg1 or "").lower()
        if pragma_name in _READONLY_SCHEMA_PRAGMAS:
            return sqlite3.SQLITE_OK
        if pragma_name in _READONLY_QUERY_PRAGMAS and arg2 is None:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    if action in _DENIED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and str(arg2 or arg1 or "").lower() in _DENIED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def open_readonly(
    db_path: str | Path,
    *,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    allow_pragma: bool = False,
) -> sqlite3.Connection:
    """Open a DB URI read-only with query_only and a side-effect authorizer.

    ``allow_pragma`` is for internal schema introspection only; the
    user-facing ``sql`` command never enables it.
    """
    path = Path(db_path).expanduser()
    if not path.is_file():
        raise ProfilerSchemaError(f"profiler db not found: {path}")
    busy_timeout_s = min(5.0, max(3.0, float(timeout_s)))
    busy_timeout_ms = min(5000, max(3000, int(round(busy_timeout_s * 1000))))
    uri = "file:" + quote(str(path.resolve()), safe="/") + "?mode=ro"
    resolved = path.resolve()
    sealed = not any(Path(f"{resolved}{suffix}").exists() for suffix in ("-wal", "-shm"))
    immutable_uri = "file:" + quote(str(resolved), safe="/") + "?mode=ro&immutable=1"

    def guarded_open(uri_text: str) -> sqlite3.Connection:
        # SQLite defers the header/WAL open until the first statement.  Probe
        # ``sqlite_master`` here so a sealed WAL file fails inside this guarded
        # block instead of later on the caller's first real query.
        connection = sqlite3.connect(uri_text, uri=True, timeout=busy_timeout_s)
        try:
            connection.execute("SELECT 1 FROM sqlite_master LIMIT 1")
        except BaseException:
            connection.close()
            raise
        return connection

    try:
        con = guarded_open(uri)
    except sqlite3.OperationalError as exc:
        err_code = getattr(exc, "sqlite_errorcode", sqlite3.SQLITE_CANTOPEN)
        sealed_now = sealed and not any(
            Path(f"{resolved}{suffix}").exists() for suffix in ("-wal", "-shm")
        )
        if not sealed_now or err_code != sqlite3.SQLITE_CANTOPEN or "unable to open" not in str(exc).lower():
            raise ProfilerQueryError(
                f"cannot open profiler db read-only: {path}: {exc}"
            ) from exc
        try:
            con = guarded_open(immutable_uri)
        except sqlite3.Error as retry_exc:
            raise ProfilerQueryError(
                f"cannot open profiler db read-only: {path}: {retry_exc}"
            ) from retry_exc
    except sqlite3.Error as exc:
        raise ProfilerQueryError(f"cannot open profiler db read-only: {path}: {exc}") from exc

    def authorizer(action: int, arg1: str | None, arg2: str | None, db: str | None, trigger: str | None) -> int:
        return _authorizer(action, arg1, arg2, db, trigger, allow_pragma=allow_pragma)

    try:
        con.execute("PRAGMA query_only = ON")
        con.execute(f"PRAGMA busy_timeout = {busy_timeout_ms}")
        try:
            con.enable_load_extension(False)
        except (AttributeError, sqlite3.Error):
            pass
        con.set_authorizer(authorizer)
    except sqlite3.Error:
        con.close()
        raise
    return con


def _strip_leading_comments(query: str) -> str:
    text = query
    while True:
        match = _COMMENT.match(text)
        if not match:
            return text
        text = text[match.end():]


def _validate_statement(query: str) -> str:
    text = query.strip()
    if not text:
        raise ProfilerSchemaError("empty SQL query")
    if not _ALLOWED_START.match(_strip_leading_comments(text)):
        raise ProfilerQueryError(
            "only read-only SELECT / WITH / EXPLAIN / VALUES queries are allowed"
        )
    if "\x00" in text:
        raise ProfilerQueryError("SQL query contains a NUL byte")
    return text


def _interrupted(exc: sqlite3.OperationalError, deadline: float | None) -> bool:
    return (
        "interrupted" in str(exc).lower()
        or (deadline is not None and time.perf_counter() >= deadline)
    )


def _find_string_table(
    tables: Sequence[str], candidates: Sequence[str]
) -> str | None:
    lowered = {str(name).lower(): str(name) for name in tables}
    for candidate in candidates:
        if str(candidate).lower() in lowered:
            return lowered[str(candidate).lower()]
    return None


def string_ids_map(
    con: sqlite3.Connection,
    *,
    table_names: Sequence[str] = _DEFAULT_STRING_ID_TABLES,
    deadline: float | None = None,
) -> dict[int, str]:
    """Load a string-id table once; an absent table is reported as unavailable.

    An interrupt is never converted into a successful ``{}`` map: that would
    emit fake ``<unresolved:N>`` rows.  It propagates to the caller's deadline
    handler, while a genuinely absent/broken table stays explicitly empty.
    """
    try:
        tables = [
            str(row[0])
            for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        ]
    except sqlite3.OperationalError as exc:
        if _interrupted(exc, deadline):
            raise
        return {}
    except sqlite3.Error:
        return {}
    table = _find_string_table(tables, table_names)
    if table is None:
        return {}
    # Discover columns through a bounded SELECT, not PRAGMA: the user-facing
    # authorizer denies PRAGMA even for internal helpers.
    try:
        probe = con.execute(f'SELECT * FROM "{table}" LIMIT 1')
        columns = [str(item[0]) for item in probe.description or ()]
    except sqlite3.OperationalError as exc:
        if _interrupted(exc, deadline):
            raise
        return {}
    except sqlite3.Error:
        return {}
    id_column = next(
        (column for column in columns if column.lower() in {"id", "string_id", "key"}),
        columns[0] if len(columns) >= 2 else None,
    )
    value_column = next(
        (column for column in columns if column.lower() in {"value", "string", "name"}),
        columns[1] if len(columns) >= 2 else None,
    )
    if id_column is None or value_column is None:
        return {}
    try:
        return {
            int(row[0]): str(row[1]) if row[1] is not None else ""
            for row in con.execute(
                f'SELECT "{id_column}", "{value_column}" FROM "{table}"'
            )
        }
    except sqlite3.OperationalError as exc:
        if _interrupted(exc, deadline):
            raise
        return {}
    except sqlite3.Error:
        return {}


def _resolve(value: Any, strings: dict[int, str]) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value in strings:
            return strings[value]
        return f"<unresolved:{value}>"
    if isinstance(value, str):
        try:
            key = int(value)
        except ValueError:
            return value
        if key in strings:
            return strings[key]
    return value


def _row_dict(
    cursor: sqlite3.Cursor,
    row: Iterable[Any],
    strings: dict[int, str],
    resolve: bool,
) -> dict[str, Any]:
    columns = [str(item[0]) for item in cursor.description or ()]
    payload: dict[str, Any] = {}
    for column, value in zip(columns, row):
        payload[column] = value
        if resolve and _STRING_ID_COLUMN.search(column):
            payload[f"{column}_resolved"] = _resolve(value, strings)
    return payload


def run_sql(
    db_path: str | Path,
    query: str,
    *,
    limit: int = _DEFAULT_LIMIT,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    resolve_strings: bool = True,
    string_id_tables: Sequence[str] = _DEFAULT_STRING_ID_TABLES,
) -> dict[str, Any]:
    """Execute one bounded read-only query and return rows plus provenance."""
    if limit <= 0:
        raise ProfilerQueryError("limit must be positive")
    if timeout_s <= 0:
        raise ProfilerQueryError("timeout_s must be positive")
    text = _validate_statement(query)
    con = open_readonly(db_path, timeout_s=timeout_s)
    started = time.perf_counter()
    deadline = started + max(0.1, float(timeout_s))
    con.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 20_000)
    try:
        strings = (
            string_ids_map(con, table_names=string_id_tables, deadline=deadline)
            if resolve_strings else {}
        )
        cursor = con.execute(text)
        rows = cursor.fetchmany(int(limit) + 1)
        if len(rows) > limit:
            raise ProfilerQueryError(
                f"query returned more than the {limit}-row limit; add a narrower WHERE or raise --limit"
            )
        payload = [_row_dict(cursor, row, strings, resolve_strings) for row in rows]
        columns = [str(item[0]) for item in cursor.description or ()]
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower() or time.perf_counter() > deadline:
            raise ProfilerQueryError(f"query exceeded the {timeout_s:.1f}s deadline") from exc
        raise ProfilerQueryError(f"query failed: {exc}") from exc
    except sqlite3.DatabaseError as exc:
        raise ProfilerQueryError(f"query rejected: {exc}") from exc
    finally:
        con.set_progress_handler(None, 0)
        con.set_authorizer(None)
        con.close()
    resolved_columns = [
        str(item) for item in payload[0].keys() if str(item).endswith("_resolved")
    ] if payload else []
    return {
        "schema_version": SQL_SCHEMA,
        "db": str(Path(db_path).expanduser().resolve()),
        "query": text,
        "row_count": len(payload),
        "row_limit": int(limit),
        "truncated": False,
        "columns": columns,
        "rows": payload,
        "string_ids": {
            "available": bool(strings),
            "count": len(strings),
            "resolved_columns": resolved_columns,
            "resolution_policy": "raw id preserved; <column>_resolved added for string-id-like columns",
        },
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 6),
    }


__all__ = ["SQL_SCHEMA", "open_readonly", "run_sql", "string_ids_map"]
