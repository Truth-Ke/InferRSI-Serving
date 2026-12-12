"""MACA fault triage: data-driven decoding of MACA/mcoplib/framework errors.

Public surface:
- :class:`TriageEngine` decodes text against YAML tables.
- :func:`discover_log_sources`, :func:`read_log_tail` and :func:`filter_window`
  implement runtime log discovery and bounded reads.
- :mod:`metax_mindie.debugger.triage.loader` validates the shipped tables.

The package performs pure text/file processing and never creates a device
context at import time.
"""

from .engine import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_FILES,
    DEFAULT_MAX_HITS_PER_CODE,
    LOG_DIRS_ENV,
    Finding,
    LogSource,
    LogSourceError,
    TriageEngine,
    discover_log_sources,
    entry_to_dict,
    filter_window,
    read_log_tail,
    select_latest,
)
from .loader import (
    SHA256_RE,
    TABLE_SCHEMA,
    Conditions,
    Provenance,
    TriageDataError,
    TriageEntry,
    TriageTable,
    Trigger,
    default_table_dir,
    load_entries,
    load_table,
    load_tables,
)

__all__ = [
    "DEFAULT_MAX_BYTES",
    "DEFAULT_MAX_FILES",
    "DEFAULT_MAX_HITS_PER_CODE",
    "LOG_DIRS_ENV",
    "SHA256_RE",
    "TABLE_SCHEMA",
    "Conditions",
    "Finding",
    "LogSource",
    "LogSourceError",
    "Provenance",
    "TriageDataError",
    "TriageEngine",
    "TriageEntry",
    "TriageTable",
    "Trigger",
    "default_table_dir",
    "discover_log_sources",
    "entry_to_dict",
    "filter_window",
    "load_entries",
    "load_table",
    "load_tables",
    "read_log_tail",
    "select_latest",
]
