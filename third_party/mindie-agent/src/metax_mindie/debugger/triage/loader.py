"""Table loader for the MACA fault-triage decoder.

[Role] Load and validate YAML triage tables. Tables are data, not code: every
error signature, stable code, workaround and provenance record lives in
``triage/tables/*.yaml``.
[Invariants] Loading performs pure text/file processing. It never imports a
device runtime, touches a device, or derives signatures from Python constants.
Codes are stable ``MXTR-<SUBSYSTEM>-NNN`` identifiers and unique per catalog.
[Timeouts & Locks] No locks; bounded by the size of the shipped tables.
[Side-Effect Policy] Read-only. Raises ``TriageDataError`` on malformed data.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion

from metax_mindie.contracts.schema import DEBUG_TRIAGE_TABLE

try:  # PyYAML is the only external dependency of the triage path.
    import yaml
except ImportError as exc:  # pragma: no cover - exercised only on broken installs
    yaml = None  # type: ignore[assignment]
    _YAML_IMPORT_ERROR: Exception | None = exc
else:
    _YAML_IMPORT_ERROR = None

TABLE_SCHEMA = DEBUG_TRIAGE_TABLE
CODE_RE = re.compile(r"^MXTR-[A-Z]+-\d{3}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
PROVENANCE_RE = re.compile(
    r"^(?P<repo>[A-Za-z0-9_.-]+)@(?P<commit>[0-9a-f]{7,40}):(?P<path>[^#\s]+)(?:#(?P<anchor>\S+))?$"
)
SEVERITIES = frozenset({"critical", "high", "medium", "low", "info"})
CONFIDENCES = frozenset({"high", "medium", "low"})
_TABLE_KEYS = frozenset({"schema", "domain", "revision", "title", "description", "notes", "entries"})
_ENTRY_KEYS = frozenset(
    {
        "code",
        "title",
        "domain",
        "subsystem",
        "severity",
        "confidence",
        "conditions",
        "triggers",
        "workarounds",
        "provenance",
        "notes",
    }
)
_TRIGGER_KEYS = frozenset({"pattern", "description", "ignore_case", "case_sensitive"})
_PROVENANCE_KEYS = frozenset({"source", "quote", "source_sha256"})
_SKU_KEYS = frozenset({"sku", "skus", "gpu_sku"})
_REQUIRED_TABLE_KEYS = ("schema", "domain", "entries")


class TriageDataError(ValueError):
    """Raised when a triage table is missing or malformed."""


@dataclass(frozen=True)
class Trigger:
    """One data-driven signature.

    ``pattern`` is a regular expression supplied by YAML. The loader compiles
    it once; the engine only runs it against log text.
    """

    pattern: str
    regex: re.Pattern[str] = field(compare=False, repr=False)
    description: str = ""
    ignore_case: bool = True

    def matches(self, line: str) -> bool:
        return self.regex.search(line) is not None


@dataclass(frozen=True)
class Conditions:
    """Optional version/SKU gate for one triage entry.

    Unknown facts never match: every referenced version key and the SKU (when
    listed) must be present in the runtime facts supplied to the engine.
    """

    version_specs: tuple[tuple[str, SpecifierSet], ...] = ()
    skus: tuple[str, ...] = ()

    def matches(self, facts: Mapping[str, str]) -> bool:
        if self.skus:
            sku = facts.get("sku") or facts.get("gpu_sku")
            if not sku or str(sku).strip().casefold() not in self.skus:
                return False
        for key, specifier in self.version_specs:
            value = facts.get(key)
            if value is None:
                return False
            text = str(value).strip()
            if not text:
                return False
            try:
                if not specifier.contains(text, prereleases=True):
                    return False
            except InvalidVersion:
                return False
        return True

    def to_dict(self) -> dict:
        payload = {key: str(specifier) for key, specifier in self.version_specs}
        if self.skus:
            payload["sku"] = list(self.skus)
        return payload


@dataclass(frozen=True)
class Provenance:
    """Evidence locator in ``repo@commit:path[#anchor]`` form."""

    source: str
    quote: str = ""
    source_sha256: str = ""


@dataclass(frozen=True)
class TriageEntry:
    code: str
    title: str
    domain: str
    subsystem: str
    severity: str
    triggers: tuple[Trigger, ...]
    workarounds: tuple[str, ...]
    provenance: tuple[Provenance, ...]
    confidence: str = "medium"
    notes: str = ""
    table: str = ""
    conditions: Conditions | None = None


@dataclass(frozen=True)
class TriageTable:
    domain: str
    path: Path
    revision: str
    entries: tuple[TriageEntry, ...]


def default_table_dir() -> Path:
    """Return the shipped table directory (source tree or wheel install)."""

    return Path(__file__).resolve().parent / "tables"


def _require_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TriageDataError(f"{context}: expected a mapping, got {type(value).__name__}")
    return value


def _require_text(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TriageDataError(f"{context}: expected a non-empty string")
    return value.strip()


def _require_sequence(value: Any, context: str) -> list[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TriageDataError(f"{context}: expected a sequence")
    items = list(value)
    if not items:
        raise TriageDataError(f"{context}: expected at least one item")
    return items


def _reject_unknown_keys(item: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(str(key) for key in item if str(key) not in allowed)
    if unknown:
        raise TriageDataError(f"{context}: unknown key(s): {', '.join(unknown)}")


def _parse_conditions(raw: Any, context: str) -> Conditions | None:
    item = _require_mapping(raw, context)
    version_specs: list[tuple[str, SpecifierSet]] = []
    skus: list[str] = []
    for raw_key, raw_value in item.items():
        key = _require_text(raw_key, f"{context} key")
        if key in _SKU_KEYS:
            values = [raw_value] if isinstance(raw_value, str) else _require_sequence(
                raw_value, f"{context}.{key}"
            )
            for index, value in enumerate(values):
                sku = _require_text(value, f"{context}.{key}[{index}]").casefold()
                if sku not in skus:
                    skus.append(sku)
            continue
        specifier_text = _require_text(raw_value, f"{context}.{key}")
        try:
            specifier = SpecifierSet(specifier_text)
        except InvalidSpecifier as exc:
            raise TriageDataError(
                f"{context}.{key}: invalid version specifier {specifier_text!r}: {exc}"
            ) from exc
        version_specs.append((key, specifier))
    if not version_specs and not skus:
        return None
    version_specs.sort(key=lambda pair: pair[0])
    return Conditions(version_specs=tuple(version_specs), skus=tuple(sorted(skus)))


def _parse_trigger(raw: Any, context: str) -> Trigger:
    if isinstance(raw, str):
        pattern = _require_text(raw, context)
        description = ""
        ignore_case = True
    else:
        item = _require_mapping(raw, context)
        _reject_unknown_keys(item, _TRIGGER_KEYS, context)
        pattern = _require_text(item.get("pattern"), f"{context}.pattern")
        description = str(item.get("description") or "").strip()
        ignore_case = bool(item.get("ignore_case", True))
        if bool(item.get("case_sensitive", False)):
            ignore_case = False
    flags = re.IGNORECASE if ignore_case else 0
    try:
        compiled = re.compile(pattern, flags)
    except re.error as exc:
        raise TriageDataError(f"{context}: invalid regex {pattern!r}: {exc}") from exc
    return Trigger(
        pattern=pattern,
        description=description,
        ignore_case=ignore_case,
        regex=compiled,
    )


def _parse_provenance(raw: Any, context: str) -> Provenance:
    item = _require_mapping(raw, context)
    _reject_unknown_keys(item, _PROVENANCE_KEYS, context)
    source = _require_text(item.get("source"), f"{context}.source")
    if not PROVENANCE_RE.match(source):
        raise TriageDataError(
            f"{context}: provenance source must be repo@commit:path[#anchor], got {source!r}"
        )
    quote = str(item.get("quote") or "").strip()
    digest = str(item.get("source_sha256") or "").strip().lower()
    if digest and not SHA256_RE.match(digest):
        raise TriageDataError(f"{context}.source_sha256: expected a 64-character hex digest")
    return Provenance(source=source, quote=quote, source_sha256=digest)


def _parse_entry(raw: Any, table_domain: str, table_name: str, index: int) -> TriageEntry:
    item = _require_mapping(raw, f"{table_name}.entries[{index}]")
    _reject_unknown_keys(item, _ENTRY_KEYS, f"{table_name}.entries[{index}]")
    code = _require_text(item.get("code"), f"{table_name}.entries[{index}].code")
    if not CODE_RE.match(code):
        raise TriageDataError(
            f"{table_name}.entries[{index}]: code must match MXTR-<SUBSYSTEM>-NNN, got {code!r}"
        )
    title = _require_text(item.get("title"), f"{code}.title")
    domain = str(item.get("domain") or table_domain).strip() or table_domain
    subsystem = str(item.get("subsystem") or domain).strip() or domain
    severity = _require_text(item.get("severity"), f"{code}.severity").lower()
    if severity not in SEVERITIES:
        raise TriageDataError(f"{code}: unknown severity {severity!r}")
    confidence = str(item.get("confidence") or "medium").strip().lower()
    if confidence not in CONFIDENCES:
        raise TriageDataError(f"{code}: unknown confidence {confidence!r}")

    raw_conditions = item.get("conditions")
    conditions = (
        _parse_conditions(raw_conditions, f"{code}.conditions")
        if raw_conditions is not None
        else None
    )
    triggers = tuple(
        _parse_trigger(raw_trigger, f"{code}.triggers[{i}]")
        for i, raw_trigger in enumerate(_require_sequence(item.get("triggers"), f"{code}.triggers"))
    )
    workarounds = tuple(
        _require_text(raw_workaround, f"{code}.workarounds[{i}]")
        for i, raw_workaround in enumerate(
            _require_sequence(item.get("workarounds"), f"{code}.workarounds")
        )
    )
    provenance = tuple(
        _parse_provenance(raw_prov, f"{code}.provenance[{i}]")
        for i, raw_prov in enumerate(
            _require_sequence(item.get("provenance"), f"{code}.provenance")
        )
    )
    notes = str(item.get("notes") or "").strip()
    return TriageEntry(
        code=code,
        title=title,
        domain=domain,
        subsystem=subsystem,
        severity=severity,
        triggers=triggers,
        workarounds=workarounds,
        provenance=provenance,
        confidence=confidence,
        notes=notes,
        table=table_name,
        conditions=conditions,
    )


def load_table(path: Path | str) -> TriageTable:
    """Load one table and validate every entry."""

    if yaml is None:  # pragma: no cover - dependency error path
        raise TriageDataError(
            "PyYAML is required for triage tables; install metax-mindie with PyYAML>=6"
        ) from _YAML_IMPORT_ERROR
    table_path = Path(path)
    try:
        document = yaml.safe_load(table_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise TriageDataError(f"cannot read triage table {table_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise TriageDataError(f"invalid YAML in {table_path}: {exc}") from exc
    table = _require_mapping(document, str(table_path))
    _reject_unknown_keys(table, _TABLE_KEYS, str(table_path))
    for key in _REQUIRED_TABLE_KEYS:
        if key not in table:
            raise TriageDataError(f"{table_path}: missing required key {key!r}")
    if table["schema"] != TABLE_SCHEMA:
        raise TriageDataError(
            f"{table_path}: unsupported schema {table['schema']!r}; expected {TABLE_SCHEMA!r}"
        )
    domain = _require_text(table.get("domain"), f"{table_path}.domain")
    revision = str(table.get("revision", "1"))
    raw_entries = _require_sequence(table.get("entries"), f"{table_path}.entries")
    entries = tuple(
        _parse_entry(raw_entry, domain, table_path.name, index)
        for index, raw_entry in enumerate(raw_entries)
    )
    return TriageTable(domain=domain, path=table_path, revision=revision, entries=entries)


def load_tables(table_dir: Path | str | None = None) -> tuple[TriageTable, ...]:
    """Load every ``*.yaml`` table in deterministic order."""

    directory = Path(table_dir) if table_dir is not None else default_table_dir()
    if not directory.is_dir():
        raise TriageDataError(f"triage table directory not found: {directory}")
    paths = sorted(directory.glob("*.yaml"))
    if not paths:
        raise TriageDataError(f"no triage tables (*.yaml) found in {directory}")
    tables = tuple(load_table(path) for path in paths)
    seen: dict[str, str] = {}
    for table in tables:
        for entry in table.entries:
            previous = seen.get(entry.code)
            if previous is not None:
                raise TriageDataError(
                    f"duplicate triage code {entry.code} in {previous} and {table.path.name}"
                )
            seen[entry.code] = table.path.name
    return tables


def load_entries(table_dir: Path | str | None = None) -> tuple[TriageEntry, ...]:
    """Flatten all tables into one entry tuple."""

    return tuple(entry for table in load_tables(table_dir) for entry in table.entries)


__all__ = [
    "CONFIDENCES",
    "CODE_RE",
    "Conditions",
    "PROVENANCE_RE",
    "SEVERITIES",
    "SHA256_RE",
    "TABLE_SCHEMA",
    "Provenance",
    "TriageDataError",
    "TriageEntry",
    "TriageTable",
    "Trigger",
    "default_table_dir",
    "load_entries",
    "load_table",
    "load_tables",
]
