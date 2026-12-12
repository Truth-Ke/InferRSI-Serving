"""MetaX (MACA) device discovery via mx-smi; no performance claims."""

import re

# `mx-smi -L` prints one device per line, for example:
#   GPU#<index> <reported model> <PCI BDF> <state> (UUID: GPU-<uuid>)
# The header line carries the mx-smi version instead of a device. A device row
# must carry a numeric index, a model name, a PCI BDF and a state; the trailing
# UUID annotation is optional for discovery. A complete UUID can identify
# the same device in separate environment snapshots.
_DEVICE_ROW = re.compile(
    r"^GPU#(?P<index>[0-9]+)\s+"
    r"(?P<name>\S.*?)[ \t]+"
    r"(?P<pci>[0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f])\s+"
    r"(?P<state>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\s+\(UUID:\s*(?P<uuid>[^)]*)\))?\s*$"
)
_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)


def _canonical_id(value) -> str:
    """Normalize a numeric MetaX device ID so `0` and `00` name one device."""
    text = str(value).strip()
    return (text.lstrip("0") or "0") if text.isascii() and text.isdecimal() else text


def _mx_smi_records(stdout: str) -> list[dict]:
    """Read one record per strict `GPU#N <model> <pci> <state>` row of `mx-smi -L`."""
    records = []
    for line in stdout.splitlines():
        match = _DEVICE_ROW.match(line.strip())
        if match is not None:
            record = {"id": _canonical_id(match.group("index")), "name": match.group("name")}
            uuid = (match.group("uuid") or "").strip()
            if _UUID.fullmatch(uuid):
                record["uuid"] = uuid.lower()
            records.append(record)
    return records


_VERSION_VALUE = r"[0-9]+(?:\.[0-9A-Za-z]+)+(?:[-+_][0-9A-Za-z.+_-]+)?"
# The MX-SMI tool version is recorded only under tool_version; it never stands
# in for the driver or MACA SDK version when those labelled fields are absent.
_MX_SMI_FIELDS = (
    ("driver_version", re.compile(rf"Kernel Mode Driver Version\s*:\s*({_VERSION_VALUE})")),
    ("maca_version", re.compile(rf"MACA Version\s*:\s*({_VERSION_VALUE})")),
    ("tool_version", re.compile(rf"\bMX-SMI\s+({_VERSION_VALUE})", re.IGNORECASE)),
)


def _mx_smi_versions(stdout: str) -> dict:
    """Read labelled version cells from the read-only `mx-smi` summary table."""
    versions = {}
    for line in stdout.splitlines():
        for cell in line.split("|"):
            for key, pattern in _MX_SMI_FIELDS:
                match = pattern.search(cell)
                if match is not None and key not in versions:
                    versions[key] = match.group(1)
    return versions


def inspect_runtime(command) -> dict:
    """Expose parsed MetaX versions only; the vendor table itself is not echoed."""
    probe = command(["mx-smi"])
    facts = {"status": "unavailable", "driver_version": None,
             "maca_version": None, "tool_version": None}
    if probe.get("returncode") != 0:
        return facts
    facts.update(_mx_smi_versions(probe.get("stdout") or ""))
    complete = facts["driver_version"] is not None and facts["maca_version"] is not None
    facts["status"] = "available" if complete else "incomplete"
    return facts
