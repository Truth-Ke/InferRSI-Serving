"""Hardware input adapters. Importing performs no device work."""
from .maca import (
    ADAPTER_PROTOCOL,
    MacaBackend,
    ProfileNotCalibrated,
    ProfileRegistry,
    discover,
    materialize,
    profiles,
    registry,
)

__all__ = [
    "ADAPTER_PROTOCOL", "MacaBackend", "ProfileNotCalibrated",
    "ProfileRegistry", "discover", "materialize", "profiles", "registry",
]
