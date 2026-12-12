"""Environment fingerprint: static, stack-conditioned bucket identity.

The static key set is configurable; the default is the MACA stack projection.
Unknown facts do not match a bucket. Host-specific noise (hostname, IP, paths,
timestamps, live-clock jitter) is excluded by construction.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from . import schema

DEFAULT_STATIC_KEYS: tuple[str, ...] = (
    "sku",
    "xcore_arch",
    "hw_geometry",
    "driver_version",
    "maca_version",
    "maca_inner_version",
    "maca_packages",
    "torch_version",
    "torch_maca_version",
    "mcoplib_version",
    "vllm_commit",
    "sglang_commit",
    "triton_version",
    "custom_op_libs",
    "profiler_version",
    "timing_protocol_id",
    "cache_partition",
)

#: Authoritative spelling -> accepted producer aliases.  The plan names the
#: vLLM commit ``vllm_metax_commit``; the contract keeps ``vllm_commit`` as the
#: canonical static key and resolves the alias so two different commits can
#: never collapse into one bucket.
STATIC_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "vllm_commit": ("vllm_metax_commit",),
}

CACHE_PARTITIONS: tuple[str, ...] = ("shared", "train", "heldout")


@dataclass
class EnvFingerprint:
    values: dict[str, Any]
    static_keys: Sequence[str] = field(default_factory=lambda: DEFAULT_STATIC_KEYS)
    schema: str = schema.BENCH_ENV

    def resolved_values(self) -> dict[str, Any]:
        """Static projection with plan-spelled aliases resolved.

        An explicit canonical value wins; otherwise the first present alias is
        used.  A key with no value stays ``None`` (unknown), never ``""``.
        """
        resolved: dict[str, Any] = {}
        for key in self.static_keys:
            value = self.values.get(key)
            if value is None:
                for alias in STATIC_KEY_ALIASES.get(key, ()):
                    if self.values.get(alias) is not None:
                        value = self.values.get(alias)
                        break
            resolved[key] = value
        return resolved

    def projection(self) -> dict[str, Any]:
        return self.resolved_values()

    def static_bucket_key(self) -> str:
        proj = self.projection()
        canonical = json.dumps(proj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        sku = str(proj.get("sku") or "unknown").lower().replace(" ", "-")
        maca = str(proj.get("maca_version") or "unknown").replace(".", "")
        return f"env-{sku}-maca{maca}-{digest}"

    def cache_partition(self) -> Optional[str]:
        value = self.values.get("cache_partition")
        return value if value in CACHE_PARTITIONS else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "static_keys": list(self.static_keys),
            "values": self.projection(),
            "bucket_key": self.static_bucket_key(),
        }
