# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CUDAGraph-safe host-metadata dispatch policy with JSON autotune tables."""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from kernvane_kernels.runtime.jit import cache_dir

logger = logging.getLogger(__name__)
_SEEN_DEBUG: set[str] = set()

DISPATCH_SCHEMA_VERSION = 1


def is_op_enabled(op_name: str) -> bool:
    if os.environ.get("KERNVANE_KERNELS_ENABLE", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    disabled = {
        tok.strip().lower()
        for tok in os.environ.get("KERNVANE_KERNELS_DISABLE", "").split(",")
        if tok.strip()
    }
    return op_name.lower() not in disabled


def default_dispatch_table_path(arch: str) -> Path:
    """Return user cache path for an architecture's autotuned JSON dispatch table."""
    safe_arch = arch.strip().lower() or "unknown"
    return cache_dir() / f"dispatch_{safe_arch}.json"


def resolve_dispatch_table_path(arch: str | None = None) -> Path | None:
    """Resolve active JSON dispatch table: env override > user cache."""
    explicit = os.environ.get("KERNVANE_KERNELS_CONFIG", "").strip()
    if explicit:
        return Path(explicit)
    if arch:
        cand = default_dispatch_table_path(arch)
        if cand.is_file():
            return cand
    return None


@lru_cache(maxsize=8)
def load_dispatch_table(arch: str | None = None) -> dict[str, Any]:
    """Load and cache the versioned ``(arch, op, dtype, shape) -> backend`` JSON."""
    path = resolve_dispatch_table_path(arch)
    if path is None:
        return {}
    if not path.is_file():
        logger.warning("KERNVANE_KERNELS_CONFIG not found: %s", path)
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to parse %s: %s", path, exc)
        return {}
    if not isinstance(data, dict):
        logger.warning("Ignoring non-object dispatch table: %s", path)
        return {}
    table_arch = data.get("arch")
    if arch and isinstance(table_arch, str) and table_arch not in (arch, "any"):
        logger.warning(
            "Dispatch table %s targets arch=%s (current arch=%s); ignoring.",
            path,
            table_arch,
            arch,
        )
        return {}
    return data


def load_policy_overrides() -> dict[str, Any]:
    """Backward-compatible alias for loading explicit ``KERNVANE_KERNELS_CONFIG``."""
    return load_dispatch_table(None)


def clear_policy_cache() -> None:
    """Clear cached JSON dispatch tables (for tests or after live retuning)."""
    load_dispatch_table.cache_clear()


def lookup_dispatch(
    op_name: str,
    arch: str,
    dtype: str,
    shape_key: str,
) -> dict[str, Any] | None:
    """Look up an exact autotuned entry for ``(arch, op_name, dtype, shape_key)``."""
    table = load_dispatch_table(arch)
    ops = table.get("ops")
    if not isinstance(ops, dict):
        return None
    op_entry = ops.get(op_name)
    if not isinstance(op_entry, dict):
        return None
    dtype_entry = op_entry.get(dtype)
    if not isinstance(dtype_entry, dict):
        return None
    rec = dtype_entry.get(shape_key)
    return rec if isinstance(rec, dict) else None


def get_op_policy_param(
    op_name: str,
    arch: str | None,
    param: str,
    default: Any,
) -> Any:
    """Read a tuned numeric/string threshold under ``ops.<op>.policy.<param>``."""
    table = load_dispatch_table(arch)
    ops = table.get("ops")
    if not isinstance(ops, dict):
        return default
    op_entry = ops.get(op_name)
    if not isinstance(op_entry, dict):
        return default
    policy_cfg = op_entry.get("policy")
    if not isinstance(policy_cfg, dict) or param not in policy_cfg:
        return default
    return policy_cfg[param]


def debug_reject(op_name: str, reason: str) -> bool:
    if os.environ.get("KERNVANE_KERNELS_DEBUG", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    ):
        key = f"{op_name}:{reason}"
        if key not in _SEEN_DEBUG:
            _SEEN_DEBUG.add(key)
            logger.info("[kernvane-kernels] %s skipped: %s", op_name, reason)
    return False
