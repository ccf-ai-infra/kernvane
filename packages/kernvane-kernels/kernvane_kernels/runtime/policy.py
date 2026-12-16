# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CUDAGraph-safe host-metadata dispatch policy with JSON autotune overrides."""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_SEEN_DEBUG: set[str] = set()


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


@lru_cache(maxsize=1)
def load_policy_overrides() -> dict[str, Any]:
    cfg_path = os.environ.get("KERNVANE_KERNELS_CONFIG", "").strip()
    if not cfg_path:
        return {}
    path = Path(cfg_path)
    if not path.is_file():
        logger.warning("KERNVANE_KERNELS_CONFIG not found: %s", path)
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to parse %s: %s", path, exc)
        return {}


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
