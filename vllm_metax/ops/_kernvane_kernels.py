# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Thin loader bridging ``vllm_metax`` to standalone ``kernvane-kernels``."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

_LOADED: Any = None
_TRIED: bool = False


def ensure_kernvane_kernels_on_path() -> None:
    """Ensure ``kernvane_kernels`` is importable (site-packages or repo checkout)."""
    if "kernvane_kernels" in sys.modules:
        return
    repo_pkg = Path(__file__).resolve().parents[2] / "packages" / "kernvane-kernels"
    if (repo_pkg / "kernvane_kernels" / "__init__.py").is_file():
        pkg_str = str(repo_pkg)
        # A source checkout must win over a previous site-packages wheel.
        if pkg_str in sys.path:
            sys.path.remove(pkg_str)
        sys.path.insert(0, pkg_str)


def require_kernvane_kernels() -> ModuleType:
    """Fail fast with an actionable error when the kernel wheel is missing."""
    # Older wheels have the top-level package but lack the migrated runtime.
    return load_kernvane_submodule("kernvane_kernels.runtime.c550_build")


def load_kernvane_submodule(module_name: str) -> ModuleType:
    """Import a submodule from ``kernvane_kernels`` (always-on for core shims)."""
    # Resolve before importing: a failed submodule import still caches the
    # parent package. Never splice two versions into a live interpreter.
    ensure_kernvane_kernels_on_path()
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if not exc.name or not (
            module_name == exc.name or module_name.startswith(exc.name + ".")
        ):
            raise  # A dependency of the module itself is missing.
        raise ImportError(
            f"Cannot load {module_name}. Install the matching kernvane-kernels "
            "wheel from the same checkout and restart the process."
        ) from exc


def is_kernvane_kernels_bridge_enabled() -> bool:
    if os.environ.get("KERNVANE_C550_FAST_DECODE_OPS", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    return os.environ.get("KERNVANE_KERNELS_ENABLE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def get_kernvane_kernels() -> Any | None:
    """Import ``kernvane_kernels`` (from site-packages or repo-local package)."""
    global _LOADED, _TRIED
    if not is_kernvane_kernels_bridge_enabled():
        return None
    if _TRIED:
        return _LOADED
    _TRIED = True
    try:
        _LOADED = load_kernvane_submodule("kernvane_kernels")
        return _LOADED
    except ImportError:
        return None
