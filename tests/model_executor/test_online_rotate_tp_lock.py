# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for TP-safe deterministic TileLang Hadamard JIT compilation."""

from __future__ import annotations

from pathlib import Path

import vllm_metax  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNEL_PATH = (
    REPO_ROOT / "vllm_metax/model_executor/kernels/online_rotate/tilelang_kernels.py"
)


def test_hadamard_uses_deterministic_jit_without_cross_gpu_autotune() -> None:
    src = KERNEL_PATH.read_text(encoding="utf-8")
    assert "@tilelang.autotune" not in src
    assert "@tilelang.jit(" in src
    assert "_select_default_hadamard_config(" in src
