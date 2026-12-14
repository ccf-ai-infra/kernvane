# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for TP-safe serialization of TileLang Hadamard autotuning."""

from __future__ import annotations

from pathlib import Path

import vllm_metax  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNEL_PATH = (
    REPO_ROOT / "vllm_metax/model_executor/kernels/online_rotate/tilelang_kernels.py"
)


def test_hadamard_autotune_uses_interprocess_flock_guard() -> None:
    src = KERNEL_PATH.read_text(encoding="utf-8")
    assert "fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)" in src
    assert "fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)" in src
    assert "with _hadamard_autotune_lock():" in src
    assert "make_hadamard_kernel.compile(" in src
