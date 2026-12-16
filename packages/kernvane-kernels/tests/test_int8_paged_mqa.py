# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Standalone CPU contract tests for kernvane-kernels."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kernvane_kernels.ops import int8_paged_mqa
from kernvane_kernels.runtime.arch import ArchInfo
from kernvane_kernels.runtime.jit import compute_source_hash


class _StubCudaTensor:
    def __init__(self, shape, dtype, *, contiguous=True, strides=None):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.is_cuda = True
        self.device = torch.device("cpu")
        self._contiguous = contiguous
        if strides is None:
            s = [1] * len(shape)
            for i in range(len(shape) - 2, -1, -1):
                s[i] = s[i + 1] * shape[i + 1]
            self._strides = tuple(s)
        else:
            self._strides = strides

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def is_contiguous(self) -> bool:
        return self._contiguous

    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]


def test_source_hash_deterministic() -> None:
    cu = Path(__file__).resolve().parents[1] / "csrc" / "attention" / "int8_paged_mqa.cu"
    assert cu.is_file()
    h1 = compute_source_hash(cu)
    h2 = compute_source_hash(cu)
    assert len(h1) == 16 and h1 == h2


def test_policy_and_arch_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    c550 = ArchInfo(0, "MetaX C550", "xcore1000", 104)
    c600 = ArchInfo(0, "MetaX C600", "xcore1500", 128)
    monkeypatch.setattr(int8_paged_mqa, "get_arch_info", lambda _d: c550)
    monkeypatch.delenv("KERNVANE_KERNELS_ENABLE", raising=False)
    monkeypatch.delenv("KERNVANE_KERNELS_DISABLE", raising=False)

    q = _StubCudaTensor((4, 5, 32, 128), torch.int8)
    kv = _StubCudaTensor((64, 64, 1, 132), torch.uint8)
    w = _StubCudaTensor((20, 32), torch.float32)
    ctx = _StubCudaTensor((4, 5), torch.int32)
    bt = _StubCudaTensor((4, 128), torch.int32)

    assert int8_paged_mqa.can_use_int8_paged_mqa_logits(q, kv, w, ctx, bt, 131072)

    monkeypatch.setattr(int8_paged_mqa, "get_arch_info", lambda _d: c600)
    assert not int8_paged_mqa.can_use_int8_paged_mqa_logits(q, kv, w, ctx, bt, 131072)

    monkeypatch.setattr(int8_paged_mqa, "get_arch_info", lambda _d: c550)
    monkeypatch.setenv("KERNVANE_KERNELS_DISABLE", "int8_paged_mqa")
    assert not int8_paged_mqa.can_use_int8_paged_mqa_logits(q, kv, w, ctx, bt, 131072)
