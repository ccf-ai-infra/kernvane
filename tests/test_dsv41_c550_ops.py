# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for MetaX C550 native ops migrated to DeepSeek-V4.1 (H=5120, block_kv=32)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeDevice:
    def __init__(self, index: int = 0) -> None:
        self.index = index


class _FakeCudaTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        is_cuda: bool = True,
        contiguous: bool = True,
        strides: tuple[int, ...] | None = None,
    ) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self.device = _FakeDevice(0)
        self._contiguous = contiguous
        if strides is not None:
            self._strides = strides
        else:
            s: list[int] = [1] * len(shape)
            for i in range(len(shape) - 2, -1, -1):
                s[i] = s[i + 1] * shape[i + 1]
            self._strides = tuple(s)

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def is_contiguous(self) -> bool:
        return self._contiguous

    def stride(self, dim: int | None = None):
        return self._strides if dim is None else self._strides[dim]


def test_decode_mhc_supports_h4096_and_h5120() -> None:
    decode_ops = _load_module(
        "c550_decode_ops_dsv41", "vllm_metax/ops/c550_decode_ops.py"
    )
    for hidden_size, expected in [(4096, True), (5120, True), (2048, False)]:
        comb = _FakeCudaTensor((8, 4, 4), torch.float32)
        res = _FakeCudaTensor((8, 4, hidden_size), torch.bfloat16)
        post = _FakeCudaTensor((8, 4), torch.float32)
        x = _FakeCudaTensor((8, hidden_size), torch.bfloat16)
        fn = _FakeCudaTensor((24, 4 * hidden_size), torch.float32)
        ok = decode_ops.can_use_fast_mhc_post_mma_sk64(
            comb,
            res,
            post,
            x,
            fn,
            num_tokens=8,
            hc_mult=4,
            hidden_size=hidden_size,
            mix_size=24,
        )
        assert ok is expected

    cu = (REPO_ROOT / "vllm_metax/ops/csrc/c550_decode_ops.cu").read_text(
        encoding="utf-8"
    )
    assert "fast_mhc_fused_post_mma_sk64_dropin_kernel<4096, 64>" in cu
    assert "fast_mhc_fused_post_mma_sk64_dropin_kernel<5120, 80>" in cu


def test_prefill_mhc_supports_h5120_pack_and_sk() -> None:
    prefill_ops = _load_module(
        "c550_prefill_ops_dsv41", "vllm_metax/ops/c550_prefill_ops.py"
    )
    for num_tokens, expected_sk in [
        (512, 20),
        (1024, 20),
        (2048, 8),
        (4096, 4),
        (8192, 1),
    ]:
        sk = prefill_ops.select_mhc_prefill_sk(num_tokens, hidden_size=5120)
        assert sk == expected_sk
        assert 40 % sk == 0

    fn_5120 = torch.randn(24, 4 * 5120, dtype=torch.float32)
    packed = prefill_ops.pack_mhc_fn_bf16_mma(fn_5120)
    assert packed.shape == (40, 2, 2, 2, 8, 4, 16, 4)
    assert packed.dtype == torch.bfloat16
    assert packed.is_contiguous()

    cu = (REPO_ROOT / "vllm_metax/ops/csrc/c550_prefill_ops.cu").read_text(
        encoding="utf-8"
    )
    assert "launch_c550_mhc_prefill_fused_h" in cu
    assert "mhc_prefill_fused_h128_sk_kernel<5120, 20>" in cu


def test_int8_paged_mqa_supports_block_kv_32(monkeypatch: pytest.MonkeyPatch) -> None:
    mqa = _load_module(
        "c550_int8_paged_mqa_dsv41", "vllm_metax/ops/c550_int8_paged_mqa.py"
    )
    monkeypatch.setattr(mqa, "_is_xcore1000_device", lambda _dev: True)
    monkeypatch.setenv("KERNVANE_C550_FAST_PAGED_MQA", "1")

    def _make(block_kv: int, next_n: int, heads: int = 32, with_indices: bool = False):
        batch = 4
        rows = batch * next_n
        q = _FakeCudaTensor((batch, next_n, heads, 128), torch.int8)
        kv = _FakeCudaTensor(
            (64, block_kv, 1, 132),
            torch.int8,
            strides=(block_kv * 132 * 3, 132, 132, 1),
        )
        w = _FakeCudaTensor((rows, heads), torch.float32)
        ctx = _FakeCudaTensor((batch, next_n), torch.int32)
        bt = _FakeCudaTensor((batch, 64), torch.int32)
        idx = _FakeCudaTensor((rows,), torch.int32) if with_indices else None
        return q, kv, w, ctx, bt, idx

    # block_kv=32 takes over direct next_n=1 and next_n=4 (V4.1 compress_ratio=2)
    for next_n in (1, 2, 4):
        q, kv, w, ctx, bt, idx = _make(32, next_n)
        assert (
            mqa.can_use_fast_int8_paged_mqa_logits(
                q, kv, w, ctx, bt, 16384, indices=idx
            )
            is True
        )

    # block_kv=64 keeps next_n=1 direct on maca_c, takes over next_n>=2
    q64_1, kv64_1, w64_1, ctx64_1, bt64_1, _ = _make(64, 1)
    assert (
        mqa.can_use_fast_int8_paged_mqa_logits(
            q64_1, kv64_1, w64_1, ctx64_1, bt64_1, 16384
        )
        is False
    )
    q64_2, kv64_2, w64_2, ctx64_2, bt64_2, _ = _make(64, 2)
    assert (
        mqa.can_use_fast_int8_paged_mqa_logits(
            q64_2, kv64_2, w64_2, ctx64_2, bt64_2, 16384
        )
        is True
    )

    # Unsupported block_kv=128 is rejected
    q128, kv128, w128, ctx128, bt128, _ = _make(128, 1)
    assert (
        mqa.can_use_fast_int8_paged_mqa_logits(q128, kv128, w128, ctx128, bt128, 16384)
        is False
    )

    cu = (REPO_ROOT / "vllm_metax/ops/csrc/c550_int8_paged_mqa.cu").read_text(
        encoding="utf-8"
    )
    assert "launch_fast_int8_paged_mqa_logits_v4_bs" in cu
    assert "fast_int8_paged_mqa_logits_v4_kernel<32, 4, 32>" in cu
    assert "while (true)" not in cu
    assert "atomicCAS" not in cu
