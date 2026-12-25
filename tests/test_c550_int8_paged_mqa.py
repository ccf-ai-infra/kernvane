# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit and GPU parity tests for native MetaX C550 INT8 Paged MQA Logits."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
CSRC_PATH = REPO_ROOT / "packages/kernvane-kernels/csrc/c550/c550_int8_paged_mqa.cu"

_SPEC = importlib.util.spec_from_file_location(
    "c550_int8_paged_mqa_test",
    REPO_ROOT / "packages/kernvane-kernels/kernvane_kernels/ops/c550_int8_paged_mqa.py",
)
assert _SPEC is not None and _SPEC.loader is not None
mqa_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mqa_mod)


class _FakeDevice:
    def __init__(self, index: int = 0) -> None:
        self.index = index


class _FakeCudaTensor:
    """Lightweight tensor stub for testing CUDA shape/dtype/stride guards on CPU."""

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
        if dim is None:
            return self._strides
        return self._strides[dim]


def _make_valid_inputs(
    batch: int = 16,
    next_n: int = 1,
    heads: int = 32,
    *,
    with_indices: bool = True,
    kv_stride0: int | None = None,
    weights_dtype: torch.dtype = torch.float32,
    ctx_ndim: int = 2,
):
    rows = batch * next_n
    q = _FakeCudaTensor((batch, next_n, heads, 128), torch.int8)
    kv_strides = (kv_stride0 or 64 * 132, 132, 132, 1)
    kv = _FakeCudaTensor((128, 64, 1, 132), torch.uint8, strides=kv_strides)
    w = _FakeCudaTensor((rows, heads), weights_dtype)
    ctx_shape = (batch, next_n) if ctx_ndim == 2 else (batch,)
    ctx = _FakeCudaTensor(ctx_shape, torch.int32)
    bt = _FakeCudaTensor((batch, 256), torch.int32)
    idx = _FakeCudaTensor((rows,), torch.int32) if with_indices else None
    return q, kv, w, ctx, bt, idx


def test_csrc_exports_arch_guard_and_wiring() -> None:
    cu = CSRC_PATH.read_text(encoding="utf-8")
    for token in (
        "launch_fast_int8_paged_mqa_logits_v4",
        "__builtin_mxc_mma_16x16x16i8",
        "__builtin_mxc_pk_fma_f32",
        "defined(__MACA_ARCH__) && __MACA_ARCH__ < 1500",
        "MAX_GRP_N = 5",
    ):
        assert token in cu
    # Safety: no unbounded GPU spin-waits or cross-CTA synchronization
    assert "while (true)" not in cu
    assert "atomicCAS" not in cu

    dg_src = (REPO_ROOT / "vllm_metax/utils/deep_gemm.py").read_text(encoding="utf-8")
    assert "try_fast_int8_paged_mqa_logits" in dg_src

    si_src = (
        REPO_ROOT / "vllm_metax/models/glm5next/metax/sparse_indexer.py"
    ).read_text(encoding="utf-8")
    assert "num_decode_tokens > attn_metadata_narrowed.num_decodes" in si_src
    assert "indices=varlen_indices" in si_src

    reg_src = (
        REPO_ROOT / "vllm_metax/registry/custom_ops/layers/sparse_attn_indexer/int8.py"
    ).read_text(encoding="utf-8")
    assert "num_decode_tokens > attn_metadata_narrowed.num_decodes" in reg_src
    assert "indices=varlen_indices" in reg_src

    build_src = (REPO_ROOT / "vllm_metax/ops/_build.py").read_text(encoding="utf-8")
    assert "--paged-mqa" in build_src
    assert "build_int8_paged_mqa_so" in build_src


def test_env_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KERNVANE_C550_FAST_DECODE_OPS", raising=False)
    monkeypatch.delenv("KERNVANE_C550_FAST_PAGED_MQA_NEXTN", raising=False)
    assert mqa_mod.is_c550_fast_paged_mqa_enabled() is True

    monkeypatch.setenv("KERNVANE_C550_FAST_PAGED_MQA_NEXTN", "0")
    assert mqa_mod.is_c550_fast_paged_mqa_enabled() is False

    monkeypatch.setenv("KERNVANE_C550_FAST_PAGED_MQA_NEXTN", "1")
    monkeypatch.setenv("KERNVANE_C550_FAST_DECODE_OPS", "0")
    assert mqa_mod.is_c550_fast_paged_mqa_enabled() is False


def test_can_use_guards_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KERNVANE_C550_FAST_DECODE_OPS", raising=False)
    monkeypatch.delenv("KERNVANE_C550_FAST_PAGED_MQA_NEXTN", raising=False)
    monkeypatch.setattr(mqa_mod, "_is_xcore1000_device", lambda _dev: True)

    # 1. Valid varlen H=32 and H=64, including multi-layer strided kv_cache stride(0)
    for heads in (32, 64):
        q, kv, w, ctx, bt, idx = _make_valid_inputs(
            batch=20, next_n=1, heads=heads, with_indices=True, kv_stride0=64 * 132 * 4
        )
        assert mqa_mod.can_use_fast_int8_paged_mqa_logits(
            q, kv, w, ctx, bt, 131072, indices=idx
        )

    # 2. Valid direct 4D multi-step speculative decode (next_n=2..5)
    for next_n in (2, 4, 5):
        q, kv, w, ctx, bt, _ = _make_valid_inputs(
            batch=4, next_n=next_n, heads=32, with_indices=False
        )
        assert mqa_mod.can_use_fast_int8_paged_mqa_logits(
            q, kv, w, ctx, bt, 131072, indices=None
        )

    # 3. Direct 4D next_n == 1 stays on DeepGEMM flat_walk_kv256
    q, kv, w, ctx, bt, _ = _make_valid_inputs(
        batch=4, next_n=1, heads=32, with_indices=False
    )
    assert not mqa_mod.can_use_fast_int8_paged_mqa_logits(
        q, kv, w, ctx, bt, 131072, indices=None
    )

    # 4. Unsupported head counts, page sizes, row cap, non-contiguous q, bad kv stride
    q, kv, w, ctx, bt, idx = _make_valid_inputs(batch=16, next_n=1, heads=16)
    assert not mqa_mod.can_use_fast_int8_paged_mqa_logits(
        q, kv, w, ctx, bt, 131072, indices=idx
    )

    q, kv, w, ctx, bt, idx = _make_valid_inputs(batch=257, next_n=1, heads=32)
    assert not mqa_mod.can_use_fast_int8_paged_mqa_logits(
        q, kv, w, ctx, bt, 131072, indices=idx
    )

    q, kv, w, ctx, bt, idx = _make_valid_inputs(batch=16, next_n=1, heads=32)
    q_nc = _FakeCudaTensor((16, 1, 32, 128), torch.int8, contiguous=False)
    assert not mqa_mod.can_use_fast_int8_paged_mqa_logits(
        q_nc, kv, w, ctx, bt, 131072, indices=idx
    )

    kv_blk32 = _FakeCudaTensor((128, 32, 1, 132), torch.uint8)
    assert mqa_mod.can_use_fast_int8_paged_mqa_logits(
        q, kv_blk32, w, ctx, bt, 131072, indices=idx
    )

    kv_bad_blk = _FakeCudaTensor((128, 16, 1, 132), torch.uint8)
    assert not mqa_mod.can_use_fast_int8_paged_mqa_logits(
        q, kv_bad_blk, w, ctx, bt, 131072, indices=idx
    )

    kv_bad_stride = _FakeCudaTensor(
        (128, 64, 1, 132), torch.uint8, strides=(64 * 256, 256, 256, 1)
    )
    assert not mqa_mod.can_use_fast_int8_paged_mqa_logits(
        q, kv_bad_stride, w, ctx, bt, 131072, indices=idx
    )

    # 5. Non-xcore1000 device (e.g. C600/CUDA) must safely fall back
    monkeypatch.setattr(mqa_mod, "_is_xcore1000_device", lambda _dev: False)
    assert not mqa_mod.can_use_fast_int8_paged_mqa_logits(
        q, kv, w, ctx, bt, 131072, indices=idx
    )


def _reference_int8_paged_mqa(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    """Exact FP32 PyTorch reference for block-segregated INT8 paged MQA logits."""
    B, next_n, H, D = q.shape
    rows = B * next_n
    q_flat = q.reshape(rows, H, D).float()
    w_f32 = weights.float()
    kv_i8 = kv_cache.view(torch.int8).reshape(kv_cache.shape[0], 64 * 132)
    kv_vals = kv_i8[:, : 64 * 128].reshape(kv_cache.shape[0], 64, 128).float()
    kv_scales = kv_i8[:, 64 * 128 :].contiguous().view(torch.float32)

    out = torch.full((rows, max_model_len), float("-inf"), device=q.device)
    for r in range(rows):
        b = r // next_n
        cl = (
            int(context_lens.reshape(-1)[r].item())
            if context_lens.ndim == 2
            else int(context_lens[b].item()) - (next_n - 1 - (r % next_n))
        )
        cl = min(cl, max_model_len)
        if cl <= 0:
            continue
        nb = (cl + 63) // 64
        blks = block_tables[b, :nb].long()
        k_tok = kv_vals[blks].reshape(nb * 64, D)[:cl]
        s_tok = kv_scales[blks].reshape(nb * 64)[:cl]
        dots = torch.relu(k_tok @ q_flat[r].T)  # [cl, H]
        out[r, :cl] = (dots * w_f32[r].unsqueeze(0)).sum(dim=-1) * s_tok
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires MetaX C550 GPU")
@torch.no_grad()
@pytest.mark.parametrize("heads", [32, 64])
def test_gpu_varlen_and_cudagraph_parity(heads: int) -> None:
    if not mqa_mod._is_xcore1000_device(torch.device("cuda:0")):
        pytest.skip("Native kernel targets MetaX xcore1000 (C550)")

    torch.manual_seed(42 + heads)
    M, max_len, num_blks = 16, 512, 64
    q = torch.randint(-64, 64, (M, 1, heads, 128), dtype=torch.int8, device="cuda")
    kv = torch.empty((num_blks, 64, 1, 132), dtype=torch.uint8, device="cuda")
    kv_flat = kv.view(torch.int8).reshape(num_blks, 64 * 132)
    kv_flat[:, : 64 * 128] = torch.randint(
        -64, 64, (num_blks, 64 * 128), dtype=torch.int8, device="cuda"
    )
    scales = torch.empty((num_blks, 64), dtype=torch.float32, device="cuda").uniform_(
        0.01, 0.05
    )
    kv_flat[:, 64 * 128 :] = scales.view(torch.int8)
    w = torch.randn((M, heads), dtype=torch.float32, device="cuda") * 0.1

    # Capture with dummy indices=[0..15], then replay with MTP k=3 + padding
    bt = torch.arange(num_blks, dtype=torch.int32, device="cuda")[:8].repeat(M, 1)
    ctx = torch.full((M, 1), 128, dtype=torch.int32, device="cuda")
    idx = torch.arange(M, dtype=torch.int32, device="cuda")

    # Warmup & capture
    warm = mqa_mod.try_fast_int8_paged_mqa_logits(
        q, kv, w, ctx, bt, max_len, clean_logits=True, indices=idx
    )
    assert warm is not None
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = mqa_mod.try_fast_int8_paged_mqa_logits(
            q, kv, w, ctx, bt, max_len, clean_logits=True, indices=idx
        )
    assert out is not None

    # Replay with mixed group sizes: req 0 (5 tokens), req 1 (4 tokens), req 2 (3 tokens), 4 padded
    idx.copy_(
        torch.tensor(
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 4, 5, 6],
            dtype=torch.int32,
            device="cuda",
        )
    )
    ctx.copy_(
        torch.tensor(
            [
                [210],
                [211],
                [212],
                [213],
                [214],
                [150],
                [151],
                [152],
                [153],
                [95],
                [96],
                [97],
                [0],
                [0],
                [0],
                [0],
            ],
            dtype=torch.int32,
            device="cuda",
        )
    )
    for req_id, rows_slice in ((0, slice(0, 5)), (1, slice(5, 9)), (2, slice(9, 12))):
        bt[rows_slice] = torch.arange(
            req_id * 8, (req_id + 1) * 8, dtype=torch.int32, device="cuda"
        )

    g.replay()
    torch.cuda.synchronize()

    ref = _reference_int8_paged_mqa(q, kv, w, ctx, bt, max_len)
    for r in range(12):
        cl = int(ctx[r, 0].item())
        diff = (out[r, :cl] - ref[r, :cl]).abs().max().item()
        assert diff < 0.01, f"heads={heads} row={r} max_abs={diff}"
    for r in range(12, M):
        assert torch.isneginf(out[r]).all()
