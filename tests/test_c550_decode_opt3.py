# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit and MetaX C550 GPU regression tests for native C550 decode ops:
- Native H=8/16 INT8 656B KV Sparse MLA Decode & Mixed-Batch kernel
- Single-CTA Wave64 MoE Align Block Size kernel
- Native SK=64 MMA mHC Post+Sqrsum+Prenorm Decode kernel
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
CSRC_DIR = REPO_ROOT / "packages/kernvane-kernels/csrc/c550"

_DOP_SPEC = importlib.util.spec_from_file_location(
    "c550_decode_ops_opt3_test",
    REPO_ROOT / "packages/kernvane-kernels/kernvane_kernels/ops/c550_decode_ops.py",
)
assert _DOP_SPEC is not None and _DOP_SPEC.loader is not None
dop = importlib.util.module_from_spec(_DOP_SPEC)
_DOP_SPEC.loader.exec_module(dop)


class _FakeCudaTensor:
    """Lightweight stand-in for testing CUDA shape/dtype guards on CPU."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        is_cuda: bool = True,
        contiguous: bool = True,
    ) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self._contiguous = contiguous

    def size(self, dim: int) -> int:
        return self.shape[dim]

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def is_contiguous(self) -> bool:
        return self._contiguous

    def contiguous(self) -> _FakeCudaTensor:
        return self


def test_csrc_exports_and_wiring_present() -> None:
    cu = (CSRC_DIR / "c550_decode_ops.cu").read_text(encoding="utf-8")
    assert "sparse_mla_int8_656_decode_kernel" in cu
    assert "sparse_mla_int8_combine_kernel" in cu
    assert "fast_moe_align_block_size_1cta_kernel" in cu
    assert "fast_mhc_fused_post_mma_sk64_dropin_kernel" in cu
    assert 'm.def("sparse_mla_int8_decode"' in cu
    assert 'm.def("fast_moe_align_block_size"' in cu
    assert 'm.def("fast_mhc_post_mma_sk64"' in cu
    # Verify 64-bit indexing for large mixed batches (up to T=65535)
    assert (
        "static_cast<size_t>(t) * H * 576" in cu
        or "static_cast<size_t>(t) * H * q_head_stride" in cu
    )
    assert "static_cast<size_t>(t) * topk" in cu

    flashmla_src = (
        REPO_ROOT / "vllm_metax/v1/attention/backends/mla/flashmla_sparse.py"
    ).read_text(encoding="utf-8")
    assert "try_sparse_mla_int8_decode" in flashmla_src

    perf_init = (
        REPO_ROOT / "vllm_metax/patch/enhancement/performance/__init__.py"
    ).read_text(encoding="utf-8")
    assert "from . import fast_moe_align" in perf_init

    mhc_tl = (
        REPO_ROOT / "vllm_metax/model_executor/kernels/mhc/tilelang.py"
    ).read_text(encoding="utf-8")
    assert mhc_tl.count("try_fast_mhc_post_mma_sk64") >= 2

    mhc_kernels = (
        REPO_ROOT / "vllm_metax/model_executor/kernels/mhc/tilelang_kernels.py"
    ).read_text(encoding="utf-8")
    assert "splits.add(64)" in mhc_kernels


def test_env_kill_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "KERNVANE_C550_FAST_DECODE_OPS",
        "KERNVANE_C550_MLA_INT8_DECODE",
        "KERNVANE_C550_FAST_MOE_ALIGN",
        "KERNVANE_C550_FAST_MHC_DECODE",
    ):
        monkeypatch.delenv(var, raising=False)

    assert dop.is_c550_mla_int8_decode_enabled() is True
    assert dop.is_c550_fast_moe_align_enabled() is True
    assert dop.is_c550_fast_mhc_decode_enabled() is True

    monkeypatch.setenv("KERNVANE_C550_FAST_DECODE_OPS", "0")
    assert dop.is_c550_mla_int8_decode_enabled() is False
    assert dop.is_c550_fast_moe_align_enabled() is False
    assert dop.is_c550_fast_mhc_decode_enabled() is False

    monkeypatch.setenv("KERNVANE_C550_FAST_DECODE_OPS", "1")
    monkeypatch.setenv("KERNVANE_C550_MLA_INT8_DECODE", "0")
    monkeypatch.setenv("KERNVANE_C550_FAST_MOE_ALIGN", "0")
    monkeypatch.setenv("KERNVANE_C550_FAST_MHC_DECODE", "0")
    assert dop.is_c550_mla_int8_decode_enabled() is False
    assert dop.is_c550_fast_moe_align_enabled() is False
    assert dop.is_c550_fast_mhc_decode_enabled() is False


def test_sparse_mla_int8_guard_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    # Eligible small decode (T=24, H=8) and large mixed batch (T=16384, H=8) and H=16
    for t, h in ((1, 8), (24, 8), (16384, 8), (65535, 8), (24, 16)):
        q = _FakeCudaTensor((1, t, h, 576), torch.bfloat16)
        kv = _FakeCudaTensor((4096, 656), torch.uint8)
        idx = _FakeCudaTensor((1, t, 2048), torch.int32)
        assert dop.can_use_sparse_mla_int8_decode(q, kv, idx) is True

    # Rejections: unsupported H, D, KV width, T=0, T>65535, wrong dtypes, CPU
    bad_cases = [
        (
            (1, 24, 32, 576),
            torch.bfloat16,
            (4096, 656),
            (1, 24, 2048),
            torch.int32,
            True,
        ),
        (
            (1, 24, 8, 512),
            torch.bfloat16,
            (4096, 656),
            (1, 24, 2048),
            torch.int32,
            True,
        ),
        (
            (1, 24, 8, 576),
            torch.bfloat16,
            (4096, 576),
            (1, 24, 2048),
            torch.int32,
            True,
        ),
        ((1, 0, 8, 576), torch.bfloat16, (4096, 656), (1, 0, 2048), torch.int32, True),
        (
            (1, 65536, 8, 576),
            torch.bfloat16,
            (4096, 656),
            (1, 65536, 2048),
            torch.int32,
            True,
        ),
        ((1, 24, 8, 576), torch.float16, (4096, 656), (1, 24, 2048), torch.int32, True),
        (
            (1, 24, 8, 576),
            torch.bfloat16,
            (4096, 656),
            (1, 24, 2048),
            torch.int64,
            True,
        ),
        (
            (1, 24, 8, 576),
            torch.bfloat16,
            (4096, 656),
            (1, 24, 2048),
            torch.int32,
            False,
        ),
    ]
    for q_sh, q_dt, kv_sh, idx_sh, idx_dt, is_cuda in bad_cases:
        q = _FakeCudaTensor(q_sh, q_dt, is_cuda=is_cuda)
        kv = _FakeCudaTensor(kv_sh, torch.uint8, is_cuda=is_cuda)
        idx = _FakeCudaTensor(idx_sh, idx_dt, is_cuda=is_cuda)
        assert dop.can_use_sparse_mla_int8_decode(q, kv, idx) is False

    # Dispatches cleanly through try_sparse_mla_int8_decode when mocked ext is present
    called: list[tuple[int, float, int]] = []

    def _fake_fn(q, kv, idx, scale, splits):
        called.append((q.size(1), scale, splits))
        return ("out", "lse")

    monkeypatch.setattr(
        dop,
        "get_decode_ops_ext",
        lambda: SimpleNamespace(sparse_mla_int8_decode=_fake_fn),
    )
    q = _FakeCudaTensor((1, 16384, 8, 576), torch.bfloat16)
    kv = _FakeCudaTensor((4096, 656), torch.uint8)
    idx = _FakeCudaTensor((1, 16384, 2048), torch.int32)
    assert dop.try_sparse_mla_int8_decode(q, kv, idx, 0.0416667) == ("out", "lse")
    assert called == [(16384, 0.0416667, 0)]


def test_fast_moe_align_guard_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    topk32 = _FakeCudaTensor((24, 8), torch.int32)
    topk64 = _FakeCudaTensor((128, 8), torch.int64)
    sorted_ids = _FakeCudaTensor((2048,), torch.int32)
    expert_ids = _FakeCudaTensor((128,), torch.int32)
    post_pad = _FakeCudaTensor((1,), torch.int32)

    assert (
        dop.can_use_fast_moe_align_block_size(
            topk32, 288, 16, sorted_ids, expert_ids, post_pad
        )
        is True
    )
    assert (
        dop.can_use_fast_moe_align_block_size(
            topk64, 512, 64, sorted_ids, expert_ids, post_pad
        )
        is True
    )

    # Rejections
    assert (
        dop.can_use_fast_moe_align_block_size(
            topk32, 513, 16, sorted_ids, expert_ids, post_pad
        )
        is False
    )
    assert (
        dop.can_use_fast_moe_align_block_size(
            topk32, 288, 128, sorted_ids, expert_ids, post_pad
        )
        is False
    )
    assert (
        dop.can_use_fast_moe_align_block_size(
            _FakeCudaTensor((200, 8), torch.int32),
            288,
            16,
            sorted_ids,
            expert_ids,
            post_pad,
        )
        is False
    )
    assert (
        dop.can_use_fast_moe_align_block_size(
            topk32, 288, 16, sorted_ids, expert_ids, post_pad, expert_map=expert_ids
        )
        is False
    )
    assert (
        dop.can_use_fast_moe_align_block_size(
            topk32, 288, 16, sorted_ids, expert_ids, post_pad, scatter_idx=sorted_ids
        )
        is False
    )
    assert (
        dop.can_use_fast_moe_align_block_size(
            _FakeCudaTensor((24, 8), torch.int32, is_cuda=False),
            288,
            16,
            sorted_ids,
            expert_ids,
            post_pad,
        )
        is False
    )

    dispatched: list[tuple[int, int]] = []
    monkeypatch.setattr(
        dop,
        "get_decode_ops_ext",
        lambda: SimpleNamespace(
            fast_moe_align_block_size=lambda t, ne, bs, s, e, p: dispatched.append(
                (ne, bs)
            )
        ),
    )
    assert (
        dop.try_fast_moe_align_block_size(
            topk32, 288, 16, sorted_ids, expert_ids, post_pad
        )
        is True
    )
    assert dispatched == [(288, 16)]


def test_fast_mhc_guard_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    comb = _FakeCudaTensor((24, 16), torch.float32)
    res = _FakeCudaTensor((24, 4, 4096), torch.bfloat16)
    post = _FakeCudaTensor((24, 4), torch.float32)
    x = _FakeCudaTensor((24, 4096), torch.bfloat16)
    fn = _FakeCudaTensor((24, 4, 4096), torch.float32)

    assert (
        dop.can_use_fast_mhc_post_mma_sk64(
            comb,
            res,
            post,
            x,
            fn,
            num_tokens=24,
            hc_mult=4,
            hidden_size=4096,
            mix_size=24,
        )
        is True
    )
    assert (
        dop.can_use_fast_mhc_post_mma_sk64(
            comb,
            res,
            post,
            x,
            fn,
            num_tokens=64,
            hc_mult=4,
            hidden_size=4096,
            mix_size=24,
        )
        is True
    )
    assert (
        dop.can_use_fast_mhc_post_mma_sk64(
            comb,
            res,
            post,
            x,
            fn,
            num_tokens=65,
            hc_mult=4,
            hidden_size=4096,
            mix_size=24,
        )
        is False
    )
    assert (
        dop.can_use_fast_mhc_post_mma_sk64(
            comb,
            res,
            post,
            x,
            fn,
            num_tokens=0,
            hc_mult=4,
            hidden_size=4096,
            mix_size=24,
        )
        is False
    )
    assert (
        dop.can_use_fast_mhc_post_mma_sk64(
            comb,
            res,
            post,
            x,
            fn,
            num_tokens=24,
            hc_mult=2,
            hidden_size=4096,
            mix_size=24,
        )
        is False
    )
    assert (
        dop.can_use_fast_mhc_post_mma_sk64(
            comb,
            res,
            post,
            x,
            fn,
            num_tokens=24,
            hc_mult=4,
            hidden_size=2048,
            mix_size=24,
        )
        is False
    )
    assert (
        dop.can_use_fast_mhc_post_mma_sk64(
            comb,
            res,
            post,
            x,
            _FakeCudaTensor((24, 4, 4096), torch.bfloat16),
            num_tokens=24,
            hc_mult=4,
            hidden_size=4096,
            mix_size=24,
        )
        is False
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="MetaX C550 GPU required")
def test_gpu_all_three_kernels_parity() -> None:
    ext = dop.get_decode_ops_ext()
    if ext is None or not all(
        hasattr(ext, name)
        for name in (
            "sparse_mla_int8_decode",
            "fast_moe_align_block_size",
            "fast_mhc_post_mma_sk64",
        )
    ):
        pytest.skip(
            "Compiled _sage21_decode_ops extension with opt3 kernels not present"
        )

    # 1. Sparse MLA INT8 656B KV (Split-K T=24 H=8/16 + DIRECT_OUT T=512 H=8)
    from flash_mla import flash_mla_with_kvcache, get_mla_metadata

    torch.manual_seed(42)
    nslots = 2048
    kv = torch.zeros((nslots, 656), device="cuda", dtype=torch.uint8)
    kv[:, :512] = torch.randint(
        -60, 60, (nslots, 512), device="cuda", dtype=torch.int8
    ).view(torch.uint8)
    kv[:, 512:528] = (
        torch.rand((nslots, 4), device="cuda", dtype=torch.float32) * 0.05 + 0.01
    ).view(torch.uint8)
    kv[:, 528:656] = (
        torch.randn((nslots, 64), device="cuda", dtype=torch.bfloat16) * 0.2
    ).view(torch.uint8)
    cache_lens = torch.tensor([nslots], device="cuda", dtype=torch.int32)
    bt = torch.arange(nslots // 64, device="cuda", dtype=torch.int32).unsqueeze(0)

    for t, h, topk in ((24, 8, 512), (24, 16, 256), (512, 8, 256)):
        q = torch.randn(1, t, h, 576, device="cuda", dtype=torch.bfloat16) * 0.2
        idx = torch.randint(0, nslots, (1, t, topk), device="cuda", dtype=torch.int32)
        idx[:, :4, topk // 2 :] = -1
        out_ours, lse_ours = ext.sparse_mla_int8_decode(q, kv, idx, 576**-0.5, 0)

        q_pad = torch.zeros(1, t, 64, 576, device="cuda", dtype=torch.bfloat16)
        q_pad[:, :, :h, :] = q
        sched, _ = get_mla_metadata()
        out_ref, lse_ref = flash_mla_with_kvcache(
            q=q_pad,
            k_cache=kv.view(torch.int8).view(-1, 64, 1, 656),
            block_table=bt,
            head_dim_v=512,
            cache_seqlens=cache_lens,
            tile_scheduler_metadata=sched,
            is_fp8_kvcache=True,
            indices=idx,
            softmax_scale=576**-0.5,
        )
        assert (out_ours - out_ref[:, :, :h, :]).abs().max().item() < 0.01
        assert (lse_ours - lse_ref[:, :h, :]).abs().max().item() < 2e-4

    # 2. Single-CTA Wave64 MoE Align (int32 + int64 exact reference parity)
    for dtype in (torch.int32, torch.int64):
        topk_ids = torch.randint(0, 288, (24, 8), device="cuda", dtype=dtype)
        num_experts, block_size = 288, 16
        n_elem = topk_ids.numel()
        max_pad = n_elem + num_experts * (block_size - 1)
        max_pad = ((max_pad + block_size - 1) // block_size) * block_size
        max_blks = max_pad // block_size

        s_ours = torch.empty((max_pad,), device="cuda", dtype=torch.int32)
        e_ours = torch.empty((max_blks,), device="cuda", dtype=torch.int32)
        n_ours = torch.empty((1,), device="cuda", dtype=torch.int32)
        ext.fast_moe_align_block_size(
            topk_ids, num_experts, block_size, s_ours, e_ours, n_ours
        )

        flat = topk_ids.reshape(-1).cpu().tolist()
        by_exp: list[list[int]] = [[] for _ in range(num_experts)]
        for idx_i, exp_i in enumerate(flat):
            by_exp[exp_i].append(idx_i)
        exp_blocks: list[tuple[int, list[int]]] = []
        for exp_i, toks in enumerate(by_exp):
            if not toks:
                continue
            n_b = (len(toks) + block_size - 1) // block_size
            padded = sorted(toks) + [n_elem] * (n_b * block_size - len(toks))
            exp_blocks.append((exp_i, padded))

        total_blks = sum(len(p) // block_size for _, p in exp_blocks)
        assert n_ours.item() == total_blks * block_size
        s_cpu = s_ours.cpu().tolist()
        e_cpu = e_ours.cpu().tolist()
        blk_cur = 0
        for exp_i, padded in exp_blocks:
            n_b = len(padded) // block_size
            for b in range(n_b):
                assert e_cpu[blk_cur + b] == exp_i
            seg = sorted(s_cpu[blk_cur * block_size : (blk_cur + n_b) * block_size])
            assert seg == sorted(padded)
            blk_cur += n_b
        assert all(v == 0 for v in e_cpu[total_blks:])
        assert all(v == n_elem for v in s_cpu[total_blks * block_size :])

    # 3. Native SK=64 MMA mHC Post+Sqrsum+Prenorm parity vs FP32 reference
    for m in (1, 12, 24, 64):
        comb = torch.randn(m, 16, device="cuda", dtype=torch.float32) * 0.2
        res = torch.randn(m, 4, 4096, device="cuda", dtype=torch.bfloat16) * 0.5
        post = torch.randn(m, 4, device="cuda", dtype=torch.float32) * 0.2
        x = torch.randn(m, 4096, device="cuda", dtype=torch.bfloat16) * 0.5
        fn = torch.randn(24, 4, 4096, device="cuda", dtype=torch.float32) * 0.1

        yp, rp, res_out = ext.fast_mhc_post_mma_sk64(comb, res, post, x, fn)

        res_f = res.float()
        x_f = x.float()
        cm = comb.view(m, 4, 4)
        # res_ref[m, j, h] = post[m, j] * x[m, h] + sum_i cm[m, i, j] * res[m, i, h]
        res_ref_f = post.unsqueeze(-1) * x_f.unsqueeze(1) + torch.einsum(
            "mij,mih->mjh", cm, res_f
        )
        res_ref_bf16 = res_ref_f.to(torch.bfloat16)
        rp_ref = (res_ref_f * res_ref_f).sum(dim=(1, 2))
        yp_ref = torch.einsum(
            "mjh,njh->mn", res_ref_bf16.float(), fn.to(torch.bfloat16).float()
        )
        assert (res_out - res_ref_bf16).abs().max().item() <= 0.02
        assert (
            rp.sum(dim=0) - rp_ref
        ).abs().max().item() / rp_ref.abs().max().item() < 1e-4
        assert (
            yp.sum(dim=0) - yp_ref
        ).abs().max().item() / yp_ref.abs().max().item() < 2e-3
