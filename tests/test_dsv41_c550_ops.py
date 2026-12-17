# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit and GPU parity tests for MetaX C550 ops migrated to DeepSeek-V4.1."""

from __future__ import annotations

import importlib.util
import types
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

    def contiguous(self) -> _FakeCudaTensor:
        return self

    def stride(self, dim: int | None = None):
        return self._strides if dim is None else self._strides[dim]


def test_decode_mhc_supports_h4096_and_h5120_and_guards_stale_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decode_ops = _load_module(
        "c550_decode_ops_dsv41", "vllm_metax/ops/c550_decode_ops.py"
    )
    monkeypatch.setenv("KERNVANE_C550_FAST_DECODE_OPS", "1")
    monkeypatch.setenv("KERNVANE_C550_FAST_MHC_DECODE", "1")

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

    # Stale .so lacking fast_mhc_post_mma_h must refuse H=5120 and keep H=4096
    called: list[str] = []
    stale_ext = types.SimpleNamespace(
        fast_mhc_post_mma_sk64=lambda *_args: called.append("sk64") or ("y", "r", "o")
    )
    monkeypatch.setattr(decode_ops, "get_decode_ops_ext", lambda: stale_ext)

    def _call(hidden_size: int):
        return decode_ops.try_fast_mhc_post_mma_sk64(
            _FakeCudaTensor((8, 4, 4), torch.float32),
            _FakeCudaTensor((8, 4, hidden_size), torch.bfloat16),
            _FakeCudaTensor((8, 4), torch.float32),
            _FakeCudaTensor((8, hidden_size), torch.bfloat16),
            _FakeCudaTensor((24, 4 * hidden_size), torch.float32),
            num_tokens=8,
            hc_mult=4,
            hidden_size=hidden_size,
            mix_size=24,
        )

    assert _call(5120) is None
    assert called == []
    assert _call(4096) == ("y", "r", "o")
    assert called == ["sk64"]

    cu = (REPO_ROOT / "vllm_metax/ops/csrc/c550_decode_ops.cu").read_text(
        encoding="utf-8"
    )
    assert "fast_mhc_fused_post_mma_sk64_dropin_kernel<4096, 64>" in cu
    assert "fast_mhc_fused_post_mma_sk64_dropin_kernel<5120, 80>" in cu
    assert 'm.def("fast_mhc_post_mma_h"' in cu


def test_prefill_mhc_supports_h5120_and_stale_so_configure() -> None:
    prefill_ops = _load_module(
        "c550_prefill_ops_dsv41", "vllm_metax/ops/c550_prefill_ops.py"
    )
    for num_tokens, expected_sk in [
        (256, 20),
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
    assert prefill_ops._FN_PACKED_CACHE_LIMIT >= 256

    # _configure_lib must not raise on older .so without launch_c550_mhc_prefill_fused_h
    stub_syms = [
        "launch_c550_mhc_prefill_fused",
        "launch_c550_bitmap_plan",
        "launch_c550_bitmap_pack_and_remap",
        "launch_c550_gather_int8_656_bf16",
        "launch_c550_merge_mha_segments",
        "launch_c550_sparse_mla_prefill_int8_nope",
        "launch_c550_quant_pack_int8_scale",
        "launch_c550_unpack_int8_scale",
        "launch_c550_quant_pack_int8_moe",
        "launch_c550_unpack_int8_moe",
    ]
    stale_lib = types.SimpleNamespace(**{s: types.SimpleNamespace() for s in stub_syms})
    prefill_ops._configure_lib(stale_lib)
    assert not hasattr(stale_lib, "launch_c550_mhc_prefill_fused_h")

    cu = (REPO_ROOT / "vllm_metax/ops/csrc/c550_prefill_ops.cu").read_text(
        encoding="utf-8"
    )
    assert "launch_c550_mhc_prefill_fused_h" in cu
    assert "mhc_prefill_fused_h128_sk_kernel<5120, 20>" in cu


def test_int8_paged_mqa_supports_block_kv_32_and_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mqa = _load_module(
        "c550_int8_paged_mqa_dsv41", "vllm_metax/ops/c550_int8_paged_mqa.py"
    )
    monkeypatch.setattr(mqa, "_is_xcore1000_device", lambda _dev: True)
    monkeypatch.setenv("KERNVANE_C550_FAST_DECODE_OPS", "1")
    monkeypatch.setenv("KERNVANE_C550_FAST_PAGED_MQA_NEXTN", "1")

    def _make(
        block_kv: int,
        next_n: int,
        heads: int = 32,
        with_indices: bool = False,
        kv_stride0: int | None = None,
    ):
        batch = 4
        rows = batch * next_n
        q = _FakeCudaTensor((batch, next_n, heads, 128), torch.int8)
        stride0 = kv_stride0 if kv_stride0 is not None else block_kv * 132 * 3
        kv = _FakeCudaTensor(
            (64, block_kv, 1, 132),
            torch.int8,
            strides=(stride0, 132, 132, 1),
        )
        w = _FakeCudaTensor((rows, heads), torch.float32)
        ctx = _FakeCudaTensor((batch, next_n), torch.int32)
        bt = _FakeCudaTensor((batch, 512), torch.int32)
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

    # Unaligned stride(0) (not 16B-aligned for uint4 loads) is rejected
    q_u, kv_u, w_u, ctx_u, bt_u, _ = _make(32, 1, kv_stride0=32 * 132 + 4)
    assert (
        mqa.can_use_fast_int8_paged_mqa_logits(q_u, kv_u, w_u, ctx_u, bt_u, 16384)
        is False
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
    assert "page_idx < bt_cols" in cu
    assert "while (true)" not in cu
    assert "atomicCAS" not in cu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/MACA GPU")
def test_gpu_parity_dsv41_mhc_and_paged_mqa_bs32() -> None:
    decode_ops = _load_module(
        "c550_decode_ops_gpu", "vllm_metax/ops/c550_decode_ops.py"
    )
    prefill_ops = _load_module(
        "c550_prefill_ops_gpu", "vllm_metax/ops/c550_prefill_ops.py"
    )
    mqa = _load_module(
        "c550_int8_paged_mqa_gpu", "vllm_metax/ops/c550_int8_paged_mqa.py"
    )

    torch.manual_seed(0)
    hidden = 5120
    fn = torch.randn(24, 4 * hidden, device="cuda", dtype=torch.float32) * 0.02

    def _ref_mhc(comb, res, post, x):
        out = (
            torch.einsum("mij,mih->mjh", comb, res.float())
            + post.view(-1, 4, 1) * x.float().unsqueeze(1)
        ).to(torch.bfloat16)
        flat = out.float().reshape(res.shape[0], -1)
        return out, flat @ fn.T, (flat * flat).sum(dim=-1)

    # Decode mHC H=5120 SK=80
    for m_tok in (1, 16):
        comb = torch.randn(m_tok, 4, 4, device="cuda", dtype=torch.float32) * 0.25
        res = torch.randn(m_tok, 4, hidden, device="cuda", dtype=torch.bfloat16)
        post = torch.randn(m_tok, 4, device="cuda", dtype=torch.float32) * 0.25
        x = torch.randn(m_tok, hidden, device="cuda", dtype=torch.bfloat16)
        out = decode_ops.try_fast_mhc_post_mma_sk64(
            comb,
            res,
            post,
            x,
            fn,
            num_tokens=m_tok,
            hc_mult=4,
            hidden_size=hidden,
            mix_size=24,
        )
        if out is not None:
            yp, rp, res_out = out
            ref_res, ref_mix, ref_sq = _ref_mhc(comb, res, post, x)
            assert yp.shape[0] == 80
            assert (res_out.float() - ref_res.float()).abs().max().item() < 0.05
            assert (yp.sum(0) - ref_mix).abs().max().item() / (
                ref_mix.abs().max().item() + 1e-6
            ) < 0.02
            assert (rp.sum(0) - ref_sq).abs().max().item() / (
                ref_sq.abs().max().item() + 1e-6
            ) < 0.01

    # Prefill mHC H=5120
    for m_tok in (256, 1024):
        comb = torch.randn(m_tok, 4, 4, device="cuda", dtype=torch.float32) * 0.25
        res = torch.randn(m_tok, 4, hidden, device="cuda", dtype=torch.bfloat16)
        post = torch.randn(m_tok, 4, 1, device="cuda", dtype=torch.float32) * 0.25
        x = torch.randn(m_tok, hidden, device="cuda", dtype=torch.bfloat16)
        out = prefill_ops.try_mhc_post_and_prenorm_c550(comb, res, post, x, fn)
        if out is not None:
            res_out, mixes, sqr = out
            ref_res, ref_mix, ref_sq = _ref_mhc(comb, res, post, x)
            assert (res_out.float() - ref_res.float()).abs().max().item() < 0.05
            assert (mixes[0] - ref_mix).abs().max().item() / (
                ref_mix.abs().max().item() + 1e-6
            ) < 0.02
            assert (sqr[0] - ref_sq).abs().max().item() / (
                ref_sq.abs().max().item() + 1e-6
            ) < 0.01

    # INT8 paged MQA block_kv=32 (strided + clean_logits + bt_cols bounds)
    bs = 32
    num_blocks = 12
    q = torch.randint(-12, 12, (2, 1, 32, 128), dtype=torch.int8, device="cuda")
    kv_vals = torch.randint(
        -12, 12, (num_blocks, bs, 128), dtype=torch.int8, device="cuda"
    )
    kv_scales = (
        torch.rand((num_blocks, bs), dtype=torch.float32, device="cuda") * 0.5 + 0.1
    )
    slab = torch.zeros((num_blocks, 3, bs * 132), dtype=torch.int8, device="cuda")
    slab[:, 1, : bs * 128] = kv_vals.view(num_blocks, -1)
    slab[:, 1, bs * 128 :].view(torch.float32)[:] = kv_scales
    kv_strided = slab[:, 1, :].as_strided(
        (num_blocks, bs, 1, 132), (slab.stride(0), 132, 132, 1)
    )
    w = torch.rand((2, 32), dtype=torch.float32, device="cuda")
    ctx = torch.tensor([[bs * 3 + 7], [bs * 2 + 11]], dtype=torch.int32, device="cuda")
    bt = torch.tensor([[5, 2, 7, 1], [9, 4, 8, 0]], dtype=torch.int32, device="cuda")
    out = mqa.try_fast_int8_paged_mqa_logits(
        q, kv_strided, w, ctx, bt, bs * 6, clean_logits=True
    )
    if out is not None:
        for b in range(2):
            cl = int(ctx[b, 0].item())
            k_flat = torch.cat([kv_vals[blk].float() for blk in bt[b].tolist()], dim=0)
            s_flat = torch.cat([kv_scales[blk] for blk in bt[b].tolist()], dim=0)
            ref = (torch.relu(q[b, 0].float() @ k_flat[:cl].T) * w[b, :, None]).sum(
                dim=0
            ) * s_flat[:cl]
            assert (out[b, :cl] - ref).abs().max().item() < 1e-2
            assert torch.isneginf(out[b, cl:]).all()
