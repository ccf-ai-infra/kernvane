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

    def dim(self) -> int:
        return self.ndim

    def element_size(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()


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

    cu = (
        REPO_ROOT / "packages/kernvane-kernels/csrc/c550/c550_decode_ops.cu"
    ).read_text(encoding="utf-8")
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

    cu = (
        REPO_ROOT / "packages/kernvane-kernels/csrc/c550/c550_prefill_ops.cu"
    ).read_text(encoding="utf-8")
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

    cu = (
        REPO_ROOT / "packages/kernvane-kernels/csrc/c550/c550_int8_paged_mqa.cu"
    ).read_text(encoding="utf-8")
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


def test_dsv4_topk_and_gate_linear_guards_and_stale_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decode_ops = _load_module(
        "c550_decode_ops_reuse", "vllm_metax/ops/c550_decode_ops.py"
    )
    monkeypatch.setenv("KERNVANE_C550_FAST_DECODE_OPS", "1")

    called: list[str] = []
    stale_ext = types.SimpleNamespace()
    monkeypatch.setattr(decode_ops, "get_decode_ops_ext", lambda: stale_ext)

    logits = _FakeCudaTensor((6, 384), torch.float32)
    bias = _FakeCudaTensor((384,), torch.float32)
    # Stale .so lacking fast_dsv4_topk_softplus_sqrt returns None cleanly
    assert (
        decode_ops.try_fast_dsv4_topk_softplus_sqrt(
            logits, bias, 6, True, torch.int32, 2.5
        )
        is None
    )

    good_ext = types.SimpleNamespace(
        fast_dsv4_topk_softplus_sqrt=lambda *args: called.append("topk") or ("w", "i")
    )
    monkeypatch.setattr(decode_ops, "get_decode_ops_ext", lambda: good_ext)
    # Eligible shapes: (384, 6), (256, 6), (128, 3)
    for num_experts, topk in [(384, 6), (256, 6), (128, 3)]:
        res = decode_ops.try_fast_dsv4_topk_softplus_sqrt(
            _FakeCudaTensor((6, num_experts), torch.float32),
            _FakeCudaTensor((num_experts,), torch.float32),
            topk,
            True,
            torch.int32,
            2.5,
        )
        assert res == ("w", "i")
    assert len(called) == 3

    # Rejected cases: renormalize=False, unsupported (E, K), bias_vl without input_ids
    assert (
        decode_ops.try_fast_dsv4_topk_softplus_sqrt(
            logits, bias, 6, False, torch.int32, 2.5
        )
        is None
    )
    assert (
        decode_ops.try_fast_dsv4_topk_softplus_sqrt(
            _FakeCudaTensor((6, 128), torch.float32),
            _FakeCudaTensor((128,), torch.float32),
            6,
            True,
            torch.int32,
            2.5,
        )
        is None
    )
    assert (
        decode_ops.try_fast_dsv4_topk_softplus_sqrt(
            logits,
            bias,
            6,
            True,
            torch.int32,
            2.5,
            bias_vl=bias,
            image_sentinel_lo=150000,
        )
        is None
    )

    cu = (
        REPO_ROOT / "packages/kernvane-kernels/csrc/c550/c550_decode_ops.cu"
    ).read_text(encoding="utf-8")
    assert "fast_dsv4_topk_softplus_sqrt_kernel" in cu
    assert 'm.def("fast_dsv4_topk_softplus_sqrt"' in cu
    assert "M >= 4" in cu


def test_gather_int8_576_bf16_guards_and_stale_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefill_ops = _load_module(
        "c550_prefill_ops_reuse", "vllm_metax/ops/c550_prefill_ops.py"
    )
    monkeypatch.setenv("KERNVANE_C550_FAST_PREFILL_OPS", "1")

    out = _FakeCudaTensor((1, 1024, 512), torch.bfloat16)
    k_cache = _FakeCudaTensor((32, 64, 576), torch.int8)
    seq_lens = _FakeCudaTensor((1,), torch.int32)
    bt = _FakeCudaTensor((1, 16), torch.int32)

    # Stale .so lacking launch_c550_gather_int8_576_bf16 must return False cleanly
    monkeypatch.setattr(
        prefill_ops, "get_prefill_ops_lib", lambda: types.SimpleNamespace()
    )
    assert (
        prefill_ops.try_gather_int8_576_bf16_c550(
            out, k_cache, seq_lens, None, bt, 64, 0
        )
        is False
    )

    # Unaligned output stride is rejected
    out_bad = _FakeCudaTensor(
        (1, 1024, 512), torch.bfloat16, strides=(1024 * 514, 514, 1)
    )
    assert (
        prefill_ops.try_gather_int8_576_bf16_c550(
            out_bad, k_cache, seq_lens, None, bt, 64, 0
        )
        is False
    )

    cu = (
        REPO_ROOT / "packages/kernvane-kernels/csrc/c550/c550_prefill_ops.cu"
    ).read_text(encoding="utf-8")
    assert "launch_c550_gather_int8_576_bf16" in cu
    assert "block_in_seq >= bt_cols" in cu


def test_engram_comm_chunking_and_flashmla_sched_cache_source() -> None:
    engram_src = (
        REPO_ROOT / "vllm_metax/models/deepseek_v41/metax/engram.py"
    ).read_text(encoding="utf-8")
    assert "_MACA_ENGRAM_AG_AR_MIN_BYTES = 16 * 1024 * 1024" in engram_src
    assert "_MACA_ENGRAM_AR_FC8_MAX_BYTES = 160 * 1024 * 1024" in engram_src
    assert "def _all_reduce_chunked_fc8(" in engram_src
    assert "def _forward_rotated_a2a_fc8(" in engram_src

    flashmla_src = (
        REPO_ROOT / "vllm_metax/models/deepseek_v41/metax/flashmla.py"
    ).read_text(encoding="utf-8")
    assert "_SHARED_FLASHMLA_SCHED_CACHE" in flashmla_src
    assert "weakref.ref(tile_metadata_own)" in flashmla_src
    assert "_get_indices_all_valid_false" in flashmla_src


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/MACA GPU")
def test_gpu_parity_dsv41_reuse_ops() -> None:
    decode_ops = _load_module(
        "c550_decode_ops_reuse_gpu", "vllm_metax/ops/c550_decode_ops.py"
    )
    prefill_ops = _load_module(
        "c550_prefill_ops_reuse_gpu", "vllm_metax/ops/c550_prefill_ops.py"
    )
    torch.manual_seed(0)

    # 1. fused_gate_linear_fp32 at M=5 (DSpark)
    x = torch.randn(5, 5120, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(384, 5120, device="cuda", dtype=torch.bfloat16) * 0.02
    ref = torch.nn.functional.linear(x.float(), w.float())
    out = decode_ops.fused_gate_linear_fp32(x, w)
    assert (ref - out).abs().max().item() < 1e-4

    # 2. fast_dsv4_topk_softplus_sqrt parity against torch reference
    logits = torch.randn(6, 384, device="cuda", dtype=torch.float32) * 0.5
    bias = torch.randn(384, device="cuda", dtype=torch.float32) * 0.2
    res = decode_ops.try_fast_dsv4_topk_softplus_sqrt(
        logits, bias, 6, True, torch.int32, 2.5
    )
    if res is not None:
        w_out, i_out = res
        scores = torch.sqrt(torch.nn.functional.softplus(logits))
        _, ref_idx = torch.topk(scores + bias, 6, dim=-1, sorted=True)
        ref_w = scores.gather(1, ref_idx)
        ref_w = ref_w / (ref_w.sum(dim=-1, keepdim=True) + 1e-20) * 2.5
        assert torch.equal(ref_idx.to(torch.int32), i_out)
        assert (ref_w - w_out).abs().max().item() < 1e-5

    # 3. c550_gather_int8_576_bf16 bit-exact parity
    bs = 64
    num_blocks = 8
    kv_cache = torch.randint(
        -127, 128, (num_blocks, bs, 576), device="cuda", dtype=torch.int8
    )
    scales = torch.rand((num_blocks, bs, 16), device="cuda", dtype=torch.float32) * 0.05
    kv_cache.view(num_blocks, bs * 576)[:, bs * 512 :] = scales.view(torch.int8).view(
        num_blocks, bs * 64
    )
    bt = torch.tensor([[3, 1, 5, 0]], device="cuda", dtype=torch.int32)
    seq_lens = torch.tensor([200], device="cuda", dtype=torch.int32)
    out_new = torch.empty((1, 200, 512), device="cuda", dtype=torch.bfloat16)
    if prefill_ops.try_gather_int8_576_bf16_c550(
        out_new, kv_cache, seq_lens, None, bt, bs, 0
    ):
        for t in range(200):
            blk = int(bt[0, t // bs].item())
            pos = t % bs
            vals = kv_cache.view(num_blocks, bs * 576)[blk, pos * 512 : (pos + 1) * 512]
            sc = scales[blk, pos].repeat_interleave(32)
            ref_row = (vals.float() * sc).to(torch.bfloat16)
            assert torch.equal(out_new[0, t], ref_row)


def test_round2_round3_guards_and_stale_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    decode_ops = _load_module("c550_decode_ops_r3", "vllm_metax/ops/c550_decode_ops.py")
    prefill_ops = _load_module(
        "c550_prefill_ops_r3", "vllm_metax/ops/c550_prefill_ops.py"
    )
    monkeypatch.setenv("KERNVANE_C550_FAST_DECODE_OPS", "1")
    monkeypatch.setenv("KERNVANE_C550_FAST_PREFILL_OPS", "1")
    monkeypatch.setenv("KERNVANE_C550_MHC_PREFILL_MMA", "1")
    monkeypatch.setenv("KERNVANE_C550_FAST_HADAMARD", "1")

    # 1. Decode mHC covers M up to 256 (eliminating M in (64, 256) dead zone)
    assert decode_ops.MAX_FAST_MHC_DECODE_M >= 256
    assert (
        decode_ops.can_use_fast_mhc_post_mma_sk64(
            _FakeCudaTensor((128, 4, 4), torch.float32),
            _FakeCudaTensor((128, 4, 5120), torch.bfloat16),
            _FakeCudaTensor((128, 4), torch.float32),
            _FakeCudaTensor((128, 5120), torch.bfloat16),
            _FakeCudaTensor((24, 4 * 5120), torch.float32),
            num_tokens=128,
            hc_mult=4,
            hidden_size=5120,
            mix_size=24,
        )
        is True
    )

    # 2. Stale .so guards for all new Round 2/3 prefill & decode entrypoints
    monkeypatch.setattr(
        prefill_ops, "get_prefill_ops_lib", lambda: types.SimpleNamespace()
    )
    monkeypatch.setattr(prefill_ops, "_is_c550_device", lambda _d: True)
    monkeypatch.setattr(
        decode_ops, "get_decode_ops_ext", lambda: types.SimpleNamespace()
    )

    assert (
        prefill_ops.try_composite_hadamard_bf16_c550(
            _FakeCudaTensor((8, 5120), torch.bfloat16),
            _FakeCudaTensor((5120,), torch.int8),
            _FakeCudaTensor((40, 40), torch.float32),
            inverse=True,
            k=40,
            p=128,
        )
        is None
    )
    assert (
        prefill_ops.try_kv_rope_quant_insert_int8_c550(
            _FakeCudaTensor((8, 512), torch.bfloat16),
            _FakeCudaTensor((4, 64, 576), torch.int8),
            _FakeCudaTensor((8,), torch.int64),
            _FakeCudaTensor((8,), torch.int64),
            _FakeCudaTensor((128, 64), torch.float32),
            64,
            1,
        )
        is False
    )
    assert (
        prefill_ops.try_hc_prenorm_gemm_bf16_c550(
            _FakeCudaTensor((8, 5120), torch.bfloat16),
            _FakeCudaTensor((24, 5120), torch.float32),
            _FakeCudaTensor((16, 8, 24), torch.float32),
            _FakeCudaTensor((16, 8), torch.float32),
            16,
        )
        is False
    )
    assert (
        decode_ops.try_fused_dsv4_gate_topk_softplus_sqrt(
            _FakeCudaTensor((8, 5120), torch.bfloat16),
            _FakeCudaTensor((384, 5120), torch.bfloat16),
            _FakeCudaTensor((384,), torch.float32),
            6,
            True,
            torch.int32,
            2.5,
        )
        is None
    )

    # 3. Packing layout for universal HC prenorm GEMM
    packed = prefill_ops.pack_hc_prenorm_fn_bf16_mma(
        torch.randn(24, 5120, dtype=torch.float32)
    )
    assert packed.shape == (40, 2, 2, 4, 4, 16, 4)
    assert packed.dtype == torch.bfloat16
    assert packed.is_contiguous()

    # 4. Source contracts for FlashMLA sched_key, o_proj, MoE router, Engram
    swa_src = (
        REPO_ROOT / "vllm_metax/v1/attention/backends/mla/sparse_swa.py"
    ).read_text(encoding="utf-8")
    assert "has_replay_start: bool = False" in swa_src

    flashmla_src = (
        REPO_ROOT / "vllm_metax/models/deepseek_v41/metax/flashmla.py"
    ).read_text(encoding="utf-8")
    assert 'getattr(swa_metadata, "has_replay_start", False)' in flashmla_src
    assert "_c550_decode_global_topk_cache" in flashmla_src

    o_proj_src = (
        REPO_ROOT / "vllm_metax/models/deepseek_v4/metax/ops/o_proj_metax.py"
    ).read_text(encoding="utf-8")
    assert "if n_groups == 1:" in o_proj_src
    assert "torch.nn.functional.linear(" in o_proj_src

    dsv4_model_src = (
        REPO_ROOT / "vllm_metax/models/deepseek_v4/metax/model.py"
    ).read_text(encoding="utf-8")
    assert "not parallel_config.enable_expert_parallel" in dsv4_model_src

    engram_src = (
        REPO_ROOT / "vllm_metax/models/deepseek_v41/metax/engram.py"
    ).read_text(encoding="utf-8")
    assert "def _is_maca_engram_thp_enabled(" in engram_src
    assert "def _is_kernel_madv_collapse_supported(" in engram_src
    assert "self.embed(hash_ids)" in engram_src

    decode_cu = (
        REPO_ROOT / "packages/kernvane-kernels/csrc/c550/c550_decode_ops.cu"
    ).read_text(encoding="utf-8")
    assert (
        "template <bool HAS_CLAMP, int VEC_ITERS, bool HAS_TAIL = false>" in decode_cu
    )
    assert "fused_dsv4_gate_topk_softplus_sqrt" in decode_cu

    prefill_cu = (
        REPO_ROOT / "packages/kernvane-kernels/csrc/c550/c550_prefill_ops.cu"
    ).read_text(encoding="utf-8")
    assert "launch_c550_composite_hadamard_bf16" in prefill_cu
    assert "launch_c550_kv_rope_quant_insert_int8" in prefill_cu
    assert "launch_c550_hc_prenorm_gemm_bf16" in prefill_cu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/MACA GPU")
def test_gpu_parity_round2_round3_c550_ops() -> None:
    decode_ops = _load_module(
        "c550_decode_ops_r3_gpu", "vllm_metax/ops/c550_decode_ops.py"
    )
    prefill_ops = _load_module(
        "c550_prefill_ops_r3_gpu", "vllm_metax/ops/c550_prefill_ops.py"
    )
    torch.manual_seed(42)

    # 1. Composite Hadamard BF16 (forward & inverse, K=1 and K=40)
    def _fwht_matrix(p: int, device: torch.device) -> torch.Tensor:
        h = torch.ones((1, 1), device=device, dtype=torch.float32)
        while h.shape[0] < p:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        return h

    for k_dim, p_dim, inv in [(40, 128, True), (5, 64, False), (1, 256, True)]:
        n_dim = k_dim * p_dim
        x = torch.randn((17, n_dim), device="cuda", dtype=torch.bfloat16) * 0.5
        sign = torch.where(
            torch.rand((n_dim,), device="cuda") > 0.5,
            torch.ones((n_dim,), device="cuda", dtype=torch.int8),
            -torch.ones((n_dim,), device="cuda", dtype=torch.int8),
        )
        q_mat, _ = torch.linalg.qr(
            torch.randn((k_dim, k_dim), device="cuda", dtype=torch.float32)
        )
        hk = q_mat.contiguous() * (k_dim**0.5)
        out = prefill_ops.try_composite_hadamard_bf16_c550(
            x, sign, hk, inverse=inv, k=k_dim, p=p_dim
        )
        if out is not None:
            hp = _fwht_matrix(p_dim, x.device)
            xf = x.float()
            sf = sign.float()
            scale = n_dim**-0.5
            if not inv:
                t = (xf * sf).view(-1, k_dim, p_dim)
                t = torch.matmul(t, hp.t())
                ref = torch.einsum("mkp,kl->mlp", t, hk).reshape(-1, n_dim) * scale
            else:
                t = xf.view(-1, k_dim, p_dim)
                t = torch.matmul(t, hp.t())
                ref = torch.einsum("mkp,lk->mlp", t, hk).reshape(-1, n_dim) * scale * sf
            cos = torch.nn.functional.cosine_similarity(
                out.float().flatten(), ref.flatten(), dim=0
            ).item()
            assert cos > 0.9999

    # 2. KV RoPE + per-32 INT8 quant + 576B paged insert
    for cs_dtype in (torch.float32, torch.bfloat16):
        for idx_dtype in (torch.int64, torch.int32):
            for ratio in (1, 2):
                num_tok = 19
                bs = 64
                kv = torch.randn((num_tok, 512), device="cuda", dtype=torch.bfloat16)
                positions = torch.arange(num_tok, device="cuda", dtype=idx_dtype) * 3
                cos_sin = torch.randn((128, 64), device="cuda", dtype=cs_dtype)
                slot_map = torch.arange(num_tok, device="cuda", dtype=idx_dtype)
                k_cache = torch.zeros((4, bs, 576), device="cuda", dtype=torch.int8)
                ok = prefill_ops.try_kv_rope_quant_insert_int8_c550(
                    kv, k_cache, slot_map, positions, cos_sin, bs, ratio
                )
                if ok:
                    for t in range(num_tok):
                        pos = int(positions[t].item())
                        if ratio > 1:
                            pos = (pos // ratio) * ratio
                        slot = int(slot_map[t].item())
                        blk, off = divmod(slot, bs)
                        row = kv[t].float().clone()
                        cs = cos_sin[pos].float()
                        c, s = cs[:32], cs[32:64]
                        x0, x1 = row[448:512:2].clone(), row[449:512:2].clone()
                        row[448:512:2] = x0 * c - x1 * s
                        row[449:512:2] = x1 * c + x0 * s
                        groups = row.view(16, 32)
                        sc_ref = (groups.abs().amax(dim=-1) / 127.0).clamp_min(1e-12)
                        q_ref = torch.clamp(
                            torch.round(groups / sc_ref[:, None]), -127, 127
                        ).to(torch.int8)
                        flat_blk = k_cache.view(4, bs * 576)[blk]
                        q_got = flat_blk[off * 512 : (off + 1) * 512].view(16, 32)
                        sc_got = flat_blk[
                            bs * 512 + off * 64 : bs * 512 + (off + 1) * 64
                        ].view(torch.float32)
                        assert (q_got.int() - q_ref.int()).abs().max().item() <= 1
                        assert (
                            (sc_got - sc_ref).abs() / sc_ref.clamp_min(1e-6)
                        ).max().item() < 1e-3

    # 3. Universal HC prenorm GEMM + sqrsum
    for m_dim, k_dim, n_splits in [(6, 5120, 16), (40, 20480, 16), (128, 4096, 4)]:
        x = torch.randn((m_dim, k_dim), device="cuda", dtype=torch.bfloat16) * 0.5
        fn = torch.randn((24, k_dim), device="cuda", dtype=torch.float32) * 0.05
        mixes = torch.empty((n_splits, m_dim, 24), device="cuda", dtype=torch.float32)
        sqr = torch.empty((n_splits, m_dim), device="cuda", dtype=torch.float32)
        if prefill_ops.try_hc_prenorm_gemm_bf16_c550(x, fn, mixes, sqr, n_splits):
            ref_mix = x.float() @ fn.t()
            ref_sqr = (x.float() ** 2).sum(dim=-1)
            cos = torch.nn.functional.cosine_similarity(
                mixes.sum(0).flatten(), ref_mix.flatten(), dim=0
            ).item()
            sqr_rel = (
                ((sqr.sum(0) - ref_sqr).abs() / ref_sqr.clamp_min(1e-6)).max().item()
            )
            assert cos > 0.9999
            assert sqr_rel < 1e-5

    # 4. Generalized Wave64 silu_mul_int8_quant for non-512-multiple widths (D=288)
    ext = decode_ops.get_decode_ops_ext()
    if ext is not None:
        for d_dim in (288, 384, 576):
            for lim in (0.0, 7.0):
                gu = torch.randn((64, 2 * d_dim), device="cuda", dtype=torch.bfloat16)
                q, sc = ext.fused_silu_mul_clamp_int8_quant(gu, lim, 256)
                g, u = gu[:, :d_dim].float(), gu[:, d_dim:].float()
                if lim > 0.0:
                    g = torch.clamp(g, max=lim)
                    u = torch.clamp(u, min=-lim, max=lim)
                ref = torch.nn.functional.silu(g) * u
                ref_sc = (ref.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
                ref_q = torch.clamp(torch.round(ref / ref_sc), -127, 127).to(torch.int8)
                assert (q.int() - ref_q.int()).abs().max().item() <= 1
                assert (
                    (sc - ref_sc).abs() / ref_sc.clamp_min(1e-6)
                ).max().item() < 1e-4

    # 5. Fused gate + topk_softplus_sqrt (SK=4 / SK=8)
    for m_dim, n_exp, topk in [(6, 384, 6), (40, 384, 6), (6, 128, 3)]:
        x = torch.randn((m_dim, 5120), device="cuda", dtype=torch.bfloat16)
        w = torch.randn((n_exp, 5120), device="cuda", dtype=torch.bfloat16) * 0.02
        b = torch.randn((n_exp,), device="cuda", dtype=torch.float32) * 0.2
        res = decode_ops.try_fused_dsv4_gate_topk_softplus_sqrt(
            x, w, b, topk, True, torch.int32, 2.5
        )
        if res is not None:
            w_out, i_out = res
            logits = torch.nn.functional.linear(x.float(), w.float())
            scores = torch.sqrt(torch.nn.functional.softplus(logits))
            _, ref_idx = torch.topk(scores + b, topk, dim=-1, sorted=True)
            ref_w = scores.gather(1, ref_idx)
            ref_w = ref_w / (ref_w.sum(dim=-1, keepdim=True) + 1e-20) * 2.5
            assert torch.equal(ref_idx.to(torch.int32), i_out)
            assert (ref_w - w_out).abs().max().item() < 1e-4
