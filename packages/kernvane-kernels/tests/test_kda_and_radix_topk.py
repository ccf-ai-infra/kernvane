# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit and C550 GPU correctness tests for wave64_radix_topk and kda_decode_fused."""

from __future__ import annotations

import pytest
import torch

import kernvane_kernels as kk
from kernvane_kernels.runtime.arch import get_arch_info


def test_public_exports_present() -> None:
    expected = [
        "can_use_int8_paged_mqa_logits",
        "try_int8_paged_mqa_logits",
        "can_use_wave64_radix_topk",
        "try_wave64_radix_topk",
        "select_kda_decode_mode",
        "can_use_kda_decode_fused",
        "try_kda_decode_fused",
    ]
    for name in expected:
        assert hasattr(kk, name), f"Missing public export: {name}"


def test_kda_decode_routing_policy() -> None:
    assert kk.select_kda_decode_mode(16, 8, 4) == "mk3in1"
    assert kk.select_kda_decode_mode(10, 8, 4) == "mk3in1"
    assert kk.select_kda_decode_mode(1, 8, 1) == "splitv"
    assert kk.select_kda_decode_mode(4, 8, 1) == "splitv"
    assert kk.select_kda_decode_mode(1, 8, 4) is None
    assert kk.select_kda_decode_mode(4, 8, 4) is None
    assert kk.select_kda_decode_mode(0, 8, 1) is None
    assert kk.select_kda_decode_mode(1, 8, 9) is None


def test_cpu_tensors_rejected_cleanly() -> None:
    logits = torch.randn(4, 32768)
    sl = torch.full((1, 4), 32768, dtype=torch.int32)
    out = torch.empty((4, 512), dtype=torch.int32)
    assert not kk.can_use_wave64_radix_topk(logits, sl, out, 512, 4)
    assert not kk.try_wave64_radix_topk(logits, sl, out, 512, next_n=4)


def _require_c550() -> None:
    if not torch.cuda.is_available() or not get_arch_info().is_xcore1000:
        pytest.skip("MetaX C550 (xcore1000) GPU required")


def test_c550_wave64_radix_topk_exact_and_cudagraph() -> None:
    _require_c550()
    torch.manual_seed(0)
    device = "cuda"
    logits = torch.randn((4, 65536), dtype=torch.float32, device=device)
    sl = torch.full((1, 4), 65536, dtype=torch.int32, device=device)
    out = torch.empty((4, 512), dtype=torch.int32, device=device)

    assert kk.try_wave64_radix_topk(logits, sl, out, 512, next_n=4)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        assert kk.try_wave64_radix_topk(logits, sl, out, 512, next_n=4)
    for _ in range(3):
        logits.normal_()
        g.replay()
        torch.cuda.synchronize()
        ref_v, _ = torch.topk(logits[0], 512)
        got_v = logits[0][out[0].long()]
        assert len(set(out[0].cpu().tolist())) == 512
        assert float(got_v.min()) >= float(ref_v[-1])


def test_c550_kda_decode_noncontig_conv_idx() -> None:
    """Regression: spec conv_indices = state_indices[:, 0] has stride(0) > 1."""
    _require_c550()
    torch.manual_seed(7)
    device = "cuda"
    n_seqs, num_heads, head_dim = 12, 8, 128
    t_seq, max_k, width = 4, 4, 4
    state_len = (width - 1) + max_k
    dim = 3 * num_heads * head_dim
    num_blocks = 128

    s_idx = torch.arange(
        1, 1 + n_seqs * (max_k + 1), dtype=torch.int32, device=device
    ).view(n_seqs, max_k + 1)
    c_idx_nc = s_idx[:, 0]
    assert c_idx_nc.stride(0) == max_k + 1
    c_idx_c = c_idx_nc.contiguous()

    cu_sl = torch.arange(
        0, (n_seqs + 1) * t_seq, t_seq, dtype=torch.int32, device=device
    )
    n_acc = torch.tensor(
        [(i % t_seq) + 1 for i in range(n_seqs)], dtype=torch.int32, device=device
    )
    qkv = torch.randn((n_seqs * t_seq, dim), dtype=torch.bfloat16, device=device) * 0.2
    conv_w = torch.randn((dim, width), dtype=torch.bfloat16, device=device) * 0.2
    g1 = (
        torch.randn(
            (1, n_seqs * t_seq, num_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.2
    )
    g2 = (
        torch.randn(
            (n_seqs * t_seq, num_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.2
    )
    beta = (
        torch.randn((1, n_seqs * t_seq, num_heads), dtype=torch.bfloat16, device=device)
        * 0.2
    )
    onorm_w = torch.ones((head_dim,), dtype=torch.bfloat16, device=device)
    a_log = torch.zeros((num_heads,), dtype=torch.float32, device=device)
    dt_bias = torch.zeros((num_heads * head_dim,), dtype=torch.bfloat16, device=device)

    cs_a = (
        torch.randn((num_blocks, dim, state_len), dtype=torch.bfloat16, device=device)
        * 0.2
    )
    cs_b = cs_a.clone()
    h_a = (
        torch.randn(
            (num_blocks, num_heads, head_dim, head_dim),
            dtype=torch.float32,
            device=device,
        )
        * 0.1
    )
    h_b = h_a.clone()
    out_a = torch.empty(
        (n_seqs * t_seq, num_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    out_b = torch.empty_like(out_a)

    assert kk.try_kda_decode_fused(
        qkv,
        cs_a,
        conv_w,
        g1,
        g2,
        beta,
        onorm_w,
        out_a,
        h_a,
        s_idx,
        c_idx_c,
        a_log,
        dt_bias,
        num_seqs=n_seqs,
        t_seq=t_seq,
        num_heads=num_heads,
        scale=head_dim**-0.5,
        cu_seqlens=cu_sl,
        num_accepted=n_acc,
        is_spec=True,
    )
    assert kk.try_kda_decode_fused(
        qkv,
        cs_b,
        conv_w,
        g1,
        g2,
        beta,
        onorm_w,
        out_b,
        h_b,
        s_idx,
        c_idx_nc,
        a_log,
        dt_bias,
        num_seqs=n_seqs,
        t_seq=t_seq,
        num_heads=num_heads,
        scale=head_dim**-0.5,
        cu_seqlens=cu_sl,
        num_accepted=n_acc,
        is_spec=True,
    )
    assert torch.equal(out_a, out_b)
    assert torch.equal(cs_a, cs_b)
    assert torch.equal(h_a, h_b)
