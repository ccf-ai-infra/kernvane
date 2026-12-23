# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for MetaX C550 MX-GQA-K8V4 (208B@D128 / 416B@D256) paged KV ops."""

from __future__ import annotations

import math

import pytest
import torch

from kernvane_kernels.ops.mx_gqa_k8v4 import (
    mx_gqa_k8v4_dequant_kv,
    mx_gqa_k8v4_paged_decode,
    mx_gqa_k8v4_paged_qpack,
    mx_gqa_k8v4_slot_bytes,
    mx_gqa_k8v4_write,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires MetaX/CUDA GPU"
)


def _ref_quant_dequant_k8v4(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact bit-matched reference for per-32 symmetric K8 + V4 with BF16 scales."""
    T, H, D = k.shape
    kf = k.float().view(T, H, D // 32, 32)
    k_sc = (
        (kf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0)
        .to(torch.bfloat16)
        .float()
    )
    kq = torch.clamp(torch.round(kf / k_sc), -127, 127)
    k_rec = (kq * k_sc).view(T, H, D).to(torch.bfloat16)

    vf = v.float().view(T, H, D // 32, 32)
    v_sc = (
        (vf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0)
        .to(torch.bfloat16)
        .float()
    )
    vq = torch.clamp(torch.round(vf / v_sc), -7, 7)
    v_rec = (vq * v_sc).view(T, H, D).to(torch.bfloat16)
    return k_rec, v_rec


def _ref_gqa_attn(
    q: torch.Tensor,
    k_rec: torch.Tensor,
    v_rec: torch.Tensor,
    cu_seqlens_k: list[int],
    scale: float,
    sliding_window: int = -1,
) -> torch.Tensor:
    B, H_q, D = q.shape
    H_kv = k_rec.shape[1]
    G = H_q // H_kv
    out = torch.zeros_like(q)
    for b in range(B):
        s0, s1 = cu_seqlens_k[b], cu_seqlens_k[b + 1]
        if s1 <= s0:
            continue
        if sliding_window > 0 and (s1 - s0) > sliding_window:
            s0 = s1 - sliding_window
        kb = k_rec[s0:s1].float().repeat_interleave(G, dim=1)  # [L, H_q, D]
        vb = v_rec[s0:s1].float().repeat_interleave(G, dim=1)
        qb = q[b].float()  # [H_q, D]
        logits = torch.einsum("hd,lhd->hl", qb, kb) * scale
        probs = torch.softmax(logits, dim=-1)
        out[b] = torch.einsum("hl,lhd->hd", probs, vb).to(torch.bfloat16)
    return out


@pytest.mark.parametrize("head_dim", [128, 256])
def test_write_and_dequant_roundtrip(head_dim: int):
    torch.manual_seed(0)
    device = torch.device("cuda")
    block_size = 16
    num_blocks = 32
    num_kv_heads = 8
    slot_bytes = mx_gqa_k8v4_slot_bytes(head_dim)
    kv_cache = torch.zeros(
        (num_blocks, block_size, num_kv_heads, slot_bytes),
        dtype=torch.uint8,
        device=device,
    )

    seq_lens = [37, 19, 64]
    total_k = sum(seq_lens)
    k = torch.randn(
        (total_k, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    v = torch.randn(
        (total_k, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
    )

    # Non-contiguous shuffled blocks
    perm = torch.randperm(num_blocks, device=device, dtype=torch.int32)
    max_blks = 6
    block_table = torch.zeros(
        (len(seq_lens), max_blks), dtype=torch.int32, device=device
    )
    slots = []
    blk_cursor = 0
    for r, L in enumerate(seq_lens):
        n_b = (L + block_size - 1) // block_size
        for bi in range(n_b):
            phys = int(perm[blk_cursor].item())
            blk_cursor += 1
            block_table[r, bi] = phys
            for off in range(min(block_size, L - bi * block_size)):
                slots.append(phys * block_size + off)

    slot_mapping = torch.tensor(slots, dtype=torch.int64, device=device)
    mx_gqa_k8v4_write(k, v, kv_cache, slot_mapping)

    cu_k = torch.tensor([0, 37, 56, 120], dtype=torch.int32, device=device)
    k_dq, v_dq = mx_gqa_k8v4_dequant_kv(kv_cache, block_table, cu_k, total_k, head_dim)
    k_ref, v_ref = _ref_quant_dequant_k8v4(k, v)

    # Bit-matched against BF16-scale quantized reference (allow rare .5 tie bin flip)
    assert (
        torch.nn.functional.cosine_similarity(
            k_dq.float().flatten(), k_ref.float().flatten(), dim=0
        )
        > 0.99999
    )
    assert (
        torch.nn.functional.cosine_similarity(
            v_dq.float().flatten(), v_ref.float().flatten(), dim=0
        )
        > 0.9999
    )
    assert (k_dq.float() - k_ref.float()).abs().mean().item() < 1e-4
    assert (v_dq.float() - v_ref.float()).abs().mean().item() < 5e-4
    cos_k = torch.nn.functional.cosine_similarity(
        k_dq.float().flatten(), k.float().flatten(), dim=0
    )
    cos_v = torch.nn.functional.cosine_similarity(
        v_dq.float().flatten(), v.float().flatten(), dim=0
    )
    assert cos_k > 0.9995, f"cos_k={cos_k}"
    assert cos_v > 0.985, f"cos_v={cos_v}"


@pytest.mark.parametrize(
    "head_dim,num_heads,num_kv_heads", [(128, 32, 8), (128, 32, 4), (256, 16, 4)]
)
@pytest.mark.parametrize("num_splits", [1, 4, 16])
def test_paged_decode_accuracy(
    head_dim: int, num_heads: int, num_kv_heads: int, num_splits: int
):
    torch.manual_seed(42)
    device = torch.device("cuda")
    block_size = 16
    seq_lens_list = [1, 17, 131, 0, 513]  # includes 0 (padded req) & non-multiple of 16
    B = len(seq_lens_list)
    total_k = sum(seq_lens_list)
    num_blocks = 80
    slot_bytes = mx_gqa_k8v4_slot_bytes(head_dim)
    kv_cache = torch.zeros(
        (num_blocks, block_size, num_kv_heads, slot_bytes),
        dtype=torch.uint8,
        device=device,
    )

    k = (
        torch.randn(
            (total_k, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    v = (
        torch.randn(
            (total_k, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    q = torch.randn((B, num_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.5

    perm = torch.randperm(num_blocks, device=device, dtype=torch.int32)
    max_blks = 40
    block_table = torch.zeros((B, max_blks), dtype=torch.int32, device=device)
    slots = []
    cu = [0]
    blk_cursor = 0
    for r, L in enumerate(seq_lens_list):
        n_b = (L + block_size - 1) // block_size
        for bi in range(n_b):
            phys = int(perm[blk_cursor].item())
            blk_cursor += 1
            block_table[r, bi] = phys
            for off in range(min(block_size, L - bi * block_size)):
                slots.append(phys * block_size + off)
        cu.append(cu[-1] + L)

    mx_gqa_k8v4_write(
        k, v, kv_cache, torch.tensor(slots, dtype=torch.int64, device=device)
    )
    cu_k = torch.tensor(cu, dtype=torch.int32, device=device)
    k_dq, v_dq = mx_gqa_k8v4_dequant_kv(kv_cache, block_table, cu_k, total_k, head_dim)

    scale = 1.0 / math.sqrt(head_dim)
    out = mx_gqa_k8v4_paged_decode(
        q,
        kv_cache,
        block_table,
        torch.tensor(seq_lens_list, dtype=torch.int32, device=device),
        scale,
        num_splits=num_splits,
    )
    ref = _ref_gqa_attn(q, k_dq, v_dq, cu, scale)

    # Padded seq_len=0 row must be exact zero
    assert torch.all(out[3] == 0)
    max_diff = (out.float() - ref.float()).abs().max().item()
    assert max_diff < 1.5e-2, (
        f"max_diff={max_diff} (D={head_dim}, H={num_heads}, Hkv={num_kv_heads}, splits={num_splits})"
    )


def test_continuation_prefill_and_sliding_window():
    torch.manual_seed(7)
    device = torch.device("cuda")
    head_dim, num_heads, num_kv_heads, block_size = 128, 32, 8, 16
    slot_bytes = mx_gqa_k8v4_slot_bytes(head_dim)
    kv_cache = torch.zeros(
        (32, block_size, num_kv_heads, slot_bytes), dtype=torch.uint8, device=device
    )

    L = 95
    k = (
        torch.randn((L, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    v = (
        torch.randn((L, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    block_table = torch.arange(8, dtype=torch.int32, device=device).unsqueeze(0)
    mx_gqa_k8v4_write(k, v, kv_cache, torch.arange(L, dtype=torch.int64, device=device))
    k_dq, v_dq = mx_gqa_k8v4_dequant_kv(
        kv_cache,
        block_table,
        torch.tensor([0, L], dtype=torch.int32, device=device),
        L,
        head_dim,
    )

    # 4 continuation query tokens at positions 91, 92, 93, 94 (ctx_lens = 92, 93, 94, 95)
    q = torch.randn((4, num_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.5
    q_req_ids = torch.zeros((4,), dtype=torch.int32, device=device)
    q_ctx_lens = torch.tensor([92, 93, 94, 95], dtype=torch.int32, device=device)
    scale = 1.0 / math.sqrt(head_dim)

    out = mx_gqa_k8v4_paged_decode(
        q,
        kv_cache,
        block_table,
        torch.tensor([L], dtype=torch.int32, device=device),
        scale,
        q_req_ids=q_req_ids,
        q_ctx_lens=q_ctx_lens,
        sliding_window=32,
        num_splits=4,
    )
    for qi, context_len in enumerate([92, 93, 94, 95]):
        ref_i = _ref_gqa_attn(
            q[qi : qi + 1],
            k_dq[:context_len],
            v_dq[:context_len],
            [0, context_len],
            scale,
            sliding_window=32,
        )
        assert (out[qi : qi + 1].float() - ref_i.float()).abs().max().item() < 1.5e-2


def test_cudagraph_capture_and_replay():
    torch.manual_seed(123)
    device = torch.device("cuda")
    B, H_q, H_kv, D, block_size = 8, 32, 8, 128, 16
    slot_bytes = mx_gqa_k8v4_slot_bytes(D)
    kv_cache = torch.zeros(
        (64, block_size, H_kv, slot_bytes), dtype=torch.uint8, device=device
    )
    k_init = (
        torch.randn((64 * block_size, H_kv, D), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    v_init = (
        torch.randn((64 * block_size, H_kv, D), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    mx_gqa_k8v4_write(
        k_init,
        v_init,
        kv_cache,
        torch.arange(64 * block_size, dtype=torch.int64, device=device),
    )
    block_table = torch.arange(64, dtype=torch.int32, device=device).view(B, 8)
    seq_lens = torch.full((B,), 96, dtype=torch.int32, device=device)
    q = torch.randn((B, H_q, D), dtype=torch.bfloat16, device=device) * 0.5
    out = torch.empty((B, H_q, D), dtype=torch.bfloat16, device=device)
    partial_o = torch.empty((B, H_q, 2, D), dtype=torch.float32, device=device)
    partial_lse = torch.empty((B, H_q, 2), dtype=torch.float32, device=device)
    scale = 1.0 / math.sqrt(D)

    # Warmup
    mx_gqa_k8v4_paged_decode(
        q,
        kv_cache,
        block_table,
        seq_lens,
        scale,
        out=out,
        num_splits=2,
        partial_o=partial_o,
        partial_lse=partial_lse,
    )
    ref1 = out.clone()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mx_gqa_k8v4_paged_decode(
            q,
            kv_cache,
            block_table,
            seq_lens,
            scale,
            out=out,
            num_splits=2,
            partial_o=partial_o,
            partial_lse=partial_lse,
        )
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, ref1)

    # Mutate seq_lens in-place and replay
    seq_lens.fill_(48)
    g.replay()
    torch.cuda.synchronize()
    ref2 = mx_gqa_k8v4_paged_decode(
        q, kv_cache, block_table, seq_lens, scale, num_splits=2
    )
    assert torch.equal(out, ref2)


@pytest.mark.parametrize("head_dim", [128, 256])
def test_v_only_bf16_shield_accuracy_and_cudagraph(head_dim: int):
    torch.manual_seed(99)
    device = torch.device("cuda")
    B, H_q, H_kv, block_size = 4, 24, 4, 16
    seq_len = 128  # 8 blocks per req -> shield Sink (blk 0,1) + Local (blk 6,7)
    num_blocks = B * (seq_len // block_size)
    slot_bytes = mx_gqa_k8v4_slot_bytes(head_dim)
    kv_cache = torch.zeros(
        (num_blocks, block_size, H_kv, slot_bytes), dtype=torch.uint8, device=device
    )
    blk_to_vshield = torch.full((num_blocks,), -1, dtype=torch.int32, device=device)
    num_shield = B * 4
    vshield_pool = torch.zeros(
        (num_shield, block_size, H_kv, head_dim), dtype=torch.bfloat16, device=device
    )

    # Pin Sink (0, 1) and Local (6, 7) blocks for every request
    s_cursor = 0
    for b in range(B):
        for lb in (0, 1, 6, 7):
            blk_to_vshield[b * 8 + lb] = s_cursor
            s_cursor += 1

    total_k = B * seq_len
    k = (
        torch.randn((total_k, H_kv, head_dim), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    v = (
        torch.randn((total_k, H_kv, head_dim), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    # Inject strong spike values on Sink & Local tokens to prove V-Shield preserves them exactly
    v_reshaped = v.view(B, seq_len, H_kv, head_dim)
    v_reshaped[:, :32, :, 0] = 6.0
    v_reshaped[:, -32:, :, 1] = -5.5
    v = v_reshaped.reshape(total_k, H_kv, head_dim)

    slots = torch.arange(total_k, dtype=torch.int64, device=device)
    mx_gqa_k8v4_write(
        k, v, kv_cache, slots, blk_to_vshield=blk_to_vshield, vshield_pool=vshield_pool
    )

    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).view(B, 8)
    cu_k = torch.arange(0, B + 1, dtype=torch.int32, device=device) * seq_len
    k_dq, v_dq = mx_gqa_k8v4_dequant_kv(
        kv_cache,
        block_table,
        cu_k,
        total_k,
        head_dim,
        blk_to_vshield=blk_to_vshield,
        vshield_pool=vshield_pool,
    )
    # Shielded Sink & Local V tokens must be bit-exact BF16!
    v_dq_4d = v_dq.view(B, seq_len, H_kv, head_dim)
    v_orig_4d = v.view(B, seq_len, H_kv, head_dim)
    assert torch.equal(v_dq_4d[:, :32], v_orig_4d[:, :32])
    assert torch.equal(v_dq_4d[:, -32:], v_orig_4d[:, -32:])

    q = torch.randn((B, H_q, head_dim), dtype=torch.bfloat16, device=device) * 0.5
    seq_lens = torch.full((B,), seq_len, dtype=torch.int32, device=device)
    scale = 1.0 / math.sqrt(head_dim)
    out = mx_gqa_k8v4_paged_decode(
        q,
        kv_cache,
        block_table,
        seq_lens,
        scale,
        blk_to_vshield=blk_to_vshield,
        vshield_pool=vshield_pool,
        num_splits=2,
    )
    ref = _ref_gqa_attn(q, k_dq, v_dq, cu_k.tolist(), scale)
    max_diff = (out.float() - ref.float()).abs().max().item()
    assert max_diff < 2.5e-2, f"V-Shield D={head_dim} max_diff={max_diff}"

    # Verify CUDAGraph capture & bit-exact replay with V-Shield enabled
    out_g = torch.empty_like(out)
    po = torch.empty((B, H_q, 2, head_dim), dtype=torch.float32, device=device)
    plse = torch.empty((B, H_q, 2), dtype=torch.float32, device=device)
    mx_gqa_k8v4_paged_decode(
        q,
        kv_cache,
        block_table,
        seq_lens,
        scale,
        out=out_g,
        blk_to_vshield=blk_to_vshield,
        vshield_pool=vshield_pool,
        num_splits=2,
        partial_o=po,
        partial_lse=plse,
    )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mx_gqa_k8v4_paged_decode(
            q,
            kv_cache,
            block_table,
            seq_lens,
            scale,
            out=out_g,
            blk_to_vshield=blk_to_vshield,
            vshield_pool=vshield_pool,
            num_splits=2,
            partial_o=po,
            partial_lse=plse,
        )
    out_g.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, out)


@pytest.mark.parametrize(
    "head_dim,num_heads,num_kv_heads",
    [
        (128, 8, 8),  # G=1, Q_PACK=16
        (128, 16, 8),  # G=2, Q_PACK=8
        (128, 32, 8),  # G=4, Q_PACK=4
        (128, 32, 4),  # G=8, Q_PACK=2
        (256, 16, 8),  # D=256, G=2, Q_PACK=8
        (256, 16, 4),  # D=256, G=4, Q_PACK=4
    ],
)
@pytest.mark.parametrize("q_len,num_splits", [(2, 1), (5, 4), (9, 16)])
def test_paged_qpack_corner_cases(
    head_dim: int, num_heads: int, num_kv_heads: int, q_len: int, num_splits: int
):
    """Verify QPack across pref=0, odd Q_LEN, scrambled block_table, Split-K=16, NaN-poisoned out."""
    torch.manual_seed(2026)
    device = torch.device("cuda")
    block_size = 16
    # Mix of pref=0 (cold), tiny prefix, non-multiple of 16, and long prefix
    prefix_list = [0, 7, 31, 259]
    B = len(prefix_list)
    seq_lens = [p + q_len for p in prefix_list]
    total_k = sum(seq_lens)
    num_blocks = 128
    slot_bytes = mx_gqa_k8v4_slot_bytes(head_dim)
    kv_cache = torch.zeros(
        (num_blocks, block_size, num_kv_heads, slot_bytes),
        dtype=torch.uint8,
        device=device,
    )

    k = (
        torch.randn(
            (total_k, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    v = (
        torch.randn(
            (total_k, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    q = (
        torch.randn(
            (B * q_len, num_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )

    perm = torch.randperm(num_blocks, device=device, dtype=torch.int32)
    max_blks = 32
    block_table = torch.zeros((B, max_blks), dtype=torch.int32, device=device)
    slots = []
    cu = [0]
    blk_cursor = 0
    for r, L in enumerate(seq_lens):
        n_b = (L + block_size - 1) // block_size
        for bi in range(n_b):
            phys = int(perm[blk_cursor].item())
            blk_cursor += 1
            block_table[r, bi] = phys
            for off in range(min(block_size, L - bi * block_size)):
                slots.append(phys * block_size + off)
        cu.append(cu[-1] + L)

    mx_gqa_k8v4_write(
        k, v, kv_cache, torch.tensor(slots, dtype=torch.int64, device=device)
    )
    cu_k = torch.tensor(cu, dtype=torch.int32, device=device)
    k_dq, v_dq = mx_gqa_k8v4_dequant_kv(kv_cache, block_table, cu_k, total_k, head_dim)

    scale = 1.0 / math.sqrt(head_dim)
    prefix_t = torch.tensor(prefix_list, dtype=torch.int32, device=device)
    # Poison output with NaN to prove every single active element is overwritten cleanly
    out = torch.full(
        (B * q_len, num_heads, head_dim),
        float("nan"),
        dtype=torch.bfloat16,
        device=device,
    )
    mx_gqa_k8v4_paged_qpack(
        q, kv_cache, block_table, prefix_t, q_len, scale, out=out, num_splits=num_splits
    )
    assert torch.isfinite(out).all(), "QPack produced non-finite values!"

    for r in range(B):
        s0, s1 = cu[r], cu[r + 1]
        kr, vr = k_dq[s0:s1], v_dq[s0:s1]
        for qi in range(q_len):
            context_len = prefix_list[r] + qi + 1
            ref_i = _ref_gqa_attn(
                q[r * q_len + qi : r * q_len + qi + 1],
                kr[:context_len],
                vr[:context_len],
                [0, context_len],
                scale,
            )
            diff = (
                (out[r * q_len + qi : r * q_len + qi + 1].float() - ref_i.float())
                .abs()
                .max()
                .item()
            )
            assert diff < 2.0e-2, (
                f"QPack diff={diff} (D={head_dim}, G={num_heads // num_kv_heads}, r={r}, qi={qi}, splits={num_splits})"
            )


def test_dequant_kv_sliding_window_trim():
    """Verify req_win_start trimmed dequant matches full-dequant tail bit-for-bit across mixed lengths."""
    torch.manual_seed(314)
    device = torch.device("cuda")
    head_dim, num_kv_heads, block_size = 128, 4, 16
    slot_bytes = mx_gqa_k8v4_slot_bytes(head_dim)
    seq_lens = [31, 64, 195]  # spans < W, == W, > W for W=64
    win_len = 64
    q_lens = [1, 8, 13]
    total_k = sum(seq_lens)
    num_blocks = 32
    kv_cache = torch.zeros(
        (num_blocks, block_size, num_kv_heads, slot_bytes),
        dtype=torch.uint8,
        device=device,
    )

    k = torch.randn(
        (total_k, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    v = torch.randn(
        (total_k, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    perm = torch.randperm(num_blocks, device=device, dtype=torch.int32)
    block_table = torch.zeros((len(seq_lens), 16), dtype=torch.int32, device=device)
    slots, cu = [], [0]
    blk_cursor = 0
    for r, L in enumerate(seq_lens):
        for bi in range((L + block_size - 1) // block_size):
            phys = int(perm[blk_cursor].item())
            blk_cursor += 1
            block_table[r, bi] = phys
            for off in range(min(block_size, L - bi * block_size)):
                slots.append(phys * block_size + off)
        cu.append(cu[-1] + L)

    mx_gqa_k8v4_write(
        k, v, kv_cache, torch.tensor(slots, dtype=torch.int64, device=device)
    )
    cu_full = torch.tensor(cu, dtype=torch.int32, device=device)
    k_full, v_full = mx_gqa_k8v4_dequant_kv(
        kv_cache, block_table, cu_full, total_k, head_dim
    )

    win_starts = []
    cu_win = [0]
    for L, ql in zip(seq_lens, q_lens, strict=False):
        keep = min(L, win_len + ql - 1)
        win_starts.append(L - keep)
        cu_win.append(cu_win[-1] + keep)
    k_sw, v_sw = mx_gqa_k8v4_dequant_kv(
        kv_cache,
        block_table,
        torch.tensor(cu_win, dtype=torch.int32, device=device),
        cu_win[-1],
        head_dim,
        req_win_start=torch.tensor(win_starts, dtype=torch.int32, device=device),
    )

    for r in range(len(seq_lens)):
        ws = win_starts[r]
        s0_f, s1_f = cu[r] + ws, cu[r + 1]
        s0_w, s1_w = cu_win[r], cu_win[r + 1]
        assert torch.equal(k_sw[s0_w:s1_w], k_full[s0_f:s1_f])
        assert torch.equal(v_sw[s0_w:s1_w], v_full[s0_f:s1_f])


def test_write_strided_and_negative_slot_skip():
    """Verify vectorized write handles fused QKV slices (strided) and slot_mapping == -1."""
    torch.manual_seed(55)
    device = torch.device("cuda")
    T, H_q, H_kv, D, block_size = 35, 16, 4, 128, 16
    slot_bytes = mx_gqa_k8v4_slot_bytes(D)
    kv_cache = torch.zeros(
        (8, block_size, H_kv, slot_bytes), dtype=torch.uint8, device=device
    )
    qkv = torch.randn((T, H_q + 2 * H_kv, D), dtype=torch.bfloat16, device=device)
    k = qkv[:, H_q : H_q + H_kv, :]
    v = qkv[:, H_q + H_kv :, :]
    slots = torch.arange(T, dtype=torch.int64, device=device)
    slots[3] = -1
    slots[19] = -1
    mx_gqa_k8v4_write(k, v, kv_cache, slots)
    # Skipped slots must remain zeroed
    assert torch.all(kv_cache[0, 3] == 0)
    assert torch.all(kv_cache[1, 3] == 0)
    # Valid slot 18 must roundtrip accurately
    bt = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    k_dq, v_dq = mx_gqa_k8v4_dequant_kv(
        kv_cache, bt, torch.tensor([0, 19], dtype=torch.int32, device=device), 19, D
    )
    k_ref, v_ref = _ref_quant_dequant_k8v4(k[:19].contiguous(), v[:19].contiguous())
    assert torch.equal(k_dq[18], k_ref[18])
    assert torch.equal(v_dq[18], v_ref[18])


@pytest.mark.parametrize("d", [128, 256])
def test_gqa_view_bounds_and_pin(d):
    from kernvane_kernels.ops.mx_gqa_k8v4 import pin_vshield

    dev = "cuda"
    raw = torch.full(
        (42, 16, 1, mx_gqa_k8v4_slot_bytes(d)), 0x55, device=dev, dtype=torch.uint8
    )
    cache = raw[3:37]
    # Only pages with a newly written offset zero are eligible. Prefix,
    # partial, padded, negative and out-of-view pages must stay untouched.
    bt = torch.tensor([[1, 11, 22, 33], [-1, 34, 0, 0]], device=dev, dtype=torch.int32)
    slots = torch.tensor(
        [11 * 16 + 15, *range(22 * 16, 23 * 16), 33 * 16, -1, 34 * 16], device=dev
    )
    mapping = torch.full((34,), -1, dtype=torch.int32, device=dev)
    owners = torch.full((4,), -1, dtype=torch.int32, device=dev)
    cursors = torch.zeros(2, dtype=torch.int32, device=dev)
    cu_q = torch.tensor([0, 18, 20], device=dev, dtype=torch.int32)
    cu_k = torch.tensor([0, 49, 51], device=dev, dtype=torch.int32)
    pin_vshield(mapping, owners, cursors, slots, bt, cu_q, cu_k, 16, 2, 3, 1)
    assert owners.tolist() == [22, -1, 33, -1]
    assert (mapping >= 0).sum().item() == 2
    mapping[11] = 4  # beyond this pool's view
    pool = torch.zeros((5, 16, 1, d), device=dev, dtype=torch.bfloat16)
    args = dict(blk_to_vshield=mapping, vshield_pool=pool[:4])
    x = torch.randn((20, 1, d), device=dev, dtype=torch.bfloat16)
    mx_gqa_k8v4_write(x, x, cache, slots, **args)
    keep = torch.ones(raw.shape[:2], dtype=torch.bool, device=dev)
    keep[14, 15] = False
    keep[25, :] = False
    keep[36, 0] = False
    assert torch.all(raw[keep] == 0x55)
    assert not pool[4].count_nonzero()
    assert torch.equal(pool[0], x[1:17])
    invalid = torch.tensor([[-1, 34]], dtype=torch.int32, device=dev)
    k, v = mx_gqa_k8v4_dequant_kv(
        cache,
        invalid,
        torch.tensor([0, 32], device=dev, dtype=torch.int32),
        32,
        d,
        **args,
    )
    assert not k.count_nonzero() and not v.count_nonzero()
    y = mx_gqa_k8v4_paged_decode(
        x[:1],
        cache,
        invalid,
        torch.tensor([32], dtype=torch.int32, device=dev),
        0.05,
        **args,
    )
    assert not y.count_nonzero()
