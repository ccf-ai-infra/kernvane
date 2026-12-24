# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests and 1-GPU Pure-CUDAGraph benchmark for MX-MLA-INT4 (288B / 320B) kernels."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch

_CSRC_COMMON = Path(__file__).resolve().parents[1] / "csrc" / "common"


def test_kv_quant_atom_cpu_offline():
    """Verify kv_quant_atom.cuh pack/unpack and layout ABI on host CPU with g++."""
    cpp = r"""
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <initializer_list>
#include "kv_quant_atom.cuh"

using namespace kernvane_kernels;

int main() {
  static_assert(MxMlaInt4Layout<32>::kRowBytes == 288);
  static_assert(MxMlaInt4Layout<16>::kRowBytes == 320);

  // Exhaustive check of all signed INT4 pairs [-7..7] x [-7..7]
  for (int a = -7; a <= 7; ++a) {
    for (int b = -7; b <= 7; ++b) {
      uint8_t p = pack_int4x2_sym(static_cast<int8_t>(a), static_cast<int8_t>(b));
      assert(sign_extend_nibble(p, 0) == a);
      assert(sign_extend_nibble(p, 4) == b);
    }
  }

  // Check unpack_int4x4_to_i8x4
  uint8_t lo = pack_int4x2_sym(-7, 7);
  uint8_t hi = pack_int4x2_sym(-1, 3);
  uint16_t p4 = static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
  int32_t i8x4 = unpack_int4x4_to_i8x4(p4);
  const int8_t* bytes = reinterpret_cast<const int8_t*>(&i8x4);
  assert(bytes[0] == -7 && bytes[1] == 7 && bytes[2] == -1 && bytes[3] == 3);

  // BF16 roundtrip check
  for (float x : {0.0f, 1.0f, -1.0f, 0.125f, 3.5f, -12.25f}) {
    short raw = float_to_bf16_bits(x);
    float y = bf16_bits_to_float(raw);
    assert(std::fabs(x - y) <= std::fabs(x) * 0.01f + 1e-6f);
  }
  printf("KV_QUANT_ATOM_CPU_OK\n");
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "t.cpp"
        exe = Path(td) / "t"
        src.write_text(cpp)
        r = subprocess.run(
            ["g++", "-std=c++17", "-O2", f"-I{_CSRC_COMMON}", str(src), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, f"g++ compile failed:\n{r.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0 and "KV_QUANT_ATOM_CPU_OK" in run.stdout


def _ref_quant_dequant_int4(kv_c: torch.Tensor, group_size: int) -> torch.Tensor:
    T, D = kv_c.shape
    xb = kv_c.float().reshape(T, D // group_size, group_size)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = (amax / 7.0).to(torch.bfloat16).float().clamp_min(1e-6)
    v = xb / scale
    r = torch.where(v >= 0.0, torch.floor(v + 0.5), torch.ceil(v - 0.5)).clamp(
        -7.0, 7.0
    )
    return (r * scale).to(torch.bfloat16).reshape(T, D)


def _ref_sparse_attention(
    q: torch.Tensor, kv_bf16: torch.Tensor, indices: torch.Tensor, softmax_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    # q: [num_q, H, 512], kv_bf16: [num_slots, 512], indices: [num_q, topk]
    num_q = q.shape[0]
    outs = []
    lses = []
    for i in range(num_q):
        idx = indices[i]
        valid = idx >= 0
        safe_idx = idx.clamp_min(0).long()
        k = kv_bf16[safe_idx].float()  # [topk, 512]
        qi = q[i].float()  # [H, 512]
        scores = (qi @ k.T) * softmax_scale  # [H, topk]
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)  # [H]
        p = torch.softmax(scores, dim=-1)
        p = torch.nan_to_num(p, nan=0.0)
        o = (p @ k).to(torch.bfloat16)  # [H, 512]
        outs.append(o)
        lses.append(lse)
    return torch.stack(outs, dim=0), torch.stack(lses, dim=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("group_size", [32, 16])
def test_mx_mla_int4_write_and_gather_exact(group_size: int):
    from kernvane_kernels.ops.mx_mla_int4 import (
        mx_mla_int4_gather_upconvert,
        mx_mla_int4_write,
        mx_mla_row_bytes,
    )

    torch.manual_seed(42)
    T = 256
    num_slots = 512
    kv_c = torch.randn((T, 512), dtype=torch.bfloat16, device="cuda")
    slots = torch.randperm(num_slots, device="cuda")[:T].to(torch.int64)
    kv_cache = torch.zeros(
        (num_slots, mx_mla_row_bytes(group_size)), dtype=torch.uint8, device="cuda"
    )

    mx_mla_int4_write(kv_c, kv_cache, slots, group_size=group_size)
    rec = mx_mla_int4_gather_upconvert(kv_cache, slots, group_size=group_size)
    ref = _ref_quant_dequant_int4(kv_c, group_size=group_size)

    diff = (rec.float() - ref.float()).abs()
    assert diff.max().item() == 0.0, f"Write/gather mismatch max={diff.max().item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("group_size", [32, 16])
@pytest.mark.parametrize(
    "num_q,num_heads,topk", [(1, 8, 64), (4, 8, 512), (2, 16, 2048)]
)
def test_mx_mla_int4_sparse_decode_accuracy(
    group_size: int, num_q: int, num_heads: int, topk: int
):
    from kernvane_kernels.ops.mx_mla_int4 import (
        mx_mla_int4_gather_upconvert,
        mx_mla_int4_sparse_decode,
        mx_mla_int4_write,
        mx_mla_row_bytes,
    )

    torch.manual_seed(123)
    num_slots = 4096
    kv_c = torch.randn((num_slots, 512), dtype=torch.bfloat16, device="cuda") * 0.5
    all_slots = torch.arange(num_slots, dtype=torch.int64, device="cuda")
    kv_cache = torch.zeros(
        (num_slots, mx_mla_row_bytes(group_size)), dtype=torch.uint8, device="cuda"
    )
    mx_mla_int4_write(kv_c, kv_cache, all_slots, group_size=group_size)
    kv_deq = mx_mla_int4_gather_upconvert(kv_cache, all_slots, group_size=group_size)

    q = torch.randn((num_q, num_heads, 512), dtype=torch.bfloat16, device="cuda") * 0.5
    indices = torch.randint(
        0, num_slots, (num_q, topk), dtype=torch.int32, device="cuda"
    )
    # Mask tail 25% of slots to -1 to test partial/empty split handling
    indices[:, int(topk * 0.75) :] = -1
    softmax_scale = 1.0 / math.sqrt(512.0)

    out, lse = mx_mla_int4_sparse_decode(
        q, kv_cache, indices, softmax_scale=softmax_scale, group_size=group_size
    )
    ref_out, ref_lse = _ref_sparse_attention(q, kv_deq, indices, softmax_scale)

    cos = (
        torch.nn.functional.cosine_similarity(
            out.float().reshape(-1, 512), ref_out.float().reshape(-1, 512), dim=-1
        )
        .min()
        .item()
    )
    max_err = (out.float() - ref_out.float()).abs().max().item()
    lse_err = (lse - ref_lse).abs().max().item()
    assert cos > 0.9995, f"cos={cos:.6f}, max_err={max_err:.5f}"
    assert max_err < 2e-2, f"max_err={max_err:.5f}, cos={cos:.6f}"
    assert lse_err < 3e-2, f"lse_err={lse_err:.5f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("num_splits", [1, 16])
def test_mx_mla_int4_strided_blocks_and_cudagraph(num_splits: int):
    """Verify hybrid page-strided 3D cache, DIRECT_OUT/Split-K, OOB guard, and CUDAGraph replay."""
    from kernvane_kernels.ops.mx_mla_int4 import (
        mx_mla_int4_gather_upconvert,
        mx_mla_int4_sparse_decode,
        mx_mla_int4_write,
    )

    torch.manual_seed(99)
    num_blocks, blk, stride_rows = 8, 256, 320
    raw = torch.zeros((num_blocks, stride_rows, 288), dtype=torch.uint8, device="cuda")
    kv_strided = raw[:, :blk, :]
    assert not kv_strided.is_contiguous()

    kv_c = (
        torch.randn((num_blocks * blk, 512), dtype=torch.bfloat16, device="cuda") * 0.5
    )
    slots = torch.arange(num_blocks * blk, dtype=torch.int64, device="cuda")
    mx_mla_int4_write(kv_c, kv_strided, slots, group_size=32)
    deq = mx_mla_int4_gather_upconvert(kv_strided, slots, group_size=32)
    assert (
        deq.float() - _ref_quant_dequant_int4(kv_c, 32).float()
    ).abs().max().item() == 0.0

    # Padded 576-dim Q (NoPE + 64 zero tail), sparse 20 valid tokens + -1 + OOB guard
    q = torch.randn((2, 1, 8, 576), dtype=torch.bfloat16, device="cuda") * 0.5
    idx = torch.full((2, 1, 512), -1, dtype=torch.int32, device="cuda")
    for b in range(2):
        log_ids = torch.randperm(num_blocks * blk, device="cuda")[:20]
        phys_ids = (log_ids // blk) * stride_rows + (log_ids % blk)
        idx[b, 0, :20] = phys_ids.to(torch.int32)
    idx[0, 0, -1] = num_blocks * stride_rows + 12345  # OOB guard

    kv_pages = raw.reshape(-1, 64, 288)
    scale = 1.0 / math.sqrt(512.0)
    out_eager, lse_eager = mx_mla_int4_sparse_decode(
        q, kv_pages, idx, softmax_scale=scale, group_size=32, num_splits=num_splits
    )

    # CUDAGraph capture & replay with in-place input mutation
    q_buf = q.clone()
    idx_buf = idx.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_cg, lse_cg = mx_mla_int4_sparse_decode(
            q_buf,
            kv_pages,
            idx_buf,
            softmax_scale=scale,
            group_size=32,
            num_splits=num_splits,
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_eager, out_cg)
    assert torch.equal(lse_eager, lse_cg)

    # Mutate inputs in-place and replay again
    q_new = torch.randn_like(q) * 0.5
    q_buf.copy_(q_new)
    g.replay()
    torch.cuda.synchronize()
    out_ref2, _ = mx_mla_int4_sparse_decode(
        q_new,
        kv_pages,
        idx_buf,
        softmax_scale=scale,
        group_size=32,
        num_splits=num_splits,
    )
    assert torch.equal(out_cg, out_ref2)


@pytest.mark.parametrize("width", [288, 320])
def test_view_bounds_do_not_follow_storage(width):
    from kernvane_kernels.ops.mx_mla_int4 import _kv_cache_block_layout

    storage = torch.full((20, width), 0x55, dtype=torch.uint8)
    for view in (storage[:8], storage[3:11], storage[3:11].view(2, 4, width)):
        assert _kv_cache_block_layout(view, width)[1] == 8
    with pytest.raises(ValueError):
        _kv_cache_block_layout(storage[:1].expand(8, -1), width)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("group_size", [16, 32])
@pytest.mark.parametrize("padding", [0, 3])
def test_mla_subview_canary(group_size, padding):
    from kernvane_kernels.ops.mx_mla_int4 import (
        mx_mla_int4_write,
        mx_mla_int4_sparse_decode,
        mx_mla_row_bytes,
    )

    # Nonzero offset, non-adjacent physical pages and a sub-64-row final page.
    raw = torch.full(
        (40, 8 + padding, mx_mla_row_bytes(group_size)),
        0x55,
        device="cuda",
        dtype=torch.uint8,
    )
    view = raw[2:36, :8]
    positions = [8, 11 * 8 + 1, 22 * 8 + 2, 33 * 8 + 7]
    outside = view.shape[0] * 8
    ids = torch.tensor(positions + [-1, outside], device="cuda")
    x = torch.randn((6, 512), device="cuda", dtype=torch.bfloat16)
    mx_mla_int4_write(x, view, ids, group_size)
    untouched = torch.ones(raw.shape[:2], device="cuda", dtype=torch.bool)
    for i in positions:
        untouched[2 + i // 8, i % 8] = False
    assert torch.all(raw[untouched] == 0x55)
    q = torch.randn((1, 8, 512), device="cuda", dtype=torch.bfloat16)
    idx = torch.full((1, 32), -1, device="cuda", dtype=torch.int32)
    idx[0, :6] = ids
    clean = idx.clone()
    clean[0, 5] = -1
    expected = mx_mla_int4_sparse_decode(q, view.contiguous(), clean, 0.04, group_size)
    actual = mx_mla_int4_sparse_decode(q, view, idx, 0.04, group_size)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


def test_choose_num_splits_no_high_batch_tail_cliff():
    from kernvane_kernels.ops.mx_mla_int4 import choose_num_splits

    assert choose_num_splits(1, 8, 2048) == 16
    assert choose_num_splits(64, 8, 2048) >= 3
    # High-concurrency batches (>104 CTAs on C550) must not drop to ns=1
    assert choose_num_splits(128, 8, 2048) >= 4
    assert choose_num_splits(256, 8, 2048) >= 4
    # Q_PACK=2 halves query CTAs and still avoids tail cliff
    assert choose_num_splits(128, 8, 2048, q_pack=2, seq_len_q=4) >= 3
    assert choose_num_splits(256, 8, 2048, q_pack=2, seq_len_q=4) >= 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("group_size", [32, 16])
@pytest.mark.parametrize("B,S_q", [(8, 4), (8, 3)])
@pytest.mark.parametrize("broadcast", [True, False])
@pytest.mark.parametrize("num_splits", [1, 4])
def test_mx_mla_int4_shared_indices_qpack2_and_cudagraph(
    group_size: int, B: int, S_q: int, broadcast: bool, num_splits: int
):
    """Verify Q_PACK=2 (2 x 8 = 16 MMA rows) for even/odd S_q, broadcast & CUDAGraph."""
    from kernvane_kernels.ops.mx_mla_int4 import (
        mx_mla_int4_sparse_decode,
        mx_mla_int4_write,
        mx_mla_row_bytes,
    )

    torch.manual_seed(321)
    num_slots = 4096
    kv_c = torch.randn((num_slots, 512), dtype=torch.bfloat16, device="cuda") * 0.5
    all_slots = torch.arange(num_slots, dtype=torch.int64, device="cuda")
    kv_cache = torch.zeros(
        (num_slots, mx_mla_row_bytes(group_size)), dtype=torch.uint8, device="cuda"
    )
    mx_mla_int4_write(kv_c, kv_cache, all_slots, group_size=group_size)

    topk = 512
    q = torch.randn((B, S_q, 8, 512), dtype=torch.bfloat16, device="cuda") * 0.5
    req_idx = torch.randint(
        0, num_slots, (B, 1, topk), dtype=torch.int32, device="cuda"
    )
    req_idx[:, :, int(topk * 0.75) :] = -1
    exp_idx = req_idx.expand(B, S_q, topk).contiguous()
    scale = 1.0 / math.sqrt(512.0)

    # Reference: single-query Q_PACK=1 (shared_indices=False)
    ref_out, ref_lse = mx_mla_int4_sparse_decode(
        q,
        kv_cache,
        exp_idx,
        softmax_scale=scale,
        group_size=group_size,
        num_splits=num_splits,
        shared_indices=False,
    )

    idx_in = req_idx if broadcast else exp_idx
    out, lse = mx_mla_int4_sparse_decode(
        q,
        kv_cache,
        idx_in,
        softmax_scale=scale,
        group_size=group_size,
        num_splits=num_splits,
        shared_indices=not broadcast,
    )
    assert torch.equal(out, ref_out), (
        f"max_diff={(out.float() - ref_out.float()).abs().max()}"
    )
    assert torch.allclose(lse, ref_lse, atol=1e-5, rtol=1e-5)

    # Verify CUDAGraph capture & replay on Q_PACK=2 path
    if group_size == 32 and broadcast and num_splits == 4:
        q_buf = q.clone()
        idx_buf = idx_in.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_cg, lse_cg = mx_mla_int4_sparse_decode(
                q_buf,
                kv_cache,
                idx_buf,
                softmax_scale=scale,
                group_size=group_size,
                num_splits=num_splits,
            )
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_cg, ref_out)
        assert torch.allclose(lse_cg, ref_lse, atol=1e-5, rtol=1e-5)
