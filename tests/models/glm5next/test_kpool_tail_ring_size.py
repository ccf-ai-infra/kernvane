# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Regression tests for KPool decode tail-ring indexing under speculative decode.

When speculative decoding is active (num_speculative_tokens >= 1),
Glm5NextTailCache allocates a ring larger than pool_size (e.g. ring_size = 8
for pool_size = 4, num_spec = 2) and writes tail_slot = own_block * ring_size
+ pos % ring_size. Both INT8 and BF16 decode-update kernels must divide/mod by
ring_size (TAIL_RING_SIZE) rather than pool_size; dividing by pool_size doubles
tail_block and corrupts adjacent blocks in the unified KV/Mamba cache pool.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
KPOOL_INT8_PATH = ROOT / "vllm_metax/models/glm5next/metax/kpool_int8.py"
KPOOL_BF16_PATH = ROOT / "vllm_metax/models/glm5next/metax/kpool_bf16.py"


def _fwht128_ref(x: torch.Tensor) -> torch.Tensor:
    y = x.to(torch.float32)
    stride = 1
    while stride < 128:
        y = y.reshape(*y.shape[:-1], -1, 2, stride)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
        stride *= 2
    return y * (128.0**-0.5)


def _round_half_away_from_zero(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x >= 0.0, torch.floor(x + 0.5), torch.ceil(x - 0.5))


@pytest.mark.parametrize(
    ("path", "kernel_name"),
    [
        (KPOOL_INT8_PATH, "_kpool_decode_update_batched_int8_kernel"),
        (KPOOL_BF16_PATH, "_kpool_decode_update_batched_bf16_kernel"),
    ],
)
def test_decode_kernels_use_tail_ring_size_not_pool_size(
    path: Path, kernel_name: str
) -> None:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == kernel_name
    )
    arg_names = [a.arg for a in fn.args.args]
    assert "TAIL_RING_SIZE" in arg_names
    body_src = ast.get_source_segment(src, fn) or ""
    assert "// TAIL_RING_SIZE" in body_src
    assert "% TAIL_RING_SIZE" in body_src
    assert "// POOL_SIZE" not in body_src


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/MACA GPU")
@pytest.mark.parametrize("bad_ring", [2, 6, 7])
def test_kpool_decode_rejects_invalid_ring_size(bad_ring: int) -> None:
    from vllm_metax.models.glm5next.metax.kpool_bf16 import (
        kpool_decode_update_and_maybe_write_cache_bf16,
    )
    from vllm_metax.models.glm5next.metax.kpool_int8 import (
        kpool_decode_update_and_maybe_write_cache_int8,
    )

    device = torch.device("cuda")
    pool_size, head_dim = 4, 128
    tail = torch.zeros((4, 2, bad_ring, head_dim), dtype=torch.bfloat16, device=device)
    key = torch.zeros((1, 2, head_dim), dtype=torch.bfloat16, device=device)
    score = torch.zeros_like(key)
    ape = torch.zeros((pool_size, head_dim), dtype=torch.float32, device=device)
    tmap = torch.zeros((1, 2), dtype=torch.int32, device=device)
    smap = torch.full((1, 2), -1, dtype=torch.int32, device=device)
    pos = torch.tensor([[0, 1]], dtype=torch.int32, device=device)

    int8_cache = torch.zeros((2, 64, head_dim + 4), dtype=torch.uint8, device=device)
    with pytest.raises(ValueError, match="ring size"):
        kpool_decode_update_and_maybe_write_cache_int8(
            int8_cache, tail, tmap, key, score, ape, smap, pos, pool_size, head_dim
        )

    bf16_cache = torch.zeros((2, 64, head_dim), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="ring size"):
        kpool_decode_update_and_maybe_write_cache_bf16(
            bf16_cache, tail, tmap, key, score, ape, smap, pos, pool_size, head_dim
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/MACA GPU")
@pytest.mark.parametrize("mode", ["int8", "bf16"])
def test_kpool_decode_ring8_multi_request_isolation_and_accuracy(mode: str) -> None:
    """Verify ring_size=8 (spec decode) never clobbers 2*own_block(+1) and matches ref."""
    from vllm_metax.models.glm5next.metax.kpool_bf16 import (
        kpool_decode_update_and_maybe_write_cache_bf16,
    )
    from vllm_metax.models.glm5next.metax.kpool_int8 import (
        kpool_decode_update_and_maybe_write_cache_int8,
    )

    device = torch.device("cuda")
    torch.manual_seed(0)
    pool_size, ring_size, head_dim, page_size = 4, 8, 128, 64
    num_blocks = 80
    # Mirror real multi-request block IDs (1, 11, 22, 33) whose doubled IDs
    # (23, 45, 67) previously collided with other active requests' blocks.
    own_blocks = [1, 11, 22, 33]
    num_reqs = len(own_blocks)

    # Fill entire tail buffer with distinct non-zero canary values.
    canary = (
        torch.arange(num_blocks, device=device, dtype=torch.float32)
        .view(num_blocks, 1, 1, 1)
        .expand(num_blocks, 2, ring_size, head_dim)
        .to(torch.bfloat16)
        .contiguous()
    )
    tail_cache = canary.clone()

    if mode == "int8":
        kv_cache = torch.zeros(
            (4, page_size, head_dim + 4), dtype=torch.uint8, device=device
        )
        fn = kpool_decode_update_and_maybe_write_cache_int8
    else:
        kv_cache = torch.zeros(
            (4, page_size, head_dim), dtype=torch.bfloat16, device=device
        )
        fn = kpool_decode_update_and_maybe_write_cache_bf16

    ape = (torch.randn((pool_size, head_dim), device=device) * 0.1).to(torch.float32)

    # Feed 8 tokens (positions 0..7) in speculative chunks of next_n=3, 3, 2
    # so both halves of the 8-slot ring (slots 0..3 and slots 4..7) complete pools.
    all_keys = (torch.randn((num_reqs, 8, head_dim), device=device) * 0.5).to(
        torch.bfloat16
    )
    all_scores = (torch.randn((num_reqs, 8, head_dim), device=device) * 0.5).to(
        torch.bfloat16
    )

    chunks = [(0, 3), (3, 6), (6, 8)]
    for start, end in chunks:
        next_n = end - start
        positions = (
            torch.arange(start, end, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(num_reqs, next_n)
            .contiguous()
        )
        tail_slot_mapping = torch.tensor(
            [
                [b * ring_size + (p % ring_size) for p in range(start, end)]
                for b in own_blocks
            ],
            dtype=torch.int32,
            device=device,
        )
        slot_mapping = torch.tensor(
            [
                [
                    (req_idx * 4 + (p // pool_size))
                    if (p % pool_size == pool_size - 1)
                    else -1
                    for p in range(start, end)
                ]
                for req_idx in range(num_reqs)
            ],
            dtype=torch.int32,
            device=device,
        )
        fn(
            kv_cache,
            tail_cache,
            tail_slot_mapping,
            all_keys[:, start:end],
            all_scores[:, start:end],
            ape,
            slot_mapping,
            positions,
            pool_size,
            head_dim,
        )

    # 1. Untouched blocks (including 2*b and 2*b+1 such as 23, 45, 67) must be untouched.
    untouched = [b for b in range(num_blocks) if b not in own_blocks]
    assert torch.equal(tail_cache[untouched], canary[untouched]), (
        "Out-of-block write detected in tail_kv_cache!"
    )

    # 2. All 8 ring slots of each request must contain the exact stashed keys & scores.
    for req_idx, blk in enumerate(own_blocks):
        assert torch.equal(tail_cache[blk, 0], all_keys[req_idx])
        assert torch.equal(tail_cache[blk, 1], all_scores[req_idx])

    # 3. Both completed pools (pos 0..3 -> pool 0, pos 4..7 -> pool 1) must match reference.
    for req_idx in range(num_reqs):
        for pool_idx in (0, 1):
            sl = slice(pool_idx * pool_size, (pool_idx + 1) * pool_size)
            k_f32 = all_keys[req_idx, sl].to(torch.float32)
            s_f32 = all_scores[req_idx, sl].to(torch.float32) + ape
            prob = torch.softmax(s_f32, dim=0)
            pooled = (k_f32 * prob).sum(dim=0).to(torch.bfloat16).to(torch.float32)
            rotated = _fwht128_ref(pooled).to(torch.bfloat16)
            cache_loc = req_idx * 4 + pool_idx
            page, off = cache_loc // page_size, cache_loc % page_size
            if mode == "bf16":
                got = kv_cache[page, off]
                torch.testing.assert_close(got, rotated, atol=1e-2, rtol=1e-2)
            else:
                rot_f32 = rotated.to(torch.float32)
                scale_ref = torch.clamp(rot_f32.abs().max(), min=1e-4) / 127.0
                q_ref = (
                    _round_half_away_from_zero(rot_f32 / scale_ref)
                    .clamp(-127.0, 127.0)
                    .to(torch.int8)
                )
                page_bytes = kv_cache[page].reshape(-1)
                got_q = page_bytes[off * head_dim : (off + 1) * head_dim].view(
                    torch.int8
                )
                scale_byte_off = page_size * head_dim + off * 4
                got_s = page_bytes[scale_byte_off : scale_byte_off + 4].view(
                    torch.float32
                )[0]
                assert (got_q.to(torch.int32) - q_ref.to(torch.int32)).abs().max().item() <= 1
                torch.testing.assert_close(got_s, scale_ref, atol=1e-4, rtol=1e-3)
