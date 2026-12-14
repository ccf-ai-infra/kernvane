# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Opt-in MetaX C550 INT8 656B KV-cache Triton kernels for FlashMLA Sparse.

MetaX C550 (``xcore1000``) natively supports the 656-byte INT8 MLA KV-cache
layout in ``flash_mla_with_kvcache(..., is_fp8_kvcache=True)`` (43% smaller
than BF16 and faster on C550 decode), while FP8 (``uint8``/``fp8_e4m3fn``) is
only supported on ``x1600``.

Each 656-byte token slot stores:
- Bytes ``[0:512]``: 512 ``int8`` quantized NoPE values (4 groups of 128).
- Bytes ``[512:528]``: 4 ``float32`` per-group scales (``amax / 127.0``).
- Bytes ``[528:656]``: 64 ``bfloat16`` unquantized RoPE values.

Enable with ``KERNVANE_SAGE21_INT8_KV_656=1`` together with
``--kv-cache-dtype fp8_ds_mla`` (reuses the 656-byte per-token cache layout
and Mooncake raw-byte KV transfer without upstream vLLM edits).
"""

from __future__ import annotations

import os

import torch
from vllm.triton_utils import tl, triton

_INT8_KV_656_ENV = "KERNVANE_SAGE21_INT8_KV_656"


def is_int8_kv_656_enabled() -> bool:
    """Return True when opt-in C550 INT8 656B KV cache is enabled."""
    return os.environ.get(_INT8_KV_656_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


@triton.jit
def _concat_and_cache_mla_int8_656_kernel(
    kv_c_ptr,
    k_pe_ptr,
    kv_cache_ptr,
    slot_mapping_ptr,
    kv_c_stride_t,
    k_pe_stride_t,
    cache_stride_block,
    cache_stride_row,
    block_size: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    tok_idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + tok_idx).to(tl.int64)
    if slot < 0:
        return

    block_idx = slot // block_size
    block_off = slot % block_size
    dst_base = (
        kv_cache_ptr + block_idx * cache_stride_block + block_off * cache_stride_row
    )

    offs_128 = tl.arange(0, 128)
    src_kv_base = kv_c_ptr + tok_idx.to(tl.int64) * kv_c_stride_t

    # 4 groups of 128 dims -> 512 int8 values + 4 fp32 scales at bytes [512:528]
    scale_base_ptr = (dst_base + 512).to(tl.pointer_type(tl.float32))
    for g in tl.static_range(4):
        x = tl.load(src_kv_base + g * 128 + offs_128).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-6)
        scale = amax / 127.0
        v = x / scale
        rounded = tl.where(v >= 0.0, tl.floor(v + 0.5), tl.ceil(v - 0.5))
        q = tl.minimum(tl.maximum(rounded, -127.0), 127.0).to(tl.int8)
        tl.store(dst_base + g * 128 + offs_128, q)
        tl.store(scale_base_ptr + g, scale)

    # 64 unquantized bf16 RoPE dims at bytes [528:656] (zero-filled for NoPE)
    offs_64 = tl.arange(0, 64)
    rope_dst_ptr = (dst_base + 528).to(tl.pointer_type(tl.bfloat16))
    if HAS_ROPE:
        k_pe_vals = tl.load(k_pe_ptr + tok_idx.to(tl.int64) * k_pe_stride_t + offs_64)
        tl.store(rope_dst_ptr + offs_64, k_pe_vals)
    else:
        tl.store(rope_dst_ptr + offs_64, tl.zeros((64,), dtype=tl.bfloat16))


def concat_and_cache_mla_int8_656(
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Quantize ``kv_c_normed`` (512) to per-128-group INT8 and write 656B slot."""
    num_tokens = kv_c_normed.shape[0]
    if num_tokens == 0 or kv_cache.numel() == 0:
        return
    k_pe_2d = k_pe.squeeze(1) if k_pe.ndim == 3 else k_pe
    has_rope = k_pe_2d.numel() > 0 and k_pe_2d.shape[-1] == 64
    slots = slot_mapping.flatten()
    cache_i8 = kv_cache.view(torch.int8)
    block_size = cache_i8.shape[1]

    _concat_and_cache_mla_int8_656_kernel[(num_tokens,)](
        kv_c_normed,
        k_pe_2d if has_rope else kv_c_normed,
        cache_i8,
        slots,
        kv_c_normed.stride(0),
        k_pe_2d.stride(0) if has_rope else 0,
        cache_i8.stride(0),
        cache_i8.stride(1),
        block_size=block_size,
        HAS_ROPE=has_rope,
        num_warps=4,
    )

    from vllm_metax.diagnostics.precision_audit import (
        is_shadow_enabled,
        report_shadow_diff,
    )

    if is_shadow_enabled("mla.int8_kv_656"):
        valid = slots >= 0
        if bool(valid.any().item()):
            v_slots = slots[valid].to(torch.int64)
            flat_cache = cache_i8.reshape(-1, cache_i8.shape[-1])
            packed = flat_cache.index_select(0, v_slots)
            q_i8 = packed[:, :512].to(torch.float32).reshape(-1, 4, 128)
            scales = (
                packed[:, 512:528]
                .contiguous()
                .view(torch.float32)
                .reshape(-1, 4, 1)
            )
            dequant = (q_i8 * scales).reshape(-1, 512)
            ref = kv_c_normed[valid]
            report_shadow_diff(
                "mla.int8_kv_656",
                dequant,
                ref,
                extra={"num_valid_tokens": int(v_slots.numel())},
            )


@triton.jit
def _cp_gather_and_upconvert_int8_656_kernel(
    src_cache_ptr,
    dst_ptr,
    block_table_ptr,
    workspace_starts_ptr,
    seq_starts_ptr,
    num_reqs,
    bt_stride_req,
    cache_stride_block,
    cache_stride_row,
    dst_stride_row,
    block_size: tl.constexpr,
    HAS_SEQ_STARTS: tl.constexpr,
):
    tok_idx = tl.program_id(0)

    # Linear scan (num_reqs is small, typically <= 8 in prefill chunks) to find
    # the owning request r with workspace_starts[r] <= tok_idx.
    req_idx = tl.full((), 0, dtype=tl.int32)
    for r in range(1, num_reqs):
        start_r = tl.load(workspace_starts_ptr + r)
        req_idx = tl.where(start_r <= tok_idx, r, req_idx)

    req_ws_start = tl.load(workspace_starts_ptr + req_idx)
    local_tok = tok_idx - req_ws_start
    if HAS_SEQ_STARTS:
        local_tok += tl.load(seq_starts_ptr + req_idx)

    logical_block = local_tok // block_size
    block_off = local_tok % block_size
    phys_block = tl.load(
        block_table_ptr + req_idx.to(tl.int64) * bt_stride_req + logical_block
    ).to(tl.int64)

    src_base = (
        src_cache_ptr + phys_block * cache_stride_block + block_off * cache_stride_row
    )
    dst_base = dst_ptr + tok_idx.to(tl.int64) * dst_stride_row

    offs_128 = tl.arange(0, 128)
    scale_base_ptr = (src_base + 512).to(tl.pointer_type(tl.float32))
    for g in tl.static_range(4):
        q = tl.load(src_base + g * 128 + offs_128).to(tl.float32)
        scale = tl.load(scale_base_ptr + g)
        x = (q * scale).to(tl.bfloat16)
        tl.store(dst_base + g * 128 + offs_128, x)

    offs_64 = tl.arange(0, 64)
    rope_src_ptr = (src_base + 528).to(tl.pointer_type(tl.bfloat16))
    rope_vals = tl.load(rope_src_ptr + offs_64)
    tl.store(dst_base + 512 + offs_64, rope_vals)


def cp_gather_and_upconvert_int8_656_kv_cache(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    workspace_starts: torch.Tensor,
    batch_size: int,
    seq_starts: torch.Tensor | None = None,
) -> None:
    """Gather paged INT8 656B KV cache and dequantize to BF16 ``dst``."""
    total_tokens = dst.shape[0]
    if total_tokens == 0 or batch_size == 0:
        return
    cache_i8 = src_cache.view(torch.int8)
    block_size = cache_i8.shape[1]

    _cp_gather_and_upconvert_int8_656_kernel[(total_tokens,)](
        cache_i8,
        dst,
        block_table,
        workspace_starts,
        seq_starts if seq_starts is not None else workspace_starts,
        batch_size,
        block_table.stride(0),
        cache_i8.stride(0),
        cache_i8.stride(1),
        dst.stride(0),
        block_size=block_size,
        HAS_SEQ_STARTS=seq_starts is not None,
        num_warps=4,
    )
