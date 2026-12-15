# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for Qwen4Exp QSA sparse attention and cache updates."""

from __future__ import annotations

import os
from functools import lru_cache

import torch

from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
    triton_scalar_specialization_rep,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_metax import envs as metax_envs


@lru_cache(maxsize=1)
def _is_maca() -> bool:
    """we treat maca as sm90"""
    return True


_QSA_MTP_EXTRA_SLOTS = 24
_SPLITK_SCRATCH: dict[torch.device, torch.Tensor] = {}
_QSA_MMA_W11_RESOLVED = False
_QSA_MMA_W11_FN = None


def _get_qsa_mma_w11_fn():
    global _QSA_MMA_W11_RESOLVED, _QSA_MMA_W11_FN
    if not _QSA_MMA_W11_RESOLVED:
        from vllm_metax.ops.c550_qwen4_ops import get_qsa_decode_mma_c550_ops

        mma_ext = get_qsa_decode_mma_c550_ops()
        if mma_ext is not None:
            _QSA_MMA_W11_FN = getattr(mma_ext, "qsa_decode_nvfp4_mma_w11", None)
        _QSA_MMA_W11_RESOLVED = True
    return _QSA_MMA_W11_FN


def _env_int(name: str, default: int | None = None) -> int | None:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return int(val)


def _use_qsa_d64(head_dim: int) -> bool:
    """Use zero-spill D64/D128 sub-tiled QSA kernels for HEAD_DIM == 256."""
    return _is_maca() and head_dim == 256 and metax_envs.VLLM_METAX_QSA_D64


def _use_fp8_scaled256() -> bool:
    """Use 5-op bit-exact E4M3FN -> FP16 * 2^-8 decoder."""
    return _is_maca() and metax_envs.VLLM_METAX_QSA_FP8_SCALED256


def _use_nvfp4_fast3op() -> bool:
    """Use 3-op branch-free E2M1 -> FP16 * 2^-14 unpack."""
    return metax_envs.VLLM_METAX_QSA_NVFP4_FAST3OP


def _use_splitk_scratch() -> bool:
    """Reuse per-device Split-K scratch buffer outside CUDAGraph capture."""
    return metax_envs.VLLM_METAX_QSA_SPLITK_SCRATCH


def _get_splitk_scratch(
    device: torch.device,
    po_shape: tuple[int, ...],
    pl_shape: tuple[int, ...],
    po_numel: int,
    pl_numel: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Align partial_lse offset to 64 float32s (256 bytes).
    po_aligned = (po_numel + 63) & ~63
    need = po_aligned + pl_numel
    buf = _SPLITK_SCRATCH.get(device)
    if buf is None or buf.numel() < need:
        buf = torch.empty(need, dtype=torch.float32, device=device)
        _SPLITK_SCRATCH[device] = buf
    return (
        buf[:po_numel].view(po_shape),
        buf[po_aligned : po_aligned + pl_numel].view(pl_shape),
    )


@triton.jit
def _e4m3_to_fp32_fma(bits):
    """Decode IEEE FP8 E4M3FN byte codes stored as uint8 to FP32."""
    code = bits.to(tl.uint32)
    magnitude = code & 0x7F
    sign = (code & 0x80) << 24
    normal = ((magnitude << 20) + (120 << 23)).to(tl.float32, bitcast=True)
    subnormal = tl.fma(normal, 2.0, -0.015625)
    value = tl.where(magnitude < 8, subnormal, normal)
    result = value.to(tl.uint32, bitcast=True) | sign
    result = tl.where(magnitude == 0x7F, 0x7FC00000 | sign, result)
    return result.to(tl.float32, bitcast=True)


@triton.jit
def _e4m3_to_fp16_scaled256_u16(bits):
    """5-op bit-exact E4M3FN (uint8) -> FP16 * 2^-8 (normals + subnormals + +/-0)."""
    c = bits.to(tl.uint16)
    u = ((c & tl.full((), 0x0080, tl.uint16)) << tl.full((), 8, tl.uint16)) | (
        (c & tl.full((), 0x007F, tl.uint16)) << tl.full((), 7, tl.uint16)
    )
    return u.to(tl.float16, bitcast=True)


@triton.jit
def _fp32_to_e4m3_uint8(values):
    """Convert FP32 tensor to IEEE FP8 E4M3FN byte codes stored as uint8."""
    is_nan = values != values
    clamped = tl.minimum(tl.maximum(values, -448.0), 448.0)
    bits = clamped.to(tl.int32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    sign = (bits >> 24) & 0x80
    normal = ((magnitude + 0x7FFFF + ((magnitude >> 20) & 1)) >> 20) - 960
    subnormal = (tl.abs(clamped) + 16384.0).to(tl.int32, bitcast=True) - 0x46800000
    encoded = sign | tl.where(magnitude < 0x3C800000, subnormal, normal)
    encoded = tl.where(is_nan, 0x7F, encoded)
    return encoded.to(tl.uint8)


@triton.jit
def _fp32_to_e2m1_nibble(values):
    """Quantize FP32 values to 4-bit NVFP4 E2M1 nibble (uint8 in 0..15, RNE)."""
    sign = tl.where(values < 0.0, 8, 0).to(tl.uint8)
    ax = tl.abs(values)
    # Round-to-nearest-even across {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    # even codes (0, 2, 4, 6) win exact ties; odd codes (1, 3, 5) lose ties.
    code = (
        (ax > 0.25).to(tl.uint8)
        + (ax >= 0.75).to(tl.uint8)
        + (ax > 1.25).to(tl.uint8)
        + (ax >= 1.75).to(tl.uint8)
        + (ax > 2.50).to(tl.uint8)
        + (ax >= 3.50).to(tl.uint8)
        + (ax > 5.00).to(tl.uint8)
    )
    return sign | code


@triton.jit
def _quantize_nvfp4_row(x_f32, global_scale, HEAD_DIM: tl.constexpr):
    """Quantize a [HEAD_DIM] FP32 vector into packed NVFP4 E2M1 + block-16 E4M3FN scales.

    Returns ``(packed_u8[HEAD_DIM // 2], scales_u8[HEAD_DIM // 16])`` where
    byte ``j`` packs element ``2*j`` in the low nibble and ``2*j + 1`` in the
    high nibble.
    """
    NUM_GROUPS: tl.constexpr = HEAD_DIM // 16
    x_blk = tl.reshape(x_f32, (NUM_GROUPS, 16))
    amax = tl.max(tl.abs(x_blk), axis=1)
    raw_scale = amax / (6.0 * global_scale)
    scales_u8 = _fp32_to_e4m3_uint8(raw_scale)
    q_scale = _e4m3_to_fp32_fma(scales_u8) * global_scale
    inv_scale = tl.where(q_scale > 0.0, 1.0 / q_scale, 0.0)
    x_scaled = x_blk * inv_scale[:, None]
    x_even, x_odd = tl.split(tl.reshape(x_scaled, (NUM_GROUPS, 8, 2)))
    lo = _fp32_to_e2m1_nibble(x_even)
    hi = _fp32_to_e2m1_nibble(x_odd)
    packed_u8 = tl.reshape(lo | (hi << 4), (HEAD_DIM // 2,))
    return packed_u8, scales_u8


@triton.jit
def _e2m1_to_fp16_scaled2m14(nibble):
    """3-op branch-free bit-exact E2M1 nibble -> FP16 * 2^-14 (0x0200 subnormal for mag=1)."""
    c = nibble.to(tl.uint16)
    u = ((c & tl.full((), 0x0008, tl.uint16)) << tl.full((), 12, tl.uint16)) | (
        (c & tl.full((), 0x0007, tl.uint16)) << tl.full((), 9, tl.uint16)
    )
    return u.to(tl.float16, bitcast=True)


@triton.jit
def _e2m1_to_fp16_nosub(nibble):
    """FTZ-immune register-only E2M1 nibble -> exact unscaled FP16 (zero subnormals)."""
    c = nibble.to(tl.uint16)
    mag = c & tl.full((), 0x0007, tl.uint16)
    sign = (c & tl.full((), 0x0008, tl.uint16)) << tl.full((), 12, tl.uint16)
    u = tl.full((), 0x3800, tl.uint16) + (mag << tl.full((), 9, tl.uint16))
    u = tl.where(mag == 1, tl.full((), 0x3800, tl.uint16), u)
    u = tl.where(mag == 0, tl.full((), 0x0000, tl.uint16), u)
    return (u | sign).to(tl.float16, bitcast=True)


@triton.jit
def _unpack_nvfp4_qtr(
    packed_u8, scales_u8, BLOCK_N: tl.constexpr, USE_FAST3OP: tl.constexpr
):
    """Unpack (BLOCK_N, 32) packed E2M1 bytes + (BLOCK_N, 4) E4M3FN scales -> (BLOCK_N, 64) FP16.

    When USE_FAST3OP=True, returns exact ``val * 2^-8`` in FP16 (caller folds 256.0
    into softmax_scale / output_scale). When USE_FAST3OP=False, returns exact
    unscaled ``val`` in FP16 with zero FP16 subnormals anywhere (FTZ-immune).
    """
    lo = packed_u8 & tl.full((), 0x0F, tl.uint8)
    hi = packed_u8 >> tl.full((), 4, tl.uint8)
    if USE_FAST3OP:
        s_fp16 = _e4m3_to_fp16_scaled256_u16(scales_u8) * tl.full(
            (), 16384.0, tl.float16
        )
        s_bcast = tl.reshape(
            tl.broadcast_to(s_fp16[:, :, None], (BLOCK_N, 4, 8)), (BLOCK_N, 32)
        )
        v_lo = _e2m1_to_fp16_scaled2m14(lo) * s_bcast
        v_hi = _e2m1_to_fp16_scaled2m14(hi) * s_bcast
    else:
        s_fp16 = _e4m3_to_fp32_fma(scales_u8).to(tl.float16)
        s_bcast = tl.reshape(
            tl.broadcast_to(s_fp16[:, :, None], (BLOCK_N, 4, 8)), (BLOCK_N, 32)
        )
        v_lo = _e2m1_to_fp16_nosub(lo) * s_bcast
        v_hi = _e2m1_to_fp16_nosub(hi) * s_bcast
    return tl.reshape(tl.join(v_lo, v_hi), (BLOCK_N, 64))


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
    IS_FP8_UINT8: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    # The packed selection buffer carries one TRAILING COUNT COLUMN per row
    # (column TOPK of a TOPK+1-wide buffer): the row's valid-entry count,
    # written by the expand kernel. It is never a token index — the tile loop
    # and the index load below only ever cover columns [0, TOPK).
    valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    # softmax_scale is the host-side attention scale (1/sqrt(head_dim), with the
    # fp8 K dequant scale already pre-multiplied in); convert to log2 units once
    # here for the exp2-based online softmax.
    score_scale = softmax_scale * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        if IS_FP8_UINT8:
            keys_u8 = tl.load(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0,
            )
            values_u8 = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0,
            )
            keys = _e4m3_to_fp32_fma(keys_u8).to(query.dtype)
            values = _e4m3_to_fp32_fma(values_u8).to(tl.float16)
        else:
            keys = tl.load(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
            )
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            if IS_FP8:
                # e4m3 -> Q dtype is exact; keep the QK dot in Q's dtype (fp8 QK
                # measured slower here and less accurate).
                keys = keys.to(query.dtype)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16; for fp8
        # caches the K dequant scale is already folded into softmax_scale on the
        # host.
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        if IS_FP8 and not IS_FP8_UINT8:
            # Dequant V to fp16 (not bf16) for the PV dot: P <= 1 (online
            # softmax) so fp16 has the range, its wider mantissa is more
            # accurate, and the fp8->fp16 upcast with an fp16 PV dot is faster.
            values = values.to(tl.float16)
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    # Fold the fp8 V dequant scale (output_scale, 1.0 for bf16) into a per-row
    # reciprocal normalizer, so the output is a per-row multiply rather than a
    # HEAD_DIM-wide scale. The split-K LSE below keeps the unscaled normalizer,
    # so the merge stays correct.
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        # Preserve the unfused path's BF16 attention-output rounding before
        # applying the gate in FP32.
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit(do_not_specialize=["num_rows", "num_requests", "token_to_req_ptr"])
def _qsa_sparse_paged_gqa_d64_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
    IS_FP8_UINT8: tl.constexpr = False,
    USE_FP8_SCALED256: tl.constexpr = False,
    IS_NVFP4: tl.constexpr = False,
    USE_NVFP4_FAST3OP: tl.constexpr = True,
) -> None:
    """Zero-spill 4x64 sub-tiled sparse paged GQA kernel for HEAD_DIM == 256 on C500.

    Sub-tiling K and V into 64-dim quarters keeps peak live VGPRs below C500's
    256-VGPR/thread limit (0 spills for BF16 BN=32 and FP8 uint8 BN=32/16),
    deriving PAGE_SIZE dynamically from k_cache.shape[1].
    """
    QTR: tl.constexpr = 64
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)

    head_offsets = tl.arange(0, BLOCK_M)
    d_off = tl.arange(0, QTR)
    col_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    h_mask = head_offsets[:, None] < GROUP_SIZE
    q_base = (
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
    )
    q0 = tl.load(q_base + d_off[None, :], mask=h_mask, other=0.0)
    q1 = tl.load(q_base + (64 + d_off[None, :]), mask=h_mask, other=0.0)
    q2 = tl.load(q_base + (128 + d_off[None, :]), mask=h_mask, other=0.0)
    q3 = tl.load(q_base + (192 + d_off[None, :]), mask=h_mask, other=0.0)
    if (IS_FP8_UINT8 and USE_FP8_SCALED256) or IS_NVFP4:
        q0 = q0.to(tl.float16)
        q1 = q1.to(tl.float16)
        q2 = q2.to(tl.float16)
        q3 = q3.to(tl.float16)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634
    tile_end = tl.minimum(
        NUM_TILES, tl.cdiv(tl.minimum(tl.maximum(valid_count, 0), TOPK), BLOCK_N)
    )

    k_head_base = k_cache_ptr + kv_head * stride_k_head
    v_head_base = v_cache_ptr + kv_head * stride_v_head
    bt_row = block_table_ptr + safe_request * stride_table_req
    idx_row = indices_ptr + row * stride_indices_row

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + col_offsets
        logical_token = tl.load(idx_row + columns, mask=columns < TOPK, other=-1)
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            bt_row + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        k_rows = (
            k_head_base
            + safe_page * stride_k_block
            + page_offset.to(tl.int64) * stride_k_token
        )

        if IS_NVFP4:
            p_off = tl.arange(0, 32)
            s_off = tl.arange(0, 4)
            kb0 = tl.load(
                k_rows[:, None] + p_off[None, :],
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            ks0 = tl.load(
                k_rows[:, None] + (128 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            k0 = _unpack_nvfp4_qtr(kb0, ks0, BLOCK_N, USE_NVFP4_FAST3OP)
            scores = tl.dot(q0, tl.trans(k0))
            kb1 = tl.load(
                k_rows[:, None] + (32 + p_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            ks1 = tl.load(
                k_rows[:, None] + (132 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            k1 = _unpack_nvfp4_qtr(kb1, ks1, BLOCK_N, USE_NVFP4_FAST3OP)
            scores = tl.dot(q1, tl.trans(k1), acc=scores)
            kb2 = tl.load(
                k_rows[:, None] + (64 + p_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            ks2 = tl.load(
                k_rows[:, None] + (136 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            k2 = _unpack_nvfp4_qtr(kb2, ks2, BLOCK_N, USE_NVFP4_FAST3OP)
            scores = tl.dot(q2, tl.trans(k2), acc=scores)
            kb3 = tl.load(
                k_rows[:, None] + (96 + p_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            ks3 = tl.load(
                k_rows[:, None] + (140 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            k3 = _unpack_nvfp4_qtr(kb3, ks3, BLOCK_N, USE_NVFP4_FAST3OP)
            scores = tl.dot(q3, tl.trans(k3), acc=scores)
        elif IS_FP8_UINT8:
            if USE_FP8_SCALED256:
                k0 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        k_rows[:, None] + d_off[None, :],
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                scores = tl.dot(q0, tl.trans(k0))
                k1 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        k_rows[:, None] + (64 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                scores = tl.dot(q1, tl.trans(k1), acc=scores)
                k2 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        k_rows[:, None] + (128 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                scores = tl.dot(q2, tl.trans(k2), acc=scores)
                k3 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        k_rows[:, None] + (192 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                scores = tl.dot(q3, tl.trans(k3), acc=scores)
            else:
                k0 = _e4m3_to_fp32_fma(
                    tl.load(
                        k_rows[:, None] + d_off[None, :],
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(q0.dtype)
                scores = tl.dot(q0, tl.trans(k0))
                k1 = _e4m3_to_fp32_fma(
                    tl.load(
                        k_rows[:, None] + (64 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(q0.dtype)
                scores = tl.dot(q1, tl.trans(k1), acc=scores)
                k2 = _e4m3_to_fp32_fma(
                    tl.load(
                        k_rows[:, None] + (128 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(q0.dtype)
                scores = tl.dot(q2, tl.trans(k2), acc=scores)
                k3 = _e4m3_to_fp32_fma(
                    tl.load(
                        k_rows[:, None] + (192 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(q0.dtype)
                scores = tl.dot(q3, tl.trans(k3), acc=scores)
        else:
            k0 = tl.load(
                k_rows[:, None] + d_off[None, :],
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                k0 = k0.to(q0.dtype)
            scores = tl.dot(q0, tl.trans(k0))
            k1 = tl.load(
                k_rows[:, None] + (64 + d_off[None, :]),
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                k1 = k1.to(q0.dtype)
            scores = tl.dot(q1, tl.trans(k1), acc=scores)
            k2 = tl.load(
                k_rows[:, None] + (128 + d_off[None, :]),
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                k2 = k2.to(q0.dtype)
            scores = tl.dot(q2, tl.trans(k2), acc=scores)
            k3 = tl.load(
                k_rows[:, None] + (192 + d_off[None, :]),
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                k3 = k3.to(q0.dtype)
            scores = tl.dot(q3, tl.trans(k3), acc=scores)

        scores = tl.where(valid[None, :], scores * score_scale, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        v_rows = (
            v_head_base
            + safe_page * stride_v_block
            + page_offset.to(tl.int64) * stride_v_token
        )

        if IS_NVFP4:
            p_off = tl.arange(0, 32)
            s_off = tl.arange(0, 4)
            p = probabilities.to(tl.float16)
            vb0 = tl.load(
                v_rows[:, None] + p_off[None, :],
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            vs0 = tl.load(
                v_rows[:, None] + (128 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            v0 = _unpack_nvfp4_qtr(vb0, vs0, BLOCK_N, USE_NVFP4_FAST3OP)
            acc0 = tl.dot(p, v0, acc=acc0 * alpha[:, None])
            vb1 = tl.load(
                v_rows[:, None] + (32 + p_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            vs1 = tl.load(
                v_rows[:, None] + (132 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            v1 = _unpack_nvfp4_qtr(vb1, vs1, BLOCK_N, USE_NVFP4_FAST3OP)
            acc1 = tl.dot(p, v1, acc=acc1 * alpha[:, None])
            vb2 = tl.load(
                v_rows[:, None] + (64 + p_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            vs2 = tl.load(
                v_rows[:, None] + (136 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            v2 = _unpack_nvfp4_qtr(vb2, vs2, BLOCK_N, USE_NVFP4_FAST3OP)
            acc2 = tl.dot(p, v2, acc=acc2 * alpha[:, None])
            vb3 = tl.load(
                v_rows[:, None] + (96 + p_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            vs3 = tl.load(
                v_rows[:, None] + (140 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            v3 = _unpack_nvfp4_qtr(vb3, vs3, BLOCK_N, USE_NVFP4_FAST3OP)
            acc3 = tl.dot(p, v3, acc=acc3 * alpha[:, None])
        elif IS_FP8_UINT8:
            p = probabilities.to(tl.float16)
            if USE_FP8_SCALED256:
                v0 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        v_rows[:, None] + d_off[None, :],
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                acc0 = tl.dot(p, v0, acc=acc0 * alpha[:, None])
                v1 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        v_rows[:, None] + (64 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                acc1 = tl.dot(p, v1, acc=acc1 * alpha[:, None])
                v2 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        v_rows[:, None] + (128 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                acc2 = tl.dot(p, v2, acc=acc2 * alpha[:, None])
                v3 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        v_rows[:, None] + (192 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                acc3 = tl.dot(p, v3, acc=acc3 * alpha[:, None])
            else:
                v0 = _e4m3_to_fp32_fma(
                    tl.load(
                        v_rows[:, None] + d_off[None, :],
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(tl.float16)
                acc0 = tl.dot(p, v0, acc=acc0 * alpha[:, None])
                v1 = _e4m3_to_fp32_fma(
                    tl.load(
                        v_rows[:, None] + (64 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(tl.float16)
                acc1 = tl.dot(p, v1, acc=acc1 * alpha[:, None])
                v2 = _e4m3_to_fp32_fma(
                    tl.load(
                        v_rows[:, None] + (128 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(tl.float16)
                acc2 = tl.dot(p, v2, acc=acc2 * alpha[:, None])
                v3 = _e4m3_to_fp32_fma(
                    tl.load(
                        v_rows[:, None] + (192 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(tl.float16)
                acc3 = tl.dot(p, v3, acc=acc3 * alpha[:, None])
        else:
            p = probabilities.to(tl.float16 if IS_FP8 else q0.dtype)
            v0 = tl.load(
                v_rows[:, None] + d_off[None, :],
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                v0 = v0.to(tl.float16)
            acc0 = tl.dot(p, v0, acc=acc0 * alpha[:, None])
            v1 = tl.load(
                v_rows[:, None] + (64 + d_off[None, :]),
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                v1 = v1.to(tl.float16)
            acc1 = tl.dot(p, v1, acc=acc1 * alpha[:, None])
            v2 = tl.load(
                v_rows[:, None] + (128 + d_off[None, :]),
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                v2 = v2.to(tl.float16)
            acc2 = tl.dot(p, v2, acc=acc2 * alpha[:, None])
            v3 = tl.load(
                v_rows[:, None] + (192 + d_off[None, :]),
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                v3 = v3.to(tl.float16)
            acc3 = tl.dot(p, v3, acc=acc3 * alpha[:, None])

        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    if NUM_SPLITS == 1:
        out_base = (
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
        )
        g_base = (
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
        )
        no0 = tl.where(has_values[:, None], acc0 * inv_normalizer[:, None], 0.0).to(
            output_ptr.dtype.element_ty
        )
        g0 = tl.load(g_base + d_off[None, :], mask=h_mask, other=0.0).to(tl.float32)
        tl.store(
            out_base + d_off[None, :],
            no0.to(tl.float32) * tl.sigmoid(g0),
            mask=h_mask,
        )
        no1 = tl.where(has_values[:, None], acc1 * inv_normalizer[:, None], 0.0).to(
            output_ptr.dtype.element_ty
        )
        g1 = tl.load(g_base + (64 + d_off[None, :]), mask=h_mask, other=0.0).to(
            tl.float32
        )
        tl.store(
            out_base + (64 + d_off[None, :]),
            no1.to(tl.float32) * tl.sigmoid(g1),
            mask=h_mask,
        )
        no2 = tl.where(has_values[:, None], acc2 * inv_normalizer[:, None], 0.0).to(
            output_ptr.dtype.element_ty
        )
        g2 = tl.load(g_base + (128 + d_off[None, :]), mask=h_mask, other=0.0).to(
            tl.float32
        )
        tl.store(
            out_base + (128 + d_off[None, :]),
            no2.to(tl.float32) * tl.sigmoid(g2),
            mask=h_mask,
        )
        no3 = tl.where(has_values[:, None], acc3 * inv_normalizer[:, None], 0.0).to(
            output_ptr.dtype.element_ty
        )
        g3 = tl.load(g_base + (192 + d_off[None, :]), mask=h_mask, other=0.0).to(
            tl.float32
        )
        tl.store(
            out_base + (192 + d_off[None, :]),
            no3.to(tl.float32) * tl.sigmoid(g3),
            mask=h_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        p_base = (
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
        )
        tl.store(
            p_base + d_off[None, :],
            tl.where(has_values[:, None], acc0 * inv_normalizer[:, None], 0.0),
            mask=h_mask,
        )
        tl.store(
            p_base + (64 + d_off[None, :]),
            tl.where(has_values[:, None], acc1 * inv_normalizer[:, None], 0.0),
            mask=h_mask,
        )
        tl.store(
            p_base + (128 + d_off[None, :]),
            tl.where(has_values[:, None], acc2 * inv_normalizer[:, None], 0.0),
            mask=h_mask,
        )
        tl.store(
            p_base + (192 + d_off[None, :]),
            tl.where(has_values[:, None], acc3 * inv_normalizer[:, None], 0.0),
            mask=h_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa_sparse_paged_gqa_mq_d64_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    Q_PACK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
    IS_FP8_UINT8: tl.constexpr = False,
    USE_FP8_SCALED256: tl.constexpr = False,
    IS_NVFP4: tl.constexpr = False,
    USE_NVFP4_FAST3OP: tl.constexpr = True,
    EARLY_EXIT_EMPTY: tl.constexpr = False,
) -> None:
    """Multi-query shared-KV 4x64 sub-tiled sparse paged GQA kernel on C500.

    Packs Q_PACK consecutive queries from the same request (e.g. Q_PACK=4 ->
    BLOCK_M=32, or Q_PACK=5 -> BLOCK_M=64 with m_valid masking) to load K/V
    once from the anchor-shared superset indices of last_row and apply
    per-query causal length masking via vc_per_m.
    """
    QTR: tl.constexpr = 64
    PACK_M: tl.constexpr = Q_PACK * GROUP_SIZE
    BLOCK_M: tl.constexpr = triton.next_power_of_2(PACK_M)
    HAS_M_PAD: tl.constexpr = BLOCK_M != PACK_M
    group_id = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    row_base = group_id * Q_PACK
    last_row = row_base + Q_PACK - 1

    m_offsets = tl.arange(0, BLOCK_M)
    m_valid = m_offsets < PACK_M
    q_local = (
        tl.minimum(m_offsets // GROUP_SIZE, Q_PACK - 1)
        if HAS_M_PAD
        else (m_offsets // GROUP_SIZE)
    )
    h_local = m_offsets % GROUP_SIZE
    q_rows = row_base + q_local
    first_head = kv_head * GROUP_SIZE

    if HAS_M_PAD:
        vc_per_m = tl.where(
            m_valid,
            tl.maximum(
                tl.load(
                    indices_ptr + q_rows * stride_indices_row + TOPK,
                    mask=m_valid,
                    other=0,
                ),
                0,
            ),
            0,
        )
    else:
        vc_per_m = tl.maximum(
            tl.load(indices_ptr + q_rows * stride_indices_row + TOPK), 0
        )
    max_vc = tl.max(vc_per_m, axis=0)
    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(max_vc, TOPK), BLOCK_N))

    if EARLY_EXIT_EMPTY and NUM_SPLITS > 1:
        if split_id >= tile_end:
            partial_rows = (split_id * num_rows + q_rows).to(tl.int64)
            if HAS_M_PAD:
                tl.store(
                    partial_lse_ptr
                    + partial_rows * NUM_QUERY_HEADS
                    + first_head
                    + h_local,
                    tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32),
                    mask=m_valid,
                )
            else:
                tl.store(
                    partial_lse_ptr
                    + partial_rows * NUM_QUERY_HEADS
                    + first_head
                    + h_local,
                    tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32),
                )
            return

    request = tl.load(token_to_req_ptr + row_base)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    d_off = tl.arange(0, QTR)
    col_offsets = tl.arange(0, BLOCK_N)
    q_base = (
        q_ptr
        + q_rows[:, None] * stride_q_row
        + (first_head + h_local[:, None]) * stride_q_head
    )
    if HAS_M_PAD:
        q0 = tl.load(q_base + d_off[None, :], mask=m_valid[:, None], other=0.0)
        q1 = tl.load(q_base + (64 + d_off[None, :]), mask=m_valid[:, None], other=0.0)
        q2 = tl.load(q_base + (128 + d_off[None, :]), mask=m_valid[:, None], other=0.0)
        q3 = tl.load(q_base + (192 + d_off[None, :]), mask=m_valid[:, None], other=0.0)
    else:
        q0 = tl.load(q_base + d_off[None, :])
        q1 = tl.load(q_base + (64 + d_off[None, :]))
        q2 = tl.load(q_base + (128 + d_off[None, :]))
        q3 = tl.load(q_base + (192 + d_off[None, :]))
    if (IS_FP8_UINT8 and USE_FP8_SCALED256) or IS_NVFP4:
        q0 = q0.to(tl.float16)
        q1 = q1.to(tl.float16)
        q2 = q2.to(tl.float16)
        q3 = q3.to(tl.float16)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634

    k_head_base = k_cache_ptr + kv_head * stride_k_head
    v_head_base = v_cache_ptr + kv_head * stride_v_head
    bt_row = block_table_ptr + safe_request * stride_table_req
    idx_row = indices_ptr + last_row * stride_indices_row

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + col_offsets
        logical_token = tl.load(idx_row + columns, mask=columns < TOPK, other=-1)
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            bt_row + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        k_rows = (
            k_head_base
            + safe_page * stride_k_block
            + page_offset.to(tl.int64) * stride_k_token
        )

        if IS_NVFP4:
            p_off = tl.arange(0, 32)
            s_off = tl.arange(0, 4)
            kb0 = tl.load(
                k_rows[:, None] + p_off[None, :],
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            ks0 = tl.load(
                k_rows[:, None] + (128 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            k0 = _unpack_nvfp4_qtr(kb0, ks0, BLOCK_N, USE_NVFP4_FAST3OP)
            scores = tl.dot(q0, tl.trans(k0))
            kb1 = tl.load(
                k_rows[:, None] + (32 + p_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            ks1 = tl.load(
                k_rows[:, None] + (132 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            k1 = _unpack_nvfp4_qtr(kb1, ks1, BLOCK_N, USE_NVFP4_FAST3OP)
            scores = tl.dot(q1, tl.trans(k1), acc=scores)
            kb2 = tl.load(
                k_rows[:, None] + (64 + p_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            ks2 = tl.load(
                k_rows[:, None] + (136 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            k2 = _unpack_nvfp4_qtr(kb2, ks2, BLOCK_N, USE_NVFP4_FAST3OP)
            scores = tl.dot(q2, tl.trans(k2), acc=scores)
            kb3 = tl.load(
                k_rows[:, None] + (96 + p_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            ks3 = tl.load(
                k_rows[:, None] + (140 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            k3 = _unpack_nvfp4_qtr(kb3, ks3, BLOCK_N, USE_NVFP4_FAST3OP)
            scores = tl.dot(q3, tl.trans(k3), acc=scores)
        elif IS_FP8_UINT8:
            if USE_FP8_SCALED256:
                k0 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        k_rows[:, None] + d_off[None, :],
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                scores = tl.dot(q0, tl.trans(k0))
                k1 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        k_rows[:, None] + (64 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                scores = tl.dot(q1, tl.trans(k1), acc=scores)
                k2 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        k_rows[:, None] + (128 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                scores = tl.dot(q2, tl.trans(k2), acc=scores)
                k3 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        k_rows[:, None] + (192 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                scores = tl.dot(q3, tl.trans(k3), acc=scores)
            else:
                k0 = _e4m3_to_fp32_fma(
                    tl.load(
                        k_rows[:, None] + d_off[None, :],
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(q0.dtype)
                scores = tl.dot(q0, tl.trans(k0))
                k1 = _e4m3_to_fp32_fma(
                    tl.load(
                        k_rows[:, None] + (64 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(q0.dtype)
                scores = tl.dot(q1, tl.trans(k1), acc=scores)
                k2 = _e4m3_to_fp32_fma(
                    tl.load(
                        k_rows[:, None] + (128 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(q0.dtype)
                scores = tl.dot(q2, tl.trans(k2), acc=scores)
                k3 = _e4m3_to_fp32_fma(
                    tl.load(
                        k_rows[:, None] + (192 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(q0.dtype)
                scores = tl.dot(q3, tl.trans(k3), acc=scores)
        else:
            k0 = tl.load(
                k_rows[:, None] + d_off[None, :],
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                k0 = k0.to(q0.dtype)
            scores = tl.dot(q0, tl.trans(k0))
            k1 = tl.load(
                k_rows[:, None] + (64 + d_off[None, :]),
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                k1 = k1.to(q0.dtype)
            scores = tl.dot(q1, tl.trans(k1), acc=scores)
            k2 = tl.load(
                k_rows[:, None] + (128 + d_off[None, :]),
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                k2 = k2.to(q0.dtype)
            scores = tl.dot(q2, tl.trans(k2), acc=scores)
            k3 = tl.load(
                k_rows[:, None] + (192 + d_off[None, :]),
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                k3 = k3.to(q0.dtype)
            scores = tl.dot(q3, tl.trans(k3), acc=scores)

        valid_2d = valid[None, :] & (columns[None, :] < vc_per_m[:, None])
        scores = tl.where(valid_2d, scores * score_scale, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid_2d, tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        v_rows = (
            v_head_base
            + safe_page * stride_v_block
            + page_offset.to(tl.int64) * stride_v_token
        )

        if IS_NVFP4:
            p_off = tl.arange(0, 32)
            s_off = tl.arange(0, 4)
            p = probabilities.to(tl.float16)
            vb0 = tl.load(
                v_rows[:, None] + p_off[None, :],
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            vs0 = tl.load(
                v_rows[:, None] + (128 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            v0 = _unpack_nvfp4_qtr(vb0, vs0, BLOCK_N, USE_NVFP4_FAST3OP)
            acc0 = tl.dot(p, v0, acc=acc0 * alpha[:, None])
            vb1 = tl.load(
                v_rows[:, None] + (32 + p_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            vs1 = tl.load(
                v_rows[:, None] + (132 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            v1 = _unpack_nvfp4_qtr(vb1, vs1, BLOCK_N, USE_NVFP4_FAST3OP)
            acc1 = tl.dot(p, v1, acc=acc1 * alpha[:, None])
            vb2 = tl.load(
                v_rows[:, None] + (64 + p_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            vs2 = tl.load(
                v_rows[:, None] + (136 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            v2 = _unpack_nvfp4_qtr(vb2, vs2, BLOCK_N, USE_NVFP4_FAST3OP)
            acc2 = tl.dot(p, v2, acc=acc2 * alpha[:, None])
            vb3 = tl.load(
                v_rows[:, None] + (96 + p_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            vs3 = tl.load(
                v_rows[:, None] + (140 + s_off[None, :]),
                mask=valid[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            v3 = _unpack_nvfp4_qtr(vb3, vs3, BLOCK_N, USE_NVFP4_FAST3OP)
            acc3 = tl.dot(p, v3, acc=acc3 * alpha[:, None])
        elif IS_FP8_UINT8:
            p = probabilities.to(tl.float16)
            if USE_FP8_SCALED256:
                v0 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        v_rows[:, None] + d_off[None, :],
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                acc0 = tl.dot(p, v0, acc=acc0 * alpha[:, None])
                v1 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        v_rows[:, None] + (64 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                acc1 = tl.dot(p, v1, acc=acc1 * alpha[:, None])
                v2 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        v_rows[:, None] + (128 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                acc2 = tl.dot(p, v2, acc=acc2 * alpha[:, None])
                v3 = _e4m3_to_fp16_scaled256_u16(
                    tl.load(
                        v_rows[:, None] + (192 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                )
                acc3 = tl.dot(p, v3, acc=acc3 * alpha[:, None])
            else:
                v0 = _e4m3_to_fp32_fma(
                    tl.load(
                        v_rows[:, None] + d_off[None, :],
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(tl.float16)
                acc0 = tl.dot(p, v0, acc=acc0 * alpha[:, None])
                v1 = _e4m3_to_fp32_fma(
                    tl.load(
                        v_rows[:, None] + (64 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(tl.float16)
                acc1 = tl.dot(p, v1, acc=acc1 * alpha[:, None])
                v2 = _e4m3_to_fp32_fma(
                    tl.load(
                        v_rows[:, None] + (128 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(tl.float16)
                acc2 = tl.dot(p, v2, acc=acc2 * alpha[:, None])
                v3 = _e4m3_to_fp32_fma(
                    tl.load(
                        v_rows[:, None] + (192 + d_off[None, :]),
                        mask=valid[:, None],
                        other=0,
                        eviction_policy="evict_first",
                    )
                ).to(tl.float16)
                acc3 = tl.dot(p, v3, acc=acc3 * alpha[:, None])
        else:
            p = probabilities.to(tl.float16 if IS_FP8 else q0.dtype)
            v0 = tl.load(
                v_rows[:, None] + d_off[None, :],
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                v0 = v0.to(tl.float16)
            acc0 = tl.dot(p, v0, acc=acc0 * alpha[:, None])
            v1 = tl.load(
                v_rows[:, None] + (64 + d_off[None, :]),
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                v1 = v1.to(tl.float16)
            acc1 = tl.dot(p, v1, acc=acc1 * alpha[:, None])
            v2 = tl.load(
                v_rows[:, None] + (128 + d_off[None, :]),
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                v2 = v2.to(tl.float16)
            acc2 = tl.dot(p, v2, acc=acc2 * alpha[:, None])
            v3 = tl.load(
                v_rows[:, None] + (192 + d_off[None, :]),
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                v3 = v3.to(tl.float16)
            acc3 = tl.dot(p, v3, acc=acc3 * alpha[:, None])

        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = (normalizer > 0) & m_valid if HAS_M_PAD else (normalizer > 0)
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    if NUM_SPLITS == 1:
        out_base = (
            output_ptr
            + q_rows[:, None] * stride_output_row
            + (first_head + h_local[:, None]) * stride_output_head
        )
        g_base = (
            output_gate_ptr
            + q_rows[:, None] * stride_output_gate_row
            + (first_head + h_local[:, None]) * stride_output_gate_head
        )
        no0 = tl.where(has_values[:, None], acc0 * inv_normalizer[:, None], 0.0).to(
            output_ptr.dtype.element_ty
        )
        no1 = tl.where(has_values[:, None], acc1 * inv_normalizer[:, None], 0.0).to(
            output_ptr.dtype.element_ty
        )
        no2 = tl.where(has_values[:, None], acc2 * inv_normalizer[:, None], 0.0).to(
            output_ptr.dtype.element_ty
        )
        no3 = tl.where(has_values[:, None], acc3 * inv_normalizer[:, None], 0.0).to(
            output_ptr.dtype.element_ty
        )
        if HAS_M_PAD:
            g0 = tl.load(g_base + d_off[None, :], mask=m_valid[:, None], other=0.0).to(
                tl.float32
            )
            tl.store(
                out_base + d_off[None, :],
                no0.to(tl.float32) * tl.sigmoid(g0),
                mask=m_valid[:, None],
            )
            g1 = tl.load(
                g_base + (64 + d_off[None, :]), mask=m_valid[:, None], other=0.0
            ).to(tl.float32)
            tl.store(
                out_base + (64 + d_off[None, :]),
                no1.to(tl.float32) * tl.sigmoid(g1),
                mask=m_valid[:, None],
            )
            g2 = tl.load(
                g_base + (128 + d_off[None, :]), mask=m_valid[:, None], other=0.0
            ).to(tl.float32)
            tl.store(
                out_base + (128 + d_off[None, :]),
                no2.to(tl.float32) * tl.sigmoid(g2),
                mask=m_valid[:, None],
            )
            g3 = tl.load(
                g_base + (192 + d_off[None, :]), mask=m_valid[:, None], other=0.0
            ).to(tl.float32)
            tl.store(
                out_base + (192 + d_off[None, :]),
                no3.to(tl.float32) * tl.sigmoid(g3),
                mask=m_valid[:, None],
            )
        else:
            g0 = tl.load(g_base + d_off[None, :]).to(tl.float32)
            tl.store(out_base + d_off[None, :], no0.to(tl.float32) * tl.sigmoid(g0))
            g1 = tl.load(g_base + (64 + d_off[None, :])).to(tl.float32)
            tl.store(
                out_base + (64 + d_off[None, :]), no1.to(tl.float32) * tl.sigmoid(g1)
            )
            g2 = tl.load(g_base + (128 + d_off[None, :])).to(tl.float32)
            tl.store(
                out_base + (128 + d_off[None, :]), no2.to(tl.float32) * tl.sigmoid(g2)
            )
            g3 = tl.load(g_base + (192 + d_off[None, :])).to(tl.float32)
            tl.store(
                out_base + (192 + d_off[None, :]), no3.to(tl.float32) * tl.sigmoid(g3)
            )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_rows = (split_id * num_rows + q_rows).to(tl.int64)
        p_base = (
            partial_output_ptr
            + (partial_rows[:, None] * NUM_QUERY_HEADS + first_head + h_local[:, None])
            * HEAD_DIM
        )
        if HAS_M_PAD:
            tl.store(
                p_base + d_off[None, :],
                tl.where(has_values[:, None], acc0 * inv_normalizer[:, None], 0.0),
                mask=m_valid[:, None],
            )
            tl.store(
                p_base + (64 + d_off[None, :]),
                tl.where(has_values[:, None], acc1 * inv_normalizer[:, None], 0.0),
                mask=m_valid[:, None],
            )
            tl.store(
                p_base + (128 + d_off[None, :]),
                tl.where(has_values[:, None], acc2 * inv_normalizer[:, None], 0.0),
                mask=m_valid[:, None],
            )
            tl.store(
                p_base + (192 + d_off[None, :]),
                tl.where(has_values[:, None], acc3 * inv_normalizer[:, None], 0.0),
                mask=m_valid[:, None],
            )
            tl.store(
                partial_lse_ptr + partial_rows * NUM_QUERY_HEADS + first_head + h_local,
                partial_lse,
                mask=m_valid,
            )
        else:
            tl.store(
                p_base + d_off[None, :],
                tl.where(has_values[:, None], acc0 * inv_normalizer[:, None], 0.0),
            )
            tl.store(
                p_base + (64 + d_off[None, :]),
                tl.where(has_values[:, None], acc1 * inv_normalizer[:, None], 0.0),
            )
            tl.store(
                p_base + (128 + d_off[None, :]),
                tl.where(has_values[:, None], acc2 * inv_normalizer[:, None], 0.0),
            )
            tl.store(
                p_base + (192 + d_off[None, :]),
                tl.where(has_values[:, None], acc3 * inv_normalizer[:, None], 0.0),
            )
            tl.store(
                partial_lse_ptr + partial_rows * NUM_QUERY_HEADS + first_head + h_local,
                partial_lse,
            )


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa_sparse_paged_gqa_d128_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
    IS_FP8_UINT8: tl.constexpr = False,
) -> None:
    """Zero-spill 2x128 sub-tiled sparse paged GQA kernel for BF16 decode on C500."""
    HALF: tl.constexpr = 128
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)

    head_offsets = tl.arange(0, BLOCK_M)
    d_off = tl.arange(0, HALF)
    col_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    h_mask = head_offsets[:, None] < GROUP_SIZE
    q_base = (
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
    )
    q0 = tl.load(q_base + d_off[None, :], mask=h_mask, other=0.0)
    q1 = tl.load(q_base + (HALF + d_off[None, :]), mask=h_mask, other=0.0)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634
    tile_end = tl.minimum(
        NUM_TILES, tl.cdiv(tl.minimum(tl.maximum(valid_count, 0), TOPK), BLOCK_N)
    )

    k_head_base = k_cache_ptr + kv_head * stride_k_head
    v_head_base = v_cache_ptr + kv_head * stride_v_head
    bt_row = block_table_ptr + safe_request * stride_table_req
    idx_row = indices_ptr + row * stride_indices_row

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + col_offsets
        logical_token = tl.load(idx_row + columns, mask=columns < TOPK, other=-1)
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            bt_row + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        k_rows = (
            k_head_base
            + safe_page * stride_k_block
            + page_offset.to(tl.int64) * stride_k_token
        )

        if IS_FP8_UINT8:
            k0 = _e4m3_to_fp32_fma(
                tl.load(
                    k_rows[:, None] + d_off[None, :],
                    mask=valid[:, None],
                    other=0,
                    eviction_policy="evict_first",
                )
            ).to(q0.dtype)
            scores = tl.dot(q0, tl.trans(k0))
            k1 = _e4m3_to_fp32_fma(
                tl.load(
                    k_rows[:, None] + (HALF + d_off[None, :]),
                    mask=valid[:, None],
                    other=0,
                )
            ).to(q0.dtype)
            scores = tl.dot(q1, tl.trans(k1), acc=scores)
        else:
            k0 = tl.load(
                k_rows[:, None] + d_off[None, :],
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                k0 = k0.to(q0.dtype)
            scores = tl.dot(q0, tl.trans(k0))
            k1 = tl.load(
                k_rows[:, None] + (HALF + d_off[None, :]),
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                k1 = k1.to(q0.dtype)
            scores = tl.dot(q1, tl.trans(k1), acc=scores)

        scores = tl.where(valid[None, :], scores * score_scale, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        v_rows = (
            v_head_base
            + safe_page * stride_v_block
            + page_offset.to(tl.int64) * stride_v_token
        )

        if IS_FP8_UINT8:
            p = probabilities.to(tl.float16)
            v0 = _e4m3_to_fp32_fma(
                tl.load(
                    v_rows[:, None] + d_off[None, :],
                    mask=valid[:, None],
                    other=0,
                    eviction_policy="evict_first",
                )
            ).to(tl.float16)
            acc0 = tl.dot(p, v0, acc=acc0 * alpha[:, None])
            v1 = _e4m3_to_fp32_fma(
                tl.load(
                    v_rows[:, None] + (HALF + d_off[None, :]),
                    mask=valid[:, None],
                    other=0,
                )
            ).to(tl.float16)
            acc1 = tl.dot(p, v1, acc=acc1 * alpha[:, None])
        else:
            p = probabilities.to(tl.float16 if IS_FP8 else q0.dtype)
            v0 = tl.load(
                v_rows[:, None] + d_off[None, :],
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                v0 = v0.to(tl.float16)
            acc0 = tl.dot(p, v0, acc=acc0 * alpha[:, None])
            v1 = tl.load(
                v_rows[:, None] + (HALF + d_off[None, :]),
                mask=valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if IS_FP8:
                v1 = v1.to(tl.float16)
            acc1 = tl.dot(p, v1, acc=acc1 * alpha[:, None])

        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    if NUM_SPLITS == 1:
        out_base = (
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
        )
        g_base = (
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
        )
        no0 = tl.where(has_values[:, None], acc0 * inv_normalizer[:, None], 0.0).to(
            output_ptr.dtype.element_ty
        )
        g0 = tl.load(g_base + d_off[None, :], mask=h_mask, other=0.0).to(tl.float32)
        tl.store(
            out_base + d_off[None, :],
            no0.to(tl.float32) * tl.sigmoid(g0),
            mask=h_mask,
        )
        no1 = tl.where(has_values[:, None], acc1 * inv_normalizer[:, None], 0.0).to(
            output_ptr.dtype.element_ty
        )
        g1 = tl.load(g_base + (HALF + d_off[None, :]), mask=h_mask, other=0.0).to(
            tl.float32
        )
        tl.store(
            out_base + (HALF + d_off[None, :]),
            no1.to(tl.float32) * tl.sigmoid(g1),
            mask=h_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        p_base = (
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
        )
        tl.store(
            p_base + d_off[None, :],
            tl.where(has_values[:, None], acc0 * inv_normalizer[:, None], 0.0),
            mask=h_mask,
        )
        tl.store(
            p_base + (HALF + d_off[None, :]),
            tl.where(has_values[:, None], acc1 * inv_normalizer[:, None], 0.0),
            mask=h_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit(do_not_specialize=["num_rows"])
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    output_gate_ptr,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(
        partial_lse_ptr + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    split_rows = split_offsets.to(tl.int64) * num_rows + row
    active_split = split_mask & has_values & (lse > -float("inf"))
    partial_output = tl.load(
        partial_output_ptr
        + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=active_split[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    # Preserve the unfused path's BF16 attention-output rounding before
    # applying the gate in FP32.
    merged = merged.to(output_ptr.dtype.element_ty)
    output_gate = tl.load(
        output_gate_ptr
        + row * stride_output_gate_row
        + head * stride_output_gate_head
        + dim_offsets
    ).to(tl.float32)
    merged = merged.to(tl.float32) * tl.sigmoid(output_gate)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )


@triton.jit
def _store_qsa_fp8_kv_kernel(
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slots_ptr,
    inv_k_scale,
    inv_v_scale,
    stride_k_row,
    stride_k_head,
    stride_v_row,
    stride_v_head,
    stride_kc_block,
    stride_kc_token,
    stride_kc_head,
    stride_vc_block,
    stride_vc_token,
    stride_vc_head,
    num_tokens,
    num_blocks,
    NUM_KV_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    """Quantize BF16 K/V to IEEE FP8 E4M3FN uint8 and scatter into paged KV cache."""
    pid = tl.program_id(0)
    token = pid // NUM_KV_HEADS
    kv_head = pid % NUM_KV_HEADS
    if token >= num_tokens:
        return
    slot = tl.load(slots_ptr + token).to(tl.int64)
    if slot < 0 or slot >= num_blocks * PAGE_SIZE:
        return
    block = slot // PAGE_SIZE
    page_off = slot % PAGE_SIZE
    dims = tl.arange(0, BLOCK_D)
    d_mask = dims < HEAD_DIM
    k_val = tl.load(
        key_ptr + token * stride_k_row + kv_head * stride_k_head + dims,
        mask=d_mask,
        other=0.0,
    ).to(tl.float32)
    v_val = tl.load(
        value_ptr + token * stride_v_row + kv_head * stride_v_head + dims,
        mask=d_mask,
        other=0.0,
    ).to(tl.float32)
    k_u8 = _fp32_to_e4m3_uint8(k_val * inv_k_scale)
    v_u8 = _fp32_to_e4m3_uint8(v_val * inv_v_scale)
    tl.store(
        key_cache_ptr
        + block * stride_kc_block
        + page_off * stride_kc_token
        + kv_head * stride_kc_head
        + dims,
        k_u8,
        mask=d_mask,
    )
    tl.store(
        value_cache_ptr
        + block * stride_vc_block
        + page_off * stride_vc_token
        + kv_head * stride_vc_head
        + dims,
        v_u8,
        mask=d_mask,
    )


@triton.jit
def _store_qsa_nvfp4_kv_kernel(
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slots_ptr,
    k_scale,
    v_scale,
    stride_k_row,
    stride_k_head,
    stride_v_row,
    stride_v_head,
    stride_kc_block,
    stride_kc_token,
    stride_kc_head,
    stride_vc_block,
    stride_vc_token,
    stride_vc_head,
    num_tokens,
    num_blocks,
    NUM_KV_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
) -> None:
    """Quantize BF16 K/V to NVFP4 (E2M1 + block-16 E4M3FN) and scatter into paged cache.

    Each side (K or V) stores ``[packed_e2m1(HEAD_DIM//2) | scales_e4m3(HEAD_DIM//16)]``
    contiguously (144 bytes for HEAD_DIM == 256).
    """
    DATA_DIM: tl.constexpr = HEAD_DIM // 2
    SCALE_DIM: tl.constexpr = HEAD_DIM // 16
    pid = tl.program_id(0)
    token = pid // NUM_KV_HEADS
    kv_head = pid % NUM_KV_HEADS
    if token >= num_tokens:
        return
    slot = tl.load(slots_ptr + token).to(tl.int64)
    if slot < 0 or slot >= num_blocks * PAGE_SIZE:
        return
    block = slot // PAGE_SIZE
    page_off = slot % PAGE_SIZE
    dims = tl.arange(0, HEAD_DIM)
    p_dims = tl.arange(0, DATA_DIM)
    s_dims = tl.arange(0, SCALE_DIM)

    k_val = tl.load(key_ptr + token * stride_k_row + kv_head * stride_k_head + dims).to(
        tl.float32
    )
    v_val = tl.load(
        value_ptr + token * stride_v_row + kv_head * stride_v_head + dims
    ).to(tl.float32)
    k_packed, k_scales = _quantize_nvfp4_row(k_val, k_scale, HEAD_DIM)
    v_packed, v_scales = _quantize_nvfp4_row(v_val, v_scale, HEAD_DIM)

    kc_base = (
        key_cache_ptr
        + block * stride_kc_block
        + page_off * stride_kc_token
        + kv_head * stride_kc_head
    )
    vc_base = (
        value_cache_ptr
        + block * stride_vc_block
        + page_off * stride_vc_token
        + kv_head * stride_vc_head
    )
    tl.store(kc_base + p_dims, k_packed)
    tl.store(kc_base + DATA_DIM + s_dims, k_scales)
    tl.store(vc_base + p_dims, v_packed)
    tl.store(vc_base + DATA_DIM + s_dims, v_scales)


@triton.jit
def _store_qsa_rows_kernel(
    cache_ptr,
    slots_ptr,
    rows_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_rows_row,
    stride_rows_dim,
    num_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_blocks * PAGE_SIZE)
    block = tl.maximum(slot, 0) // PAGE_SIZE
    token = tl.maximum(slot, 0) % PAGE_SIZE
    values = tl.load(
        rows_ptr + row * stride_rows_row + dims * stride_rows_dim,
        mask=valid & (dims < WIDTH),
        other=0,
    )
    tl.store(
        cache_ptr
        + block * stride_cache_block
        + token * stride_cache_token
        + dims * stride_cache_dim,
        values,
        mask=valid & (dims < WIDTH),
    )


@triton.jit
def _compress_qsa_groups_kernel(
    raw_keys_ptr,  # this step's raw key rows, straight from activations
    raw_positions_ptr,  # this step's per-token positions
    compressor_state_cache_ptr,  # per-request ring of previous raw keys
    rope_cache_ptr,  # packed RoPE position tail of the ring
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    pooled_ptr,
    first_positions_ptr,
    stride_raw_row,
    stride_raw_dim,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    stride_pooled_row,
    stride_pooled_dim,
    stride_positions_row,
    stride_positions_dim,
    num_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    end_position = tl.load(logical_positions_ptr + row)
    compressed_slot = tl.load(compressed_slots_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_row_start = tl.load(
        query_start_loc_ptr + safe_request, mask=valid_request, other=0
    )
    query_row_end = tl.load(
        query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0
    )
    chunk_start_position = end_position - (row - query_row_start)
    compressor_state_block = tl.load(
        compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
        mask=valid_request,
        other=-1,
    )
    valid_compressor_state_block = (compressor_state_block >= 0) & (
        compressor_state_block < num_compressor_state_blocks
    )
    valid_row = (
        (row < num_rows)
        & valid_request
        & (row >= query_row_start)
        & (row < query_row_end)
        & (end_position >= COMPRESS_RATIO - 1)
        & (compressed_slot >= 0)
    )
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)

    # A group can span the compressor-state ring (older members) and this
    # step's raw rows (members at positions >= chunk_start_position).
    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        use_raw = position >= chunk_start_position
        raw_row = query_row_start + position - chunk_start_position
        raw_values = tl.load(
            raw_keys_ptr + raw_row * stride_raw_row + dims * stride_raw_dim,
            mask=valid_row
            & use_raw
            & (raw_row >= query_row_start)
            & (raw_row < query_row_end)
            & (raw_row < num_rows)
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        compressor_state_values = tl.load(
            compressor_state_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64)
            * stride_compressor_state_block
            + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
            + dims * stride_compressor_state_dim,
            mask=valid_row
            & ~use_raw
            & valid_compressor_state_block
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.where(use_raw, raw_values, compressor_state_values)

    tl.store(
        pooled_ptr + row * stride_pooled_row + dims * stride_pooled_dim,
        accumulator / COMPRESS_RATIO,
        mask=(row < num_rows) & (dims < HEAD_DIM),
    )

    position_dims = tl.arange(0, 4)
    first_position = end_position - COMPRESS_RATIO + 1
    if LOAD_ROPE_POSITIONS:
        first_from_raw = first_position >= chunk_start_position
        raw_first_row = query_row_start + first_position - chunk_start_position
        raw_position_values = tl.load(
            raw_positions_ptr
            + raw_first_row * stride_raw_positions_row
            + position_dims * stride_raw_positions_dim,
            mask=valid_row
            & first_from_raw
            & (raw_first_row >= query_row_start)
            & (raw_first_row < query_row_end)
            & (raw_first_row < num_rows)
            & (position_dims < 3),
            other=0,
        )
        compressor_state_position_values = tl.load(
            rope_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_rope_block
            + (first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
            + position_dims * stride_rope_dim,
            mask=valid_row
            & ~first_from_raw
            & valid_compressor_state_block
            & (position_dims < 3),
            other=0,
        )
        position_values = tl.where(
            first_from_raw,
            raw_position_values,
            compressor_state_position_values,
        )
    else:
        position_values = tl.where(valid_row, first_position, 0)
    tl.store(
        first_positions_ptr
        + row * stride_positions_row
        + position_dims * stride_positions_dim,
        position_values,
        mask=(row < num_rows) & (position_dims < 3),
    )


def _select_sm120_config(
    base_programs: int, use_prefill_config: bool, is_fp8: bool
) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps) retuned on sm_120 (RTX PRO 6000
    Blackwell), split by cache dtype: bf16 and fp8 favour different configs on
    sm_120, most visibly on the large-prefill region. Each entry is the fastest
    config that stays correct on its own path; the main win is more warps.
    """
    if is_fp8:
        if base_programs > 2048:
            return (32, 2, 1) if use_prefill_config else (64, 1, 2)
        if base_programs <= 24:
            return 64, 64, 8
        if base_programs <= 32:
            return 128, 8, 4
        if base_programs <= 64:
            return 64, 8, 4
        if base_programs <= 128:
            return 32, 4, 4
        if base_programs <= 256:
            return 128, 4, 4
        if base_programs <= 512:
            return 64, 4, 4
        return 32, 2, 1
    # bf16 K/V cache.
    if base_programs > 2048:
        return 64, 2, 2
    if base_programs <= 24:
        return 64, 64, 8
    if base_programs <= 64:
        return 64, 8, 8
    if base_programs <= 128:
        return 32, 8, 8
    if base_programs <= 256:
        return 32, 8, 1
    if base_programs <= 512:
        return 64, 4, 2
    return 32, 4, 1


def _select_maca_baseline_config(
    base_programs: int, use_prefill_config: bool, is_fp8: bool
) -> tuple[int, int, int]:
    """Original baseline (block_n, target_splits, num_warps) for VLLM_METAX_QSA_D64=0."""
    if base_programs > 2048:
        return (32, 1, 1) if use_prefill_config else (64, 1, 2)
    if is_fp8:
        if base_programs <= 24:
            return 64, 64, 2
        if base_programs <= 32:
            return 32, 16, 1
        if base_programs <= 64:
            return 32, 8, 1
        if base_programs <= 128:
            return 32, 4, 1
        if base_programs <= 256:
            return 32, 8, 1
        return 32, 4, 1
    if base_programs <= 32:
        return 64, 64, 2
    if base_programs <= 64:
        return 32, 16, 1
    if base_programs <= 256:
        return 32, 8, 1
    return 32, 4, 1


def _select_maca_config(
    base_programs: int,
    use_prefill_config: bool,
    is_fp8: bool,
    is_nvfp4: bool = False,
) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps) empirically tuned on MetaX C500/C550 (zero VGPR spills)."""
    del use_prefill_config
    fp8_s256 = is_fp8 and _use_fp8_scaled256()
    if base_programs > 2048:
        # C500/C550 D64 winners: BF16 BN=32 w=2 (31.7 ms/L, 0 spills),
        # FP8 scaled256 BN=32 w=1 (34.4 ms/L, 0 spills),
        # NVFP4 FAST3OP BN=32 w=1 (39.97 ms/L vs 51.1 ms/L @ w=2, 0 spills),
        # FP8 fma fallback BN=16 w=1 (0 spills).
        default_bn = 32 if (not is_fp8 or fp8_s256 or is_nvfp4) else 16
        default_w = 1 if (is_fp8 or is_nvfp4) else 2
        block_n = _env_int("VLLM_METAX_QSA_PREFILL_BLOCK_N", default_bn)
        warps = _env_int("VLLM_METAX_QSA_PREFILL_WARPS", default_w)
        assert block_n is not None and warps is not None
        return block_n, 1, warps

    dec_block_n = _env_int("VLLM_METAX_QSA_DECODE_BLOCK_N", 16)
    dec_warps_override = _env_int("VLLM_METAX_QSA_DECODE_WARPS")
    dec_splits_override = _env_int("VLLM_METAX_QSA_DECODE_SPLITS")
    assert dec_block_n is not None
    if fp8_s256:
        if base_programs <= 2:
            block_n, target_splits, num_warps = dec_block_n, 32, 2
        elif base_programs <= 16:
            block_n, target_splits, num_warps = dec_block_n, 32, 1
        elif base_programs <= 32:
            block_n, target_splits, num_warps = (
                _env_int("VLLM_METAX_QSA_DECODE_BLOCK_N", 32) or 32,
                16,
                1,
            )
        elif base_programs <= 64:
            block_n, target_splits, num_warps = (
                _env_int("VLLM_METAX_QSA_DECODE_BLOCK_N", 32) or 32,
                8,
                1,
            )
        elif base_programs <= 256:
            block_n, target_splits, num_warps = (
                _env_int("VLLM_METAX_QSA_DECODE_BLOCK_N", 32) or 32,
                4,
                1,
            )
        else:
            block_n, target_splits, num_warps = (
                _env_int("VLLM_METAX_QSA_DECODE_BLOCK_N", 32) or 32,
                2,
                1,
            )
    elif is_fp8:
        if base_programs <= 2:
            block_n, target_splits, num_warps = dec_block_n, 32, 2
        elif base_programs <= 16:
            block_n, target_splits, num_warps = dec_block_n, 64, 1
        elif base_programs <= 32:
            block_n, target_splits, num_warps = dec_block_n, 32, 1
        elif base_programs <= 64:
            block_n, target_splits, num_warps = dec_block_n, 16, 1
        elif base_programs <= 256:
            block_n, target_splits, num_warps = dec_block_n, 8, 1
        else:
            block_n, target_splits, num_warps = dec_block_n, 4, 1
    else:
        # BF16 decode D128 zero-spill table.
        if base_programs <= 8:
            block_n, target_splits, num_warps = dec_block_n, 32, 2
        elif base_programs <= 16:
            block_n, target_splits, num_warps = dec_block_n, 32, 1
        elif base_programs <= 32:
            block_n, target_splits, num_warps = dec_block_n, 16, 1
        elif base_programs <= 64:
            block_n, target_splits, num_warps = dec_block_n, 8, 1
        elif base_programs <= 256:
            block_n, target_splits, num_warps = dec_block_n, 4, 1
        else:
            block_n, target_splits, num_warps = dec_block_n, 2, 2
    if dec_splits_override is not None:
        target_splits = dec_splits_override
    if dec_warps_override is not None:
        num_warps = dec_warps_override
    return block_n, target_splits, num_warps


def _select_maca_num_stages(
    use_prefill_config: bool, num_rows: int, num_kv_heads: int
) -> int:
    if num_rows * num_kv_heads > 2048 or use_prefill_config:
        stages = _env_int("VLLM_METAX_QSA_PREFILL_STAGES", 1)
    else:
        stages = _env_int("VLLM_METAX_QSA_DECODE_STAGES", 1)
    assert stages is not None
    return stages


def _select_mq_config(
    num_rows: int,
    num_kv_heads: int,
    num_columns: int,
    q_pack: int,
) -> tuple[int, int, int, int, int]:
    """Select (block_n, num_warps, num_tiles, num_splits, num_stages) for MQ_PACK D64."""
    block_n = _env_int("VLLM_METAX_QSA_MQ_BLOCK_N", 32)
    assert block_n is not None
    num_tiles = max(1, triton.cdiv(num_columns, block_n))
    base_groups = (num_rows // q_pack) * num_kv_heads
    if q_pack >= 5:
        default_warps = 4
        if base_groups <= 4:
            target_splits = 32
        elif base_groups <= 32:
            target_splits = 16
        else:
            target_splits = 8
    elif q_pack == 4:
        default_warps = 2
        if base_groups <= 4:
            target_splits = 64
        elif base_groups <= 32:
            target_splits = 32
        elif base_groups <= 48:
            target_splits = 16
        else:
            target_splits = 8
    else:
        default_warps = 1
        if base_groups <= 8:
            target_splits = 64
        elif base_groups <= 16:
            target_splits = 32
        elif base_groups <= 64:
            target_splits = 16
        else:
            target_splits = 8
    warps_override = _env_int("VLLM_METAX_QSA_MQ_WARPS")
    splits_override = _env_int("VLLM_METAX_QSA_MQ_SPLITS")
    partial_warps = warps_override if warps_override is not None else default_warps
    if splits_override is not None:
        target_splits = splits_override
    num_splits = min(target_splits, num_tiles)
    num_stages = _env_int("VLLM_METAX_QSA_MQ_STAGES", 1)
    assert num_stages is not None
    return block_n, partial_warps, num_tiles, num_splits, num_stages


def _select_config(
    num_rows: int,
    num_kv_heads: int,
    use_prefill_config: bool,
    num_columns: int,
    is_fp8: bool = False,
    use_d64: bool = False,
    is_nvfp4: bool = False,
) -> tuple[int, int, int, int]:
    """Select (block_n, num_warps, num_tiles, num_splits) for the kernel.

    Keyed on base_programs = num_rows * num_kv_heads. The bp > 2048 region splits
    on use_prefill_config (capture-stable: at FULL-graph capture max_query_len is
    the uniform decode/verify length).
    """
    base_programs = num_rows * num_kv_heads
    if _is_maca():
        if use_d64:
            BLOCK_N, target_splits, num_warps = _select_maca_config(
                base_programs, use_prefill_config, is_fp8 or is_nvfp4, is_nvfp4=is_nvfp4
            )
        else:
            BLOCK_N, target_splits, num_warps = _select_maca_baseline_config(
                base_programs, use_prefill_config, is_fp8
            )
            # NOTE(metax): Baseline non-subtiled 256-dim kernel needs BN <= 16
            # to fit C500's 64 KiB shared memory / register budget.
            BLOCK_N = min(BLOCK_N, 16)
    elif base_programs > 2048:
        BLOCK_N, target_splits, num_warps = (
            (32, 1, 1) if use_prefill_config else (64, 1, 2)
        )
    elif base_programs <= 24:
        BLOCK_N, target_splits, num_warps = 32, 64, 4
    elif base_programs <= 32:
        BLOCK_N, target_splits, num_warps = 32, 16, 1
    elif base_programs <= 64:
        BLOCK_N, target_splits, num_warps = 32, 8, 1
    elif base_programs <= 128:
        BLOCK_N, target_splits, num_warps = 32, 4, 1
    elif base_programs <= 256:
        BLOCK_N, target_splits, num_warps = 32, 8, 1
    elif base_programs <= 512:
        BLOCK_N, target_splits, num_warps = 64, 4, 2
    else:
        BLOCK_N, target_splits, num_warps = 64, 1, 2
    num_tiles = max(1, triton.cdiv(num_columns, BLOCK_N))
    # Never more splits than tiles, never empty.
    num_splits = min(target_splits, num_tiles)
    return BLOCK_N, num_warps, num_tiles, num_splits


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    *,
    output_gate: torch.Tensor,
    shared_decode_query_len: int = 0,
) -> torch.Tensor:
    """Run sparse GQA directly over paged BF16 or FP8-e4m3 K/V caches.

    With fp8 caches, k_scale/v_scale are the layer's per-tensor dequant scales
    as host floats (e.g. layer._k_scale_float/_v_scale_float): k_scale is
    pre-multiplied into the softmax scale and v_scale becomes the kernel's
    output scale, so the kernel needs no device scale buffers.

    logical_indices is the PACKED selection buffer: [rows, selection_width + 1]
    with the trailing column holding each row's valid-entry count (written by
    the expand kernel; never a token index). The kernel reads it as the
    tile-loop bound. use_prefill_config only steers the top of the config table; see
    _select_config.
    """
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if logical_indices.shape[1] < 2:
        raise ValueError(
            "QSA packed indices need selection columns plus the count column"
        )
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    nvfp4_dim = head_dim // 2 + head_dim // 16
    is_nvfp4 = k_cache.dtype == torch.uint8 and k_cache.shape[3] == nvfp4_dim
    if (not is_nvfp4 and q.shape[2] != k_cache.shape[3]) or (
        q.shape[1] % k_cache.shape[2]
    ):
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    assert q.dtype == torch.bfloat16
    assert k_cache.dtype == v_cache.dtype
    is_fp8_uint8 = (not is_nvfp4) and k_cache.dtype == torch.uint8
    is_fp8 = (not is_nvfp4) and k_cache.dtype in (torch.float8_e4m3fn, torch.uint8)
    if is_nvfp4:
        assert head_dim == 256, "QSA NVFP4 currently requires HEAD_DIM == 256"
        softmax_scale = (head_dim**-0.5) * (1.0 if k_scale is None else float(k_scale))
        output_scale = 1.0 if v_scale is None else float(v_scale)
    elif is_fp8:
        assert k_scale is not None and v_scale is not None
        # Host pre-multiply: fold the K dequant scale into the attention scale
        # and pass V's dequant scale as the kernel's output scale.
        softmax_scale = (head_dim**-0.5) * float(k_scale)
        output_scale = float(v_scale)
    else:
        assert k_cache.dtype == torch.bfloat16
        softmax_scale = head_dim**-0.5
        output_scale = 1.0
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.device == k_cache.device == v_cache.device
    assert q.device == logical_indices.device == block_table.device
    assert q.device == token_to_req.device
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1

    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    assert out.dtype == q.dtype and out.device == q.device
    assert out.stride(2) == 1
    assert output_gate.is_contiguous()
    output_gate_view = output_gate.view_as(q)
    if not q.shape[0]:
        return out

    group_size = q.shape[1] // k_cache.shape[2]
    # NOTE(metax): Smaller BF16 dot tiles hit MACA Triton's FMA lowering assert.
    block_m = max(16, triton.next_power_of_2(group_size))
    selection_width = logical_indices.shape[1] - 1  # trailing column is the count
    use_d64_path = _use_qsa_d64(head_dim) or is_nvfp4
    req_mq_pack = metax_envs.VLLM_METAX_QSA_MQ_PACK or 0
    q_pack = 0
    if (
        req_mq_pack >= 2
        and not use_prefill_config
        and use_d64_path
        and group_size == 8
        and shared_decode_query_len >= 2
        and q.shape[0] % shared_decode_query_len == 0
    ):
        for cand in (8, 7, 6, 5, 4, 2):
            if cand in (5, 6, 7, 8) and not is_nvfp4:
                continue
            if cand <= req_mq_pack and shared_decode_query_len % cand == 0:
                q_pack = cand
                break

    use_nvfp4_fast3op = is_nvfp4 and _use_nvfp4_fast3op()
    # Wave 11/13: Native MetaX C550 MMA NVFP4 QSA Decode (V2/V3/V4_W4P256, cos=1.000000;
    # Q7 k=6 V4=91.0us 4.58x, Q8 k=7 V4=95.0us 4.52x, Q6..Q4 V2/V3/V4). Keep Triton for c<4.
    eff_mma_qpack = 0
    if (
        not use_prefill_config
        and use_nvfp4_fast3op
        and head_dim == 256
        and group_size == 8
    ):
        if q_pack in (4, 5, 6, 7, 8):
            eff_mma_qpack = q_pack
        elif (
            q_pack == 0
            and shared_decode_query_len <= 1
            and 4 <= q.shape[0] <= 32
            and os.environ.get("VLLM_METAX_QSA_DECODE_MMA_Q1", "1") != "0"
        ):
            eff_mma_qpack = 1

    if eff_mma_qpack > 0:
        num_groups = q.shape[0] // eff_mma_qpack
        mma_fn = _get_qsa_mma_w11_fn() if num_groups >= 4 else None
        if mma_fn is not None:
            qs = q.stride()
            os_ = out.stride()
            gs = output_gate_view.stride()
            ks = k_cache.stride()
            vs = v_cache.stride()
            if (
                ((qs[0] | qs[1] | os_[0] | os_[1] | gs[0] | gs[1]) & 3)
                | ((ks[0] | ks[1] | ks[2] | vs[0] | vs[1] | vs[2]) & 15)
            ) == 0:
                mma_num_tiles = max(1, (selection_width + 31) // 32)
                mma_mode_override = _env_int("VLLM_METAX_QSA_DECODE_MMA_MODE")
                if mma_mode_override is not None:
                    mma_mode = mma_mode_override
                elif eff_mma_qpack in (7, 8) or (
                    eff_mma_qpack in (4, 5, 6) and num_groups <= 16
                ):
                    mma_mode = (
                        3  # V4_W4P256_lb4 (Q4..Q8 @c<=16: -30..-93us/it vs V2/V3!)
                    )
                else:
                    mma_mode = 0  # V2_Q64 (Q1 MTP 72.4us, c=32 Q4 215.8us)

                mma_splits_override = _env_int("VLLM_METAX_QSA_DECODE_MMA_SPLITS")
                if mma_splits_override is not None:
                    mma_splits = mma_splits_override
                elif eff_mma_qpack == 1:
                    mma_splits = 26 if num_groups <= 16 else 8
                else:
                    # Wave 16 L1 (C550 104 CUs): g<=8 uses sp=13 (208 CTAs=2w);
                    # g=9..16 (k=9 2xQ5, k=11 2xQ6, k=15 2xQ8) uses sp=6 (192 CTAs=2w:
                    # -145..-172us/it @512, -86..-110us/it @4K vs sp=13!).
                    mma_splits = (
                        13 if num_groups <= 8 else (6 if num_groups <= 16 else 4)
                    )
                mma_splits = max(1, min(mma_splits, mma_num_tiles, 64))

                if mma_splits == 1:
                    mma_po = out
                    mma_pl = out
                else:
                    po_shape = (mma_splits, *q.shape)
                    pl_shape = (mma_splits, q.shape[0], q.shape[1])
                    if (
                        not _use_splitk_scratch()
                        or torch.cuda.is_current_stream_capturing()
                        or torch.compiler.is_compiling()
                    ):
                        mma_po = torch.empty(
                            po_shape, dtype=torch.float32, device=q.device
                        )
                        mma_pl = torch.empty(
                            pl_shape, dtype=torch.float32, device=q.device
                        )
                    else:
                        po_numel = mma_splits * q.numel()
                        pl_numel = mma_splits * q.shape[0] * q.shape[1]
                        mma_po, mma_pl = _get_splitk_scratch(
                            q.device, po_shape, pl_shape, po_numel, pl_numel
                        )
                mma_fn(
                    q,
                    k_cache,
                    v_cache,
                    logical_indices,
                    block_table,
                    token_to_req,
                    mma_po,
                    mma_pl,
                    out,
                    output_gate_view,
                    softmax_scale * 256.0,
                    output_scale * 256.0,
                    eff_mma_qpack,
                    mma_splits,
                    mma_mode,
                )
                return out

    if q_pack > 0:
        block_n, partial_warps, num_tiles, num_splits, num_stages = _select_mq_config(
            q.shape[0], k_cache.shape[2], selection_width, q_pack
        )
    else:
        block_n, partial_warps, num_tiles, num_splits = _select_config(
            q.shape[0],
            k_cache.shape[2],
            use_prefill_config,
            selection_width,
            is_fp8,
            use_d64=use_d64_path,
            is_nvfp4=is_nvfp4,
        )
        num_stages = (
            _select_maca_num_stages(use_prefill_config, q.shape[0], k_cache.shape[2])
            if (_is_maca() and use_d64_path)
            else (1 if _is_maca() else 2)
        )

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits. Reuse a per-device scratch buffer outside graph capture to
        # avoid per-layer allocator overhead on eager decode steps while keeping
        # FULL_AND_PIECEWISE CUDAGraph capture strictly pool-local.
        po_shape = (num_splits, *q.shape)
        pl_shape = (num_splits, q.shape[0], q.shape[1])
        if (
            not _use_splitk_scratch()
            or torch.cuda.is_current_stream_capturing()
            or torch.compiler.is_compiling()
        ):
            partial_output = torch.empty(po_shape, dtype=torch.float32, device=q.device)
            partial_lse = torch.empty(pl_shape, dtype=torch.float32, device=q.device)
        else:
            po_numel = num_splits * q.numel()
            pl_numel = num_splits * q.shape[0] * q.shape[1]
            partial_output, partial_lse = _get_splitk_scratch(
                q.device, po_shape, pl_shape, po_numel, pl_numel
            )

    if q_pack > 0:
        use_fp8_s256 = is_fp8_uint8 and _use_fp8_scaled256()
        use_s256 = use_fp8_s256 or use_nvfp4_fast3op
        k_softmax_scale = softmax_scale * 256.0 if use_s256 else softmax_scale
        k_output_scale = output_scale * 256.0 if use_s256 else output_scale
        partial_grid = (q.shape[0] // q_pack, k_cache.shape[2], num_splits)
        _qsa_sparse_paged_gqa_mq_d64_splitk_kernel[partial_grid](
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            partial_output,
            partial_lse,
            out,
            k_softmax_scale,
            k_output_scale,
            output_gate_view,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            logical_indices.stride(0),
            block_table.stride(0),
            out.stride(0),
            out.stride(1),
            output_gate_view.stride(0),
            output_gate_view.stride(1),
            q.shape[0],
            k_cache.shape[0],
            block_table.shape[0],
            TOPK=selection_width,
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=group_size,
            HEAD_DIM=q.shape[2],
            NUM_QUERY_HEADS=q.shape[1],
            NUM_SPLITS=num_splits,
            NUM_TILES=num_tiles,
            Q_PACK=q_pack,
            BLOCK_N=block_n,
            IS_FP8=is_fp8,
            IS_FP8_UINT8=is_fp8_uint8,
            USE_FP8_SCALED256=use_fp8_s256,
            IS_NVFP4=is_nvfp4,
            USE_NVFP4_FAST3OP=use_nvfp4_fast3op,
            EARLY_EXIT_EMPTY=(q_pack >= 5),
            num_warps=partial_warps,
            num_stages=num_stages,
        )
    else:
        use_fp8_s256 = False
        if use_d64_path:
            if num_splits > 1 and not is_fp8 and not is_nvfp4:
                attn_kernel = _qsa_sparse_paged_gqa_d128_splitk_kernel
            else:
                attn_kernel = _qsa_sparse_paged_gqa_d64_splitk_kernel
                use_fp8_s256 = is_fp8_uint8 and _use_fp8_scaled256()
        else:
            attn_kernel = _qsa_sparse_paged_gqa_splitk_kernel

        use_s256 = use_fp8_s256 or use_nvfp4_fast3op
        k_softmax_scale = softmax_scale * 256.0 if use_s256 else softmax_scale
        k_output_scale = output_scale * 256.0 if use_s256 else output_scale
        extra_kw = (
            {
                "USE_FP8_SCALED256": use_fp8_s256,
                "IS_NVFP4": is_nvfp4,
                "USE_NVFP4_FAST3OP": use_nvfp4_fast3op,
            }
            if attn_kernel is _qsa_sparse_paged_gqa_d64_splitk_kernel
            else {}
        )

        partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
        attn_kernel[partial_grid](
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            partial_output,
            partial_lse,
            out,
            k_softmax_scale,
            k_output_scale,
            output_gate_view,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            logical_indices.stride(0),
            block_table.stride(0),
            out.stride(0),
            out.stride(1),
            output_gate_view.stride(0),
            output_gate_view.stride(1),
            q.shape[0],
            k_cache.shape[0],
            block_table.shape[0],
            TOPK=selection_width,
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=group_size,
            HEAD_DIM=q.shape[2],
            NUM_QUERY_HEADS=q.shape[1],
            NUM_SPLITS=num_splits,
            NUM_TILES=num_tiles,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            IS_FP8=is_fp8,
            IS_FP8_UINT8=is_fp8_uint8,
            **extra_kw,
            num_warps=partial_warps,
            num_stages=num_stages,
        )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
    )
    return out


def warmup_qsa_sparse_paged_attention(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_query_heads: int,
    selection_width: int,
) -> tuple[tuple[int, int, int], ...]:
    """Compile every production-reachable split-K/merge specialization."""
    kv_last_dim = kv_cache.shape[-1]
    is_nvfp4 = (
        kv_cache.dtype == torch.uint8
        and (kv_last_dim & (kv_last_dim - 1)) != 0
        and kv_last_dim % 18 == 0
    )
    if is_nvfp4:
        side_dim = kv_last_dim // 2
        head_dim = side_dim * 16 // 9
        key_cache, value_cache = kv_cache.transpose(1, 2).split(side_dim, dim=-1)
        is_fp8 = False
        is_fp8_uint8 = False
        cache_dtype = torch.uint8
    else:
        head_dim = kv_last_dim // 2
        key_cache, value_cache = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
        # An fp8 cache is allocated as uint8; on sm_89+ view as e4m3, while on
        # MetaX C500/C550 (sm < 8.9) keep uint8 and software-decode inside the kernel.
        is_fp8 = kv_cache.dtype in (torch.uint8, torch.float8_e4m3fn)
        is_fp8_uint8 = (
            kv_cache.dtype == torch.uint8
            and not current_platform.has_device_capability(89)
        )
        cache_dtype = (
            torch.float8_e4m3fn if (is_fp8 and not is_fp8_uint8) else key_cache.dtype
        )
    num_kv_heads = key_cache.shape[2]
    group_size = num_query_heads // num_kv_heads
    # NOTE(metax): Match the runtime's minimum supported dot tile.
    block_m = max(16, triton.next_power_of_2(group_size))
    use_d64_path = _use_qsa_d64(head_dim) or is_nvfp4
    use_nvfp4_fast3op = is_nvfp4 and _use_nvfp4_fast3op()
    if _is_maca() and use_nvfp4_fast3op and head_dim == 256 and group_size == 8:
        from vllm_metax.ops.c550_qwen4_ops import get_qsa_decode_mma_c550_ops

        get_qsa_decode_mma_c550_ops()

    # Every config the dispatch can pick for this group size.
    profiles = {
        (
            *_select_config(
                num_rows,
                num_kv_heads,
                use_prefill_config,
                selection_width,
                is_fp8,
                use_d64=use_d64_path,
                is_nvfp4=is_nvfp4,
            ),
            (
                _select_maca_num_stages(use_prefill_config, num_rows, num_kv_heads)
                if (_is_maca() and use_d64_path)
                else (1 if _is_maca() else 2)
            ),
        )
        for num_rows in range(1, 8193)
        for use_prefill_config in (False, True)
    }

    # Scalars constant per deployment get their real values (their divisibility
    # specialization is wanted); the batch-varying ones are do_not_specialize'd
    # on the kernels, so any value here compiles the only variant.
    num_rows = 16
    num_requests = 16
    q_ptr = TritonWarmupTensor(
        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)
    )
    k_cache_ptr = TritonWarmupTensor(
        cache_dtype,
        shape=tuple(key_cache.shape),
        strides=tuple(key_cache.stride()),
    )
    v_cache_ptr = TritonWarmupTensor(
        cache_dtype,
        shape=tuple(value_cache.shape),
        strides=tuple(value_cache.stride()),
    )
    # +1: the packed buffer's trailing count column.
    indices_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows, selection_width + 1))
    block_table_ptr = TritonWarmupTensor(
        block_table.dtype,
        shape=tuple(block_table.shape),
        strides=tuple(block_table.stride()),
    )
    token_to_req_ptr = TritonWarmupTensor(torch.int32)
    output_ptr = TritonWarmupTensor(
        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)
    )
    # The output gate is mandatory at runtime; warm the gated specialization.
    output_gate_ptr = TritonWarmupTensor(
        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)
    )
    head_stride = head_dim
    row_stride = num_query_heads * head_dim
    num_cache_blocks = triton_scalar_specialization_rep(kv_cache.shape[0])

    warmed = []
    warmed_merge_splits: set[int] = set()
    for block_n, warps, num_tiles, num_splits, num_stages in sorted(profiles):
        if num_splits == 1:
            partial_output_ptr = output_ptr
            partial_lse_ptr = output_ptr
        else:
            partial_output_ptr = TritonWarmupTensor(
                torch.float32,
                shape=(num_splits, num_rows, num_query_heads, head_dim),
            )
            partial_lse_ptr = TritonWarmupTensor(
                torch.float32, shape=(num_splits, num_rows, num_query_heads)
            )
        use_fp8_s256 = False
        if use_d64_path:
            if num_splits > 1 and not is_fp8 and not is_nvfp4:
                wu_kernel = _qsa_sparse_paged_gqa_d128_splitk_kernel
            else:
                wu_kernel = _qsa_sparse_paged_gqa_d64_splitk_kernel
                use_fp8_s256 = is_fp8_uint8 and _use_fp8_scaled256()
        else:
            wu_kernel = _qsa_sparse_paged_gqa_splitk_kernel
        wu_extra = (
            {
                "USE_FP8_SCALED256": use_fp8_s256,
                "IS_NVFP4": is_nvfp4,
                "USE_NVFP4_FAST3OP": use_nvfp4_fast3op,
            }
            if wu_kernel is _qsa_sparse_paged_gqa_d64_splitk_kernel
            else {}
        )
        wu_kernel.warmup(
            q_ptr,
            k_cache_ptr,
            v_cache_ptr,
            indices_ptr,
            block_table_ptr,
            token_to_req_ptr,
            partial_output_ptr,
            partial_lse_ptr,
            output_ptr,
            1.0,
            1.0,
            output_gate_ptr,
            row_stride,
            head_stride,
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            selection_width + 1,
            block_table.stride(0),
            row_stride,
            head_stride,
            row_stride,
            head_stride,
            num_rows,
            num_cache_blocks,
            num_requests,
            TOPK=selection_width,
            PAGE_SIZE=key_cache.shape[1],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=group_size,
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=num_query_heads,
            NUM_SPLITS=num_splits,
            NUM_TILES=num_tiles,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            IS_FP8=is_fp8,
            IS_FP8_UINT8=is_fp8_uint8,
            **wu_extra,
            num_warps=warps,
            num_stages=num_stages,
            grid=(num_rows, num_kv_heads, num_splits),
        )
        if num_splits > 1 and num_splits not in warmed_merge_splits:
            _qsa_merge_splitk_kernel.warmup(
                partial_output_ptr,
                partial_lse_ptr,
                output_ptr,
                output_gate_ptr,
                row_stride,
                head_stride,
                row_stride,
                head_stride,
                num_rows,
                HEAD_DIM=head_dim,
                NUM_QUERY_HEADS=num_query_heads,
                NUM_SPLITS=num_splits,
                BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                num_warps=2,
                num_stages=1,
                grid=(num_rows, num_query_heads),
            )
            warmed_merge_splits.add(num_splits)
        warmed.append((block_n, num_splits, warps))

    req_mq_pack = metax_envs.VLLM_METAX_QSA_MQ_PACK or 0
    if use_d64_path and group_size == 8 and req_mq_pack >= 2:
        mq_packs = [c for c in (6, 5, 4, 2) if c <= max(req_mq_pack, 6)]
        mq_profiles: set[tuple[int, int, int, int, int, int]] = set()
        for qp in mq_packs:
            for sample_rows in (qp, qp * 2, qp * 4, qp * 8, qp * 24, qp * 32, qp * 64):
                mq_profiles.add(
                    (
                        qp,
                        *_select_mq_config(
                            sample_rows, num_kv_heads, selection_width, qp
                        ),
                    )
                )
        use_fp8_s256 = is_fp8_uint8 and _use_fp8_scaled256()
        for qp, block_n, warps, num_tiles, num_splits, num_stages in sorted(
            mq_profiles
        ):
            if num_splits == 1:
                partial_output_ptr = output_ptr
                partial_lse_ptr = output_ptr
            else:
                partial_output_ptr = TritonWarmupTensor(
                    torch.float32,
                    shape=(num_splits, num_rows, num_query_heads, head_dim),
                )
                partial_lse_ptr = TritonWarmupTensor(
                    torch.float32, shape=(num_splits, num_rows, num_query_heads)
                )
            _qsa_sparse_paged_gqa_mq_d64_splitk_kernel.warmup(
                q_ptr,
                k_cache_ptr,
                v_cache_ptr,
                indices_ptr,
                block_table_ptr,
                token_to_req_ptr,
                partial_output_ptr,
                partial_lse_ptr,
                output_ptr,
                1.0,
                1.0,
                output_gate_ptr,
                row_stride,
                head_stride,
                key_cache.stride(0),
                key_cache.stride(1),
                key_cache.stride(2),
                value_cache.stride(0),
                value_cache.stride(1),
                value_cache.stride(2),
                selection_width + 1,
                block_table.stride(0),
                row_stride,
                head_stride,
                row_stride,
                head_stride,
                num_rows,
                num_cache_blocks,
                num_requests,
                TOPK=selection_width,
                PAGE_SIZE=key_cache.shape[1],
                PAGE_TABLE_WIDTH=block_table.shape[1],
                GROUP_SIZE=group_size,
                HEAD_DIM=head_dim,
                NUM_QUERY_HEADS=num_query_heads,
                NUM_SPLITS=num_splits,
                NUM_TILES=num_tiles,
                Q_PACK=qp,
                BLOCK_N=block_n,
                IS_FP8=is_fp8,
                IS_FP8_UINT8=is_fp8_uint8,
                USE_FP8_SCALED256=use_fp8_s256,
                IS_NVFP4=is_nvfp4,
                USE_NVFP4_FAST3OP=use_nvfp4_fast3op,
                EARLY_EXIT_EMPTY=(qp >= 5),
                num_warps=warps,
                num_stages=num_stages,
                grid=(max(1, num_rows // qp), num_kv_heads, num_splits),
            )
            if num_splits > 1 and num_splits not in warmed_merge_splits:
                _qsa_merge_splitk_kernel.warmup(
                    partial_output_ptr,
                    partial_lse_ptr,
                    output_ptr,
                    output_gate_ptr,
                    row_stride,
                    head_stride,
                    row_stride,
                    head_stride,
                    num_rows,
                    HEAD_DIM=head_dim,
                    NUM_QUERY_HEADS=num_query_heads,
                    NUM_SPLITS=num_splits,
                    BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                    num_warps=2,
                    num_stages=1,
                    grid=(num_rows, num_query_heads),
                )
                warmed_merge_splits.add(num_splits)
            warmed.append((block_n, num_splits, warps))
    return tuple(warmed)


def qsa_store_fp8_kv_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    """Unfused fallback: quantize BF16 K/V to E4M3FN uint8 and scatter into cache."""
    if not key.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA FP8 KV cache store requires Triton")
    num_tokens = slot_mapping.numel()
    if num_tokens == 0:
        return
    assert key_cache.dtype == torch.uint8 and value_cache.dtype == torch.uint8
    assert key_cache.shape == value_cache.shape
    num_kv_heads = key_cache.shape[2]
    head_dim = key_cache.shape[3]
    assert key.shape[0] >= num_tokens and key.shape[1:] == (num_kv_heads, head_dim)
    assert value.shape[0] >= num_tokens and value.shape[1:] == (num_kv_heads, head_dim)
    assert key.stride(2) == value.stride(2) == 1
    assert key_cache.stride(3) == value_cache.stride(3) == 1
    _store_qsa_fp8_kv_kernel[(num_tokens * num_kv_heads,)](
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        1.0 / float(k_scale),
        1.0 / float(v_scale),
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        num_tokens,
        key_cache.shape[0],
        NUM_KV_HEADS=num_kv_heads,
        PAGE_SIZE=key_cache.shape[1],
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=2,
    )


def qsa_store_nvfp4_kv_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    """Unfused fallback: quantize BF16 K/V to NVFP4 (E2M1 + blk16 E4M3FN) and scatter."""
    if not key.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA NVFP4 KV cache store requires Triton")
    num_tokens = slot_mapping.numel()
    if num_tokens == 0:
        return
    assert key_cache.dtype == torch.uint8 and value_cache.dtype == torch.uint8
    assert key_cache.shape == value_cache.shape
    num_kv_heads = key_cache.shape[2]
    head_dim = key.shape[2]
    nvfp4_dim = head_dim // 2 + head_dim // 16
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    assert key_cache.shape[3] == nvfp4_dim
    assert key.shape[0] >= num_tokens and key.shape[1:] == (num_kv_heads, head_dim)
    assert value.shape[0] >= num_tokens and value.shape[1:] == (num_kv_heads, head_dim)
    assert key.stride(2) == value.stride(2) == 1
    assert key_cache.stride(3) == value_cache.stride(3) == 1
    _store_qsa_nvfp4_kv_kernel[(num_tokens * num_kv_heads,)](
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        float(k_scale),
        float(v_scale),
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        num_tokens,
        key_cache.shape[0],
        NUM_KV_HEADS=num_kv_heads,
        PAGE_SIZE=key_cache.shape[1],
        HEAD_DIM=head_dim,
        num_warps=2,
    )


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store fixed-width rows in a QSA cache without boolean indexing."""
    if not cache.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA CUDA cache stores require Triton")
    if cache.ndim != 4 or cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, width]")
    if not all(cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    if rows.ndim == 3:
        if rows.shape[1] != 1:
            raise ValueError("QSA cache rows must have one head")
        rows = rows[:, 0]
    if rows.shape != (slot_mapping.numel(), cache.shape[3]):
        raise ValueError("QSA cache rows and slots have incompatible shapes")
    if not rows.shape[0]:
        return
    _store_qsa_rows_kernel[(rows.shape[0],)](
        cache,
        slot_mapping,
        rows,
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        rows.stride(0),
        rows.stride(1),
        rows.shape[0],
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        WIDTH=cache.shape[3],
        BLOCK_D=triton.next_power_of_2(cache.shape[3]),
        num_warps=4,
    )


def qsa_compress_groups_with_ratio(
    raw_keys: torch.Tensor,  # this step's raw key rows [rows, 1, head_size]
    raw_positions: torch.Tensor,  # this step's positions [rows, 1, 3] int64
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups from the compressor-state ring and raw token rows."""
    if not raw_keys.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA CUDA compression requires Triton")
    rows = token_to_req.numel()
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    if raw_keys.ndim != 3 or raw_keys.shape[:2] != (rows, 1):
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    if raw_positions.shape != (rows, 1, 3) or raw_positions.dtype != torch.int64:
        raise ValueError("QSA raw positions must be [rows, 1, 3] int64")
    if logical_positions.shape != (rows,) or compressed_slots.shape != (rows,):
        raise ValueError("QSA compression metadata must match token rows")
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        raise ValueError("QSA compressor-state cache has an invalid shape")
    if (
        # The ring is wider than one group so speculative rows cannot alias
        # onto the committed keys of the group still being collected.
        compressor_state_cache.shape[1] < compress_ratio
        or compressor_state_cache.shape[3] != raw_keys.shape[2]
        or compressor_state_cache.dtype != raw_keys.dtype
    ):
        raise ValueError(
            "QSA compressor-state cache does not match the compression layout"
        )
    if (
        compressor_state_block_table.ndim != 2
        or compressor_state_block_table.shape[1] < 1
    ):
        raise ValueError(
            "QSA compressor-state block table must contain one block per request"
        )
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError("QSA query starts must contain a terminal offset")
    num_requests = query_start_loc.shape[0] - 1
    if compressor_state_block_table.shape[0] < num_requests:
        raise ValueError("QSA compressor-state block table has too few request rows")
    if rope_cache is not None and (
        rope_cache.ndim != 4
        or rope_cache.shape[:3] != compressor_state_cache.shape[:3]
        or rope_cache.shape[3] != 3
        or rope_cache.dtype != torch.int64
    ):
        raise ValueError("QSA packed position view has an invalid shape or dtype")
    if rows and (
        not all(compressor_state_cache.shape)
        or not all(compressor_state_block_table.shape)
    ):
        raise ValueError("QSA compressor-state cache and block table must be nonempty")
    pooled = torch.empty(
        (rows, 1, raw_keys.shape[2]),
        dtype=raw_keys.dtype,
        device=raw_keys.device,
    )
    first_positions = torch.empty((rows, 3), dtype=torch.int64, device=raw_keys.device)
    if not rows:
        return pooled, first_positions
    if rope_cache is None:
        rope_cache = compressor_state_cache
        load_rope_positions = False
    else:
        load_rope_positions = True
    _compress_qsa_groups_kernel[(rows,)](
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        pooled,
        first_positions,
        raw_keys.stride(0),
        raw_keys.stride(2),
        raw_positions.stride(0),
        raw_positions.stride(2),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_cache.stride(0),
        rope_cache.stride(1),
        rope_cache.stride(3),
        compressor_state_block_table.stride(0),
        pooled.stride(0),
        pooled.stride(2),
        first_positions.stride(0),
        first_positions.stride(1),
        rows,
        compressor_state_cache.shape[0],
        num_requests,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=raw_keys.shape[2],
        LOAD_ROPE_POSITIONS=load_rope_positions,
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        num_warps=4,
    )
    return pooled, first_positions


__all__ = [
    "_QSA_MTP_EXTRA_SLOTS",
    "_e2m1_to_fp16_nosub",
    "_e2m1_to_fp16_scaled2m14",
    "_e4m3_to_fp16_scaled256_u16",
    "_fp32_to_e2m1_nibble",
    "_fp32_to_e4m3_uint8",
    "_quantize_nvfp4_row",
    "qsa_compress_groups_with_ratio",
    "qsa_sparse_paged_attention",
    "qsa_store_cache_rows",
    "qsa_store_fp8_kv_cache",
    "qsa_store_nvfp4_kv_cache",
    "warmup_qsa_sparse_paged_attention",
]


@triton.jit
def _qsa_index_qk_splitk_gemm_kernel(
    a_ptr,
    b_ptr,
    p_ptr,
    M,
    N,
    K,
    stride_a_m,
    stride_b_n,
    stride_p_s,
    stride_p_m,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    k_per_split = K // SPLIT_K
    k_start = pid_s * k_per_split
    k_end = k_start + k_per_split
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(k_start, k_end, BK):
        a = tl.load(
            a_ptr + offs_m[:, None] * stride_a_m + (k0 + offs_k[None, :]),
            mask=mask_m[:, None],
            other=0.0,
        )
        b = tl.load(
            b_ptr + offs_n[:, None] * stride_b_n + (k0 + offs_k[None, :]),
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(a, tl.trans(b), acc=acc, out_dtype=tl.float32)
    tl.store(
        p_ptr + pid_s * stride_p_s + offs_m[:, None] * stride_p_m + offs_n[None, :],
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _qsa_index_qk_splitk_reduce_kernel(
    p_ptr,
    out_ptr,
    M,
    N,
    stride_p_s,
    stride_p_m,
    stride_o_m,
    SK: tl.constexpr,
    BN: tl.constexpr,
):
    m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for s in tl.static_range(0, SK):
        acc += tl.load(
            p_ptr + s * stride_p_s + m * stride_p_m + offs_n,
            mask=mask_n,
            other=0.0,
        )
    tl.store(
        out_ptr + m * stride_o_m + offs_n,
        acc.to(tl.bfloat16),
        mask=mask_n,
    )


def _qsa_index_qk_proj_decode_splitk_impl(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    from vllm_metax.ops.c550_qwen4_ops import is_w9_full_decode_ctx

    m = x.shape[0]
    n, k = weight.shape
    is_full_decode = is_w9_full_decode_ctx()
    if (
        is_full_decode
        and os.environ.get("VLLM_METAX_QSA_INDEX_QK_SPLITK", "1") != "0"
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and 0 < m <= 64
        and k == 2048
        and n == 640
        and x.stride(-1) == 1
        and weight.stride(-1) == 1
    ):
        bm = 16 if m <= 16 else (32 if m <= 32 else 64)
        bn, bk, sk = 64, 128, 8
        part = torch.empty((sk, m, n), dtype=torch.float32, device=x.device)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _qsa_index_qk_splitk_gemm_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn), sk)](
            x,
            weight,
            part,
            m,
            n,
            k,
            x.stride(0),
            weight.stride(0),
            part.stride(0),
            part.stride(1),
            BM=bm,
            BN=bn,
            BK=bk,
            SPLIT_K=sk,
            num_warps=4,
            num_stages=1,
        )
        _qsa_index_qk_splitk_reduce_kernel[(m, triton.cdiv(n, 128))](
            part,
            out,
            m,
            n,
            part.stride(0),
            part.stride(1),
            out.stride(0),
            SK=sk,
            BN=128,
            num_warps=2,
            num_stages=1,
        )
        return out
    return torch.nn.functional.linear(x, weight)


def _qsa_index_qk_proj_decode_splitk_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


from vllm.utils.torch_utils import direct_register_custom_op as _qsa_direct_reg

_qsa_direct_reg(
    op_name="mx_qwen4_qsa_index_qk_splitk",
    op_func=_qsa_index_qk_proj_decode_splitk_impl,
    fake_impl=_qsa_index_qk_proj_decode_splitk_fake,
)


def qsa_index_qk_proj_decode_splitk(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return torch.ops.vllm.mx_qwen4_qsa_index_qk_splitk(x, weight)
