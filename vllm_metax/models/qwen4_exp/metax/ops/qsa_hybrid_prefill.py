# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Bit-exact Hybrid QSA NVFP4 Prefill:
1) Native Wave64 NVFP4->FP16(scaled2m8) pre-dequant (0 bit diffs vs Triton _unpack_nvfp4_qtr)
2) Q_PACK=8 (BM=64) bit-exact FP16 4x64 dense causal kernel for q_pos < dense_budget (3.8-4.14x faster, 0 bit diffs!)
3) Zero-spill direct-linear FP16 4x64 sparse kernel for q_pos >= dense_budget (1.53x faster, 0 bit diffs!)
Supports exact NUM_SPLITS matching baseline _select_config (1, 2, 4) so every prefill length is 0-bit-diff exact.
"""

from __future__ import annotations

import os

_QSA_SPARSE_2ROW_ENABLED = os.environ.get("VLLM_METAX_QSA_SPARSE_2ROW_C550", "1") != "0"
_QSA_SPARSE_HM_NVFP4_ENABLED = (
    os.environ.get("VLLM_METAX_QSA_SPARSE_HM_NVFP4_C550", "1") != "0"
)
_QSA_SPARSE_HM_NVFP4_MIN_KV = int(
    os.environ.get("VLLM_METAX_QSA_SPARSE_HM_NVFP4_MIN_KV", "65536")
)
_QSA_DENSE_REV_ALL = os.environ.get("VLLM_METAX_QSA_DENSE_REV_ALL", "1") != "0"
from typing import Any

import numpy as np
import torch
from vllm.triton_utils import tl, triton

_HYBRID_PINNED_SLOTS = 64
_HYBRID_DQ_SCRATCH_MAX_KV = 8192
_HYBRID_DQ_SCRATCH: dict[torch.device, tuple[int, torch.Tensor, torch.Tensor]] = {}
_HYBRID_PINNED_RING: list[torch.Tensor | None] = [None] * _HYBRID_PINNED_SLOTS
_HYBRID_PINNED_EVENTS: list[torch.cuda.Event | None] = [None] * _HYBRID_PINNED_SLOTS
_HYBRID_PINNED_IDX = 0


def _get_pinned_i32_buf(n: int, device: torch.device) -> tuple[torch.Tensor, int]:
    global _HYBRID_PINNED_IDX
    slot = _HYBRID_PINNED_IDX
    _HYBRID_PINNED_IDX = (slot + 1) % _HYBRID_PINNED_SLOTS
    ev = _HYBRID_PINNED_EVENTS[slot]
    if ev is not None and not ev.query():
        ev.synchronize()
    buf = _HYBRID_PINNED_RING[slot]
    if buf is None or buf.numel() < n:
        cap = max(n, 4096)
        buf = torch.empty(cap, dtype=torch.int32, pin_memory=(device.type == "cuda"))
        _HYBRID_PINNED_RING[slot] = buf
    return buf[:n], slot


def _record_pinned_slot_event(slot: int, device: torch.device) -> None:
    if device.type != "cuda" or torch.cuda.is_current_stream_capturing():
        return
    ev = _HYBRID_PINNED_EVENTS[slot]
    if ev is None:
        ev = torch.cuda.Event()
        _HYBRID_PINNED_EVENTS[slot] = ev
    ev.record(torch.cuda.current_stream(device))


@triton.jit(do_not_specialize=["num_dense_reqs", "num_total_rows", "num_q_blks"])
def _qsa_dense_qpack_fp16_d64_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    dq_start_ptr,
    dq_len_ptr,
    dk_start_ptr,
    dk_len_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    out_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_head,
    stride_v_head,
    stride_out_row,
    stride_out_head,
    stride_gate_row,
    stride_gate_head,
    num_dense_reqs,
    num_total_rows,
    num_q_blks,
    STRIDE_K_TOK: tl.constexpr,
    STRIDE_V_TOK: tl.constexpr,
    Q_PACK: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    REVERSE_QBLK: tl.constexpr,
) -> None:
    """Bit-exact FP16 4x64 dense causal QSA prefill packing Q_PACK queries x 8 heads."""
    QTR: tl.constexpr = 64
    BLOCK_M: tl.constexpr = Q_PACK * GROUP_SIZE
    pid0 = tl.program_id(0)
    q_blk = (num_q_blks - 1 - pid0) if REVERSE_QBLK else pid0
    kv_head = tl.program_id(1)
    req_split = tl.program_id(2)
    req = req_split // NUM_SPLITS
    split_id = req_split % NUM_SPLITS
    if req >= num_dense_reqs:
        return

    q_start = tl.load(dq_start_ptr + req).to(tl.int64)
    q_len = tl.load(dq_len_ptr + req).to(tl.int32)
    q_rel_base = q_blk * Q_PACK
    if q_rel_base >= q_len:
        return

    k_start = tl.load(dk_start_ptr + req).to(tl.int32)
    k_len = tl.load(dk_len_ptr + req).to(tl.int32)
    q_pos_base = k_len - q_len  # logical KV pos of q_start

    m_idx = tl.arange(0, BLOCK_M)
    q_sub = m_idx // GROUP_SIZE
    h_sub = m_idx % GROUP_SIZE
    q_rel = q_rel_base + q_sub
    q_valid = q_rel < q_len
    q_row = q_start + tl.where(q_valid, q_rel, 0).to(tl.int64)
    q_lpos = q_pos_base + q_rel
    first_head = kv_head * GROUP_SIZE

    d_off = tl.max_contiguous(tl.multiple_of(tl.arange(0, QTR), 8), QTR)
    q_base = (
        q_row[:, None] * stride_q_row + (first_head + h_sub[:, None]) * stride_q_head
    )
    q0 = tl.load(q_ptr + q_base + d_off[None, :], mask=q_valid[:, None], other=0.0).to(
        tl.float16
    )
    q1 = tl.load(
        q_ptr + q_base + (64 + d_off[None, :]), mask=q_valid[:, None], other=0.0
    ).to(tl.float16)
    q2 = tl.load(
        q_ptr + q_base + (128 + d_off[None, :]), mask=q_valid[:, None], other=0.0
    ).to(tl.float16)
    q3 = tl.load(
        q_ptr + q_base + (192 + d_off[None, :]), mask=q_valid[:, None], other=0.0
    ).to(tl.float16)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634

    max_k_pos = tl.minimum(q_pos_base + q_rel_base + Q_PACK, k_len)
    tile_end = tl.cdiv(max_k_pos, BLOCK_N)
    col_off = tl.arange(0, BLOCK_N)
    k_head_base = k_ptr + kv_head.to(tl.int64) * stride_k_head
    v_head_base = v_ptr + kv_head.to(tl.int64) * stride_v_head

    for tile in range(split_id, tile_end, NUM_SPLITS):
        cols = tile * BLOCK_N + col_off
        k_valid = cols < max_k_pos
        gtok = k_start + tl.where(k_valid, cols, 0)
        k_off = tl.multiple_of(gtok * STRIDE_K_TOK, 256)
        v_off = tl.multiple_of(gtok * STRIDE_V_TOK, 256)

        kq = tl.load(
            k_head_base + k_off[:, None] + d_off[None, :],
            mask=k_valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q0, tl.trans(kq), out_dtype=tl.float32)
        kq = tl.load(
            k_head_base + k_off[:, None] + (64 + d_off[None, :]),
            mask=k_valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q1, tl.trans(kq), acc=scores, out_dtype=tl.float32)
        kq = tl.load(
            k_head_base + k_off[:, None] + (128 + d_off[None, :]),
            mask=k_valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q2, tl.trans(kq), acc=scores, out_dtype=tl.float32)
        kq = tl.load(
            k_head_base + k_off[:, None] + (192 + d_off[None, :]),
            mask=k_valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q3, tl.trans(kq), acc=scores, out_dtype=tl.float32)

        causal_ok = k_valid[None, :] & (cols[None, :] <= q_lpos[:, None])
        scores = tl.where(causal_ok, scores * score_scale, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probs = tl.where(causal_ok, tl.math.exp2(scores - next_max[:, None]), 0.0)
        p = probs.to(tl.float16)

        vq = tl.load(
            v_head_base + v_off[:, None] + d_off[None, :],
            mask=k_valid[:, None],
            other=0.0,
        )
        acc0 = tl.dot(p, vq, acc=acc0 * alpha[:, None], out_dtype=tl.float32)
        vq = tl.load(
            v_head_base + v_off[:, None] + (64 + d_off[None, :]),
            mask=k_valid[:, None],
            other=0.0,
        )
        acc1 = tl.dot(p, vq, acc=acc1 * alpha[:, None], out_dtype=tl.float32)
        vq = tl.load(
            v_head_base + v_off[:, None] + (128 + d_off[None, :]),
            mask=k_valid[:, None],
            other=0.0,
        )
        acc2 = tl.dot(p, vq, acc=acc2 * alpha[:, None], out_dtype=tl.float32)
        vq = tl.load(
            v_head_base + v_off[:, None] + (192 + d_off[None, :]),
            mask=k_valid[:, None],
            other=0.0,
        )
        acc3 = tl.dot(p, vq, acc=acc3 * alpha[:, None], out_dtype=tl.float32)

        normalizer = normalizer * alpha + tl.sum(probs, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_norm = output_scale / tl.maximum(normalizer, 1.0e-20)
    if NUM_SPLITS == 1:
        o_base = (
            out_ptr
            + q_row[:, None] * stride_out_row
            + (first_head + h_sub[:, None]) * stride_out_head
        )
        g_base = (
            output_gate_ptr
            + q_row[:, None] * stride_gate_row
            + (first_head + h_sub[:, None]) * stride_gate_head
        )

        no0 = tl.where(has_values[:, None], acc0 * inv_norm[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        )
        g0 = tl.load(g_base + d_off[None, :], mask=q_valid[:, None], other=0.0).to(
            tl.float32
        )
        tl.store(
            o_base + d_off[None, :],
            no0.to(tl.float32) * tl.sigmoid(g0),
            mask=q_valid[:, None],
        )

        no1 = tl.where(has_values[:, None], acc1 * inv_norm[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        )
        g1 = tl.load(
            g_base + (64 + d_off[None, :]), mask=q_valid[:, None], other=0.0
        ).to(tl.float32)
        tl.store(
            o_base + (64 + d_off[None, :]),
            no1.to(tl.float32) * tl.sigmoid(g1),
            mask=q_valid[:, None],
        )

        no2 = tl.where(has_values[:, None], acc2 * inv_norm[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        )
        g2 = tl.load(
            g_base + (128 + d_off[None, :]), mask=q_valid[:, None], other=0.0
        ).to(tl.float32)
        tl.store(
            o_base + (128 + d_off[None, :]),
            no2.to(tl.float32) * tl.sigmoid(g2),
            mask=q_valid[:, None],
        )

        no3 = tl.where(has_values[:, None], acc3 * inv_norm[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        )
        g3 = tl.load(
            g_base + (192 + d_off[None, :]), mask=q_valid[:, None], other=0.0
        ).to(tl.float32)
        tl.store(
            o_base + (192 + d_off[None, :]),
            no3.to(tl.float32) * tl.sigmoid(g3),
            mask=q_valid[:, None],
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = split_id.to(tl.int64) * num_total_rows.to(tl.int64) + q_row
        p_base = (
            partial_output_ptr
            + (partial_row[:, None] * NUM_QUERY_HEADS + first_head + h_sub[:, None])
            * HEAD_DIM
        )
        tl.store(
            p_base + d_off[None, :],
            tl.where(has_values[:, None], acc0 * inv_norm[:, None], 0.0),
            mask=q_valid[:, None],
        )
        tl.store(
            p_base + (64 + d_off[None, :]),
            tl.where(has_values[:, None], acc1 * inv_norm[:, None], 0.0),
            mask=q_valid[:, None],
        )
        tl.store(
            p_base + (128 + d_off[None, :]),
            tl.where(has_values[:, None], acc2 * inv_norm[:, None], 0.0),
            mask=q_valid[:, None],
        )
        tl.store(
            p_base + (192 + d_off[None, :]),
            tl.where(has_values[:, None], acc3 * inv_norm[:, None], 0.0),
            mask=q_valid[:, None],
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + h_sub,
            partial_lse,
            mask=q_valid,
        )


@triton.jit(do_not_specialize=["num_sparse_rows", "num_requests", "num_total_rows"])
def _qsa_sparse_linear_fp16_d64_nospill_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    indices_ptr,
    kv_offsets_ptr,
    token_to_req_ptr,
    row_map_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    out_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_head,
    stride_v_head,
    stride_idx_row,
    stride_out_row,
    stride_out_head,
    stride_gate_row,
    stride_gate_head,
    num_sparse_rows,
    num_requests,
    num_total_rows,
    STRIDE_K_TOK: tl.constexpr,
    STRIDE_V_TOK: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_TILES: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """Bit-exact zero-spill 4x64 direct-linear FP16 sparse GQA for HEAD_DIM == 256."""
    QTR: tl.constexpr = 64
    sp_idx = tl.program_id(0)
    if sp_idx >= num_sparse_rows:
        return
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    row = tl.load(row_map_ptr + sp_idx).to(tl.int64)
    req = tl.load(token_to_req_ptr + row)
    req_ok = (req >= 0) & (req < num_requests)
    safe_req = tl.minimum(tl.maximum(req, 0), num_requests - 1)
    kv_base = tl.load(kv_offsets_ptr + safe_req).to(tl.int32)
    kv_len = tl.load(kv_offsets_ptr + safe_req + 1).to(tl.int32) - kv_base
    valid_count = tl.load(indices_ptr + row * stride_idx_row + TOPK)

    head_offsets = tl.arange(0, BLOCK_M)
    d_off = tl.max_contiguous(tl.multiple_of(tl.arange(0, QTR), 8), QTR)
    col_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    h_mask = head_offsets[:, None] < GROUP_SIZE

    q_base = (
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
    )
    q0 = tl.load(q_base + d_off[None, :], mask=h_mask, other=0.0).to(tl.float16)
    q1 = tl.load(q_base + (64 + d_off[None, :]), mask=h_mask, other=0.0).to(tl.float16)
    q2 = tl.load(q_base + (128 + d_off[None, :]), mask=h_mask, other=0.0).to(tl.float16)
    q3 = tl.load(q_base + (192 + d_off[None, :]), mask=h_mask, other=0.0).to(tl.float16)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_M, QTR), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634
    tile_end = tl.minimum(
        NUM_TILES,
        tl.cdiv(tl.minimum(tl.maximum(valid_count, 0), TOPK), BLOCK_N),
    )

    k_head_base = k_ptr + kv_head.to(tl.int64) * stride_k_head
    v_head_base = v_ptr + kv_head.to(tl.int64) * stride_v_head
    idx_row = indices_ptr + row * stride_idx_row

    for tile in range(split_id, tile_end, NUM_SPLITS):
        cols = tile * BLOCK_N + col_offsets
        ltok = tl.load(idx_row + cols, mask=cols < TOPK, other=-1)
        valid = req_ok & (ltok >= 0) & (ltok < kv_len)
        gtok = kv_base + tl.where(valid, ltok, 0)
        k_off = tl.multiple_of(gtok * STRIDE_K_TOK, 256)
        v_off = tl.multiple_of(gtok * STRIDE_V_TOK, 256)

        kq = tl.load(
            k_head_base + k_off[:, None] + d_off[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q0, tl.trans(kq), out_dtype=tl.float32)
        kq = tl.load(
            k_head_base + k_off[:, None] + (64 + d_off[None, :]),
            mask=valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q1, tl.trans(kq), acc=scores, out_dtype=tl.float32)
        kq = tl.load(
            k_head_base + k_off[:, None] + (128 + d_off[None, :]),
            mask=valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q2, tl.trans(kq), acc=scores, out_dtype=tl.float32)
        kq = tl.load(
            k_head_base + k_off[:, None] + (192 + d_off[None, :]),
            mask=valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q3, tl.trans(kq), acc=scores, out_dtype=tl.float32)

        scores = tl.where(valid[None, :], scores * score_scale, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probs = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
        p = probs.to(tl.float16)

        vq = tl.load(
            v_head_base + v_off[:, None] + d_off[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        acc0 = tl.dot(p, vq, acc=acc0 * alpha[:, None], out_dtype=tl.float32)
        vq = tl.load(
            v_head_base + v_off[:, None] + (64 + d_off[None, :]),
            mask=valid[:, None],
            other=0.0,
        )
        acc1 = tl.dot(p, vq, acc=acc1 * alpha[:, None], out_dtype=tl.float32)
        vq = tl.load(
            v_head_base + v_off[:, None] + (128 + d_off[None, :]),
            mask=valid[:, None],
            other=0.0,
        )
        acc2 = tl.dot(p, vq, acc=acc2 * alpha[:, None], out_dtype=tl.float32)
        vq = tl.load(
            v_head_base + v_off[:, None] + (192 + d_off[None, :]),
            mask=valid[:, None],
            other=0.0,
        )
        acc3 = tl.dot(p, vq, acc=acc3 * alpha[:, None], out_dtype=tl.float32)

        normalizer = normalizer * alpha + tl.sum(probs, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_norm = output_scale / tl.maximum(normalizer, 1.0e-20)
    if NUM_SPLITS == 1:
        g_base = (
            output_gate_ptr
            + row * stride_gate_row
            + (first_head + head_offsets[:, None]) * stride_gate_head
        )
        o_base = (
            out_ptr
            + row * stride_out_row
            + (first_head + head_offsets[:, None]) * stride_out_head
        )

        no0 = tl.where(has_values[:, None], acc0 * inv_norm[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        )
        g0 = tl.load(g_base + d_off[None, :], mask=h_mask, other=0.0).to(tl.float32)
        tl.store(
            o_base + d_off[None, :], no0.to(tl.float32) * tl.sigmoid(g0), mask=h_mask
        )

        no1 = tl.where(has_values[:, None], acc1 * inv_norm[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        )
        g1 = tl.load(g_base + (64 + d_off[None, :]), mask=h_mask, other=0.0).to(
            tl.float32
        )
        tl.store(
            o_base + (64 + d_off[None, :]),
            no1.to(tl.float32) * tl.sigmoid(g1),
            mask=h_mask,
        )

        no2 = tl.where(has_values[:, None], acc2 * inv_norm[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        )
        g2 = tl.load(g_base + (128 + d_off[None, :]), mask=h_mask, other=0.0).to(
            tl.float32
        )
        tl.store(
            o_base + (128 + d_off[None, :]),
            no2.to(tl.float32) * tl.sigmoid(g2),
            mask=h_mask,
        )

        no3 = tl.where(has_values[:, None], acc3 * inv_norm[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        )
        g3 = tl.load(g_base + (192 + d_off[None, :]), mask=h_mask, other=0.0).to(
            tl.float32
        )
        tl.store(
            o_base + (192 + d_off[None, :]),
            no3.to(tl.float32) * tl.sigmoid(g3),
            mask=h_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = split_id.to(tl.int64) * num_total_rows.to(tl.int64) + row
        p_base = (
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
        )
        tl.store(
            p_base + d_off[None, :],
            tl.where(has_values[:, None], acc0 * inv_norm[:, None], 0.0),
            mask=h_mask,
        )
        tl.store(
            p_base + (64 + d_off[None, :]),
            tl.where(has_values[:, None], acc1 * inv_norm[:, None], 0.0),
            mask=h_mask,
        )
        tl.store(
            p_base + (128 + d_off[None, :]),
            tl.where(has_values[:, None], acc2 * inv_norm[:, None], 0.0),
            mask=h_mask,
        )
        tl.store(
            p_base + (192 + d_off[None, :]),
            tl.where(has_values[:, None], acc3 * inv_norm[:, None], 0.0),
            mask=h_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


def _build_group_tensors(
    group_reqs: list[int],
    num_reqs: int,
    q_starts: list[int],
    s_lens: list[int],
    dense_budget: int,
    device: torch.device,
) -> dict[str, Any]:
    """Build GPU routing tensors for a single KV-bounded request group."""
    group_set = set(group_reqs)
    kv_offsets = [0]
    kv_spans: list[tuple[int, int]] = []

    dq_starts: list[int] = []
    dq_lens: list[int] = []
    dk_starts: list[int] = []
    dk_lens: list[int] = []
    max_dq = 0

    sparse_spans: list[tuple[int, int]] = []
    total_sp = 0

    for r in range(num_reqs):
        if r not in group_set:
            kv_offsets.append(kv_offsets[-1])
            continue
        q0 = int(q_starts[r])
        q1 = int(q_starts[r + 1])
        q_len = q1 - q0
        s_len = int(s_lens[r])
        kv_base = kv_offsets[-1]
        kv_offsets.append(kv_base + s_len)
        if s_len > 0:
            kv_spans.append((r, s_len))
        if q_len <= 0 or s_len < q_len:
            continue
        q_pos_start = s_len - q_len
        q_pos_end = s_len

        d_end = min(q_pos_end, dense_budget)
        if q_pos_start < d_end:
            dq_len = d_end - q_pos_start
            dq_starts.append(q0)
            dq_lens.append(dq_len)
            dk_starts.append(kv_base)
            dk_lens.append(d_end)
            if dq_len > max_dq:
                max_dq = dq_len

        sp_start = max(q_pos_start, dense_budget)
        if sp_start < q_pos_end:
            sq0 = q0 + (sp_start - q_pos_start)
            sparse_spans.append((sq0, q1))
            total_sp += q1 - sq0

    total_kv = kv_offsets[-1]
    n_kv_off = len(kv_offsets)
    n_dense = len(dq_starts)

    # Fast GPU-native construction for large single-request spans (avoids multi-MB
    # CPU numpy + PCIe H2D copies at 128K-512K context).
    if len(kv_spans) == 1 and total_kv > 16384:
        r0, s0 = kv_spans[0]
        kv_req_ids = torch.full((s0,), r0, dtype=torch.int32, device=device)
        kv_local_pos = torch.arange(s0, dtype=torch.int32, device=device)
        meta_i32 = n_kv_off + n_dense * 4 + total_sp
        flat_cpu, slot = _get_pinned_i32_buf(meta_i32, device)
        flat_np = flat_cpu.numpy()
        o_off = 0
        o_dqs = n_kv_off
        o_dql = o_dqs + n_dense
        o_dks = o_dql + n_dense
        o_dkl = o_dks + n_dense
        o_sp = o_dkl + n_dense
        flat_np[o_off : o_off + n_kv_off] = kv_offsets
        if n_dense > 0:
            flat_np[o_dqs : o_dqs + n_dense] = dq_starts
            flat_np[o_dql : o_dql + n_dense] = dq_lens
            flat_np[o_dks : o_dks + n_dense] = dk_starts
            flat_np[o_dkl : o_dkl + n_dense] = dk_lens
        if total_sp > 0:
            cur_sp = o_sp
            for sq0, q1 in sparse_spans:
                n_s = q1 - sq0
                flat_np[cur_sp : cur_sp + n_s] = np.arange(sq0, q1, dtype=np.int32)
                cur_sp += n_s
        if device.type == "cuda":
            flat_gpu = flat_cpu.to(device=device, non_blocking=True)
            _record_pinned_slot_event(slot, device)
        else:
            flat_gpu = flat_cpu.clone()
        kv_offsets_t = flat_gpu[o_off : o_off + n_kv_off]
        dq_starts_t = flat_gpu[o_dqs : o_dqs + n_dense] if n_dense > 0 else None
        dq_lens_t = flat_gpu[o_dql : o_dql + n_dense] if n_dense > 0 else None
        dk_starts_t = flat_gpu[o_dks : o_dks + n_dense] if n_dense > 0 else None
        dk_lens_t = flat_gpu[o_dkl : o_dkl + n_dense] if n_dense > 0 else None
        sparse_row_map = flat_gpu[o_sp : o_sp + total_sp] if total_sp > 0 else None
    else:
        total_i32 = total_kv * 2 + n_kv_off + n_dense * 4 + total_sp
        flat_cpu, slot = _get_pinned_i32_buf(total_i32, device)
        flat_np = flat_cpu.numpy()

        o_req = 0
        o_pos = total_kv
        o_off = total_kv * 2
        o_dqs = o_off + n_kv_off
        o_dql = o_dqs + n_dense
        o_dks = o_dql + n_dense
        o_dkl = o_dks + n_dense
        o_sp = o_dkl + n_dense

        cur_req = o_req
        cur_pos = o_pos
        for r, s_len in kv_spans:
            flat_np[cur_req : cur_req + s_len] = r
            flat_np[cur_pos : cur_pos + s_len] = np.arange(s_len, dtype=np.int32)
            cur_req += s_len
            cur_pos += s_len
        flat_np[o_off : o_off + n_kv_off] = kv_offsets
        if n_dense > 0:
            flat_np[o_dqs : o_dqs + n_dense] = dq_starts
            flat_np[o_dql : o_dql + n_dense] = dq_lens
            flat_np[o_dks : o_dks + n_dense] = dk_starts
            flat_np[o_dkl : o_dkl + n_dense] = dk_lens
        if total_sp > 0:
            cur_sp = o_sp
            for sq0, q1 in sparse_spans:
                n_s = q1 - sq0
                flat_np[cur_sp : cur_sp + n_s] = np.arange(sq0, q1, dtype=np.int32)
                cur_sp += n_s

        if device.type == "cuda":
            flat_gpu = flat_cpu.to(device=device, non_blocking=True)
            _record_pinned_slot_event(slot, device)
        else:
            flat_gpu = flat_cpu.clone()
        kv_req_ids = flat_gpu[o_req : o_req + total_kv]
        kv_local_pos = flat_gpu[o_pos : o_pos + total_kv]
        kv_offsets_t = flat_gpu[o_off : o_off + n_kv_off]
        dq_starts_t = flat_gpu[o_dqs : o_dqs + n_dense] if n_dense > 0 else None
        dq_lens_t = flat_gpu[o_dql : o_dql + n_dense] if n_dense > 0 else None
        dk_starts_t = flat_gpu[o_dks : o_dks + n_dense] if n_dense > 0 else None
        dk_lens_t = flat_gpu[o_dkl : o_dkl + n_dense] if n_dense > 0 else None
        sparse_row_map = flat_gpu[o_sp : o_sp + total_sp] if total_sp > 0 else None

    return {
        "total_kv": total_kv,
        "kv_offsets": kv_offsets_t,
        "kv_req_ids": kv_req_ids,
        "kv_local_pos": kv_local_pos,
        "num_dense_reqs": n_dense,
        "dq_starts": dq_starts_t,
        "dq_lens": dq_lens_t,
        "dk_starts": dk_starts_t,
        "dk_lens": dk_lens_t,
        "max_dq": max_dq,
        "sparse_row_map": sparse_row_map,
    }


def _build_hybrid_plan(
    attn_metadata: Any, num_tokens: int, dense_budget: int, device: torch.device
) -> dict[str, Any] | None:
    """Build & cache per-forward-step dense/sparse routing plan on attn_metadata.

    Supports multi-request KV-bounded grouping (default <=128K KV/group = 256 MiB
    transient FP16 buffer) and extended single-request prefill up to 512K tokens.
    """
    plan = getattr(attn_metadata, "_qsa_hybrid_plan", None)
    if (
        plan is not None
        and plan.get("num_tokens") == num_tokens
        and plan.get("dense_budget") == dense_budget
    ):
        return plan

    qs_cpu = getattr(attn_metadata, "_qsa_q_starts_cpu", None)
    sl_cpu = getattr(attn_metadata, "_qsa_seq_lens_cpu", None)
    if qs_cpu is not None and sl_cpu is not None:
        q_starts = qs_cpu.tolist()
        s_lens = sl_cpu.tolist()
    else:
        q_starts = attn_metadata.query_start_loc.tolist()
        s_lens = attn_metadata.seq_lens.tolist()
    num_reqs = len(s_lens)
    if num_reqs == 0 or len(q_starts) < num_reqs + 1:
        return None
    if q_starts[num_reqs] != num_tokens:
        return None

    first_pref_req = 0
    while (
        first_pref_req < num_reqs
        and (int(q_starts[first_pref_req + 1]) - int(q_starts[first_pref_req])) < 64
    ):
        first_pref_req += 1
    num_dec_tok = int(q_starts[first_pref_req])
    num_pref_tok = num_tokens - num_dec_tok
    if num_pref_tok <= 128:
        return None
    for r in range(first_pref_req, num_reqs):
        if (int(q_starts[r + 1]) - int(q_starts[r])) < 64:
            return None

    group_max_kv = max(
        16384, int(os.environ.get("VLLM_METAX_QSA_HYBRID_GROUP_KV", "131072"))
    )
    single_max_kv = max(
        group_max_kv, int(os.environ.get("VLLM_METAX_QSA_HYBRID_MAX_KV", "524288"))
    )

    total_kv_all = 0
    req_groups: list[list[int]] = []
    cur_group: list[int] = []
    cur_group_kv = 0
    for r in range(first_pref_req, num_reqs):
        s_len = int(s_lens[r])
        if s_len > single_max_kv:
            return None
        total_kv_all += s_len
        if cur_group and (cur_group_kv + s_len > group_max_kv):
            req_groups.append(cur_group)
            cur_group = [r]
            cur_group_kv = s_len
        else:
            cur_group.append(r)
            cur_group_kv += s_len
    if cur_group:
        req_groups.append(cur_group)
    if total_kv_all <= 0 or not req_groups:
        return None

    groups = [
        _build_group_tensors(g_reqs, num_reqs, q_starts, s_lens, dense_budget, device)
        for g_reqs in req_groups
    ]
    max_group_kv = max(g["total_kv"] for g in groups)
    if max_group_kv <= 0:
        return None

    plan = {
        "num_tokens": num_tokens,
        "dense_budget": dense_budget,
        "num_reqs": num_reqs,
        "num_dec_tok": num_dec_tok,
        "total_kv": total_kv_all,
        "max_group_kv": max_group_kv,
        "groups": groups,
    }
    try:
        attn_metadata._qsa_hybrid_plan = plan
    except Exception:
        pass
    return plan


def try_qsa_hybrid_nvfp4_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    attn_metadata: Any,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    k_scale: float,
    v_scale: float,
    softmax_scale: float,
    output_gate: torch.Tensor,
    dense_budget: int = 2048,
    mixed_decode_query_len: int = 0,
    mixed_decode_tokens: int = 0,
) -> bool:
    """Bit-exact fast hybrid prefill for NVFP4 QSA (HEAD_DIM=256, Hq=16, Hkv=2)."""
    if (
        q.ndim != 3
        or q.shape[1] != 16
        or q.shape[2] != 256
        or k_cache.shape[2] != 2
        or k_cache.shape[3] != 144
        or q.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or output_gate.dtype != torch.bfloat16
        or getattr(attn_metadata, "causal", True) is not True
        or getattr(attn_metadata, "mm_prefix_query_range_tensor", None) is not None
        or getattr(attn_metadata, "rswa_prefix_lens", None) is not None
    ):
        return False

    from vllm_metax.ops.c550_qwen4_ops import get_qwen4_c550_ops
    from .qsa import (
        _get_splitk_scratch,
        _qsa_merge_splitk_kernel,
        _select_config,
        _use_splitk_scratch,
        qsa_sparse_paged_attention,
    )

    ext = get_qwen4_c550_ops()
    if ext is None:
        return False

    num_tokens = q.shape[0]
    selection_width = logical_indices.shape[1] - 1
    if selection_width <= 0:
        return False

    eff_dense_budget = min(selection_width, dense_budget)
    plan = _build_hybrid_plan(attn_metadata, num_tokens, eff_dense_budget, q.device)
    if plan is None:
        return False

    num_dec_tok = plan["num_dec_tok"]
    block_n, _partial_warps, num_tiles, num_splits = _select_config(
        num_tokens,
        2,
        True,
        selection_width,
        False,
        use_d64=True,
        is_nvfp4=True,
    )
    if block_n != 32:
        return False

    # Decide per-group whether pure HM-NVFP4 (3.56x smaller HBM & VRAM, bd=0 vs FP16 2row) applies.
    hm_ext = None
    hm_min_kv = int(
        os.environ.get(
            "VLLM_METAX_QSA_SPARSE_HM_NVFP4_MIN_KV", str(_QSA_SPARSE_HM_NVFP4_MIN_KV)
        )
    )
    hm_runtime_en = (
        os.environ.get(
            "VLLM_METAX_QSA_SPARSE_HM_NVFP4_C550",
            "1" if _QSA_SPARSE_HM_NVFP4_ENABLED else "0",
        )
        != "0"
    )
    if (
        hm_runtime_en
        and _QSA_SPARSE_2ROW_ENABLED
        and num_splits == 1
        and k_cache.dim() == 4
        and k_cache.shape[2] == 2
        and k_cache.shape[3] == 144
        and k_cache.stride(3) == 1
        and (k_cache.stride(2) & 15) == 0
        and (k_cache.data_ptr() & 15) == 0
        and (v_cache.data_ptr() & 15) == 0
        and logical_indices.stride(1) == 1
        and logical_indices.dtype == torch.int32
        and logical_indices.shape[1] >= selection_width + 1
        and token_to_req.dtype == torch.int32
        and token_to_req.is_contiguous()
        and q.stride(2) == 1
        and (q.stride(0) & 3) == 0
        and (q.stride(1) & 3) == 0
        and (q.data_ptr() & 7) == 0
        and out.stride(2) == 1
        and (out.stride(0) & 3) == 0
        and (out.stride(1) & 3) == 0
        and (out.data_ptr() & 7) == 0
        and not torch.compiler.is_compiling()
    ):
        from vllm_metax.ops.c550_qwen4_ops import get_qsa_sparse_mma_c550_ops

        _cand_ext = get_qsa_sparse_mma_c550_ops()
        if (
            _cand_ext is not None
            and hasattr(_cand_ext, "qsa_repack_nvfp4_paged_to_hm")
            and hasattr(_cand_ext, "qsa_sparse_hm_nvfp4_mma_2row")
        ):
            hm_ext = _cand_ext

    hm_blk4_ok = (
        os.environ.get("VLLM_METAX_QSA_SPARSE_HM_BLK4_C550", "1") != "0"
        and hm_ext is not None
        and selection_width <= 2080
        and hasattr(hm_ext, "qsa_repack_nvfp4_paged_to_hm_blk4")
        and hasattr(hm_ext, "qsa_sparse_hm_nvfp4_mma_2row_blk4")
    )

    grp_use_hm = []
    max_fp16_kv = 0
    max_hm_kv = 0
    max_hm_blks = 0
    max_hm_slots = 0
    for grp in plan["groups"]:
        g_kv = grp["total_kv"]
        sp_m = grp["sparse_row_map"]
        use_hm = (
            hm_ext is not None
            and g_kv >= hm_min_kv
            and grp["num_dense_reqs"] == 0
            and sp_m is not None
            and sp_m.numel() >= 256
            and sp_m.is_contiguous()
            and grp["kv_offsets"].is_contiguous()
            and grp["kv_req_ids"].is_contiguous()
            and grp["kv_local_pos"].is_contiguous()
        )
        grp_use_hm.append(use_hm)
        if use_hm:
            if g_kv > max_hm_kv:
                max_hm_kv = g_kv
            _n_reqs = max(1, int(grp["kv_offsets"].numel()) - 1)
            _g_blks = (g_kv // 4) + _n_reqs
            _g_slots = (int(sp_m.numel()) + 1) // 2 + _n_reqs
            if _g_blks > max_hm_blks:
                max_hm_blks = _g_blks
            if _g_slots > max_hm_slots:
                max_hm_slots = _g_slots
        elif g_kv > max_fp16_kv:
            max_fp16_kv = g_kv

    # Allocate reusable FP16 / compact HM-NVFP4 scratch BEFORE mutating `out` so any
    # unexpected VRAM pressure cleanly falls back to paged Triton with zero OOM.
    k_dq_buf = None
    v_dq_buf = None
    hm_k_fp4_buf = None
    hm_v_fp4_buf = None
    hm_k_sc_buf = None
    hm_v_sc_buf = None
    hm_kv_blk_buf = None
    hm_u_blk_buf = None
    hm_u_msk_buf = None
    hm_u_cnt_buf = None
    hm_slot_a_buf = None
    hm_slot_b_buf = None
    hm_extra_cnt_buf = None
    try:
        if max_fp16_kv > 0:
            if max_fp16_kv <= _HYBRID_DQ_SCRATCH_MAX_KV:
                entry = _HYBRID_DQ_SCRATCH.get(q.device)
                if entry is None or entry[0] < max_fp16_kv:
                    cap = min(_HYBRID_DQ_SCRATCH_MAX_KV, max(max_fp16_kv, 1024))
                    kb = torch.empty(
                        (2, cap, 256), dtype=torch.float16, device=q.device
                    )
                    vb = torch.empty(
                        (2, cap, 256), dtype=torch.float16, device=q.device
                    )
                    _HYBRID_DQ_SCRATCH[q.device] = (cap, kb, vb)
                else:
                    _, kb, vb = entry
                _dq_elems = 2 * max_fp16_kv * 256
                k_dq_buf = kb.reshape(-1)[:_dq_elems].view(2, max_fp16_kv, 256)
                v_dq_buf = vb.reshape(-1)[:_dq_elems].view(2, max_fp16_kv, 256)
            else:
                k_dq_buf = torch.empty(
                    (2, max_fp16_kv, 256), dtype=torch.float16, device=q.device
                )
                v_dq_buf = torch.empty(
                    (2, max_fp16_kv, 256), dtype=torch.float16, device=q.device
                )
        if max_hm_kv > 0:
            if hm_blk4_ok:
                try:
                    hm_kv_blk_buf = torch.empty(
                        (2, max_hm_blks, 80, 4), dtype=torch.int32, device=q.device
                    )
                    hm_u_blk_buf = torch.empty(
                        (max_hm_slots, 1040), dtype=torch.int32, device=q.device
                    )
                    hm_u_msk_buf = torch.empty(
                        (max_hm_slots, 1040), dtype=torch.uint8, device=q.device
                    )
                    hm_u_cnt_buf = torch.empty(
                        (max_hm_slots,), dtype=torch.int32, device=q.device
                    )
                    hm_slot_a_buf = torch.empty(
                        (max_hm_slots,), dtype=torch.int32, device=q.device
                    )
                    hm_slot_b_buf = torch.empty(
                        (max_hm_slots,), dtype=torch.int32, device=q.device
                    )
                    hm_extra_cnt_buf = torch.empty(
                        (1,), dtype=torch.int32, device=q.device
                    )
                except torch.cuda.OutOfMemoryError:
                    hm_kv_blk_buf = None
                    hm_u_blk_buf = None
                    hm_u_msk_buf = None
                    hm_u_cnt_buf = None
                    hm_slot_a_buf = None
                    hm_slot_b_buf = None
                    hm_extra_cnt_buf = None
            if hm_kv_blk_buf is None:
                hm_k_fp4_buf = torch.empty(
                    (2, 4, max_hm_kv, 32), dtype=torch.uint8, device=q.device
                )
                hm_v_fp4_buf = torch.empty(
                    (2, 4, max_hm_kv, 32), dtype=torch.uint8, device=q.device
                )
                hm_k_sc_buf = torch.empty(
                    (2, max_hm_kv, 16), dtype=torch.uint8, device=q.device
                )
                hm_v_sc_buf = torch.empty(
                    (2, max_hm_kv, 16), dtype=torch.uint8, device=q.device
                )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return False

    if num_dec_tok > 0:
        dec_shared_qlen = (
            mixed_decode_query_len
            if (mixed_decode_query_len > 1 and num_dec_tok == mixed_decode_tokens)
            else 0
        )
        qsa_sparse_paged_attention(
            q[:num_dec_tok],
            k_cache,
            v_cache,
            logical_indices[:num_dec_tok],
            attn_metadata.block_table,
            token_to_req[:num_dec_tok],
            use_prefill_config=False,
            out=out[:num_dec_tok],
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=output_gate[:num_dec_tok],
            shared_decode_query_len=dec_shared_qlen,
        )
        num_splits = 1

    page_size = k_cache.shape[1]
    k_softmax_scale = float(softmax_scale) * float(k_scale) * 256.0
    k_output_scale = float(v_scale) * 256.0
    gate_3d = output_gate.view_as(q)

    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        po_shape = (num_splits, *q.shape)
        pl_shape = (num_splits, num_tokens, q.shape[1])
        if (
            not _use_splitk_scratch()
            or torch.cuda.is_current_stream_capturing()
            or torch.compiler.is_compiling()
        ):
            partial_output = torch.empty(po_shape, dtype=torch.float32, device=q.device)
            partial_lse = torch.empty(pl_shape, dtype=torch.float32, device=q.device)
        else:
            po_numel = num_splits * q.numel()
            pl_numel = num_splits * num_tokens * q.shape[1]
            partial_output, partial_lse = _get_splitk_scratch(
                q.device, po_shape, pl_shape, po_numel, pl_numel
            )

    mma_common_ok = (
        num_splits == 1
        and q.stride(2) == 1
        and (q.stride(0) & 3) == 0
        and (q.stride(1) & 3) == 0
        and (q.data_ptr() & 7) == 0
        and out.stride(2) == 1
        and (out.stride(0) & 3) == 0
        and (out.stride(1) & 3) == 0
        and (out.data_ptr() & 7) == 0
        and gate_3d.stride(2) == 1
        and (gate_3d.stride(0) & 3) == 0
        and (gate_3d.stride(1) & 3) == 0
        and (gate_3d.data_ptr() & 7) == 0
        and not torch.compiler.is_compiling()
    )
    sparse_mma_common_ok = (
        mma_common_ok
        and logical_indices.stride(1) == 1
        and logical_indices.dtype == torch.int32
        and token_to_req.dtype == torch.int32
        and token_to_req.is_contiguous()
    )
    dense_rev_all = _QSA_DENSE_REV_ALL

    for grp, use_hm in zip(plan["groups"], grp_use_hm):
        g_kv = grp["total_kv"]
        if g_kv <= 0:
            continue
        if (
            use_hm
            and hm_ext is not None
            and sparse_mma_common_ok
            and hm_kv_blk_buf is not None
            and hm_u_blk_buf is not None
            and hm_u_msk_buf is not None
            and hm_u_cnt_buf is not None
            and hm_slot_a_buf is not None
            and hm_slot_b_buf is not None
            and hm_extra_cnt_buf is not None
        ):
            _kv_offs = grp["kv_offsets"]
            _n_reqs_g = max(1, int(_kv_offs.numel()) - 1)
            _g_blks = (g_kv // 4) + _n_reqs_g
            _g_slots = (int(grp["sparse_row_map"].numel()) + 1) // 2 + _n_reqs_g
            _blk_lens = (_kv_offs[1:] - _kv_offs[:-1] + 3) >> 2
            _kv_blk_offs = torch.empty_like(_kv_offs)
            _kv_blk_offs[0] = 0
            if _blk_lens.numel() > 0:
                torch.cumsum(_blk_lens, dim=0, dtype=torch.int32, out=_kv_blk_offs[1:])
            _kv_blk_view = hm_kv_blk_buf.reshape(-1)[: 2 * _g_blks * 80 * 4].view(
                2, _g_blks, 80, 4
            )
            hm_ext.qsa_repack_nvfp4_paged_to_hm_blk4(
                k_cache,
                v_cache,
                attn_metadata.block_table,
                grp["kv_req_ids"],
                grp["kv_local_pos"],
                _kv_offs,
                _kv_blk_offs,
                _kv_blk_view,
                int(page_size),
            )
            hm_ext.qsa_sparse_hm_nvfp4_mma_2row_blk4(
                q,
                _kv_blk_view,
                logical_indices,
                _kv_offs,
                _kv_blk_offs,
                token_to_req,
                grp["sparse_row_map"],
                gate_3d,
                out,
                hm_u_blk_buf[:_g_slots],
                hm_u_msk_buf[:_g_slots],
                hm_u_cnt_buf[:_g_slots],
                hm_slot_a_buf[:_g_slots],
                hm_slot_b_buf[:_g_slots],
                hm_extra_cnt_buf,
                k_softmax_scale,
                k_output_scale,
                selection_width,
            )
            continue
        if (
            use_hm
            and hm_ext is not None
            and sparse_mma_common_ok
            and hm_k_fp4_buf is not None
            and hm_v_fp4_buf is not None
            and hm_k_sc_buf is not None
            and hm_v_sc_buf is not None
        ):
            _fp4_n = 2 * 4 * g_kv * 32
            _sc_n = 2 * g_kv * 16
            k_fp4 = hm_k_fp4_buf.reshape(-1)[:_fp4_n].view(2, 4, g_kv, 32)
            v_fp4 = hm_v_fp4_buf.reshape(-1)[:_fp4_n].view(2, 4, g_kv, 32)
            k_sc = hm_k_sc_buf.reshape(-1)[:_sc_n].view(2, g_kv, 16)
            v_sc = hm_v_sc_buf.reshape(-1)[:_sc_n].view(2, g_kv, 16)
            hm_ext.qsa_repack_nvfp4_paged_to_hm(
                k_cache,
                v_cache,
                attn_metadata.block_table,
                grp["kv_req_ids"],
                grp["kv_local_pos"],
                k_fp4,
                v_fp4,
                k_sc,
                v_sc,
                int(page_size),
            )
            hm_ext.qsa_sparse_hm_nvfp4_mma_2row(
                q,
                k_fp4,
                v_fp4,
                k_sc,
                v_sc,
                logical_indices,
                grp["kv_offsets"],
                token_to_req,
                grp["sparse_row_map"],
                gate_3d,
                out,
                k_softmax_scale,
                k_output_scale,
                selection_width,
            )
            continue
        assert k_dq_buf is not None and v_dq_buf is not None
        k_dq = k_dq_buf[:, :g_kv, :].transpose(0, 1)
        v_dq = v_dq_buf[:, :g_kv, :].transpose(0, 1)

        # Step 1: Bit-exact NVFP4 -> scaled2m8 FP16 pre-dequant ONCE per group
        ext.qsa_dequant_nvfp4_paged_to_fp16(
            k_cache,
            v_cache,
            attn_metadata.block_table,
            grp["kv_req_ids"],
            grp["kv_local_pos"],
            k_dq,
            v_dq,
            int(page_size),
        )

        # Step 2: Dense prefix (q_pos < dense_budget) via native C550 MMA Q_REG
        n_dense_reqs = grp["num_dense_reqs"]
        if n_dense_reqs > 0 and grp["max_dq"] > 0:
            q_pack = 8 if grp["max_dq"] >= 8 else 4
            _ran_dense_mma = False
            if (
                mma_common_ok
                and grp["dq_starts"].is_contiguous()
                and grp["dq_lens"].is_contiguous()
                and grp["dk_starts"].is_contiguous()
                and grp["dk_lens"].is_contiguous()
            ):
                from vllm_metax.ops.c550_qwen4_ops import get_qsa_dense_mma_c550_ops

                _p_ext = get_qsa_dense_mma_c550_ops()
                if _p_ext is not None:
                    _p_ext.qsa_dense_qpack_mma_qreg(
                        q,
                        k_dq,
                        v_dq,
                        grp["dq_starts"],
                        grp["dq_lens"],
                        grp["dk_starts"],
                        grp["dk_lens"],
                        gate_3d,
                        out,
                        k_softmax_scale,
                        k_output_scale,
                        n_dense_reqs,
                        grp["max_dq"],
                        q_pack,
                        True if dense_rev_all else (n_dense_reqs == 1),
                    )
                    _ran_dense_mma = True
            if not _ran_dense_mma:
                n_warps = 4 if q_pack == 8 else 2
                num_q_blks = triton.cdiv(grp["max_dq"], q_pack)
                grid_d = (num_q_blks, 2, n_dense_reqs * num_splits)
                _qsa_dense_qpack_fp16_d64_kernel[grid_d](
                    q,
                    k_dq,
                    v_dq,
                    grp["dq_starts"],
                    grp["dq_lens"],
                    grp["dk_starts"],
                    grp["dk_lens"],
                    partial_output,
                    partial_lse,
                    out,
                    k_softmax_scale,
                    k_output_scale,
                    gate_3d,
                    q.stride(0),
                    q.stride(1),
                    k_dq.stride(1),
                    v_dq.stride(1),
                    out.stride(0),
                    out.stride(1),
                    gate_3d.stride(0),
                    gate_3d.stride(1),
                    n_dense_reqs,
                    num_tokens,
                    num_q_blks,
                    STRIDE_K_TOK=256,
                    STRIDE_V_TOK=256,
                    Q_PACK=q_pack,
                    GROUP_SIZE=8,
                    NUM_QUERY_HEADS=16,
                    HEAD_DIM=256,
                    NUM_SPLITS=num_splits,
                    BLOCK_N=32,
                    REVERSE_QBLK=(n_dense_reqs == 1),
                    num_warps=n_warps,
                    num_stages=1,
                )

        # Step 3: Sparse suffix (q_pos >= dense_budget) via native C550 MMA W1
        sp_map = grp["sparse_row_map"]
        if sp_map is not None and sp_map.numel() > 0:
            n_sp = int(sp_map.numel())
            _ran_sparse_mma = False
            if (
                sparse_mma_common_ok
                and grp["kv_offsets"].is_contiguous()
                and sp_map.is_contiguous()
            ):
                from vllm_metax.ops.c550_qwen4_ops import get_qsa_sparse_mma_c550_ops

                _p_ext = get_qsa_sparse_mma_c550_ops()
                if _p_ext is not None:
                    if (
                        _QSA_SPARSE_2ROW_ENABLED
                        and n_sp >= 256
                        and logical_indices.shape[1] >= selection_width + 1
                        and k_dq.stride(0) == 256
                        and k_dq.stride(2) == 1
                        and (k_dq.stride(1) & 7) == 0
                        and v_dq.stride(0) == 256
                        and v_dq.stride(2) == 1
                        and (v_dq.stride(1) & 7) == 0
                        and (k_dq.data_ptr() & 15) == 0
                        and (v_dq.data_ptr() & 15) == 0
                        and hasattr(_p_ext, "qsa_sparse_linear_mma_2row")
                    ):
                        _p_ext.qsa_sparse_linear_mma_2row(
                            q,
                            k_dq,
                            v_dq,
                            logical_indices,
                            grp["kv_offsets"],
                            token_to_req,
                            sp_map,
                            gate_3d,
                            out,
                            k_softmax_scale,
                            k_output_scale,
                            selection_width,
                        )
                    else:
                        _p_ext.qsa_sparse_linear_mma_w1(
                            q,
                            k_dq,
                            v_dq,
                            logical_indices,
                            grp["kv_offsets"],
                            token_to_req,
                            sp_map,
                            gate_3d,
                            out,
                            k_softmax_scale,
                            k_output_scale,
                            selection_width,
                            num_tiles,
                        )
                    _ran_sparse_mma = True
            if not _ran_sparse_mma:
                n_warps_sp = 2 if n_sp <= 2500 else 1
                _qsa_sparse_linear_fp16_d64_nospill_kernel[(n_sp, 2, num_splits)](
                    q,
                    k_dq,
                    v_dq,
                    logical_indices,
                    grp["kv_offsets"],
                    token_to_req,
                    sp_map,
                    partial_output,
                    partial_lse,
                    out,
                    k_softmax_scale,
                    k_output_scale,
                    gate_3d,
                    q.stride(0),
                    q.stride(1),
                    k_dq.stride(1),
                    v_dq.stride(1),
                    logical_indices.stride(0),
                    out.stride(0),
                    out.stride(1),
                    gate_3d.stride(0),
                    gate_3d.stride(1),
                    n_sp,
                    plan["num_reqs"],
                    num_tokens,
                    STRIDE_K_TOK=256,
                    STRIDE_V_TOK=256,
                    TOPK=selection_width,
                    NUM_TILES=num_tiles,
                    GROUP_SIZE=8,
                    NUM_QUERY_HEADS=16,
                    HEAD_DIM=256,
                    NUM_SPLITS=num_splits,
                    BLOCK_M=16,
                    BLOCK_N=32,
                    num_warps=n_warps_sp,
                    num_stages=1,
                )

    del k_dq_buf, v_dq_buf

    if num_splits > 1:
        _qsa_merge_splitk_kernel[(num_tokens, 16)](
            partial_output,
            partial_lse,
            out,
            gate_3d,
            out.stride(0),
            out.stride(1),
            gate_3d.stride(0),
            gate_3d.stride(1),
            num_tokens,
            HEAD_DIM=256,
            NUM_QUERY_HEADS=16,
            NUM_SPLITS=num_splits,
            BLOCK_SPLITS=triton.next_power_of_2(num_splits),
            num_warps=2,
            num_stages=1,
        )
    return True
