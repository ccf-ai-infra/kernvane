# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for Qwen4Exp QSA index selection."""

import os

import torch

import vllm.envs as envs
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up


@triton.jit
def _e4m3_to_fp16_scaled256_i32(bits):
    """Bit-exact E4M3FN (uint8) -> FP16 * 2^-8 using 32-bit VALU ops (Wave64 fast)."""
    c = bits.to(tl.int32)
    u = ((c & 0x80) << 8) | ((c & 0x7F) << 7)
    return u.to(tl.int16).to(tl.float16, bitcast=True)


_TOPK_WORKSPACE_BYTES = 1024 * 1024
_DECODE_BLOCK_N = 64
_DECODE_FP8_BLOCK_N = 128


def _decode_block_n(is_fp8_uint8: bool, page_size: int) -> int:
    if is_fp8_uint8:
        default_bn = str(
            _DECODE_FP8_BLOCK_N if page_size >= _DECODE_FP8_BLOCK_N else _DECODE_BLOCK_N
        )
        return int(
            os.environ.get("VLLM_METAX_QSA_INDEXER_DECODE_FP8_BLOCK_N", default_bn)
        )
    return _DECODE_BLOCK_N


def _assert_q_k_dtypes(q: torch.Tensor, k_cache: torch.Tensor) -> None:
    if k_cache.dtype == torch.uint8:
        assert q.dtype in (torch.float16, torch.bfloat16), (
            f"FP8 uint8 compressed K cache requires FP16/BF16 Q, got {q.dtype}"
        )
    else:
        assert q.dtype == k_cache.dtype, "Q and the compressed K cache must match"


_QSA_IDX_COALESCED_CACHED = (
    os.environ.get("VLLM_METAX_QSA_INDEXER_COALESCED", "1") != "0"
)
_QSA_INDEX_SHARE_CACHED = os.environ.get("VLLM_METAX_QSA_INDEX_SHARE", "0") != "0"
_QSA_HIST_TOPK_CACHED = os.environ.get("VLLM_METAX_QSA_HIST_TOPK", "1") != "0"
_QSA_IDX_FAST_PAGE_CACHED = (
    os.environ.get("VLLM_METAX_QSA_INDEXER_FAST_PAGE", "1") != "0"
)
_QSA_IDX_DECODE_C550_CACHED = (
    os.environ.get("VLLM_METAX_QSA_INDEXER_DECODE_C550", "1") != "0"
)
_QSA_TRITON_TOPK_CACHED = os.environ.get("VLLM_METAX_QSA_TRITON_TOPK", "1") != "0"
_QSA_SKIP_LE_TOPK_CACHED = os.environ.get("VLLM_METAX_QSA_SKIP_LE_TOPK", "1") != "0"
_QSA_DECODE_CLAMP_CACHED = os.environ.get("VLLM_METAX_QSA_DECODE_CLAMP", "1") != "0"
_QSA_SCORE_EARLY_EXIT_CACHED = (
    os.environ.get("VLLM_METAX_QSA_SCORE_EARLY_EXIT", "1") != "0"
)
_QSA_TOPK_TILE_MAX_PRUNE_CACHED = (
    os.environ.get("VLLM_METAX_QSA_TOPK_TILE_MAX_PRUNE", "1") != "0"
)
_QSA_IDX_GLUE_C550_RESOLVED = False
_QSA_FILL_DENSE_C550_FN = None
_QSA_EXPAND_INDICES_C550_FN = None


def _get_qsa_idx_glue_c550_fns():
    global \
        _QSA_IDX_GLUE_C550_RESOLVED, \
        _QSA_FILL_DENSE_C550_FN, \
        _QSA_EXPAND_INDICES_C550_FN
    if not _QSA_IDX_GLUE_C550_RESOLVED:
        _QSA_FILL_DENSE_C550_FN = None
        _QSA_EXPAND_INDICES_C550_FN = None
        if os.environ.get("VLLM_METAX_QSA_EXPAND_STG128", "1") != "0":
            try:
                from vllm_metax.ops.c550_qwen4_ops import get_qsa_prefill_c550_ops

                _qext = get_qsa_prefill_c550_ops()
                if _qext is not None:
                    _QSA_EXPAND_INDICES_C550_FN = getattr(
                        _qext, "qsa_expand_indices_c550", None
                    )
            except Exception:
                _QSA_EXPAND_INDICES_C550_FN = None
        _QSA_IDX_GLUE_C550_RESOLVED = True
    return _QSA_FILL_DENSE_C550_FN, _QSA_EXPAND_INDICES_C550_FN


def use_coalesced_qsa_indexer_prefill() -> bool:
    """Use Stage 0 coalesced-write QSA indexer prefill kernel on MetaX C500."""
    return _QSA_IDX_COALESCED_CACHED


def use_qsa_index_share() -> bool:
    """Use Patch 2A Anchor-Shared Decode Indexer on MetaX C500."""
    return _QSA_INDEX_SHARE_CACHED


def use_qsa_hist_topk() -> bool:
    """Use Phase A Wave64-safe 2-Pass Histogram TopK on MetaX C550/C500."""
    return _QSA_HIST_TOPK_CACHED


_HIST_TOPK_EQ_CAP = 2048
_HIST_TOPK_SCRATCH: dict[torch.device, torch.Tensor] = {}


def _alloc_hist_topk_buffers(
    device: torch.device,
    rows: int,
    num_splits: int,
    eq_cap: int = _HIST_TOPK_EQ_CAP,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Allocate or reuse scratch buffers for 2-Pass Histogram TopK.

    CUDAGraph-safe: allocates graph-local buffers during capture/compile, and
    reuses a single per-device flat int32 workspace outside capture.
    """
    ph_n = rows * num_splits * 256 if num_splits > 1 else 0
    off_n = rows * num_splits if num_splits > 1 else 0
    meta_n = rows * 4 if num_splits > 1 else 0
    eq_n = rows * eq_cap

    def _align64(n: int) -> int:
        return (n + 63) & ~63

    o0 = 0
    o1 = _align64(o0 + ph_n)
    o2 = _align64(o1 + off_n)
    o3 = _align64(o2 + off_n)
    o4 = _align64(o3 + meta_n)
    o5 = _align64(o4 + eq_n)
    total = o5 + eq_n

    capturing = (
        torch.cuda.is_current_stream_capturing() or torch.compiler.is_compiling()
    )
    if capturing:
        buf = torch.empty((total,), dtype=torch.int32, device=device)
    else:
        buf = _HIST_TOPK_SCRATCH.get(device)
        if buf is None or buf.numel() < total:
            buf = torch.empty((total,), dtype=torch.int32, device=device)
            _HIST_TOPK_SCRATCH[device] = buf

    ph = buf[o0 : o0 + ph_n].view(rows, num_splits, 256) if ph_n else buf[:0]
    gt_off = buf[o1 : o1 + off_n].view(rows, num_splits) if off_n else buf[:0]
    eq_off = buf[o2 : o2 + off_n].view(rows, num_splits) if off_n else buf[:0]
    meta = buf[o3 : o3 + meta_n].view(rows, 4) if meta_n else buf[:0]
    eq_keys = buf[o4 : o4 + eq_n].view(torch.uint32).view(rows, eq_cap)
    eq_cols = buf[o5 : o5 + eq_n].view(rows, eq_cap)
    return ph, gt_off, eq_off, meta, eq_keys, eq_cols


def _select_hist_topk_splits(rows: int, columns: int) -> int:
    """Select static split factor for Multi-CTA Decode vs 1-CTA Prefill TopK."""
    if rows > 32 or columns <= 4096:
        return 1
    if rows <= 2:
        return 32
    if rows <= 8:
        return 16
    if rows <= 16:
        return 8
    return 4


@triton.jit
def _qsa_mqa_paged_uniform_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    num_cache_blocks,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DECODE_QUERY_LEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
    FAST_PAGE_LOOKUP: tl.constexpr,
    SKIP_LE_TOPK: tl.constexpr = 0,
    IS_FP8_UINT8: tl.constexpr = False,
) -> None:
    NUM_COLUMNS: tl.constexpr = PAGE_TABLE_WIDTH * PAGE_SIZE
    if NUM_COLUMNS <= 0:
        return
    DECODE_QUERY_LEN_PADDED: tl.constexpr = triton.next_power_of_2(DECODE_QUERY_LEN)
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    # tl.dot requires M, N, K >= 16 on MACA; pad M up to 16 for DQL=1, H=4.
    BLOCK_M: tl.constexpr = max(16, DECODE_QUERY_LEN_PADDED * NUM_HEADS_PADDED)
    M_Q: tl.constexpr = BLOCK_M // NUM_HEADS_PADDED
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    tile_start = tl.program_id(1) * TILES_PER_PROG
    query_offsets = tl.arange(0, DECODE_QUERY_LEN_PADDED)
    valid_query_offsets = query_offsets < DECODE_QUERY_LEN
    rows = request * DECODE_QUERY_LEN + query_offsets
    visible = tl.maximum(
        tl.load(
            visible_blocks_ptr + rows,
            mask=valid_query_offsets,
            other=0,
        ),
        0,
    )
    max_visible = tl.max(visible, axis=0)
    if SKIP_LE_TOPK > 0:
        if max_visible <= SKIP_LE_TOPK:
            return
    if tile_start * BLOCK_N >= max_visible:
        return
    tile_end = tl.minimum(tile_start + TILES_PER_PROG, tl.cdiv(max_visible, BLOCK_N))
    tile_end = tl.minimum(tile_end, tl.cdiv(NUM_COLUMNS, BLOCK_N))
    tile_end = tl.minimum(tile_end, tl.cdiv(stride_logits_row, BLOCK_N))

    SUB_D64: tl.constexpr = IS_FP8_UINT8 and HEAD_DIM == 128
    m = tl.arange(0, BLOCK_M)
    query_offset = m // NUM_HEADS_PADDED
    head = m % NUM_HEADS_PADDED
    valid_query = (query_offset < DECODE_QUERY_LEN) & (head < NUM_HEADS)
    q_row_base = (
        q_ptr
        + (request * DECODE_QUERY_LEN + query_offset).to(tl.int64)[:, None]
        * stride_q_row
        + head.to(tl.int64)[:, None] * stride_q_head
    )
    if SUB_D64:
        d64 = tl.arange(0, 64)
        q0 = tl.load(
            q_row_base + d64[None, :], mask=valid_query[:, None], other=0.0
        ).to(tl.float16)
        q1 = tl.load(
            q_row_base + (64 + d64)[None, :], mask=valid_query[:, None], other=0.0
        ).to(tl.float16)
    else:
        dims = tl.arange(0, BLOCK_D)
        # Coalesced Q load along stride-1 HEAD_DIM.
        query = tl.load(
            q_row_base + dims[None, :],
            mask=valid_query[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
        )
        if IS_FP8_UINT8:
            query = query.to(tl.float16)
    bt_row = page_table_ptr + request.to(tl.int64) * stride_table_req
    column_offsets = tl.arange(0, BLOCK_N)
    if DECODE_QUERY_LEN > 1:
        q_idx = tl.arange(0, M_Q)
        q_valid = q_idx < DECODE_QUERY_LEN
        out_rows = (request * DECODE_QUERY_LEN + q_idx).to(tl.int64)
        vis_2d = tl.maximum(
            tl.load(visible_blocks_ptr + out_rows, mask=q_valid, other=0),
            0,
        )
    for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
        col0 = tile * BLOCK_N
        columns = col0 + column_offsets
        live = (
            (columns < max_visible)
            & (columns < NUM_COLUMNS)
            & (columns < stride_logits_row)
        )
        if FAST_PAGE_LOOKUP:
            page0 = col0 // PAGE_SIZE
            off0 = col0 - page0 * PAGE_SIZE
            p0 = tl.load(
                bt_row + tl.minimum(page0, PAGE_TABLE_WIDTH - 1),
                mask=page0 < PAGE_TABLE_WIDTH,
                other=-1,
            )
            p1 = tl.load(
                bt_row + tl.minimum(page0 + 1, PAGE_TABLE_WIDTH - 1),
                mask=(page0 + 1) < PAGE_TABLE_WIDTH,
                other=-1,
            )
            raw_off = off0 + column_offsets
            in_p0 = raw_off < PAGE_SIZE
            physical_page = tl.where(in_p0, p0, p1)
            page_offset = tl.where(in_p0, raw_off, raw_off - PAGE_SIZE)
        else:
            logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
            page_offset = columns % PAGE_SIZE
            physical_page = tl.load(
                bt_row + logical_page,
                mask=live,
                other=-1,
            )
        valid_page = (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.where(valid_page, physical_page, 0).to(tl.int64)
        k_mask = live & valid_page
        k_row_base = (
            k_cache_ptr
            + safe_page[:, None] * stride_cache_block
            + page_offset[:, None].to(tl.int64) * stride_cache_token
        )
        if SUB_D64:
            k0 = _e4m3_to_fp16_scaled256_i32(
                tl.load(
                    k_row_base + d64[None, :],
                    mask=k_mask[:, None],
                    other=0,
                    eviction_policy="evict_first",
                )
            )
            scores = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
            k1 = _e4m3_to_fp16_scaled256_i32(
                tl.load(
                    k_row_base + (64 + d64)[None, :],
                    mask=k_mask[:, None],
                    other=0,
                    eviction_policy="evict_first",
                )
            )
            scores = tl.dot(q1, tl.trans(k1), acc=scores, out_dtype=tl.float32)
        else:
            k_ptrs = k_row_base + dims[None, :]
            k_load_mask = k_mask[:, None] & (dims[None, :] < HEAD_DIM)
            if IS_FP8_UINT8:
                keys_u8 = tl.load(
                    k_ptrs,
                    mask=k_load_mask,
                    other=0,
                    eviction_policy="evict_first",
                )
                keys = _e4m3_to_fp16_scaled256_i32(keys_u8)
            else:
                keys = tl.load(
                    k_ptrs,
                    mask=k_load_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                )
            scores = tl.dot(query, tl.trans(keys), out_dtype=tl.float32)
        scores = tl.where(valid_query[:, None], tl.maximum(scores, 0.0), 0.0)
        if DECODE_QUERY_LEN == 1:
            if IS_FP8_UINT8:
                score_1d = tl.sum(scores, axis=0) * (256.0 / (HEAD_DIM**0.5))
            else:
                score_1d = tl.sum(scores, axis=0) * (1.0 / (HEAD_DIM**0.5))
            score_1d = tl.where(valid_page, score_1d, -float("inf"))
            tl.store(
                logits_ptr + request.to(tl.int64) * stride_logits_row + columns,
                score_1d,
                mask=live,
            )
        else:
            scores = tl.reshape(scores, (M_Q, NUM_HEADS_PADDED, BLOCK_N))
            if IS_FP8_UINT8:
                score_2d = tl.sum(scores, axis=1) * (256.0 / (HEAD_DIM**0.5))
            else:
                score_2d = tl.sum(scores, axis=1) * (1.0 / (HEAD_DIM**0.5))
            score_2d = tl.where(valid_page[None, :], score_2d, -float("inf"))
            tl.store(
                logits_ptr + out_rows[:, None] * stride_logits_row + columns[None, :],
                score_2d,
                mask=q_valid[:, None]
                & (columns[None, :] < vis_2d[:, None])
                & (columns[None, :] < NUM_COLUMNS)
                & (columns[None, :] < stride_logits_row),
            )


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "query_offset",
        "page_table_width",
        "num_cache_blocks",
        "query_start_loc_ptr",
        "visible_blocks_ptr",
    ]
)
def _qsa_mqa_paged_prefill_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    query_start_loc_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    num_rows,
    query_offset,
    page_table_width,
    num_cache_blocks,
    PAGE_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_TILES: tl.constexpr,
    STAGES: tl.constexpr,
    FAST_PAGE_LOOKUP: tl.constexpr,
    SKIP_LE_TOPK: tl.constexpr = 0,
    IS_FP8_UINT8: tl.constexpr = False,
) -> None:
    num_columns = page_table_width * PAGE_SIZE
    if num_columns <= 0:
        return
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    # tl.dot requires a reduction dimension of at least 16.
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    query_base = tl.load(query_start_loc_ptr)
    query_end = query_offset + num_rows
    request_start = tl.maximum(
        tl.load(query_start_loc_ptr + request) - query_base, query_offset
    )
    request_end = tl.minimum(
        tl.load(query_start_loc_ptr + request + 1) - query_base, query_end
    )
    absolute_row_start = request_start + tl.program_id(1) * TILE_R
    if absolute_row_start >= request_end:
        return

    lanes = tl.arange(0, TILE_R)
    absolute_rows = absolute_row_start + lanes
    rows = absolute_rows - query_offset
    valid_rows = absolute_rows < request_end
    visible = tl.maximum(
        tl.load(
            visible_blocks_ptr + absolute_rows,
            mask=valid_rows,
            other=0,
        ),
        0,
    )
    max_visible = tl.max(visible, axis=0)
    if SKIP_LE_TOPK > 0:
        if max_visible <= SKIP_LE_TOPK:
            return
    k_tile_start = tl.program_id(2) * K_TILES
    if k_tile_start * BLOCK_N >= max_visible:
        return
    k_tile_end = tl.minimum(k_tile_start + K_TILES, tl.cdiv(max_visible, BLOCK_N))
    k_tile_end = tl.minimum(k_tile_end, tl.cdiv(num_columns, BLOCK_N))
    k_tile_end = tl.minimum(k_tile_end, tl.cdiv(stride_logits_row, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    m = tl.arange(0, TILE_R * NUM_HEADS_PADDED)
    q_row_offsets = m // NUM_HEADS_PADDED
    q_rows = absolute_row_start + q_row_offsets
    heads = m % NUM_HEADS_PADDED
    # Coalesced Q load along stride-1 HEAD_DIM.
    query = tl.load(
        q_ptr
        + q_rows.to(tl.int64)[:, None] * stride_q_row
        + heads.to(tl.int64)[:, None] * stride_q_head
        + dims[None, :],
        mask=(heads[:, None] < NUM_HEADS)
        & (absolute_row_start + q_row_offsets[:, None] < request_end)
        & (dims[None, :] < HEAD_DIM),
        other=0.0,
    )
    if IS_FP8_UINT8:
        query = query.to(tl.float16)
    bt_row = page_table_ptr + request.to(tl.int64) * stride_table_req
    column_offsets = tl.arange(0, BLOCK_N)
    rows_i64 = rows.to(tl.int64)
    for tile in tl.range(k_tile_start, k_tile_end, num_stages=STAGES):
        col0 = tile * BLOCK_N
        columns = col0 + column_offsets
        live = (
            (columns < max_visible)
            & (columns < num_columns)
            & (columns < stride_logits_row)
        )
        if FAST_PAGE_LOOKUP:
            # When BLOCK_N <= PAGE_SIZE each tile spans at most 2 pages.
            page0 = col0 // PAGE_SIZE
            off0 = col0 - page0 * PAGE_SIZE
            p0 = tl.load(
                bt_row + tl.minimum(page0, page_table_width - 1),
                mask=page0 < page_table_width,
                other=-1,
            )
            p1 = tl.load(
                bt_row + tl.minimum(page0 + 1, page_table_width - 1),
                mask=(page0 + 1) < page_table_width,
                other=-1,
            )
            raw_off = off0 + column_offsets
            in_p0 = raw_off < PAGE_SIZE
            physical_page = tl.where(in_p0, p0, p1)
            page_offset = tl.where(in_p0, raw_off, raw_off - PAGE_SIZE)
        else:
            logical_page = tl.minimum(columns // PAGE_SIZE, page_table_width - 1)
            page_offset = columns % PAGE_SIZE
            physical_page = tl.load(
                bt_row + logical_page,
                mask=live,
                other=-1,
            )
        valid_page = (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.where(valid_page, physical_page, 0).to(tl.int64)
        k_mask = live & valid_page
        k_ptrs = (
            k_cache_ptr
            + safe_page[:, None] * stride_cache_block
            + page_offset[:, None].to(tl.int64) * stride_cache_token
            + dims[None, :]
        )
        k_load_mask = k_mask[:, None] & (dims[None, :] < HEAD_DIM)
        if IS_FP8_UINT8:
            keys_u8 = tl.load(
                k_ptrs,
                mask=k_load_mask,
                other=0,
                eviction_policy="evict_first",
            )
            keys = _e4m3_to_fp16_scaled256_i32(keys_u8)
        else:
            keys = tl.load(
                k_ptrs,
                mask=k_load_mask,
                other=0.0,
                eviction_policy="evict_first",
            )
        scores = tl.dot(query, tl.trans(keys), out_dtype=tl.float32)
        scores = tl.reshape(scores, (TILE_R, NUM_HEADS_PADDED, BLOCK_N))
        score = tl.sum(tl.maximum(scores, 0.0), axis=1)
        if IS_FP8_UINT8:
            score = score * (256.0 / (HEAD_DIM**0.5))
        else:
            score = score * (1.0 / (HEAD_DIM**0.5))
        score = tl.where(valid_page[None, :], score, -float("inf"))
        store_mask = (
            valid_rows[:, None]
            & (columns[None, :] < visible[:, None])
            & (columns[None, :] < num_columns)
            & (columns[None, :] < stride_logits_row)
        )
        # Coalesced store along stride-1 columns[None, :].
        tl.store(
            logits_ptr + rows_i64[:, None] * stride_logits_row + columns[None, :],
            score,
            mask=store_mask,
        )


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "query_offset",
        "num_columns",
        "num_tmax_cols",
        "query_start_loc_ptr",
        "visible_blocks_ptr",
    ]
)
def _qsa_mqa_contig_fp16_prefill_kernel(
    q_ptr,
    k_fp16_ptr,
    valid_col_ptr,
    first_invalid_col_ptr,
    query_start_loc_ptr,
    visible_blocks_ptr,
    logits_ptr,
    tile_max_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_req,
    stride_k_col,
    stride_v_req,
    stride_logits_row,
    stride_tmax_row,
    num_rows,
    query_offset,
    num_columns,
    num_tmax_cols,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_TILES: tl.constexpr,
    STAGES: tl.constexpr,
    SKIP_LE_TOPK: tl.constexpr = 0,
    IS_FP8_SCALED: tl.constexpr = True,
    WRITE_TILE_MAX: tl.constexpr = False,
    SPLIT_FAST: tl.constexpr = False,
) -> None:
    if num_columns <= 0:
        return
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    query_base = tl.load(query_start_loc_ptr)
    query_end = query_offset + num_rows
    request_start = tl.maximum(
        tl.load(query_start_loc_ptr + request) - query_base, query_offset
    )
    request_end = tl.minimum(
        tl.load(query_start_loc_ptr + request + 1) - query_base, query_end
    )
    absolute_row_start = request_start + tl.program_id(1) * TILE_R
    if absolute_row_start >= request_end:
        return

    lanes = tl.arange(0, TILE_R)
    absolute_rows = absolute_row_start + lanes
    rows = absolute_rows - query_offset
    valid_rows = absolute_rows < request_end
    visible = tl.maximum(
        tl.load(
            visible_blocks_ptr + absolute_rows,
            mask=valid_rows,
            other=0,
        ),
        0,
    )
    max_visible = tl.max(visible, axis=0)
    if SKIP_LE_TOPK > 0:
        if max_visible <= SKIP_LE_TOPK:
            return
    k_tile_start = tl.program_id(2) * K_TILES
    if k_tile_start * BLOCK_N >= max_visible:
        return
    k_tile_end = tl.minimum(k_tile_start + K_TILES, tl.cdiv(max_visible, BLOCK_N))
    k_tile_end = tl.minimum(k_tile_end, tl.cdiv(num_columns, BLOCK_N))
    k_tile_end = tl.minimum(k_tile_end, tl.cdiv(stride_logits_row, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    m = tl.arange(0, TILE_R * NUM_HEADS_PADDED)
    q_row_offsets = m // NUM_HEADS_PADDED
    q_rows = absolute_row_start + q_row_offsets
    heads = m % NUM_HEADS_PADDED
    query = tl.load(
        q_ptr
        + q_rows.to(tl.int64)[:, None] * stride_q_row
        + heads.to(tl.int64)[:, None] * stride_q_head
        + dims[None, :],
        mask=(heads[:, None] < NUM_HEADS)
        & (absolute_row_start + q_row_offsets[:, None] < request_end)
        & (dims[None, :] < HEAD_DIM),
        other=0.0,
    )
    query = query.to(tl.float16)

    k_req_base = k_fp16_ptr + request.to(tl.int64) * stride_k_req
    v_req_base = valid_col_ptr + request.to(tl.int64) * stride_v_req
    column_offsets = tl.arange(0, BLOCK_N)
    rows_i64 = rows.to(tl.int64)
    if SPLIT_FAST and (not WRITE_TILE_MAX) and (HEAD_DIM == BLOCK_D):
        # Strictly lossless fast interior loop: all rows valid, all cols < min_visible
        # and < first_invalid_col (zero page holes), eliminating per-tile valid_c loads
        # and load/store predicates across 99.9% of tiles (~105 TFLOP/s on C550).
        min_visible = tl.min(tl.where(valid_rows, visible, max_visible), axis=0)
        first_inv = tl.load(first_invalid_col_ptr + request)
        safe_cols = tl.minimum(min_visible, first_inv)
        safe_cols = tl.minimum(safe_cols, num_columns)
        safe_cols = tl.minimum(safe_cols, stride_logits_row)
        full_tile_end = tl.minimum(k_tile_end, safe_cols // BLOCK_N)
        all_rows_valid = (absolute_row_start + TILE_R) <= request_end
        if all_rows_valid:
            for tile in tl.range(k_tile_start, full_tile_end, num_stages=STAGES):
                col0 = tile * BLOCK_N
                columns = col0 + column_offsets
                keys = tl.load(
                    k_req_base
                    + columns.to(tl.int64)[:, None] * stride_k_col
                    + dims[None, :],
                )
                scores = tl.dot(query, tl.trans(keys), out_dtype=tl.float32)
                scores = tl.reshape(scores, (TILE_R, NUM_HEADS_PADDED, BLOCK_N))
                score = tl.sum(tl.maximum(scores, 0.0), axis=1)
                if IS_FP8_SCALED:
                    score = score * (256.0 / (HEAD_DIM**0.5))
                else:
                    score = score * (1.0 / (HEAD_DIM**0.5))
                tl.store(
                    logits_ptr
                    + rows_i64[:, None] * stride_logits_row
                    + columns[None, :],
                    score,
                )
            tail_tile_start = tl.maximum(k_tile_start, full_tile_end)
        else:
            tail_tile_start = k_tile_start
        for tile in tl.range(tail_tile_start, k_tile_end, num_stages=1):
            col0 = tile * BLOCK_N
            columns = col0 + column_offsets
            live = (
                (columns < max_visible)
                & (columns < num_columns)
                & (columns < stride_logits_row)
            )
            keys = tl.load(
                k_req_base
                + columns.to(tl.int64)[:, None] * stride_k_col
                + dims[None, :],
                mask=live[:, None] & (dims[None, :] < HEAD_DIM),
                other=0.0,
            )
            scores = tl.dot(query, tl.trans(keys), out_dtype=tl.float32)
            scores = tl.reshape(scores, (TILE_R, NUM_HEADS_PADDED, BLOCK_N))
            score = tl.sum(tl.maximum(scores, 0.0), axis=1)
            if IS_FP8_SCALED:
                score = score * (256.0 / (HEAD_DIM**0.5))
            else:
                score = score * (1.0 / (HEAD_DIM**0.5))
            valid_c = tl.load(v_req_base + columns, mask=live, other=0) != 0
            score = tl.where(valid_c[None, :], score, -float("inf"))
            store_mask = (
                valid_rows[:, None]
                & (columns[None, :] < visible[:, None])
                & (columns[None, :] < num_columns)
                & (columns[None, :] < stride_logits_row)
            )
            tl.store(
                logits_ptr + rows_i64[:, None] * stride_logits_row + columns[None, :],
                score,
                mask=store_mask,
            )
    else:
        for tile in tl.range(k_tile_start, k_tile_end, num_stages=STAGES):
            col0 = tile * BLOCK_N
            columns = col0 + column_offsets
            live = (
                (columns < max_visible)
                & (columns < num_columns)
                & (columns < stride_logits_row)
            )
            keys = tl.load(
                k_req_base
                + columns.to(tl.int64)[:, None] * stride_k_col
                + dims[None, :],
                mask=live[:, None] & (dims[None, :] < HEAD_DIM),
                other=0.0,
                eviction_policy="evict_first",
            )
            scores = tl.dot(query, tl.trans(keys), out_dtype=tl.float32)
            scores = tl.reshape(scores, (TILE_R, NUM_HEADS_PADDED, BLOCK_N))
            score = tl.sum(tl.maximum(scores, 0.0), axis=1)
            if IS_FP8_SCALED:
                score = score * (256.0 / (HEAD_DIM**0.5))
            else:
                score = score * (1.0 / (HEAD_DIM**0.5))
            valid_c = tl.load(v_req_base + columns, mask=live, other=0) != 0
            score = tl.where(valid_c[None, :], score, -float("inf"))
            store_mask = (
                valid_rows[:, None]
                & (columns[None, :] < visible[:, None])
                & (columns[None, :] < num_columns)
                & (columns[None, :] < stride_logits_row)
            )
            tl.store(
                logits_ptr + rows_i64[:, None] * stride_logits_row + columns[None, :],
                score,
                mask=store_mask,
            )
            if WRITE_TILE_MAX:
                SUB_TILES: tl.constexpr = BLOCK_N // 16
                score_clean = tl.where(
                    store_mask & (score == score), score, -float("inf")
                )
                tmax = tl.max(tl.reshape(score_clean, (TILE_R, SUB_TILES, 16)), axis=2)
                t_cols = tile * SUB_TILES + tl.arange(0, SUB_TILES)
                t_mask = (
                    valid_rows[:, None]
                    & (t_cols[None, :] < tl.cdiv(visible[:, None], 16))
                    & (t_cols[None, :] < num_tmax_cols)
                )
                tl.store(
                    tile_max_ptr
                    + rows_i64[:, None] * stride_tmax_row
                    + t_cols[None, :],
                    tmax,
                    mask=t_mask,
                )


@triton.jit
def _expand_qsa_indices_kernel(
    block_indices_ptr,
    query_positions_ptr,
    visible_blocks_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_output_row,
    stride_output_column,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    query_position = tl.load(query_positions_ptr + row)
    visible_blocks = tl.load(visible_blocks_ptr + row)
    row_active = query_position >= 0
    complete_blocks = tl.where(
        row_active, tl.maximum(0, tl.minimum(visible_blocks, BLOCK_TOPK)), 0
    )
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = tl.where(
        row_active, tl.maximum(0, (query_position + 1) - tail_start), 0
    )

    is_expanded = columns < expanded_count
    block_rank = columns // COMPRESS_RATIO
    offset = columns % COMPRESS_RATIO
    safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
    block = tl.load(
        block_indices_ptr + row * stride_blocks_row + safe_rank * stride_blocks_column,
        mask=is_expanded,
        other=-1,
    )
    expanded = block * COMPRESS_RATIO + offset
    tail_offset = columns - expanded_count
    is_tail = (
        (columns >= expanded_count)
        & (tail_offset < tail_count)
        & (tail_offset < COMPRESS_RATIO - 1)
    )
    token = tl.where(is_expanded, expanded, tail_start + tail_offset)
    valid = (columns < OUTPUT_WIDTH) & (is_expanded | is_tail) & (token >= 0)
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        tl.where(valid, token, -1),
        mask=columns < OUTPUT_WIDTH,
    )
    # TRAILING COUNT COLUMN: the packed buffer is OUTPUT_WIDTH+1 wide; the
    # last column holds this row's valid-entry count (expanded blocks plus
    # causal tail). It is NOT a token index — the sparse attention kernel
    # reads it as the row's tile-loop bound.
    if tl.program_id(1) == 0:
        tl.store(
            output_ptr + row * stride_output_row + OUTPUT_WIDTH * stride_output_column,
            tl.where(row_active, expanded_count + tail_count, 0),
        )


@triton.jit
def _expand_qsa_anchor_shared_indices_kernel(
    anchor_block_indices_ptr,
    query_positions_ptr,
    visible_blocks_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_output_row,
    stride_output_column,
    DECODE_QUERY_LEN: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
) -> None:
    """Expand anchor request top-k blocks + per-token exact causal local tail."""
    row = tl.program_id(0)
    req = row // DECODE_QUERY_LEN
    anchor_row = req * DECODE_QUERY_LEN
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)

    pos0 = tl.load(query_positions_ptr + anchor_row)
    pos_dq = tl.load(query_positions_ptr + row)
    vis0 = tl.load(visible_blocks_ptr + anchor_row)
    row_active = (pos0 >= 0) & (pos_dq >= pos0)

    complete_blocks = tl.where(
        row_active, tl.maximum(0, tl.minimum(vis0, BLOCK_TOPK)), 0
    )
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start_0 = ((pos0 + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    raw_tail_count = tl.where(row_active, tl.maximum(0, (pos_dq + 1) - tail_start_0), 0)
    max_tail_slots = tl.maximum(0, OUTPUT_WIDTH - expanded_count)
    tail_count = tl.minimum(raw_tail_count, max_tail_slots)

    is_expanded = columns < expanded_count
    block_rank = columns // COMPRESS_RATIO
    offset = columns % COMPRESS_RATIO
    safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
    block = tl.load(
        anchor_block_indices_ptr
        + req * stride_blocks_row
        + safe_rank * stride_blocks_column,
        mask=is_expanded,
        other=-1,
    )
    expanded = block * COMPRESS_RATIO + offset
    tail_offset = columns - expanded_count
    is_tail = (columns >= expanded_count) & (tail_offset < tail_count)
    token = tl.where(is_expanded, expanded, tail_start_0 + tail_offset)
    valid = (columns < OUTPUT_WIDTH) & (is_expanded | is_tail) & (token >= 0)
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        tl.where(valid, token, -1),
        mask=columns < OUTPUT_WIDTH,
    )
    if tl.program_id(1) == 0:
        tl.store(
            output_ptr + row * stride_output_row + OUTPUT_WIDTH * stride_output_column,
            tl.where(row_active, expanded_count + tail_count, 0),
        )


@triton.jit
def _qsa_key32(score):
    """Order-preserving fp32 -> signed int32 key (ascending float order)."""
    b = score.to(tl.int32, bitcast=True)
    return tl.where(b >= 0, b, b ^ 2147483647)


@triton.jit
def _qsa_persistent_topk_skip_le_kernel(
    logits_ptr,
    visible_ptr,
    out_ptr,
    stride_logits_row,
    stride_out_row,
    stride_out_col,
    num_columns,
    SELECTED: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_P2: tl.constexpr,
    BLOCK_W: tl.constexpr,
    SKIP_LE_TOPK: tl.constexpr = 0,
) -> None:
    """Wave64-safe persistent top-k with instant short-context (<= 512) bypass.

    When SKIP_LE_TOPK > 0 and visible <= SKIP_LE_TOPK (<= 2048 tokens), every
    visible block [0 .. visible - 1] is selected directly without touching
    logits_ptr (matching the matching early exit in _qsa_mqa_paged_uniform_kernel).
    CUDAGraph-safe: per-request GPU check with static grid (rows,).
    """
    row = tl.program_id(0)
    visible = tl.maximum(
        tl.minimum(tl.load(visible_ptr + row).to(tl.int32), num_columns),
        0,
    )
    k = tl.minimum(SELECTED, visible)
    if SKIP_LE_TOPK > 0:
        if visible <= SKIP_LE_TOPK:
            short_cols = tl.arange(0, WIDTH_P2)
            tl.store(
                out_ptr + row * stride_out_row + short_cols * stride_out_col,
                tl.where(short_cols < k, short_cols, -1),
                mask=short_cols < WIDTH,
            )
            return

    row_logits_ptr = logits_ptr + row.to(tl.int64) * stride_logits_row
    if visible <= BLOCK_W:
        cols = tl.arange(0, BLOCK_W)
        live = cols < visible
        score = tl.load(
            row_logits_ptr + cols,
            mask=live,
            other=-float("inf"),
        )
        key = _qsa_key32(score)
        lo = -2147483647 - 1
        hi = 2147483647
        for _ in range(32):
            mid = (lo & hi) + ((lo ^ hi) >> 1) + ((lo ^ hi) & 1)
            cnt = tl.sum((live & (key >= mid)).to(tl.int32))
            take = cnt >= k
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid - 1)
        gt = live & (key > lo)
        eq = live & (key == lo)
        n_gt = tl.sum(gt.to(tl.int32))
        eq_rank = tl.cumsum(eq.to(tl.int32), axis=0) - 1
        keep = gt | (eq & (eq_rank < k - n_gt))
        pos = tl.cumsum(keep.to(tl.int32), axis=0) - 1
        selected = tl.where(score > -float("inf"), cols, -1)
        tl.store(
            out_ptr + row * stride_out_row + pos * stride_out_col,
            selected,
            mask=keep,
        )
        base = tl.sum(keep.to(tl.int32))
    else:
        lo = -2147483647 - 1
        hi = 2147483647
        for _ in range(32):
            mid = (lo & hi) + ((lo ^ hi) >> 1) + ((lo ^ hi) & 1)
            cnt = 0
            for tile in range(0, visible, BLOCK_W):
                cols = tile + tl.arange(0, BLOCK_W)
                live = cols < visible
                score = tl.load(
                    row_logits_ptr + cols,
                    mask=live,
                    other=-float("inf"),
                )
                key = _qsa_key32(score)
                cnt += tl.sum((live & (key >= mid)).to(tl.int32))
            take = cnt >= k
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid - 1)

        n_gt = 0
        for tile in range(0, visible, BLOCK_W):
            cols = tile + tl.arange(0, BLOCK_W)
            live = cols < visible
            score = tl.load(
                row_logits_ptr + cols,
                mask=live,
                other=-float("inf"),
            )
            key = _qsa_key32(score)
            n_gt += tl.sum((live & (key > lo)).to(tl.int32))
        admit = k - n_gt

        base = 0
        eq_base = 0
        for tile in range(0, visible, BLOCK_W):
            cols = tile + tl.arange(0, BLOCK_W)
            live = cols < visible
            score = tl.load(
                row_logits_ptr + cols,
                mask=live,
                other=-float("inf"),
            )
            key = _qsa_key32(score)
            gt = live & (key > lo)
            eq = live & (key == lo)
            eq_rank = eq_base + tl.cumsum(eq.to(tl.int32), axis=0) - 1
            keep = gt | (eq & (eq_rank < admit))
            pos = base + tl.cumsum(keep.to(tl.int32), axis=0) - 1
            selected = tl.where(score > -float("inf"), cols, -1)
            tl.store(
                out_ptr + row * stride_out_row + pos * stride_out_col,
                selected,
                mask=keep,
            )
            base += tl.sum(keep.to(tl.int32))
            eq_base += tl.sum(eq.to(tl.int32))

    tail = tl.arange(0, WIDTH_P2)
    neg = tl.full((WIDTH_P2,), -1, tl.int32)
    tl.store(
        out_ptr + row * stride_out_row + tail * stride_out_col,
        neg,
        mask=(tail >= base) & (tail < WIDTH),
    )


@triton.jit
def _fp32_to_ordered_u32(score):
    """Order-preserving fp32 -> uint32 key (ascending float order).

    NaNs map to -inf (0x007FFFFF); -0.0 normalizes to +0.0 so -0.0 and +0.0
    tie in deterministic column order.
    """
    clean = tl.where(score == score, score, -float("inf"))
    clean = tl.where(clean == 0.0, 0.0, clean)
    b = clean.to(tl.uint32, bitcast=True)
    sign_bit = tl.full((), 0x80000000, tl.uint32)
    return tl.where((b & sign_bit) != 0, ~b, b ^ sign_bit)


@triton.jit
def _fp32_to_fp16_bin8(score):
    """Monotonic fp32 -> 8-bit bin index [0..255] via IEEE fp16 top byte.

    IEEE 754 RNE conversion is strictly non-decreasing on [-inf, +inf], giving
    4x finer bucket resolution than fp32 byte 3 at 256-bin SMEM histogram speed.
    """
    clean = tl.where(score == score, score, -float("inf"))
    clean = tl.where(clean == 0.0, 0.0, clean)
    h = clean.to(tl.float16).to(tl.uint16, bitcast=True)
    sign_bit = tl.full((), 0x8000, tl.uint16)
    oh = tl.where((h & sign_bit) != 0, ~h, h ^ sign_bit)
    return (oh >> 8).to(tl.int32)


@triton.jit
def _hist_find_thr(hist, k, NUM_BINS: tl.constexpr):
    """Locate largest bin thr_bin with count(bin >= thr_bin) >= k."""
    bins = tl.arange(0, NUM_BINS)
    total = tl.sum(hist, axis=0)
    prefix_lt = tl.cumsum(hist, axis=0) - hist
    suffix_ge = total - prefix_lt
    thr_bin = tl.max(tl.where(suffix_ge >= k, bins, 0), axis=0)
    n_eq = tl.sum(tl.where(bins == thr_bin, hist, 0), axis=0)
    n_gt = tl.sum(tl.where(bins > thr_bin, hist, 0), axis=0)
    return thr_bin, n_gt, n_eq


@triton.jit
def _refine_eq_register_and_emit(
    eq_keys_ptr,
    eq_cols_ptr,
    out_row_ptr,
    stride_out_col,
    n_eq,
    base_out,
    rem,
    EQ_CAP: tl.constexpr,
):
    """Exact 32-bit unsigned selection over n_eq <= EQ_CAP candidates in registers."""
    idx = tl.arange(0, EQ_CAP)
    live = idx < n_eq
    keys = tl.load(eq_keys_ptr + idx, mask=live, other=tl.full((), 0, tl.uint32))
    cols = tl.load(eq_cols_ptr + idx, mask=live, other=-1)
    lo = tl.full((), 0, tl.uint32)
    hi = tl.full((), 0xFFFFFFFF, tl.uint32)
    for _ in range(32):
        diff = hi - lo
        mid = lo + (diff >> 1) + (diff & 1)
        cnt = tl.sum((live & (keys >= mid)).to(tl.int32), axis=0)
        take = cnt >= rem
        lo = tl.where(take, mid, lo)
        hi = tl.where(take, hi, mid - 1)
    gt = live & (keys > lo)
    eq = live & (keys == lo)
    n_gt = tl.sum(gt.to(tl.int32), axis=0)
    eq_rank = tl.cumsum(eq.to(tl.int32), axis=0) - 1
    keep = gt | (eq & (eq_rank < rem - n_gt))
    pos = base_out + tl.cumsum(keep.to(tl.int32), axis=0) - 1
    neg_inf_key = tl.full((), 0x007FFFFF, tl.uint32)
    sel = tl.where(keys > neg_inf_key, cols, -1)
    tl.store(out_row_ptr + pos * stride_out_col, sel, mask=keep)


@triton.jit
def _exact_fp32_radix_fallback(
    row_logits,
    out_row,
    stride_out_col,
    visible,
    k,
    BLOCK_W: tl.constexpr,
):
    """Exact 32-bit 4-byte radix fallback for adversarial rows (>EQ_CAP in 1 fp16 bin)."""
    neg_inf_key = tl.full((), 0x007FFFFF, tl.uint32)
    base_out = tl.full((), 0, tl.int32)
    rem = k

    hist = tl.zeros((256,), dtype=tl.int32)
    min_k = tl.full((), 0xFFFFFFFF, tl.uint32)
    max_k = tl.full((), 0, tl.uint32)
    for tile in range(0, visible, BLOCK_W):
        cols = tile + tl.arange(0, BLOCK_W)
        live = cols < visible
        key = _fp32_to_ordered_u32(
            tl.load(row_logits + cols, mask=live, other=-float("inf"))
        )
        hist += tl.histogram((key >> 24).to(tl.int32), 256, mask=live)
        min_k = tl.minimum(
            min_k,
            tl.min(tl.where(live, key, tl.full((), 0xFFFFFFFF, tl.uint32)), axis=0),
        )
        max_k = tl.maximum(
            max_k,
            tl.max(tl.where(live, key, tl.full((), 0, tl.uint32)), axis=0),
        )

    if min_k == max_k:
        sel_val = tl.where(
            min_k > neg_inf_key, tl.full((), 1, tl.int32), tl.full((), 0, tl.int32)
        )
        for tile in range(0, k, BLOCK_W):
            cols = tile + tl.arange(0, BLOCK_W)
            m = cols < k
            tl.store(
                out_row + cols * stride_out_col,
                tl.where(sel_val != 0, cols, -1),
                mask=m,
            )
        return

    b3, n_gt3, _ = _hist_find_thr(hist, rem, 256)
    rem = rem - n_gt3
    b3_u = b3.to(tl.uint32)

    hist2 = tl.zeros((256,), dtype=tl.int32)
    for tile in range(0, visible, BLOCK_W):
        cols = tile + tl.arange(0, BLOCK_W)
        live = cols < visible
        key = _fp32_to_ordered_u32(
            tl.load(row_logits + cols, mask=live, other=-float("inf"))
        )
        hi8 = key >> 24
        is_gt = live & (hi8 > b3_u)
        is_eq = live & (hi8 == b3_u)
        pos = base_out + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
        tl.store(
            out_row + pos * stride_out_col,
            tl.where(key > neg_inf_key, cols, -1),
            mask=is_gt,
        )
        base_out += tl.sum(is_gt.to(tl.int32), axis=0)
        hist2 += tl.histogram(((key >> 16) & 0xFF).to(tl.int32), 256, mask=is_eq)
    b2, n_gt2, _ = _hist_find_thr(hist2, rem, 256)
    rem = rem - n_gt2
    prefix16 = (b3_u << 8) | b2.to(tl.uint32)

    hist1 = tl.zeros((256,), dtype=tl.int32)
    for tile in range(0, visible, BLOCK_W):
        cols = tile + tl.arange(0, BLOCK_W)
        live = cols < visible
        key = _fp32_to_ordered_u32(
            tl.load(row_logits + cols, mask=live, other=-float("inf"))
        )
        in_b3 = live & ((key >> 24) == b3_u)
        hi16 = key >> 16
        is_gt = in_b3 & (hi16 > prefix16)
        is_eq = in_b3 & (hi16 == prefix16)
        pos = base_out + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
        tl.store(
            out_row + pos * stride_out_col,
            tl.where(key > neg_inf_key, cols, -1),
            mask=is_gt,
        )
        base_out += tl.sum(is_gt.to(tl.int32), axis=0)
        hist1 += tl.histogram(((key >> 8) & 0xFF).to(tl.int32), 256, mask=is_eq)
    b1, n_gt1, _ = _hist_find_thr(hist1, rem, 256)
    rem = rem - n_gt1
    prefix24 = (prefix16 << 8) | b1.to(tl.uint32)

    hist0 = tl.zeros((256,), dtype=tl.int32)
    for tile in range(0, visible, BLOCK_W):
        cols = tile + tl.arange(0, BLOCK_W)
        live = cols < visible
        key = _fp32_to_ordered_u32(
            tl.load(row_logits + cols, mask=live, other=-float("inf"))
        )
        in_p16 = live & ((key >> 16) == prefix16)
        hi24 = key >> 8
        is_gt = in_p16 & (hi24 > prefix24)
        is_eq = in_p16 & (hi24 == prefix24)
        pos = base_out + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
        tl.store(
            out_row + pos * stride_out_col,
            tl.where(key > neg_inf_key, cols, -1),
            mask=is_gt,
        )
        base_out += tl.sum(is_gt.to(tl.int32), axis=0)
        hist0 += tl.histogram((key & 0xFF).to(tl.int32), 256, mask=is_eq)
    b0, n_gt0, _ = _hist_find_thr(hist0, rem, 256)
    rem = rem - n_gt0
    thr_key = (prefix24 << 8) | b0.to(tl.uint32)

    eq_taken = tl.full((), 0, tl.int32)
    for tile in range(0, visible, BLOCK_W):
        cols = tile + tl.arange(0, BLOCK_W)
        live = cols < visible
        key = _fp32_to_ordered_u32(
            tl.load(row_logits + cols, mask=live, other=-float("inf"))
        )
        in_p24 = live & ((key >> 8) == prefix24)
        is_gt = in_p24 & (key > thr_key)
        is_eq = in_p24 & (key == thr_key)
        eq_rank = eq_taken + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
        keep = is_gt | (is_eq & (eq_rank < rem))
        pos = base_out + tl.cumsum(keep.to(tl.int32), axis=0) - 1
        tl.store(
            out_row + pos * stride_out_col,
            tl.where(key > neg_inf_key, cols, -1),
            mask=keep,
        )
        base_out += tl.sum(keep.to(tl.int32), axis=0)
        eq_taken += tl.sum(is_eq.to(tl.int32), axis=0)


@triton.jit
def _qsa_hist_topk_prefill_kernel(
    logits_ptr,
    visible_ptr,
    out_ptr,
    eq_keys_ptr,
    eq_cols_ptr,
    stride_logits_row,
    stride_out_row,
    stride_out_col,
    num_columns,
    SELECTED: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_P2: tl.constexpr,
    BLOCK_W: tl.constexpr,
    EQ_CAP: tl.constexpr,
    SKIP_LE_TOPK: tl.constexpr = 0,
) -> None:
    """1-CTA-per-row Wave64-safe 2-Pass Histogram TopK (Prefill / large batch)."""
    row = tl.program_id(0)
    visible = tl.maximum(
        tl.minimum(tl.load(visible_ptr + row).to(tl.int32), num_columns),
        0,
    )
    k = tl.minimum(SELECTED, visible)
    out_row = out_ptr + row.to(tl.int64) * stride_out_row

    if SKIP_LE_TOPK > 0:
        if visible <= SKIP_LE_TOPK:
            short_cols = tl.arange(0, WIDTH_P2)
            tl.store(
                out_row + short_cols * stride_out_col,
                tl.where(short_cols < k, short_cols, -1),
                mask=short_cols < WIDTH,
            )
            return

    if k == 0:
        tail0 = tl.arange(0, WIDTH_P2)
        tl.store(
            out_row + tail0 * stride_out_col,
            tl.full((WIDTH_P2,), -1, tl.int32),
            mask=tail0 < WIDTH,
        )
        return

    row_logits = logits_ptr + row.to(tl.int64) * stride_logits_row
    neg_inf_key = tl.full((), 0x007FFFFF, tl.uint32)

    if visible <= BLOCK_W:
        c0 = tl.arange(0, BLOCK_W)
        l0 = c0 < visible
        k0 = _fp32_to_ordered_u32(
            tl.load(row_logits + c0, mask=l0, other=-float("inf"))
        )
        lo = tl.full((), 0, tl.uint32)
        hi = tl.full((), 0xFFFFFFFF, tl.uint32)
        for _ in range(32):
            diff = hi - lo
            mid = lo + (diff >> 1) + (diff & 1)
            cnt = tl.sum((l0 & (k0 >= mid)).to(tl.int32), axis=0)
            take = cnt >= k
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid - 1)
        gt = l0 & (k0 > lo)
        eq = l0 & (k0 == lo)
        n_gt = tl.sum(gt.to(tl.int32), axis=0)
        eq_rank = tl.cumsum(eq.to(tl.int32), axis=0) - 1
        keep = gt | (eq & (eq_rank < k - n_gt))
        pos = tl.cumsum(keep.to(tl.int32), axis=0) - 1
        tl.store(
            out_row + pos * stride_out_col,
            tl.where(k0 > neg_inf_key, c0, -1),
            mask=keep,
        )
        tail1 = tl.arange(0, WIDTH_P2)
        tl.store(
            out_row + tail1 * stride_out_col,
            tl.full((WIDTH_P2,), -1, tl.int32),
            mask=(tail1 >= k) & (tail1 < WIDTH),
        )
        return

    hist = tl.zeros((256,), dtype=tl.int32)
    for tile in range(0, visible, BLOCK_W):
        cols = tile + tl.arange(0, BLOCK_W)
        live = cols < visible
        bidx = _fp32_to_fp16_bin8(
            tl.load(row_logits + cols, mask=live, other=-float("inf"))
        )
        hist += tl.histogram(bidx, 256, mask=live)

    thr_bin, n_gt, n_eq = _hist_find_thr(hist, k, 256)
    rem = k - n_gt

    if n_eq <= EQ_CAP:
        row_eq_keys = eq_keys_ptr + row.to(tl.int64) * EQ_CAP
        row_eq_cols = eq_cols_ptr + row.to(tl.int64) * EQ_CAP
        base_out = tl.full((), 0, tl.int32)
        eq_off = tl.full((), 0, tl.int32)
        for tile in range(0, visible, BLOCK_W):
            cols = tile + tl.arange(0, BLOCK_W)
            live = cols < visible
            score = tl.load(row_logits + cols, mask=live, other=-float("inf"))
            bidx = _fp32_to_fp16_bin8(score)
            key = _fp32_to_ordered_u32(score)
            is_gt = live & (bidx > thr_bin)
            is_eq = live & (bidx == thr_bin)
            if n_eq == rem:
                keep = is_gt | is_eq
                pos = base_out + tl.cumsum(keep.to(tl.int32), axis=0) - 1
                tl.store(
                    out_row + pos * stride_out_col,
                    tl.where(key > neg_inf_key, cols, -1),
                    mask=keep,
                )
                base_out += tl.sum(keep.to(tl.int32), axis=0)
            else:
                pos = base_out + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
                tl.store(
                    out_row + pos * stride_out_col,
                    tl.where(key > neg_inf_key, cols, -1),
                    mask=is_gt,
                )
                base_out += tl.sum(is_gt.to(tl.int32), axis=0)
                epos = eq_off + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
                tl.store(row_eq_keys + epos, key, mask=is_eq & (epos < EQ_CAP))
                tl.store(row_eq_cols + epos, cols, mask=is_eq & (epos < EQ_CAP))
                eq_off += tl.sum(is_eq.to(tl.int32), axis=0)
        if n_eq > rem:
            _refine_eq_register_and_emit(
                row_eq_keys,
                row_eq_cols,
                out_row,
                stride_out_col,
                n_eq,
                base_out,
                rem,
                EQ_CAP,
            )
    else:
        _exact_fp32_radix_fallback(
            row_logits, out_row, stride_out_col, visible, k, BLOCK_W
        )

    tail = tl.arange(0, WIDTH_P2)
    tl.store(
        out_row + tail * stride_out_col,
        tl.full((WIDTH_P2,), -1, tl.int32),
        mask=(tail >= k) & (tail < WIDTH),
    )


@triton.jit
def _qsa_hist_topk_split_hist_kernel(
    logits_ptr,
    visible_ptr,
    out_ptr,
    partial_hist_ptr,
    stride_logits_row,
    stride_out_row,
    stride_out_col,
    num_columns,
    SELECTED: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_P2: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_W: tl.constexpr,
    SKIP_LE_TOPK: tl.constexpr = 0,
) -> None:
    """Split-Row Decode Histogram TopK Stage 1: per-split 256-bin fp16 histogram."""
    row = tl.program_id(0)
    split = tl.program_id(1)
    visible = tl.maximum(
        tl.minimum(tl.load(visible_ptr + row).to(tl.int32), num_columns),
        0,
    )
    k = tl.minimum(SELECTED, visible)
    if SKIP_LE_TOPK > 0:
        if visible <= SKIP_LE_TOPK:
            if split == 0:
                short_cols = tl.arange(0, WIDTH_P2)
                out_row = out_ptr + row.to(tl.int64) * stride_out_row
                tl.store(
                    out_row + short_cols * stride_out_col,
                    tl.where(short_cols < k, short_cols, -1),
                    mask=short_cols < WIDTH,
                )
            return
    if k == 0:
        if split == 0:
            tail0 = tl.arange(0, WIDTH_P2)
            out_row = out_ptr + row.to(tl.int64) * stride_out_row
            tl.store(
                out_row + tail0 * stride_out_col,
                tl.full((WIDTH_P2,), -1, tl.int32),
                mask=tail0 < WIDTH,
            )
        return

    chunk = tl.cdiv(visible, NUM_SPLITS)
    s_start = split * chunk
    s_end = tl.minimum(s_start + chunk, visible)
    row_logits = logits_ptr + row.to(tl.int64) * stride_logits_row
    hist = tl.zeros((256,), dtype=tl.int32)
    for tile in range(s_start, s_end, BLOCK_W):
        cols = tile + tl.arange(0, BLOCK_W)
        live = cols < s_end
        bidx = _fp32_to_fp16_bin8(
            tl.load(row_logits + cols, mask=live, other=-float("inf"))
        )
        hist += tl.histogram(bidx, 256, mask=live)
    bins = tl.arange(0, 256)
    tl.store(partial_hist_ptr + (row * NUM_SPLITS + split) * 256 + bins, hist)


@triton.jit
def _qsa_hist_topk_split_reduce_kernel(
    visible_ptr,
    partial_hist_ptr,
    split_gt_off_ptr,
    split_eq_off_ptr,
    row_meta_ptr,
    num_columns,
    SELECTED: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SKIP_LE_TOPK: tl.constexpr = 0,
) -> None:
    """Split-Row Decode Histogram TopK Stage 2: reduce histograms & deterministic offsets."""
    row = tl.program_id(0)
    visible = tl.maximum(
        tl.minimum(tl.load(visible_ptr + row).to(tl.int32), num_columns),
        0,
    )
    k = tl.minimum(SELECTED, visible)
    meta_ptr = row_meta_ptr + row * 4
    if SKIP_LE_TOPK > 0:
        if visible <= SKIP_LE_TOPK:
            tl.store(meta_ptr + 0, 0)
            tl.store(meta_ptr + 1, 0)
            tl.store(meta_ptr + 2, 0)
            tl.store(meta_ptr + 3, 0)
            return
    if k == 0:
        tl.store(meta_ptr + 0, 0)
        tl.store(meta_ptr + 1, 0)
        tl.store(meta_ptr + 2, 0)
        tl.store(meta_ptr + 3, 0)
        return

    s_idx = tl.arange(0, NUM_SPLITS)
    b_idx = tl.arange(0, 256)
    ph = tl.load(
        partial_hist_ptr + (row * NUM_SPLITS + s_idx[:, None]) * 256 + b_idx[None, :]
    )
    ghist = tl.sum(ph, axis=0)
    thr_bin, n_gt, n_eq = _hist_find_thr(ghist, k, 256)

    gt_per_s = tl.sum(tl.where(b_idx[None, :] > thr_bin, ph, 0), axis=1)
    eq_per_s = tl.sum(tl.where(b_idx[None, :] == thr_bin, ph, 0), axis=1)
    gt_off = tl.cumsum(gt_per_s, axis=0) - gt_per_s
    eq_off = tl.cumsum(eq_per_s, axis=0) - eq_per_s

    tl.store(split_gt_off_ptr + row * NUM_SPLITS + s_idx, gt_off)
    tl.store(split_eq_off_ptr + row * NUM_SPLITS + s_idx, eq_off)
    tl.store(meta_ptr + 0, thr_bin)
    tl.store(meta_ptr + 1, n_gt)
    tl.store(meta_ptr + 2, n_eq)
    tl.store(meta_ptr + 3, k)


@triton.jit
def _qsa_hist_topk_split_gather_kernel(
    logits_ptr,
    visible_ptr,
    out_ptr,
    split_gt_off_ptr,
    split_eq_off_ptr,
    row_meta_ptr,
    eq_keys_ptr,
    eq_cols_ptr,
    stride_logits_row,
    stride_out_row,
    stride_out_col,
    num_columns,
    WIDTH: tl.constexpr,
    WIDTH_P2: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_W: tl.constexpr,
    EQ_CAP: tl.constexpr,
) -> None:
    """Split-Row Decode Histogram TopK Stage 3: atomic-free parallel gather."""
    row = tl.program_id(0)
    split = tl.program_id(1)
    meta_ptr = row_meta_ptr + row * 4
    k = tl.load(meta_ptr + 3)
    if k <= 0:
        return
    thr_bin = tl.load(meta_ptr + 0)
    n_gt = tl.load(meta_ptr + 1)
    n_eq = tl.load(meta_ptr + 2)
    if n_eq > EQ_CAP:
        return

    visible = tl.maximum(
        tl.minimum(tl.load(visible_ptr + row).to(tl.int32), num_columns),
        0,
    )
    chunk = tl.cdiv(visible, NUM_SPLITS)
    s_start = split * chunk
    s_end = tl.minimum(s_start + chunk, visible)

    out_row = out_ptr + row.to(tl.int64) * stride_out_row
    row_logits = logits_ptr + row.to(tl.int64) * stride_logits_row
    row_eq_keys = eq_keys_ptr + row.to(tl.int64) * EQ_CAP
    row_eq_cols = eq_cols_ptr + row.to(tl.int64) * EQ_CAP
    neg_inf_key = tl.full((), 0x007FFFFF, tl.uint32)

    gt_off = tl.load(split_gt_off_ptr + row * NUM_SPLITS + split)
    eq_off = tl.load(split_eq_off_ptr + row * NUM_SPLITS + split)
    rem = k - n_gt
    exact_fit = n_eq == rem

    for tile in range(s_start, s_end, BLOCK_W):
        cols = tile + tl.arange(0, BLOCK_W)
        live = cols < s_end
        score = tl.load(row_logits + cols, mask=live, other=-float("inf"))
        bidx = _fp32_to_fp16_bin8(score)
        key = _fp32_to_ordered_u32(score)
        is_gt = live & (bidx > thr_bin)
        is_eq = live & (bidx == thr_bin)
        pos = gt_off + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
        tl.store(
            out_row + pos * stride_out_col,
            tl.where(key > neg_inf_key, cols, -1),
            mask=is_gt,
        )
        gt_off += tl.sum(is_gt.to(tl.int32), axis=0)
        if exact_fit:
            epos = n_gt + eq_off + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
            tl.store(
                out_row + epos * stride_out_col,
                tl.where(key > neg_inf_key, cols, -1),
                mask=is_eq,
            )
            eq_off += tl.sum(is_eq.to(tl.int32), axis=0)
        else:
            epos = eq_off + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
            tl.store(row_eq_keys + epos, key, mask=is_eq & (epos < EQ_CAP))
            tl.store(row_eq_cols + epos, cols, mask=is_eq & (epos < EQ_CAP))
            eq_off += tl.sum(is_eq.to(tl.int32), axis=0)

    if split == 0:
        tail = tl.arange(0, WIDTH_P2)
        tl.store(
            out_row + tail * stride_out_col,
            tl.full((WIDTH_P2,), -1, tl.int32),
            mask=(tail >= k) & (tail < WIDTH),
        )


@triton.jit
def _qsa_hist_topk_split_finalize_kernel(
    logits_ptr,
    visible_ptr,
    out_ptr,
    row_meta_ptr,
    eq_keys_ptr,
    eq_cols_ptr,
    stride_logits_row,
    stride_out_row,
    stride_out_col,
    num_columns,
    WIDTH: tl.constexpr,
    WIDTH_P2: tl.constexpr,
    BLOCK_W: tl.constexpr,
    EQ_CAP: tl.constexpr,
) -> None:
    """Split-Row Decode Histogram TopK Stage 4: exact 32-bit boundary tie refine."""
    row = tl.program_id(0)
    meta_ptr = row_meta_ptr + row * 4
    k = tl.load(meta_ptr + 3)
    if k <= 0:
        return
    n_gt = tl.load(meta_ptr + 1)
    n_eq = tl.load(meta_ptr + 2)
    rem = k - n_gt
    if rem <= 0:
        return
    out_row = out_ptr + row.to(tl.int64) * stride_out_row
    if n_eq <= EQ_CAP:
        if n_eq == rem:
            return
        row_eq_keys = eq_keys_ptr + row.to(tl.int64) * EQ_CAP
        row_eq_cols = eq_cols_ptr + row.to(tl.int64) * EQ_CAP
        _refine_eq_register_and_emit(
            row_eq_keys,
            row_eq_cols,
            out_row,
            stride_out_col,
            n_eq,
            n_gt,
            rem,
            EQ_CAP,
        )
    else:
        visible = tl.maximum(
            tl.minimum(tl.load(visible_ptr + row).to(tl.int32), num_columns),
            0,
        )
        row_logits = logits_ptr + row.to(tl.int64) * stride_logits_row
        _exact_fp32_radix_fallback(
            row_logits, out_row, stride_out_col, visible, k, BLOCK_W
        )
        tail = tl.arange(0, WIDTH_P2)
        tl.store(
            out_row + tail * stride_out_col,
            tl.full((WIDTH_P2,), -1, tl.int32),
            mask=(tail >= k) & (tail < WIDTH),
        )


def _decode_tiles_per_program(num_requests: int, columns: int) -> int:
    programs = num_requests * triton.cdiv(columns, _DECODE_BLOCK_N)
    if programs < 16384:
        return 1
    if programs < 32768:
        return 2
    if programs < 131072:
        return 4
    return 8


def _qsa_decode_warmup_profiles(
    max_dql: int,
    max_num_reqs: int,
    max_num_batched_tokens: int,
    columns: int,
) -> tuple[tuple[int, int], ...]:
    profiles: list[tuple[int, int]] = []
    for dql in range(1, max_dql + 1):
        max_reqs = min(max_num_reqs, max_num_batched_tokens // dql)
        requests_by_grouping: dict[int, int] = {}
        for num_requests in range(1, max_reqs + 1):
            tiles_per_program = _decode_tiles_per_program(num_requests, columns)
            requests_by_grouping.setdefault(tiles_per_program, num_requests)
        profiles.extend(
            (dql, num_requests) for num_requests in requests_by_grouping.values()
        )
    return tuple(profiles)


def warmup_qsa_mqa_paged_decode(
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    max_decode_query_len: int,
    max_num_reqs: int,
    max_num_batched_tokens: int,
) -> tuple[tuple[int, int], ...]:
    """Compile every reachable decode specialization without launching it."""
    page_size = k_cache.shape[1]
    page_table_width = page_table.shape[1]
    columns = page_table_width * page_size
    profiles = _qsa_decode_warmup_profiles(
        max_decode_query_len,
        max_num_reqs,
        max_num_batched_tokens,
        columns,
    )
    if not profiles:
        return ()

    is_fp8_uint8 = k_cache.dtype == torch.uint8
    q_dtype = torch.float16 if is_fp8_uint8 else k_cache.dtype
    block_n = _decode_block_n(is_fp8_uint8, page_size)
    k_cache_ptr = TritonWarmupTensor(k_cache.dtype, shape=tuple(k_cache.shape))
    page_table_ptr = TritonWarmupTensor(
        page_table.dtype,
        shape=(max_num_reqs, page_table_width),
    )
    visible_blocks_ptr = TritonWarmupTensor(torch.int32)

    for decode_query_len, num_requests in profiles:
        num_rows = decode_query_len * num_requests
        q_ptr = TritonWarmupTensor(
            q_dtype,
            shape=(num_rows, num_heads, head_dim),
        )
        logits_ptr = TritonWarmupTensor(
            torch.float32,
            shape=(num_rows, columns),
        )
        tiles_per_program = _decode_tiles_per_program(num_requests, columns)
        fast_page_lookup = block_n <= page_size and _QSA_IDX_FAST_PAGE_CACHED
        _qsa_mqa_paged_uniform_kernel.warmup(
            q_ptr,
            k_cache_ptr,
            page_table_ptr,
            visible_blocks_ptr,
            logits_ptr,
            num_heads * head_dim,
            head_dim,
            k_cache.stride(0),
            k_cache.stride(1),
            page_table.stride(0),
            columns,
            k_cache.shape[0],
            PAGE_SIZE=page_size,
            PAGE_TABLE_WIDTH=page_table_width,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            DECODE_QUERY_LEN=decode_query_len,
            BLOCK_N=block_n,
            TILES_PER_PROG=tiles_per_program,
            STAGES=1,
            FAST_PAGE_LOOKUP=fast_page_lookup,
            SKIP_LE_TOPK=0,
            IS_FP8_UINT8=is_fp8_uint8,
            num_warps=4
            if is_fp8_uint8
            else (1 if k_cache.dtype == torch.float8_e4m3fn else 2),
            grid=(
                num_requests,
                triton.cdiv(columns, block_n * tiles_per_program),
            ),
        )
    if is_fp8_uint8:
        try:
            from .qsa_mqa_mma_fused import (
                is_qsa_mma_radix_fused_enabled,
                prewarm_qsa_mma_radix_workspace,
            )

            if is_qsa_mma_radix_fused_enabled():
                prewarm_qsa_mma_radix_workspace(k_cache.device, 512)
        except ImportError:
            pass
    if k_cache.dtype != torch.float8_e4m3fn and use_qsa_index_share():
        fast_page_lookup = block_n <= page_size and _QSA_IDX_FAST_PAGE_CACHED
        tpp_pairs = (
            ((1, 4), (min(2, max_num_reqs), 8))
            if (is_fp8_uint8 and block_n == _DECODE_FP8_BLOCK_N)
            else ((1, 8), (min(2, max_num_reqs), 16))
        )
        for nr, tpp in tpp_pairs:
            q_ptr = TritonWarmupTensor(q_dtype, shape=(nr, num_heads, head_dim))
            logits_ptr = TritonWarmupTensor(torch.float32, shape=(nr, columns))
            if _QSA_IDX_DECODE_C550_CACHED:
                from vllm_metax.ops.c550_qwen4_ops import get_qsa_decode_mma_c550_ops

                get_qsa_decode_mma_c550_ops()
            _qsa_mqa_paged_uniform_kernel.warmup(
                q_ptr,
                k_cache_ptr,
                page_table_ptr,
                visible_blocks_ptr,
                logits_ptr,
                num_heads * head_dim,
                head_dim,
                k_cache.stride(0),
                k_cache.stride(1),
                page_table.stride(0),
                columns,
                k_cache.shape[0],
                PAGE_SIZE=page_size,
                PAGE_TABLE_WIDTH=page_table_width,
                NUM_HEADS=num_heads,
                HEAD_DIM=head_dim,
                DECODE_QUERY_LEN=1,
                BLOCK_N=block_n,
                TILES_PER_PROG=tpp,
                STAGES=1,
                FAST_PAGE_LOOKUP=fast_page_lookup,
                SKIP_LE_TOPK=512,
                IS_FP8_UINT8=is_fp8_uint8,
                num_warps=4 if is_fp8_uint8 else 2,
                grid=(nr, triton.cdiv(columns, block_n * tpp)),
            )
    return profiles


@triton.jit
def _qsa_fill_dense_blocks_kernel(
    visible_ptr,
    out_ptr,
    stride_out_row,
    stride_out_col,
    WIDTH: tl.constexpr,
    WIDTH_P2: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    vis = tl.maximum(tl.load(visible_ptr + row).to(tl.int32), 0)
    k = tl.minimum(WIDTH, vis)
    cols = tl.arange(0, WIDTH_P2)
    tl.store(
        out_ptr + row * stride_out_row + cols * stride_out_col,
        tl.where(cols < k, cols, -1),
        mask=cols < WIDTH,
    )


def _prefill_logits(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits_workspace: torch.Tensor,
    max_query_len: int,
    logits_width: int,
    query_offset: int,
    num_queries: int,
    skip_le_topk: int = 0,
    k_fp16: torch.Tensor | None = None,
    valid_col: torch.Tensor | None = None,
    tile_max: torch.Tensor | None = None,
    first_invalid_col: torch.Tensor | None = None,
    tmax_bin: torch.Tensor | None = None,
) -> torch.Tensor:
    assert query_start_loc.shape == (page_table.shape[0] + 1,)
    assert visible_blocks.shape == (q.shape[0],)
    assert 0 <= query_offset <= query_offset + num_queries <= q.shape[0]
    assert 0 < logits_width <= page_table.shape[1] * k_cache.shape[1]
    assert logits_workspace.is_contiguous()
    assert logits_workspace.numel() >= num_queries * logits_width

    assert q.stride(-1) == 1
    assert k_cache.stride(-1) == 1
    assert page_table.stride(-1) == 1

    # slice from pre-allocated workspace
    logits = logits_workspace[: num_queries * logits_width].view(
        num_queries, logits_width
    )

    is_fp8_uint8 = k_cache.dtype == torch.uint8
    if k_fp16 is not None and valid_col is not None:
        if (
            tile_max is None
            and first_invalid_col is not None
            and q.dtype in (torch.float16, torch.bfloat16)
            and k_fp16.dtype == torch.float16
            and q.shape[1] == 4
            and q.shape[2] == 128
            and q.stride(2) == 1
            and (q.data_ptr() & 15) == 0
            and (q.stride(0) & 7) == 0
            and (q.stride(1) & 7) == 0
            and k_fp16.stride(1) == 128
            and k_fp16.stride(2) == 1
            and (k_fp16.data_ptr() & 15) == 0
            and (k_fp16.stride(0) & 7) == 0
            and query_start_loc.dtype == torch.int32
            and visible_blocks.dtype == torch.int32
            and not torch.cuda.is_current_stream_capturing()
            and not torch.compiler.is_compiling()
        ):
            from vllm_metax.ops.c550_qwen4_ops import get_qsa_indexer_mctlass_c550_ops

            _mc_ext = get_qsa_indexer_mctlass_c550_ops()
            if _mc_ext is not None:
                scale = (256.0 if is_fp8_uint8 else 1.0) / (q.shape[2] ** 0.5)
                _mc_ext.qsa_mqa_contig_fp16_mctlass_c550(
                    q,
                    k_fp16,
                    valid_col,
                    first_invalid_col,
                    query_start_loc,
                    visible_blocks,
                    logits,
                    tmax_bin,
                    int(query_offset),
                    int(num_queries),
                    int(max_query_len),
                    int(skip_le_topk),
                    float(scale),
                )
                return logits
        TILE_R = int(os.environ.get("VLLM_METAX_QSA_INDEXER_CONTIG_TILE_R", "16"))
        BLOCK_N = int(os.environ.get("VLLM_METAX_QSA_INDEXER_CONTIG_BLOCK_N", "128"))
        K_TILES = int(os.environ.get("VLLM_METAX_QSA_INDEXER_CONTIG_K_TILES", "32"))
        STAGES = int(os.environ.get("VLLM_METAX_QSA_INDEXER_CONTIG_STAGES", "2"))
        num_warps = int(os.environ.get("VLLM_METAX_QSA_INDEXER_CONTIG_WARPS", "4"))
        write_tmax = tile_max is not None and (BLOCK_N % 16) == 0
        split_fast = (
            (not write_tmax)
            and first_invalid_col is not None
            and os.environ.get("VLLM_METAX_QSA_INDEXER_SPLIT_FAST", "1") != "0"
        )
        fi_tensor = (
            first_invalid_col if first_invalid_col is not None else query_start_loc
        )
        if write_tmax and tile_max is not None:
            tm_tensor = tile_max
            tm_stride = tile_max.stride(0)
            tm_cols = tile_max.shape[1]
        else:
            tm_tensor = logits
            tm_stride = 0
            tm_cols = 0
        effective_max_q = (
            num_queries if max_query_len <= 0 else min(num_queries, max_query_len)
        )
        grid = (
            page_table.shape[0],
            triton.cdiv(effective_max_q, TILE_R),
            triton.cdiv(logits_width, BLOCK_N * K_TILES),
        )
        _qsa_mqa_contig_fp16_prefill_kernel[grid](
            q,
            k_fp16,
            valid_col,
            fi_tensor,
            query_start_loc,
            visible_blocks,
            logits,
            tm_tensor,
            *q.stride()[:-1],
            k_fp16.stride(0),
            k_fp16.stride(1),
            valid_col.stride(0),
            *logits.stride()[:-1],
            tm_stride,
            num_queries,
            query_offset,
            logits_width,
            tm_cols,
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            TILE_R=TILE_R,
            BLOCK_N=BLOCK_N,
            K_TILES=K_TILES,
            STAGES=STAGES,
            SKIP_LE_TOPK=skip_le_topk,
            IS_FP8_SCALED=is_fp8_uint8,
            WRITE_TILE_MAX=write_tmax,
            SPLIT_FAST=split_fast,
            num_warps=num_warps,
        )
        return logits
    if not use_coalesced_qsa_indexer_prefill() and not is_fp8_uint8:
        from .qsa_indexer_fallback import _qsa_index_score_kernel

        relative_starts = query_start_loc - query_start_loc[0]
        rows = torch.arange(
            query_offset,
            query_offset + num_queries,
            device=q.device,
            dtype=relative_starts.dtype,
        )
        token_to_req = torch.bucketize(rows, relative_starts[1:], right=True)
        block_n = 32
        block_d = triton.next_power_of_2(q.shape[-1])
        early_exit = _QSA_SCORE_EARLY_EXIT_CACHED
        _qsa_index_score_kernel[(num_queries, triton.cdiv(logits_width, block_n))](
            q[query_offset : query_offset + num_queries],
            k_cache,
            page_table,
            token_to_req,
            visible_blocks[query_offset : query_offset + num_queries],
            logits,
            *q.stride()[:-1],
            *k_cache.stride()[:2],
            *page_table.stride()[:-1],
            *logits.stride()[:-1],
            logits_width,
            PAGE_SIZE=k_cache.shape[1],
            TABLE_WIDTH=page_table.shape[1],
            CACHE_PAGES=k_cache.shape[0],
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            EARLY_EXIT=early_exit,
            num_warps=1,
        )
        return logits

    # NOTE(metax): C500 exposes 64 KiB shared memory per program.
    # Stage 0 Phase 4A winner: TILE_R=16, STAGES=1, num_warps=4,
    # BLOCK_N=128 (when PAGE_SIZE >= 128) with dual-scalar page-table lookup.
    page_size = k_cache.shape[1]
    TILE_R = int(os.environ.get("VLLM_METAX_QSA_INDEXER_TILE_R", "16"))
    STAGES = int(os.environ.get("VLLM_METAX_QSA_INDEXER_STAGES", "1"))
    num_warps = int(os.environ.get("VLLM_METAX_QSA_INDEXER_WARPS", "4"))
    default_bn = "64" if is_fp8_uint8 else ("128" if page_size >= 128 else "64")
    BLOCK_N = int(os.environ.get("VLLM_METAX_QSA_INDEXER_BLOCK_N", default_bn))
    default_kt = "32" if BLOCK_N == 64 else "16"
    K_TILES = int(os.environ.get("VLLM_METAX_QSA_INDEXER_K_TILES", default_kt))
    fast_page_lookup = BLOCK_N <= page_size and _QSA_IDX_FAST_PAGE_CACHED
    effective_max_q = (
        num_queries if max_query_len <= 0 else min(num_queries, max_query_len)
    )
    grid = (
        page_table.shape[0],
        triton.cdiv(effective_max_q, TILE_R),
        triton.cdiv(logits_width, BLOCK_N * K_TILES),
    )
    _qsa_mqa_paged_prefill_kernel[grid](
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        logits,
        *q.stride()[:-1],
        *k_cache.stride()[:2],
        *page_table.stride()[:-1],
        *logits.stride()[:-1],
        num_queries,
        query_offset,
        page_table.shape[1],
        k_cache.shape[0],
        PAGE_SIZE=page_size,
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        TILE_R=TILE_R,
        BLOCK_N=BLOCK_N,
        K_TILES=K_TILES,
        STAGES=STAGES,
        FAST_PAGE_LOOKUP=fast_page_lookup,
        SKIP_LE_TOPK=skip_le_topk,
        IS_FP8_UINT8=is_fp8_uint8,
        num_warps=num_warps,
    )
    return logits


def expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    visible_blocks: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor,
) -> None:
    """Expand compressed blocks and compact the causal tail of the open group."""
    assert token_topk % compress_ratio == 0
    block_topk = token_topk // compress_ratio
    min_output_width = token_topk + compress_ratio - 1
    assert block_indices.shape == (query_positions.numel(), block_topk)
    assert visible_blocks.shape == query_positions.shape
    # +1: the packed buffer's trailing column holds each row's valid-entry
    # count (never a token index); extra trailing slots beyond min_output_width
    # reserve room for anchor-shared speculative tail windows & MTP appends.
    output_width = out.shape[1] - 1
    assert out.shape[0] == block_indices.shape[0] and output_width >= min_output_width
    if block_indices.shape[0] == 0:
        return
    _, expand_c550_fn = _get_qsa_idx_glue_c550_fns()
    if (
        expand_c550_fn is not None
        and compress_ratio == 4
        and block_indices.is_cuda
        and not torch.compiler.is_compiling()
        and block_indices.dtype == torch.int32
        and block_indices.stride(1) == 1
        and out.dtype == torch.int32
        and out.stride(1) == 1
        and query_positions.is_contiguous()
        and visible_blocks.is_contiguous()
        and query_positions.dtype in (torch.int32, torch.int64)
        and visible_blocks.dtype in (torch.int32, torch.int64)
    ):
        expand_c550_fn(
            block_indices,
            query_positions,
            visible_blocks,
            compress_ratio,
            block_topk,
            out,
        )
        return
    column_block = 256
    grid = (block_indices.shape[0], triton.cdiv(output_width, column_block))
    _expand_qsa_indices_kernel[grid](
        block_indices,
        query_positions,
        visible_blocks,
        out,
        *block_indices.stride(),
        *out.stride(),
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        OUTPUT_WIDTH=output_width,
        COLUMN_BLOCK=column_block,
        num_warps=4,
    )


def expand_qsa_anchor_shared_indices(
    anchor_block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    visible_blocks: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    decode_query_len: int,
    out: torch.Tensor,
) -> None:
    """Expand anchor-shared compressed blocks + exact per-token causal local tail."""
    assert token_topk % compress_ratio == 0
    block_topk = token_topk // compress_ratio
    num_rows = query_positions.numel()
    assert decode_query_len > 0 and num_rows % decode_query_len == 0
    num_reqs = num_rows // decode_query_len
    assert anchor_block_indices.shape == (num_reqs, block_topk)
    assert visible_blocks.shape == query_positions.shape
    output_width = out.shape[1] - 1
    assert out.shape[0] == num_rows and output_width >= token_topk + compress_ratio - 1
    if num_rows == 0:
        return
    column_block = 256
    grid = (num_rows, triton.cdiv(output_width, column_block))
    _expand_qsa_anchor_shared_indices_kernel[grid](
        anchor_block_indices,
        query_positions,
        visible_blocks,
        out,
        *anchor_block_indices.stride(),
        *out.stride(),
        DECODE_QUERY_LEN=decode_query_len,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        OUTPUT_WIDTH=output_width,
        COLUMN_BLOCK=column_block,
        num_warps=4,
    )


def _topk(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    block_indices: torch.Tensor,
    topk_workspace: torch.Tensor | None = None,
    *,
    skip_le_topk: int = 0,
    tile_max: torch.Tensor | None = None,
    tmax_bin: torch.Tensor | None = None,
) -> None:
    del topk_workspace
    from .qsa_indexer_fallback import (
        _qsa_persistent_topk_kernel,
        _store_topk_indices,
    )

    width = token_topk // compress_ratio
    rows, columns = logits.shape
    if rows == 0 or width == 0:
        return
    selected = min(width, columns)
    if _QSA_TRITON_TOPK_CACHED:
        width_p2 = triton.next_power_of_2(width)
        if use_qsa_hist_topk():
            num_splits = _select_hist_topk_splits(rows, columns)
            if (
                os.environ.get("VLLM_METAX_QSA_MMA_RADIX_FUSED", "1") != "0"
                and logits.is_cuda
                and logits.dtype == torch.float32
                and visible_blocks.dtype == torch.int32
                and block_indices.dtype == torch.int32
                and logits.stride(1) == 1
                and block_indices.stride(1) == 1
                and visible_blocks.is_contiguous()
                and not torch.cuda.is_current_stream_capturing()
                and not torch.compiler.is_compiling()
                and num_splits > 1
                and rows <= 32
            ):
                try:
                    import kernvane_kernels as _kk

                    if _kk.try_wave64_radix_topk(
                        logits,
                        visible_blocks,
                        block_indices,
                        int(selected),
                        next_n=1,
                        force=True,
                    ):
                        return
                except Exception:
                    pass
            if (
                num_splits == 1
                and columns <= 2048
                and logits.is_cuda
                and logits.dtype == torch.float32
                and visible_blocks.dtype == torch.int32
                and block_indices.dtype == torch.int32
                and logits.stride(1) == 1
                and block_indices.stride(1) == 1
                and visible_blocks.is_contiguous()
                and not torch.cuda.is_current_stream_capturing()
                and not torch.compiler.is_compiling()
            ):
                from vllm_metax.ops.c550_qwen4_ops import get_qsa_prefill_c550_ops

                _p_ext = get_qsa_prefill_c550_ops()
                if _p_ext is not None:
                    _p_ext.qsa_hist_topk_1024_exact(
                        logits,
                        visible_blocks,
                        block_indices,
                        int(selected),
                        int(skip_le_topk),
                    )
                    return
            elif (
                num_splits == 1
                and columns > 2048
                and logits.is_cuda
                and logits.dtype == torch.float32
                and visible_blocks.dtype == torch.int32
                and block_indices.dtype == torch.int32
                and logits.stride(1) == 1
                and block_indices.stride(1) == 1
                and visible_blocks.is_contiguous()
                and not torch.cuda.is_current_stream_capturing()
                and not torch.compiler.is_compiling()
            ):
                from vllm_metax.ops.c550_qwen4_ops import get_qsa_topk_large_c550_ops

                _p_ext = get_qsa_topk_large_c550_ops()
                if _p_ext is not None:
                    _p_ext.qsa_hist_topk_large_exact(
                        logits,
                        visible_blocks,
                        block_indices,
                        int(selected),
                        int(skip_le_topk),
                        tile_max,
                        tmax_bin,
                    )
                    return
            ph, gt_off, eq_off, meta, eq_keys, eq_cols = _alloc_hist_topk_buffers(
                logits.device, rows, num_splits, _HIST_TOPK_EQ_CAP
            )
            if num_splits == 1:
                _qsa_hist_topk_prefill_kernel[(rows,)](
                    logits,
                    visible_blocks,
                    block_indices,
                    eq_keys,
                    eq_cols,
                    logits.stride(0),
                    block_indices.stride(0),
                    block_indices.stride(1),
                    columns,
                    SELECTED=selected,
                    WIDTH=width,
                    WIDTH_P2=width_p2,
                    BLOCK_W=2048,
                    EQ_CAP=_HIST_TOPK_EQ_CAP,
                    SKIP_LE_TOPK=skip_le_topk,
                    num_warps=4,
                )
            else:
                _qsa_hist_topk_split_hist_kernel[(rows, num_splits)](
                    logits,
                    visible_blocks,
                    block_indices,
                    ph,
                    logits.stride(0),
                    block_indices.stride(0),
                    block_indices.stride(1),
                    columns,
                    SELECTED=selected,
                    WIDTH=width,
                    WIDTH_P2=width_p2,
                    NUM_SPLITS=num_splits,
                    BLOCK_W=2048,
                    SKIP_LE_TOPK=skip_le_topk,
                    num_warps=4,
                )
                _qsa_hist_topk_split_reduce_kernel[(rows,)](
                    visible_blocks,
                    ph,
                    gt_off,
                    eq_off,
                    meta,
                    columns,
                    SELECTED=selected,
                    NUM_SPLITS=num_splits,
                    SKIP_LE_TOPK=skip_le_topk,
                    num_warps=4,
                )
                _qsa_hist_topk_split_gather_kernel[(rows, num_splits)](
                    logits,
                    visible_blocks,
                    block_indices,
                    gt_off,
                    eq_off,
                    meta,
                    eq_keys,
                    eq_cols,
                    logits.stride(0),
                    block_indices.stride(0),
                    block_indices.stride(1),
                    columns,
                    WIDTH=width,
                    WIDTH_P2=width_p2,
                    NUM_SPLITS=num_splits,
                    BLOCK_W=2048,
                    EQ_CAP=_HIST_TOPK_EQ_CAP,
                    num_warps=4,
                )
                _qsa_hist_topk_split_finalize_kernel[(rows,)](
                    logits,
                    visible_blocks,
                    block_indices,
                    meta,
                    eq_keys,
                    eq_cols,
                    logits.stride(0),
                    block_indices.stride(0),
                    block_indices.stride(1),
                    columns,
                    WIDTH=width,
                    WIDTH_P2=width_p2,
                    BLOCK_W=2048,
                    EQ_CAP=_HIST_TOPK_EQ_CAP,
                    num_warps=4,
                )
        elif skip_le_topk > 0:
            _qsa_persistent_topk_skip_le_kernel[(rows,)](
                logits,
                visible_blocks,
                block_indices,
                logits.stride(0),
                block_indices.stride(0),
                block_indices.stride(1),
                columns,
                SELECTED=selected,
                WIDTH=width,
                WIDTH_P2=width_p2,
                BLOCK_W=1024,
                SKIP_LE_TOPK=skip_le_topk,
                num_warps=4,
            )
        else:
            _qsa_persistent_topk_kernel[(rows,)](
                logits,
                visible_blocks,
                block_indices,
                logits.stride(0),
                block_indices.stride(0),
                block_indices.stride(1),
                columns,
                SELECTED=selected,
                WIDTH=width,
                WIDTH_P2=width_p2,
                BLOCK_W=1024,
                num_warps=4,
            )
    else:
        values, indices = torch.topk(logits, selected, dim=-1)
        _store_topk_indices[(rows, triton.cdiv(width, 256))](
            indices,
            values,
            block_indices,
            indices.stride(0),
            block_indices.stride(0),
            block_indices.stride(1),
            WIDTH=width,
            SELECTED=selected,
            BLOCK=256,
        )


def qsa_select_paged_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    decode_query_len: int,
    block_indices: torch.Tensor,
    max_seq_len: int | None = None,
) -> None:
    """Score and select compressed blocks for a request-major decode batch.

    Args:
        q: Query tensor shaped ``[num_requests * decode_query_len, heads,
            head_dim]``.
        k_cache: Compressed key cache shaped ``[blocks, page_size, 1,
            head_dim]``.
        page_table: Request block table shaped ``[num_requests, max_pages]``.
        visible_blocks: Number of visible compressed blocks per query.
        token_topk: Number of logical tokens selected per query.
        compress_ratio: Number of logical tokens represented by a cache row.
        decode_query_len: Number of query tokens per request.
        block_indices: Compressed-index output buffer.
        max_seq_len: Optional longest context length in the batch (used to
            clamp logits columns outside CUDAGraph capture).

    """
    if (
        os.environ.get("VLLM_METAX_QSA_INDEXER_FALLBACK", "0") == "1"
        and k_cache.dtype != torch.uint8
    ):
        from .qsa_indexer_fallback import (
            qsa_select_paged_decode as _fallback_select_paged_decode,
        )

        _fallback_select_paged_decode(
            q,
            k_cache,
            page_table,
            visible_blocks,
            token_topk,
            compress_ratio,
            decode_query_len,
            block_indices,
        )
        return

    assert token_topk % compress_ratio == 0
    block_topk = token_topk // compress_ratio
    assert block_indices.shape == (q.shape[0], block_topk)
    assert decode_query_len > 0 and q.shape[0] % decode_query_len == 0
    _assert_q_k_dtypes(q, k_cache)
    assert q.stride(-1) == 1
    assert k_cache.stride(-1) == 1
    assert page_table.stride(-1) == 1
    if q.shape[0] == 0 or block_topk == 0:
        return
    num_requests = q.shape[0] // decode_query_len
    assert page_table.shape[0] == num_requests
    assert visible_blocks.shape == (q.shape[0],)

    page_size = k_cache.shape[1]
    full_columns = page_table.shape[1] * page_size
    if full_columns == 0:
        block_indices.fill_(-1)
        return

    if (
        max_seq_len is not None
        and max_seq_len > 0
        and _QSA_DECODE_CLAMP_CACHED
        and not torch.cuda.is_current_stream_capturing()
    ):
        clamped_columns = round_up(triton.cdiv(max_seq_len, compress_ratio), 64)
        columns = min(full_columns, max(64, clamped_columns))
    else:
        columns = full_columns

    use_triton_topk = _QSA_TRITON_TOPK_CACHED
    skip_le_topk = block_topk if (use_triton_topk and _QSA_SKIP_LE_TOPK_CACHED) else 0

    if (
        skip_le_topk > 0
        and max_seq_len is not None
        and max_seq_len > 0
        and max_seq_len <= token_topk
        and not torch.cuda.is_current_stream_capturing()
        and not torch.compiler.is_compiling()
    ):
        fill_c550_fn, _ = _get_qsa_idx_glue_c550_fns()
        if (
            fill_c550_fn is not None
            and block_indices.is_cuda
            and block_indices.dtype == torch.int32
            and block_indices.stride(1) == 1
            and visible_blocks.is_contiguous()
            and visible_blocks.dtype in (torch.int32, torch.int64)
        ):
            fill_c550_fn(visible_blocks, block_indices)
            return
        _qsa_fill_dense_blocks_kernel[(q.shape[0],)](
            visible_blocks,
            block_indices,
            block_indices.stride(0),
            block_indices.stride(1),
            WIDTH=block_topk,
            WIDTH_P2=triton.next_power_of_2(block_topk),
            num_warps=4,
        )
        return

    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    if not use_triton_topk:
        logits.fill_(-float("inf"))

    is_fp8_uint8 = k_cache.dtype == torch.uint8
    if (
        decode_query_len == 1
        and is_fp8_uint8
        and use_triton_topk
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[1] == 4
        and q.shape[2] == 128
        and q.stride(0) % 8 == 0
        and q.stride(1) % 8 == 0
        and (q.data_ptr() & 15) == 0
        and k_cache.stride(0) % 8 == 0
        and k_cache.stride(1) % 8 == 0
        and (k_cache.data_ptr() & 7) == 0
        and page_table.dtype == torch.int32
        and page_table.stride(1) == 1
        and visible_blocks.dtype == torch.int32
        and visible_blocks.is_contiguous()
        and block_indices.dtype == torch.int32
        and block_indices.stride(1) == 1
        and not torch.compiler.is_compiling()
        and _QSA_IDX_DECODE_C550_CACHED
    ):
        from vllm_metax.ops.c550_qwen4_ops import get_qsa_decode_mma_c550_ops

        _dec_ext = get_qsa_decode_mma_c550_ops()
        if _dec_ext is not None and hasattr(_dec_ext, "qsa_mqa_paged_decode_fp8"):
            s_col = 16 if num_requests <= 16 else 8
            _mqa_v2 = None
            _k_v2 = (
                k_cache.squeeze(2)
                if (k_cache.ndim == 4 and k_cache.shape[2] == 1)
                else k_cache
            )
            if (
                _k_v2.ndim == 3
                and _k_v2.dtype == torch.uint8
                and _k_v2.shape[1] >= page_size
                and _k_v2.shape[2] >= 128
                and _k_v2.stride(2) == 1
                and ((_k_v2.stride(0) | _k_v2.stride(1)) & 15) == 0
                and (_k_v2.data_ptr() & 15) == 0
                and q.ndim == 3
                and q.stride(2) == 1
            ):
                try:
                    from .decode_w22_c550_ops import get_qsa_indexer_v2_c550_fns

                    _mqa_v2, _ = get_qsa_indexer_v2_c550_fns()
                except ImportError:
                    _mqa_v2 = None
            if _mqa_v2 is not None:
                _mqa_v2(
                    q,
                    _k_v2,
                    page_table,
                    visible_blocks,
                    logits,
                    1,
                    int(page_size),
                    int(skip_le_topk),
                    int(s_col),
                )
            else:
                _dec_ext.qsa_mqa_paged_decode_fp8(
                    q,
                    k_cache,
                    page_table,
                    visible_blocks,
                    logits,
                    int(page_size),
                    int(skip_le_topk),
                    int(s_col),
                )
            _dec_ext.qsa_hist_topk_decode_exact(
                logits,
                visible_blocks,
                block_indices,
                int(min(block_topk, columns)),
                int(skip_le_topk),
            )
            return

    block_n = _decode_block_n(is_fp8_uint8, page_size)
    if decode_query_len == 1 and k_cache.dtype != torch.float8_e4m3fn:
        if is_fp8_uint8 and block_n == _DECODE_FP8_BLOCK_N:
            tiles_per_program = 4 if num_requests == 1 else 8
        else:
            tiles_per_program = 8 if num_requests == 1 else 16
    else:
        tiles_per_program = _decode_tiles_per_program(num_requests, columns)

    fast_page_lookup = block_n <= page_size and _QSA_IDX_FAST_PAGE_CACHED
    grid = (
        num_requests,
        triton.cdiv(columns, block_n * tiles_per_program),
    )
    _qsa_mqa_paged_uniform_kernel[grid](
        q,
        k_cache,
        page_table,
        visible_blocks,
        logits,
        *q.stride()[:-1],
        *k_cache.stride()[:2],
        *page_table.stride()[:-1],
        *logits.stride()[:-1],
        k_cache.shape[0],
        PAGE_SIZE=page_size,
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        DECODE_QUERY_LEN=decode_query_len,
        BLOCK_N=block_n,
        TILES_PER_PROG=tiles_per_program,
        STAGES=1,
        FAST_PAGE_LOOKUP=fast_page_lookup,
        SKIP_LE_TOPK=skip_le_topk,
        IS_FP8_UINT8=is_fp8_uint8,
        num_warps=4
        if is_fp8_uint8
        else (1 if k_cache.dtype == torch.float8_e4m3fn else 2),
    )
    _topk(
        logits,
        visible_blocks,
        token_topk,
        compress_ratio,
        block_indices,
        skip_le_topk=skip_le_topk,
    )


def qsa_select_paged_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    max_query_len: int,
    block_indices: torch.Tensor,
    max_seq_len: int,
) -> None:
    """Score and select compressed prefill blocks in bounded chunks.

    Args:
        q: Packed prefill query tensor shaped ``[num_tokens, heads, head_dim]``.
        k_cache: Compressed key cache shaped ``[blocks, page_size, 1,
            head_dim]``.
        page_table: Block table shaped ``[num_requests, max_pages]``.
        query_start_loc: Packed prefill query offsets with a terminal offset.
            Offsets may share the base of a larger backing tensor.
        visible_blocks: Number of visible compressed blocks per query.
        token_topk: Number of logical tokens selected per query.
        compress_ratio: Number of logical tokens represented by a cache row.
        max_query_len: Maximum number of query tokens in one request.
        block_indices: Compressed-index output buffer.
        max_seq_len: Longest context length in the batch this step.

    """
    if not use_coalesced_qsa_indexer_prefill() and k_cache.dtype != torch.uint8:
        from .qsa_indexer_fallback import (
            qsa_select_paged_prefill as _fallback_select_paged_prefill,
        )

        _fallback_select_paged_prefill(
            q,
            k_cache,
            page_table,
            query_start_loc,
            visible_blocks,
            token_topk,
            compress_ratio,
            max_query_len,
            block_indices,
            max_seq_len,
        )
        return

    assert token_topk % compress_ratio == 0
    assert block_indices.shape == (q.shape[0], token_topk // compress_ratio)
    _assert_q_k_dtypes(q, k_cache)
    rows = q.shape[0]
    if rows == 0 or block_indices.shape[1] == 0:
        return
    max_cache_columns = page_table.shape[1] * k_cache.shape[1]
    if max_cache_columns == 0:
        block_indices.fill_(-1)
        return

    block_topk = token_topk // compress_ratio

    # Long-context (>32K) block-aligned query sharing: tokens within the same
    # compress_ratio=4 block share identical visible_blocks (zero causal leakage).
    # Scoring 1 anchor per 4-token block cuts 128K-512K prefill indexer cost by ~4x!
    _pf_share_min_ctx = int(
        os.environ.get("VLLM_METAX_QSA_PREFILL_BLOCK_SHARE_MIN_CTX", "32768")
    )
    if (
        os.environ.get("VLLM_METAX_QSA_PREFILL_BLOCK_SHARE", "0") != "0"
        and compress_ratio == 4
        and max_seq_len > _pf_share_min_ctx
        and rows >= 256
        and q.is_cuda
        and visible_blocks.is_cuda
        and not torch.cuda.is_current_stream_capturing()
        and not torch.compiler.is_compiling()
    ):
        is_new = torch.ones((rows,), dtype=torch.bool, device=q.device)
        is_new[1:] = visible_blocks[1:] != visible_blocks[:-1]
        num_reqs_pf = page_table.shape[0]
        if num_reqs_pf > 1:
            rel_starts = query_start_loc[1:-1] - query_start_loc[0]
            valid_b = (rel_starts > 0) & (rel_starts < rows)
            if valid_b.any():
                is_new.index_fill_(0, rel_starts[valid_b].to(torch.int64), True)
        anchor_idx = torch.nonzero(is_new, as_tuple=False).squeeze(1)
        num_anchors = int(anchor_idx.numel())
        if 0 < num_anchors < (rows * 3) // 4:
            row_to_anchor = torch.cumsum(is_new.to(torch.int64), dim=0) - 1
            if num_reqs_pf == 1:
                anchor_qsl = torch.tensor(
                    [0, num_anchors], dtype=query_start_loc.dtype, device=q.device
                )
            else:
                cs = torch.cumsum(is_new.to(torch.int32), dim=0)
                rel_ends = (query_start_loc[1:] - query_start_loc[0]).clamp(
                    min=0, max=rows
                )
                anchor_qsl = torch.zeros(
                    (num_reqs_pf + 1,), dtype=query_start_loc.dtype, device=q.device
                )
                nz = rel_ends > 0
                if nz.any():
                    anchor_qsl[1:][nz] = cs[(rel_ends[nz] - 1).to(torch.int64)].to(
                        query_start_loc.dtype
                    )
            q_anchor = q.index_select(0, anchor_idx)
            vis_anchor = visible_blocks.index_select(0, anchor_idx)
            anchor_out = torch.empty(
                (num_anchors, block_topk),
                dtype=block_indices.dtype,
                device=block_indices.device,
            )
            # Temporarily bypass recursion by running inner path via max_query_len=num_anchors
            _saved = os.environ.get("VLLM_METAX_QSA_PREFILL_BLOCK_SHARE")
            os.environ["VLLM_METAX_QSA_PREFILL_BLOCK_SHARE"] = "0"
            try:
                qsa_select_paged_prefill(
                    q_anchor,
                    k_cache,
                    page_table,
                    anchor_qsl,
                    vis_anchor,
                    token_topk,
                    compress_ratio,
                    max(1, (max_query_len + compress_ratio - 1) // compress_ratio),
                    anchor_out,
                    max_seq_len,
                )
            finally:
                if _saved is None:
                    os.environ.pop("VLLM_METAX_QSA_PREFILL_BLOCK_SHARE", None)
                else:
                    os.environ["VLLM_METAX_QSA_PREFILL_BLOCK_SHARE"] = _saved
            block_indices.copy_(anchor_out.index_select(0, row_to_anchor))
            return

    use_triton_topk = _QSA_TRITON_TOPK_CACHED
    skip_le_topk = block_topk if (use_triton_topk and _QSA_SKIP_LE_TOPK_CACHED) else 0
    # Instant zero-scoring bypass when every request fits within token_topk (<= 2048)!
    if skip_le_topk > 0 and max_seq_len > 0 and max_seq_len <= token_topk:
        fill_c550_fn, _ = _get_qsa_idx_glue_c550_fns()
        if (
            fill_c550_fn is not None
            and block_indices.is_cuda
            and not torch.compiler.is_compiling()
            and block_indices.dtype == torch.int32
            and block_indices.stride(1) == 1
            and visible_blocks.is_contiguous()
            and visible_blocks.dtype in (torch.int32, torch.int64)
        ):
            fill_c550_fn(visible_blocks, block_indices)
            return
        _qsa_fill_dense_blocks_kernel[(rows,)](
            visible_blocks,
            block_indices,
            block_indices.stride(0),
            block_indices.stride(1),
            WIDTH=block_topk,
            WIDTH_P2=triton.next_power_of_2(block_topk),
            num_warps=4,
        )
        return

    # No row scores beyond cdiv(max_seq_len, compress_ratio) compressed
    # columns. Round up to 64 to keep rows 256-byte aligned for coalesced stores.
    logits_width = round_up(triton.cdiv(max_seq_len, compress_ratio), 64)
    logits_width = min(max(64, logits_width), max_cache_columns)

    # Route 2 fast path: BM=64 x BN=64 uint16 monotonic logits + 512t exact FP32 Top-K.
    # 2x less K HBM traffic (AI=256), 2x smaller logits (2x larger chunk_rows in same VRAM),
    # 100% strictly lossless via in-CTA exact FP32 dot-product tie-breaker.
    if (
        os.environ.get("VLLM_METAX_QSA_INDEXER_BM64_U16_C550", "1") != "0"
        and k_cache.dtype == torch.uint8
        and k_cache.is_cuda
        and page_table.dtype == torch.int32
        and use_triton_topk
        and use_qsa_hist_topk()
        and rows >= 64
        and logits_width > 2048
        and logits_width <= 131072
        and block_topk <= 512
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.shape[1] == 4
        and q.shape[2] == 128
        and q.stride(2) == 1
        and (q.data_ptr() & 15) == 0
        and (q.stride(0) & 7) == 0
        and (q.stride(1) & 7) == 0
        and query_start_loc.dtype == torch.int32
        and query_start_loc.is_contiguous()
        and visible_blocks.dtype == torch.int32
        and visible_blocks.is_contiguous()
        and block_indices.dtype == torch.int32
        and block_indices.stride(1) == 1
        and not torch.cuda.is_current_stream_capturing()
        and not torch.compiler.is_compiling()
    ):
        _num_reqs_u16 = page_table.shape[0]
        _head_dim_u16 = k_cache.shape[-1]
        _contig_max_u16 = (
            int(os.environ.get("VLLM_METAX_QSA_INDEXER_CONTIG_MAX_MB", "128"))
            * 1024
            * 1024
        )
        if (
            _head_dim_u16 == 128
            and _num_reqs_u16 * logits_width * _head_dim_u16 * 2 <= _contig_max_u16
        ):
            from vllm_metax.ops.c550_qwen4_ops import (
                get_qsa_indexer_dequant_c550_ops,
                get_qsa_indexer_mctlass_c550_ops,
            )

            _dq_ext_u16 = get_qsa_indexer_dequant_c550_ops()
            _mc_ext_u16 = get_qsa_indexer_mctlass_c550_ops()
            if (
                _dq_ext_u16 is not None
                and _mc_ext_u16 is not None
                and hasattr(_mc_ext_u16, "qsa_mqa_contig_fp16_bm64_u16_c550")
                and hasattr(_mc_ext_u16, "qsa_hist_topk_u16_from_tmax_exact_c550")
            ):
                _def_mb_u16 = min(
                    max(envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB, 1024), 1024
                )
                _max_mb_u16 = max(
                    1,
                    int(
                        os.environ.get(
                            "VLLM_METAX_QSA_INDEXER_MAX_LOGITS_MB", str(_def_mb_u16)
                        )
                    ),
                )
                _num_tmax_u16 = triton.cdiv(logits_width, 16)
                _k_fp16_u16 = None
                _valid_col_u16 = None
                _first_inv_u16 = None
                _logits_u16_ws = None
                _tmax_u16_ws = None
                _cur_mb_u16 = _max_mb_u16
                try:
                    _k_fp16_u16 = torch.empty(
                        (_num_reqs_u16, logits_width, _head_dim_u16),
                        dtype=torch.float16,
                        device=q.device,
                    )
                    _valid_col_u16 = torch.empty(
                        (_num_reqs_u16, logits_width),
                        dtype=torch.uint8,
                        device=q.device,
                    )
                    _first_inv_u16 = torch.full(
                        (_num_reqs_u16,),
                        logits_width,
                        dtype=torch.int32,
                        device=q.device,
                    )
                    _dq_ext_u16.qsa_indexer_dequant_fp8_paged_to_fp16(
                        k_cache, page_table, _k_fp16_u16, _valid_col_u16, _first_inv_u16
                    )
                    # Pad BOTH logits_u16 and tmax_u16 row strides to 64 uint16s (128B) so:
                    #  1) bm64_u16 ALWAYS satisfies aligned_out ((stride_out_row & 7) == 0) even when
                    #     logits_width is odd (e.g. 489K -> 122,215!), unlocking the pipelined uint4 fast-path;
                    #  2) hist_topk_u16 ALWAYS satisfies u16_aligned16 on 100% of rows (uint4 loads);
                    #  3) every 128B HBM/L2 store sector is aligned (avoids 1.7x store cliff).
                    _logits_stride_u16 = round_up(logits_width, 64)
                    _tmax_stride_u16 = round_up(_num_tmax_u16, 64)
                    while True:
                        _max_bytes_u16 = _cur_mb_u16 * 1024 * 1024
                        _rpc_u16 = max(
                            64, (_max_bytes_u16 // (_logits_stride_u16 * 2)) // 64 * 64
                        )
                        _cr_u16 = min(rows, _rpc_u16)
                        try:
                            _logits_u16_ws = q.new_empty(
                                (_cr_u16, _logits_stride_u16), dtype=torch.uint16
                            )[:, :logits_width]
                            _tmax_u16_ws = q.new_empty(
                                (_cr_u16, _tmax_stride_u16), dtype=torch.uint16
                            )[:, :_num_tmax_u16]
                            break
                        except torch.cuda.OutOfMemoryError:
                            if _cur_mb_u16 <= 64:
                                raise
                            _cur_mb_u16 = max(64, _cur_mb_u16 // 2)
                except torch.cuda.OutOfMemoryError:
                    _k_fp16_u16 = None
                    _valid_col_u16 = None
                    _first_inv_u16 = None
                    _logits_u16_ws = None
                    _tmax_u16_ws = None

                if (
                    _k_fp16_u16 is not None
                    and _logits_u16_ws is not None
                    and _tmax_u16_ws is not None
                ):
                    _scale_u16 = 256.0 / (128.0**0.5)
                    for _qs in range(0, rows, _rpc_u16):
                        _qe = min(_qs + _rpc_u16, rows)
                        _nq = _qe - _qs
                        _lu = _logits_u16_ws[:_nq]
                        _tu = _tmax_u16_ws[:_nq]
                        _mc_ext_u16.qsa_mqa_contig_fp16_bm64_u16_c550(
                            q,
                            _k_fp16_u16,
                            _valid_col_u16,
                            _first_inv_u16,
                            query_start_loc,
                            visible_blocks,
                            _lu,
                            _tu,
                            int(_qs),
                            int(_nq),
                            int(max_query_len),
                            int(skip_le_topk),
                            float(_scale_u16),
                        )
                        _mc_ext_u16.qsa_hist_topk_u16_from_tmax_exact_c550(
                            _lu,
                            _tu,
                            q,
                            _k_fp16_u16,
                            query_start_loc,
                            visible_blocks[_qs:_qe],
                            block_indices[_qs:_qe],
                            int(_qs),
                            int(block_topk),
                            int(skip_le_topk),
                            float(_scale_u16),
                        )
                    del (
                        _logits_u16_ws,
                        _tmax_u16_ws,
                        _k_fp16_u16,
                        _valid_col_u16,
                        _first_inv_u16,
                    )
                    return

    # Chunk rows to cap transient logits memory (512 MiB default with OOM-safe
    # halving fallback down to 64 MiB under tight KV-cache utilization).
    default_max_mb = min(envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB, 512)
    max_logits_mb = max(
        1,
        int(
            os.environ.get("VLLM_METAX_QSA_INDEXER_MAX_LOGITS_MB", str(default_max_mb))
        ),
    )
    cur_max_mb = max_logits_mb
    while True:
        max_logits_bytes = cur_max_mb * 1024 * 1024
        rows_per_chunk = max(1, max_logits_bytes // (logits_width * 4))
        chunk_rows = min(rows, rows_per_chunk)
        try:
            logits_workspace = q.new_empty(
                chunk_rows * logits_width, dtype=torch.float32
            )
            break
        except torch.cuda.OutOfMemoryError:
            if cur_max_mb <= 64:
                raise
            cur_max_mb = max(64, cur_max_mb // 2)

    # Pre-unpack paged uint8 E4M3FN keys -> contiguous FP16 ONCE across all query
    # chunks (32 MiB @ 512K, ~40 us), eliminating redundant page-table lookups
    # and per-tile software FP8 decodes across dozens of query chunks.
    k_fp16: torch.Tensor | None = None
    valid_col: torch.Tensor | None = None
    first_invalid_col: torch.Tensor | None = None
    num_reqs = page_table.shape[0]
    head_dim = k_cache.shape[-1]
    contig_max_bytes = (
        int(os.environ.get("VLLM_METAX_QSA_INDEXER_CONTIG_MAX_MB", "128")) * 1024 * 1024
    )
    if (
        k_cache.dtype == torch.uint8
        and k_cache.is_cuda
        and page_table.dtype == torch.int32
        and rows >= 64
        and logits_width >= 512
        and (head_dim % 8) == 0
        and num_reqs * logits_width * head_dim * 2 <= contig_max_bytes
        and not torch.cuda.is_current_stream_capturing()
        and not torch.compiler.is_compiling()
    ):
        from vllm_metax.ops.c550_qwen4_ops import get_qsa_indexer_dequant_c550_ops

        _dq_ext = get_qsa_indexer_dequant_c550_ops()
        if _dq_ext is not None:
            try:
                k_fp16 = torch.empty(
                    (num_reqs, logits_width, head_dim),
                    dtype=torch.float16,
                    device=q.device,
                )
                valid_col = torch.empty(
                    (num_reqs, logits_width),
                    dtype=torch.uint8,
                    device=q.device,
                )
                first_invalid_col = torch.full(
                    (num_reqs,),
                    logits_width,
                    dtype=torch.int32,
                    device=q.device,
                )
                _dq_ext.qsa_indexer_dequant_fp8_paged_to_fp16(
                    k_cache, page_table, k_fp16, valid_col, first_invalid_col
                )
            except torch.cuda.OutOfMemoryError:
                k_fp16 = None
                valid_col = None
                first_invalid_col = None

    # For <=512K (logits_width <= 131072, block_topk <= 512), use the strictly lossless
    # in-LDS S=16 tile_max TopK kernel (qsa_lds_tmax16_topk_exact) so Triton skips
    # cross-warp tile_max reductions and runs at ~105 TFLOP/s via SPLIT_FAST.
    from vllm_metax.ops.c550_qwen4_ops import get_qsa_topk_large_c550_ops

    use_lds_tmax_topk = (
        k_fp16 is not None
        and use_triton_topk
        and use_qsa_hist_topk()
        and logits_width <= 131072
        and block_topk <= 512
        and os.environ.get("VLLM_METAX_QSA_LDS_TOPK_EXACT", "1") != "0"
        and get_qsa_topk_large_c550_ops() is not None
    )

    tile_max_workspace: torch.Tensor | None = None
    tmax_bin_workspace: torch.Tensor | None = None
    num_tmax_cols = triton.cdiv(logits_width, 16)
    if (
        use_lds_tmax_topk
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.shape[1] == 4
        and q.shape[2] == 128
        and first_invalid_col is not None
        and logits_width > 2048
        and query_start_loc.dtype == torch.int32
        and visible_blocks.dtype == torch.int32
    ):
        from vllm_metax.ops.c550_qwen4_ops import get_qsa_indexer_mctlass_c550_ops

        if get_qsa_indexer_mctlass_c550_ops() is not None:
            try:
                tmax_bin_workspace = q.new_empty(
                    (chunk_rows, num_tmax_cols), dtype=torch.uint16
                )
            except torch.cuda.OutOfMemoryError:
                tmax_bin_workspace = None
    if (
        not use_lds_tmax_topk
        and k_fp16 is not None
        and use_triton_topk
        and use_qsa_hist_topk()
        and num_tmax_cols > block_topk * 2
        and num_tmax_cols <= 65535
        and _QSA_TOPK_TILE_MAX_PRUNE_CACHED
    ):
        try:
            tile_max_workspace = q.new_empty(
                (chunk_rows, num_tmax_cols), dtype=torch.float32
            )
        except torch.cuda.OutOfMemoryError:
            tile_max_workspace = None

    needs_neg_inf_init = not use_triton_topk

    for query_start in range(0, rows, rows_per_chunk):
        query_end = min(query_start + rows_per_chunk, rows)
        query_slice = slice(query_start, query_end)
        num_chunk_queries = query_end - query_start
        if needs_neg_inf_init:
            logits_workspace[: num_chunk_queries * logits_width].fill_(-float("inf"))
        chunk_tmax = (
            tile_max_workspace[:num_chunk_queries]
            if tile_max_workspace is not None
            else None
        )
        chunk_tbin = (
            tmax_bin_workspace[:num_chunk_queries]
            if tmax_bin_workspace is not None
            else None
        )
        logits = _prefill_logits(
            q,
            k_cache,
            page_table,
            query_start_loc,
            visible_blocks,
            logits_workspace,
            max_query_len,
            logits_width,
            query_offset=query_start,
            num_queries=num_chunk_queries,
            skip_le_topk=skip_le_topk,
            k_fp16=k_fp16,
            valid_col=valid_col,
            tile_max=chunk_tmax,
            first_invalid_col=first_invalid_col,
            tmax_bin=chunk_tbin,
        )
        _topk(
            logits,
            visible_blocks[query_slice],
            token_topk,
            compress_ratio,
            block_indices[query_slice],
            skip_le_topk=skip_le_topk,
            tile_max=chunk_tmax,
            tmax_bin=chunk_tbin,
        )
    del (
        logits_workspace,
        tile_max_workspace,
        tmax_bin_workspace,
        k_fp16,
        valid_col,
        first_invalid_col,
    )


__all__ = [
    "expand_qsa_anchor_shared_indices",
    "expand_qsa_block_indices",
    "qsa_select_paged_decode",
    "qsa_select_paged_prefill",
    "use_coalesced_qsa_indexer_prefill",
    "use_qsa_hist_topk",
    "use_qsa_index_share",
    "warmup_qsa_mqa_paged_decode",
]
