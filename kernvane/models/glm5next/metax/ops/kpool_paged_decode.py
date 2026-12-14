# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Expand KPool4 selections directly into BF16 MLA decode page slots."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _expand_kpool4_to_paged_decode(
    pools_ptr,
    positions_ptr,
    req_ids_ptr,
    query_start_loc_ptr,
    block_table_ptr,
    logical_ptr,
    paged_ptr,
    num_requests,
    table_width,
    table_stride,
    num_cache_blocks,
    BLOCK_SIZE: tl.constexpr,
    NUM_POOLS: tl.constexpr,
    OUT_COLS: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    valid_col = col < OUT_COLS
    is_history = col < NUM_POOLS * 4
    seq_len = tl.load(positions_ptr + row).to(tl.int32) + 1
    pool = tl.load(
        pools_ptr + row * NUM_POOLS + col // 4,
        valid_col & is_history,
        other=-1,
    )
    tail = col - NUM_POOLS * 4
    tail_start = seq_len // 4 * 4
    logical = tl.where(
        is_history,
        tl.where(pool >= 0, pool * 4 + col % 4, -1),
        tl.where((tail < 3) & (tail_start + tail < seq_len), tail_start + tail, -1),
    )
    # query_start_loc is mutable graph input. A padded row can carry stale positions.
    actual_rows = tl.load(query_start_loc_ptr + num_requests)
    req = tl.load(req_ids_ptr + row)
    block = logical // BLOCK_SIZE
    valid = (
        valid_col
        & (row < actual_rows)
        & (logical >= 0)
        & (block < table_width)
        & (req >= 0)
        & (req < num_requests)
    )
    page = tl.load(block_table_ptr + req * table_stride + block, valid, other=-1)
    paged = tl.where(
        valid & (page >= 0) & (page < num_cache_blocks),
        page * BLOCK_SIZE + logical % BLOCK_SIZE,
        -1,
    )
    offset = row * OUT_COLS + col
    tl.store(logical_ptr + offset, logical, valid_col)
    tl.store(paged_ptr + offset, paged, valid_col)


def expand_kpool4_to_paged_decode(
    pools: torch.Tensor,
    positions: torch.Tensor,
    req_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_table: torch.Tensor,
    logical: torch.Tensor,
    paged: torch.Tensor,
    *,
    block_size: int,
    num_cache_blocks: int,
) -> None:
    """Write the ordinary logical buffer and ordered, masked paged decode slots."""
    rows, num_pools = pools.shape
    columns = logical.shape[1]
    if not rows:
        return
    # The checked caller supplies one decode row per request and distinct outputs.
    tile = 256
    _expand_kpool4_to_paged_decode[(rows, triton.cdiv(columns, tile))](
        pools,
        positions,
        req_ids,
        query_start_loc,
        block_table,
        logical,
        paged,
        rows,
        block_table.shape[1],
        block_table.stride(0),
        num_cache_blocks,
        block_size,
        num_pools,
        columns,
        tile,
        num_warps=4,
    )
