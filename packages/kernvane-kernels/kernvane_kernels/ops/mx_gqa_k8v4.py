# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""MetaX C550 MX-GQA-K8V4 (208B@D128 / 416B@D256) Paged GQA KV Cache ops."""

from __future__ import annotations

import ctypes
from pathlib import Path

import torch

from kernvane_kernels.runtime.jit import KernelLibrary, resolve_csrc_root

OP_NAME = "mx_gqa_k8v4"

_CSRC_ROOT = resolve_csrc_root()
_CSRC = _CSRC_ROOT / "attention" / "mx_gqa_k8v4.cu"
_COMMON_INC = _CSRC_ROOT / "common"
_PREBUILT = Path(__file__).resolve().parent / "_mx_gqa_k8v4.so"


def mx_gqa_k8v4_slot_bytes(head_dim: int) -> int:
    """Return canonical packed slot size in bytes per (token, kv_head)."""
    if head_dim == 128:
        return 208
    if head_dim == 256:
        return 416
    raise ValueError(f"MX-GQA-K8V4 supports head_dim 128 or 256, got {head_dim}")


def _configure(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.launch_mx_gqa_pin_vshield.argtypes = (
        [ctypes.c_void_p] * 7 + [ctypes.c_int] * 10 + [ctypes.c_void_p]
    )
    lib.launch_mx_gqa_pin_vshield.restype = ctypes.c_int
    lib.launch_mx_gqa_k8v4_write_v2.argtypes = [
        ctypes.c_void_p,  # key_ptr
        ctypes.c_void_p,  # val_ptr
        ctypes.c_void_p,  # kv_cache_ptr
        ctypes.c_void_p,  # slot_mapping_ptr
        ctypes.c_void_p,  # blk_to_vshield_ptr
        ctypes.c_void_p,  # vshield_pool_ptr
        ctypes.c_int,  # num_tokens
        ctypes.c_int,  # num_kv_heads
        ctypes.c_int,  # head_dim
        ctypes.c_int64,  # k_stride_t
        ctypes.c_int64,  # k_stride_h
        ctypes.c_int64,  # v_stride_t
        ctypes.c_int64,  # v_stride_h
        ctypes.c_int64,  # total_slots
        ctypes.c_int,  # shield_size
        ctypes.c_int64,  # block_size
        ctypes.c_int64,  # cache_stride_block
        ctypes.c_int64,  # cache_stride_slot
        ctypes.c_int64,  # cache_stride_head
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.launch_mx_gqa_k8v4_write_v2.restype = ctypes.c_int

    lib.launch_mx_gqa_k8v4_dequant_kv_v2.argtypes = [
        ctypes.c_void_p,  # kv_cache_ptr
        ctypes.c_void_p,  # block_table_ptr
        ctypes.c_void_p,  # cu_seqlens_k_ptr
        ctypes.c_void_p,  # req_win_start_ptr (optional)
        ctypes.c_void_p,  # blk_to_vshield_ptr
        ctypes.c_void_p,  # vshield_pool_ptr
        ctypes.c_void_p,  # k_out_ptr
        ctypes.c_void_p,  # v_out_ptr
        ctypes.c_int,  # num_reqs
        ctypes.c_int,  # total_k
        ctypes.c_int,  # num_kv_heads
        ctypes.c_int,  # head_dim
        ctypes.c_int,  # num_blocks
        ctypes.c_int,  # table_rows
        ctypes.c_int,  # table_width
        ctypes.c_int,  # shield_size
        ctypes.c_int,  # block_table_stride
        ctypes.c_int,  # block_size
        ctypes.c_int64,  # cache_stride_block
        ctypes.c_int64,  # cache_stride_slot
        ctypes.c_int64,  # cache_stride_head
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.launch_mx_gqa_k8v4_dequant_kv_v2.restype = ctypes.c_int

    lib.launch_mx_gqa_k8v4_paged_decode_v2.argtypes = [
        ctypes.c_void_p,  # q_ptr
        ctypes.c_void_p,  # kv_cache_ptr
        ctypes.c_void_p,  # block_table_ptr
        ctypes.c_void_p,  # seq_lens_ptr
        ctypes.c_void_p,  # q_req_ids_ptr
        ctypes.c_void_p,  # q_ctx_lens_ptr
        ctypes.c_void_p,  # blk_to_vshield_ptr
        ctypes.c_void_p,  # vshield_pool_ptr
        ctypes.c_void_p,  # partial_o_ptr
        ctypes.c_void_p,  # partial_lse_ptr
        ctypes.c_void_p,  # out_ptr
        ctypes.c_float,  # softmax_scale
        ctypes.c_int,  # num_q
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # num_kv_heads
        ctypes.c_int,  # head_dim
        ctypes.c_int,  # num_splits
        ctypes.c_int,  # sliding_window
        ctypes.c_int,  # num_blocks
        ctypes.c_int,  # table_rows
        ctypes.c_int,  # table_width
        ctypes.c_int,  # shield_size
        ctypes.c_int,  # block_table_stride
        ctypes.c_int,  # block_size
        ctypes.c_int64,  # q_stride_q
        ctypes.c_int64,  # q_stride_h
        ctypes.c_int64,  # out_stride_q
        ctypes.c_int64,  # out_stride_h
        ctypes.c_int64,  # cache_stride_block
        ctypes.c_int64,  # cache_stride_slot
        ctypes.c_int64,  # cache_stride_head
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.launch_mx_gqa_k8v4_paged_decode_v2.restype = ctypes.c_int

    lib.launch_mx_gqa_k8v4_paged_qpack_v2.argtypes = [
        ctypes.c_void_p,  # q_ptr
        ctypes.c_void_p,  # kv_cache_ptr
        ctypes.c_void_p,  # block_table_ptr
        ctypes.c_void_p,  # prefix_lens_ptr
        ctypes.c_void_p,  # partial_o_ptr
        ctypes.c_void_p,  # partial_lse_ptr
        ctypes.c_void_p,  # out_ptr
        ctypes.c_float,  # softmax_scale
        ctypes.c_int,  # B
        ctypes.c_int,  # Q_LEN
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # num_kv_heads
        ctypes.c_int,  # head_dim
        ctypes.c_int,  # num_splits
        ctypes.c_int,  # sliding_window
        ctypes.c_int,  # num_blocks
        ctypes.c_int,  # table_rows
        ctypes.c_int,  # table_width
        ctypes.c_int,  # shield_size
        ctypes.c_int,  # block_table_stride
        ctypes.c_int,  # block_size
        ctypes.c_int64,  # q_stride_q
        ctypes.c_int64,  # q_stride_h
        ctypes.c_int64,  # out_stride_q
        ctypes.c_int64,  # out_stride_h
        ctypes.c_int64,  # cache_stride_block
        ctypes.c_int64,  # cache_stride_slot
        ctypes.c_int64,  # cache_stride_head
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.launch_mx_gqa_k8v4_paged_qpack_v2.restype = ctypes.c_int
    return lib


LIBRARY = KernelLibrary(
    OP_NAME,
    _CSRC,
    include_dirs=(_COMMON_INC,),
    prebuilt_path=_PREBUILT,
    configure_fn=_configure,
)


def is_available() -> bool:
    return LIBRARY.available()


def _parse_kv_cache_4d(
    kv_cache: torch.Tensor, head_dim: int
) -> tuple[int, int, int, int, int, int]:
    """Return (num_blocks, block_size, num_kv_heads, stride_block, stride_slot, stride_head)."""
    expected_bytes = mx_gqa_k8v4_slot_bytes(head_dim)
    assert kv_cache.ndim == 4, (
        f"kv_cache must be 4D [num_blocks, block_size, num_kv_heads, slot_bytes], "
        f"got shape={tuple(kv_cache.shape)}"
    )
    assert kv_cache.dtype == torch.uint8, f"expected uint8, got {kv_cache.dtype}"
    assert kv_cache.shape[-1] == expected_bytes, (
        f"expected slot_bytes={expected_bytes}, got {kv_cache.shape[-1]}"
    )
    assert kv_cache.stride(-1) == 1, "last dim of kv_cache must be contiguous"
    num_blocks, block_size, num_kv_heads, _ = kv_cache.shape
    return (
        num_blocks,
        block_size,
        num_kv_heads,
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
    )


def _shield_args(cache, head_dim, mapping, pool):
    if mapping is None and pool is None:
        return 0, 0, 0
    if (
        mapping is None
        or pool is None
        or mapping.dtype != torch.int32
        or mapping.shape != (cache.shape[0],)
        or pool.dtype != torch.bfloat16
        or pool.ndim != 4
        or pool.shape[1:] != (*cache.shape[1:3], head_dim)
        or not mapping.is_contiguous()
        or not pool.is_contiguous()
        or mapping.device != cache.device
        or pool.device != cache.device
    ):
        raise ValueError("Invalid V-Shield mapping or pool layout")
    return mapping.data_ptr(), pool.data_ptr(), pool.shape[0]


def pin_vshield(
    mapping,
    owners,
    cursors,
    slots,
    table,
    cu_q,
    cu_k,
    block_size,
    sink_cap,
    sinks,
    local,
):
    n = table.shape[0]
    if (
        table.ndim != 2
        or table.stride(1) != 1
        or cu_q.numel() != n + 1
        or cu_k.numel() != n + 1
        or block_size <= 0
        or sinks < 0
        or local < 0
        or sink_cap < 0
        or sink_cap > owners.numel()
        or cursors.numel() != 2
        or slots.ndim != 1
        or slots.dtype != torch.int64
        or not slots.is_contiguous()
        or slots.device != mapping.device
        or table.device != mapping.device
        or table.dtype != torch.int32
        or any(
            t.dtype != torch.int32
            or not t.is_contiguous()
            or t.device != mapping.device
            for t in (mapping, owners, cursors, cu_q, cu_k)
        )
    ):
        raise ValueError("Invalid V-Shield metadata")
    lib = LIBRARY.load()
    rc = lib.launch_mx_gqa_pin_vshield(
        *(t.data_ptr() for t in (mapping, owners, cursors, slots, table, cu_q, cu_k)),
        n,
        table.shape[1],
        table.stride(0),
        slots.numel(),
        mapping.numel(),
        block_size,
        owners.numel(),
        sink_cap,
        sinks,
        local,
        torch.cuda.current_stream(mapping.device).cuda_stream,
    )
    if rc:
        raise RuntimeError(f"V-Shield pin failed: {rc}")


def mx_gqa_k8v4_write(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    blk_to_vshield: torch.Tensor | None = None,
    vshield_pool: torch.Tensor | None = None,
) -> None:
    """Quantize BF16 key (per-32 INT8) + value (per-32 INT4) into LBNHC kv_cache."""
    assert key.ndim == 3 and value.ndim == 3, "key/value must be [T, H_kv, D]"
    assert key.dtype == torch.bfloat16 and value.dtype == torch.bfloat16
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    num_tokens = int(slot_mapping.shape[0])
    if value.shape != key.shape or num_tokens > key.shape[0] or slot_mapping.ndim != 1:
        raise ValueError("Inconsistent K/V or slot mapping shape")
    if num_tokens == 0:
        return
    _, num_kv_heads, head_dim = key.shape
    num_blocks, block_size, cache_hkv, sb, ss, sh = _parse_kv_cache_4d(
        kv_cache, head_dim
    )
    assert cache_hkv == num_kv_heads
    total_slots = num_blocks * block_size
    if slot_mapping.dtype != torch.int64:
        slot_mapping = slot_mapping.to(torch.int64)
    if not slot_mapping.is_contiguous():
        slot_mapping = slot_mapping.contiguous()

    vs_map_ptr, vs_pool_ptr, shield_size = _shield_args(
        kv_cache, head_dim, blk_to_vshield, vshield_pool
    )

    lib = LIBRARY.load()
    stream_ptr = torch.cuda.current_stream(kv_cache.device).cuda_stream
    rc = lib.launch_mx_gqa_k8v4_write_v2(
        key.data_ptr(),
        value.data_ptr(),
        kv_cache.data_ptr(),
        slot_mapping.data_ptr(),
        vs_map_ptr,
        vs_pool_ptr,
        num_tokens,
        num_kv_heads,
        head_dim,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        total_slots,
        shield_size,
        block_size,
        sb,
        ss,
        sh,
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"launch_mx_gqa_k8v4_write_v2 failed with error code {rc}")


def mx_gqa_k8v4_dequant_kv(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    total_k: int,
    head_dim: int,
    k_out: torch.Tensor | None = None,
    v_out: torch.Tensor | None = None,
    *,
    req_win_start: torch.Tensor | None = None,
    blk_to_vshield: torch.Tensor | None = None,
    vshield_pool: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather and dequantize cached K8V4 blocks into contiguous BF16 [total_k, H_kv, D]."""
    _, block_size, num_kv_heads, sb, ss, sh = _parse_kv_cache_4d(kv_cache, head_dim)
    num_reqs = int(cu_seqlens_k.shape[0]) - 1
    if k_out is None:
        k_out = torch.empty(
            (total_k, num_kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=kv_cache.device,
        )
    if v_out is None:
        v_out = torch.empty(
            (total_k, num_kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=kv_cache.device,
        )
    if total_k == 0 or num_reqs <= 0:
        return k_out, v_out

    if (
        block_table.ndim != 2
        or block_table.stride(1) != 1
        or block_table.device != kv_cache.device
    ):
        raise ValueError(
            "Expected paged block table with contiguous columns on the cache device"
        )
    if block_table.dtype != torch.int32:
        block_table = block_table.to(torch.int32)
    if cu_seqlens_k.dtype != torch.int32:
        cu_seqlens_k = cu_seqlens_k.to(torch.int32)
    if not cu_seqlens_k.is_contiguous():
        cu_seqlens_k = cu_seqlens_k.contiguous()

    win_start_ptr = 0
    if req_win_start is not None:
        if req_win_start.dtype != torch.int32:
            req_win_start = req_win_start.to(torch.int32)
        if not req_win_start.is_contiguous():
            req_win_start = req_win_start.contiguous()
        win_start_ptr = req_win_start.data_ptr()

    vs_map_ptr, vs_pool_ptr, shield_size = _shield_args(
        kv_cache, head_dim, blk_to_vshield, vshield_pool
    )

    lib = LIBRARY.load()
    stream_ptr = torch.cuda.current_stream(kv_cache.device).cuda_stream
    rc = lib.launch_mx_gqa_k8v4_dequant_kv_v2(
        kv_cache.data_ptr(),
        block_table.data_ptr(),
        cu_seqlens_k.data_ptr(),
        win_start_ptr,
        vs_map_ptr,
        vs_pool_ptr,
        k_out.data_ptr(),
        v_out.data_ptr(),
        num_reqs,
        total_k,
        num_kv_heads,
        head_dim,
        kv_cache.shape[0],
        block_table.shape[0],
        block_table.shape[1],
        shield_size,
        block_table.stride(0),
        block_size,
        sb,
        ss,
        sh,
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(
            f"launch_mx_gqa_k8v4_dequant_kv_v2 failed with error code {rc}"
        )
    return k_out, v_out


def choose_gqa_num_splits(
    num_q: int, num_heads: int, num_kv_heads: int, head_dim: int
) -> int:
    """Choose CUDAGraph-static Split-K count aligned to C550 104-CU wave capacity.

    Targets <= 208 CTAs (2 CTAs/CU full wave on 104 CUs, avoiding 48-CTA tail
    quantization) while saturating all 104 CUs at small batch sizes.
    """
    del head_dim
    g = num_heads // num_kv_heads
    g_tiles = (g + 15) // 16
    base_ctas = max(1, num_q * num_kv_heads * g_tiles)
    if base_ctas >= 160:
        return 1
    if base_ctas >= 104:
        return 2
    return max(1, min(52, 208 // base_ctas))


def mx_gqa_k8v4_paged_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    softmax_scale: float,
    out: torch.Tensor | None = None,
    *,
    q_req_ids: torch.Tensor | None = None,
    q_ctx_lens: torch.Tensor | None = None,
    blk_to_vshield: torch.Tensor | None = None,
    vshield_pool: torch.Tensor | None = None,
    sliding_window: int = -1,
    num_splits: int | None = None,
    partial_o: torch.Tensor | None = None,
    partial_lse: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Hybrid MmaI8+MmaBf16 Split-K Paged GQA Decode over MX-GQA-K8V4 cache."""
    assert q.ndim == 3 and q.dtype == torch.bfloat16 and q.stride(-1) == 1
    num_q, num_heads, head_dim = q.shape
    _, block_size, num_kv_heads, sb, ss, sh = _parse_kv_cache_4d(kv_cache, head_dim)
    assert num_heads % num_kv_heads == 0

    if out is None:
        out = torch.empty(
            (num_q, num_heads, head_dim), dtype=torch.bfloat16, device=q.device
        )
    if num_q == 0:
        return out

    if (
        block_table.ndim != 2
        or block_table.stride(1) != 1
        or block_table.device != kv_cache.device
    ):
        raise ValueError(
            "Expected paged block table with contiguous columns on the cache device"
        )
    if block_table.dtype != torch.int32:
        block_table = block_table.to(torch.int32)
    if seq_lens.dtype != torch.int32:
        seq_lens = seq_lens.to(torch.int32)

    if (
        seq_lens.numel() < block_table.shape[0]
        or not seq_lens.is_contiguous()
        or seq_lens.device != kv_cache.device
    ):
        raise ValueError("Expected one sequence length per block table row")
    if (q_req_ids is None) != (q_ctx_lens is None) or any(
        x is not None
        and (
            x.dtype != torch.int32
            or x.numel() != num_q
            or not x.is_contiguous()
            or x.device != kv_cache.device
        )
        for x in (q_req_ids, q_ctx_lens)
    ):
        raise ValueError("Invalid continuation metadata")
    if num_splits is None:
        num_splits = choose_gqa_num_splits(num_q, num_heads, num_kv_heads, head_dim)

    po_ptr = 0
    plse_ptr = 0
    if num_splits > 1:
        if partial_o is None:
            partial_o = torch.empty(
                (num_q, num_heads, num_splits, head_dim),
                dtype=torch.float32,
                device=q.device,
            )
        if partial_lse is None:
            partial_lse = torch.empty(
                (num_q, num_heads, num_splits),
                dtype=torch.float32,
                device=q.device,
            )
        po_ptr = partial_o.data_ptr()
        plse_ptr = partial_lse.data_ptr()

    q_req_ptr = q_req_ids.data_ptr() if q_req_ids is not None else 0
    q_ctx_ptr = q_ctx_lens.data_ptr() if q_ctx_lens is not None else 0
    vs_map_ptr, vs_pool_ptr, shield_size = _shield_args(
        kv_cache, head_dim, blk_to_vshield, vshield_pool
    )

    lib = LIBRARY.load()
    stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
    rc = lib.launch_mx_gqa_k8v4_paged_decode_v2(
        q.data_ptr(),
        kv_cache.data_ptr(),
        block_table.data_ptr(),
        seq_lens.data_ptr(),
        q_req_ptr,
        q_ctx_ptr,
        vs_map_ptr,
        vs_pool_ptr,
        po_ptr,
        plse_ptr,
        out.data_ptr(),
        float(softmax_scale),
        num_q,
        num_heads,
        num_kv_heads,
        head_dim,
        int(num_splits),
        int(sliding_window),
        kv_cache.shape[0],
        block_table.shape[0],
        block_table.shape[1],
        shield_size,
        block_table.stride(0),
        block_size,
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        sb,
        ss,
        sh,
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(
            f"launch_mx_gqa_k8v4_paged_decode_v2 failed with error code {rc}"
        )
    return out


def choose_gqa_qpack_num_splits(
    num_reqs: int, q_len: int, num_heads: int, num_kv_heads: int
) -> int:
    """Choose Split-K count for QPack aligned to C550 104-CU wave capacity."""
    g = num_heads // num_kv_heads
    q_pack = 16 // g
    n_qgrp = (q_len + q_pack - 1) // q_pack
    base_ctas = max(1, num_reqs * n_qgrp * num_kv_heads)
    if base_ctas >= 160:
        return 1
    if base_ctas >= 104:
        return 2
    return max(1, min(32, 208 // base_ctas))


def mx_gqa_k8v4_paged_qpack(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    prefix_lens: torch.Tensor,
    q_len: int,
    softmax_scale: float,
    out: torch.Tensor | None = None,
    *,
    sliding_window: int = -1,
    num_splits: int | None = None,
    partial_o: torch.Tensor | None = None,
    partial_lse: torch.Tensor | None = None,
) -> torch.Tensor:
    """M=16 empty-row multi-Q packed Hybrid MMA attention for uniform q_len >= 2."""
    assert q.ndim == 3 and q.dtype == torch.bfloat16 and q.stride(-1) == 1
    total_q, num_heads, head_dim = q.shape
    _, block_size, num_kv_heads, sb, ss, sh = _parse_kv_cache_4d(kv_cache, head_dim)
    assert num_heads % num_kv_heads == 0
    g = num_heads // num_kv_heads
    assert g in (1, 2, 4, 8), f"QPack supports G in (1, 2, 4, 8), got {g}"
    assert q_len >= 1 and total_q % q_len == 0
    num_reqs = total_q // q_len
    shield_size = 0

    if out is None:
        out = torch.empty(
            (total_q, num_heads, head_dim), dtype=torch.bfloat16, device=q.device
        )
    if total_q == 0 or num_reqs == 0:
        return out

    if (
        block_table.ndim != 2
        or block_table.stride(1) != 1
        or block_table.device != kv_cache.device
    ):
        raise ValueError(
            "Expected paged block table with contiguous columns on the cache device"
        )
    if block_table.dtype != torch.int32:
        block_table = block_table.to(torch.int32)
    if prefix_lens.numel() < num_reqs or block_table.shape[0] < num_reqs:
        raise ValueError("Insufficient QPack rows")
    if prefix_lens.dtype != torch.int32:
        prefix_lens = prefix_lens.to(torch.int32)
    if not prefix_lens.is_contiguous():
        prefix_lens = prefix_lens.contiguous()

    if num_splits is None:
        num_splits = choose_gqa_qpack_num_splits(
            num_reqs, q_len, num_heads, num_kv_heads
        )

    po_ptr = 0
    plse_ptr = 0
    if num_splits > 1:
        if partial_o is None:
            partial_o = torch.empty(
                (total_q, num_heads, num_splits, head_dim),
                dtype=torch.float32,
                device=q.device,
            )
        if partial_lse is None:
            partial_lse = torch.empty(
                (total_q, num_heads, num_splits),
                dtype=torch.float32,
                device=q.device,
            )
        po_ptr = partial_o.data_ptr()
        plse_ptr = partial_lse.data_ptr()

    lib = LIBRARY.load()
    stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
    rc = lib.launch_mx_gqa_k8v4_paged_qpack_v2(
        q.data_ptr(),
        kv_cache.data_ptr(),
        block_table.data_ptr(),
        prefix_lens.data_ptr(),
        po_ptr,
        plse_ptr,
        out.data_ptr(),
        float(softmax_scale),
        int(num_reqs),
        int(q_len),
        int(num_heads),
        int(num_kv_heads),
        int(head_dim),
        int(num_splits),
        int(sliding_window),
        kv_cache.shape[0],
        block_table.shape[0],
        block_table.shape[1],
        shield_size,
        block_table.stride(0),
        block_size,
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        sb,
        ss,
        sh,
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(
            f"launch_mx_gqa_k8v4_paged_qpack_v2 failed with error code {rc}"
        )
    return out
