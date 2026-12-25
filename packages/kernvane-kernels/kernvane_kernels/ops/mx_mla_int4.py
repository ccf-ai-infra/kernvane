# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""MetaX C550 MX-MLA-INT4 (288B / 320B) KV Cache Write, Gather, and Sparse Decode ops."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import torch

from kernvane_kernels.runtime.arch import get_arch_info
from kernvane_kernels.runtime.jit import (
    KernelLibrary,
    compute_source_hash,
    resolve_csrc_root,
)
from kernvane_kernels.runtime.policy import (
    format_mla_shape_key,
    lookup_dispatch,
)

OP_NAME = "mx_mla_int4"

_CSRC_ROOT = resolve_csrc_root()
_CSRC = _CSRC_ROOT / "attention" / "mx_mla_int4.cu"
_COMMON_INC = _CSRC_ROOT / "common"
_PREBUILT = Path(__file__).resolve().parent / "_mx_mla_int4.so"


def _configure(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.launch_mx_mla_int4_write.argtypes = [
        ctypes.c_void_p,  # kv_c_ptr
        ctypes.c_void_p,  # kv_cache_ptr
        ctypes.c_void_p,  # slot_mapping_ptr
        ctypes.c_int,  # num_tokens
        ctypes.c_int,  # kv_c_stride_t
        ctypes.c_int64,  # total_slots
        ctypes.c_int64,  # block_size
        ctypes.c_int64,  # cache_stride_block
        ctypes.c_int,  # group_size
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.launch_mx_mla_int4_write.restype = ctypes.c_int

    lib.launch_mx_mla_int4_gather_upconvert.argtypes = [
        ctypes.c_void_p,  # kv_cache_ptr
        ctypes.c_void_p,  # dst_bf16_ptr
        ctypes.c_void_p,  # slot_indices_ptr
        ctypes.c_int,  # num_tokens
        ctypes.c_int,  # dst_stride_t
        ctypes.c_int64,  # total_slots
        ctypes.c_int64,  # block_size
        ctypes.c_int64,  # cache_stride_block
        ctypes.c_int,  # group_size
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.launch_mx_mla_int4_gather_upconvert.restype = ctypes.c_int

    lib.launch_mx_mla_int4_sparse_decode_v2.argtypes = [
        ctypes.c_void_p,  # q_ptr
        ctypes.c_void_p,  # kv_cache_ptr
        ctypes.c_void_p,  # indices_ptr
        ctypes.c_void_p,  # partial_o_ptr
        ctypes.c_void_p,  # partial_lse_ptr
        ctypes.c_void_p,  # out_ptr
        ctypes.c_void_p,  # out_lse_ptr
        ctypes.c_float,  # softmax_scale
        ctypes.c_int,  # num_q
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # topk
        ctypes.c_int,  # num_splits
        ctypes.c_int,  # q_stride_q
        ctypes.c_int,  # q_stride_h
        ctypes.c_int64,  # total_slots
        ctypes.c_int,  # block_size
        ctypes.c_int64,  # block_gap
        ctypes.c_int,  # group_size
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.launch_mx_mla_int4_sparse_decode_v2.restype = ctypes.c_int

    lib.launch_mx_mla_int4_sparse_decode_v3.argtypes = [
        ctypes.c_void_p,  # q_ptr
        ctypes.c_void_p,  # kv_cache_ptr
        ctypes.c_void_p,  # indices_ptr
        ctypes.c_void_p,  # partial_o_ptr
        ctypes.c_void_p,  # partial_lse_ptr
        ctypes.c_void_p,  # out_ptr
        ctypes.c_void_p,  # out_lse_ptr
        ctypes.c_float,  # softmax_scale
        ctypes.c_int,  # num_q
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # topk
        ctypes.c_int,  # num_splits
        ctypes.c_int,  # q_stride_q
        ctypes.c_int,  # q_stride_h
        ctypes.c_int64,  # total_slots
        ctypes.c_int,  # block_size
        ctypes.c_int64,  # block_gap
        ctypes.c_int,  # group_size
        ctypes.c_int,  # q_pack
        ctypes.c_int,  # seq_len_q
        ctypes.c_int,  # idx_stride_req
        ctypes.c_void_p,  # stream_ptr
    ]
    lib.launch_mx_mla_int4_sparse_decode_v3.restype = ctypes.c_int
    return lib


LIBRARY = KernelLibrary(
    OP_NAME,
    _CSRC,
    include_dirs=(_COMMON_INC,),
    prebuilt_path=_PREBUILT,
    configure_fn=_configure,
)


@lru_cache(maxsize=1)
def mx_mla_int4_source_version() -> str:
    """Return cached recursive SHA-256 hash of mx_mla_int4 native sources."""
    if _CSRC.is_file():
        return compute_source_hash(_CSRC, (_COMMON_INC,))
    return "prebuilt"


def can_use_mla_q_pack2(
    *,
    num_heads: int,
    seq_len_q: int,
    orig_ndim: int,
    shared_indices: bool,
    broadcast_idx: bool,
) -> bool:
    """Strict semantic invariant for Q_PACK=2 across MLA kernels.

    Q_PACK=2 packs two queries from the same request into one M=16 MMA tile
    reading a single shared top-k index row. It MUST NEVER be enabled unless
    index semantics explicitly guarantee shared indices across tokens.
    """
    return bool(
        (broadcast_idx or shared_indices)
        and orig_ndim == 4
        and seq_len_q >= 2
        and num_heads <= 8
    )


def select_mx_mla_int4_config(
    *,
    batch_size: int,
    seq_len_q: int,
    num_heads: int,
    topk: int,
    group_size: int,
    orig_ndim: int,
    shared_indices: bool,
    broadcast_idx: bool,
    page_stride_padded: bool = False,
    arch: str = "xcore1000",
    device_name: str | None = None,
    is_cudagraph: bool = True,
    eff_topk: int | None = None,
    force_q_pack: int | None = None,
) -> tuple[int, int]:
    """Host-metadata-only selector returning ``(q_pack, num_splits)``.

    Dispatch table entries may choose between verified configurations, but can
    NEVER relax the ``can_use_mla_q_pack2`` semantic guard.
    """
    q_pack2_allowed = can_use_mla_q_pack2(
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        orig_ndim=orig_ndim,
        shared_indices=shared_indices,
        broadcast_idx=broadcast_idx,
    )
    if force_q_pack is not None:
        if force_q_pack == 2 and not q_pack2_allowed:
            raise ValueError(
                "Q_PACK=2 is forbidden unless shared/broadcast indices, 4D q, "
                "S_q >= 2, and H_q <= 8 are explicitly satisfied."
            )
        if force_q_pack not in (1, 2):
            raise ValueError(f"Unsupported q_pack={force_q_pack}; expected 1 or 2")
        q_pack = force_q_pack
    else:
        num_q = batch_size * seq_len_q
        q_pack = 2 if (q_pack2_allowed and num_q >= 24) else 1
        variant = f"mla_int4_{mx_mla_row_bytes(group_size)}"
        shape_key = format_mla_shape_key(
            variant,
            batch_size,
            seq_len_q,
            num_heads,
            topk,
            eff_topk,
            group_size=group_size,
            shared_indices=(broadcast_idx or shared_indices),
            page_stride_padded=page_stride_padded,
            is_cudagraph=is_cudagraph,
        )
        override = lookup_dispatch(
            OP_NAME,
            arch,
            variant,
            shape_key,
            expected_op_version=mx_mla_int4_source_version(),
            expected_device_name=device_name,
            require_verified=True,
        )
        if override is not None:
            rec_qp = override.get("q_pack")
            if rec_qp == 2 and q_pack2_allowed:
                q_pack = 2
            elif rec_qp == 1:
                q_pack = 1
            rec_splits = override.get("num_splits")
            if isinstance(rec_splits, int) and 1 <= rec_splits <= 16:
                return q_pack, rec_splits

    num_splits = choose_num_splits(
        batch_size * seq_len_q,
        num_heads,
        topk,
        q_pack=q_pack,
        seq_len_q=seq_len_q,
    )
    return q_pack, num_splits


def mx_mla_row_bytes(group_size: int = 32) -> int:
    if group_size == 32:
        return 288
    if group_size == 16:
        return 320
    raise ValueError(f"Unsupported group_size={group_size}; expected 16 or 32")


def choose_num_splits(
    num_q: int,
    num_heads: int,
    topk: int,
    num_sms: int = 104,
    *,
    q_pack: int = 1,
    seq_len_q: int = 1,
) -> int:
    head_groups = 1 if num_heads <= 8 else (num_heads + 15) // 16
    if q_pack == 2 and num_heads <= 8 and seq_len_q >= 2:
        q_ctas = (num_q // seq_len_q) * ((seq_len_q + 1) // 2)
    else:
        q_ctas = num_q
    base_ctas = max(1, q_ctas * head_groups)
    max_tiles = max(1, (topk + 15) // 16)
    # On 104-AP C550, this kernel uses ~11-13 KB LDS (3-4 CTAs/AP).
    # For small/medium batches, target 2 CTAs/AP (208 CTAs) to avoid extra
    # combine overhead. For base_ctas > num_sms (e.g. 128, 256), ns=1 creates
    # severe wave-tail imbalance (1.2-2.5 CTAs/AP); using ns=4 (when topk>=512)
    # cuts latency by 19-68%.
    if base_ctas <= num_sms:
        target = max(2 if topk >= 512 else 1, (num_sms * 2) // base_ctas)
    else:
        target = 4 if topk >= 512 else 2
    splits = min(16, target, max_tiles)
    return max(1, splits)


def _kv_cache_block_layout(
    kv_cache: torch.Tensor, row_bytes: int
) -> tuple[torch.Tensor, int, int, int]:
    """Return ``(cache_u8, total_slots, block_size, cache_stride_block_bytes)``."""
    cache_u8 = kv_cache.view(torch.uint8)
    if (
        cache_u8.ndim not in (2, 3)
        or cache_u8.shape[-1] != row_bytes
        or cache_u8.stride(-1) != 1
    ):
        raise ValueError(
            f"Invalid packed KV layout: {cache_u8.shape}, expected {row_bytes} bytes per row"
        )
    block_size = cache_u8.shape[1] if cache_u8.ndim == 3 else 1
    if (
        block_size < 1
        or cache_u8.stride(0) < block_size * row_bytes
        or cache_u8.stride(0) % 16
        or cache_u8.storage_offset() % 16
    ):
        raise ValueError("MX-MLA requires non-overlapping, 16-byte aligned pages")
    if cache_u8.ndim == 2:
        return cache_u8, cache_u8.shape[0], 1, cache_u8.stride(0)
    if cache_u8.ndim == 3:
        if cache_u8.stride(1) != row_bytes:
            raise ValueError("MX-MLA requires packed rows within a page")
        return (
            cache_u8,
            cache_u8.shape[0] * cache_u8.shape[1],
            cache_u8.shape[1],
            cache_u8.stride(0),
        )
    raise ValueError(f"Expected 2D or 3D kv_cache, got shape={tuple(cache_u8.shape)}")


def mx_mla_int4_write(
    kv_c: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    group_size: int = 32,
) -> None:
    """Quantize BF16 kv_c [T, 512] into MX-MLA-288 (g32) or MX-MLA-320 (g16) kv_cache."""
    row_bytes = mx_mla_row_bytes(group_size)
    assert kv_c.dtype == torch.bfloat16 and kv_c.ndim == 2 and kv_c.shape[1] == 512
    if kv_c.shape[0] == 0 or kv_cache.numel() == 0:
        return
    cache_u8, total_slots, block_size, cache_stride_block = _kv_cache_block_layout(
        kv_cache, row_bytes
    )
    if kv_c.stride(-1) != 1 or slot_mapping.numel() < kv_c.shape[0]:
        raise ValueError("Expected packed features and one slot per input row")
    slots = slot_mapping.reshape(-1)
    if slots.dtype != torch.int64 or not slots.is_contiguous():
        slots = slots.to(torch.int64).contiguous()
    lib = LIBRARY.load()
    stream = torch.cuda.current_stream(kv_c.device).cuda_stream
    rc = lib.launch_mx_mla_int4_write(
        kv_c.data_ptr(),
        cache_u8.data_ptr(),
        slots.data_ptr(),
        kv_c.shape[0],
        kv_c.stride(0),
        total_slots,
        block_size,
        cache_stride_block,
        group_size,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_mx_mla_int4_write failed with rc={rc}")


def mx_mla_int4_gather_upconvert(
    kv_cache: torch.Tensor,
    slot_indices: torch.Tensor,
    dst_bf16: torch.Tensor | None = None,
    group_size: int = 32,
) -> torch.Tensor:
    """Gather & upconvert MX-MLA-288/320 slots to BF16 [T, 512+]."""
    row_bytes = mx_mla_row_bytes(group_size)
    slots = slot_indices.reshape(-1)
    if slots.dtype != torch.int64 or not slots.is_contiguous():
        slots = slots.to(torch.int64).contiguous()
    n = slots.numel()
    if dst_bf16 is None:
        dst_bf16 = torch.empty((n, 512), dtype=torch.bfloat16, device=kv_cache.device)
    if (
        dst_bf16.dtype != torch.bfloat16
        or dst_bf16.ndim != 2
        or dst_bf16.shape[0] < n
        or dst_bf16.shape[1] < 512
        or dst_bf16.stride(1) != 1
        or dst_bf16.stride(0) < 512
    ):
        raise ValueError("Invalid gather destination")
    if n == 0 or kv_cache.numel() == 0:
        dst_bf16[:n, :512].zero_()
        return dst_bf16
    cache_u8, total_slots, block_size, cache_stride_block = _kv_cache_block_layout(
        kv_cache, row_bytes
    )
    lib = LIBRARY.load()
    stream = torch.cuda.current_stream(kv_cache.device).cuda_stream
    rc = lib.launch_mx_mla_int4_gather_upconvert(
        cache_u8.data_ptr(),
        dst_bf16.data_ptr(),
        slots.data_ptr(),
        n,
        dst_bf16.stride(0),
        total_slots,
        block_size,
        cache_stride_block,
        group_size,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_mx_mla_int4_gather_upconvert failed with rc={rc}")
    return dst_bf16


def mx_mla_int4_sparse_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    group_size: int = 32,
    num_splits: int | None = None,
    partial_o: torch.Tensor | None = None,
    partial_lse: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_lse: torch.Tensor | None = None,
    shared_indices: bool = False,
    force_q_pack: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wave64 Hybrid INT8/BF16-MMA Split-K Sparse Decode over MX-MLA-288/320 KV cache.

    Args:
        q: [num_q, H_q, 512+] BF16 (or [B, S_q, H_q, 512+] BF16; dims > 512 ignored)
        kv_cache: [blocks, rows, RowBytes] or [rows, RowBytes]; indices exclude page padding
        indices: [num_q, topk] int32, [B, S_q, topk] int32, or broadcast [B, 1, topk] int32
        shared_indices: If True (or if 3D indices has shape [B, 1, topk] for 4D q),
            tokens within each request share identical top-k indices, enabling
            M=16 Q-packing (2 queries x 8 heads per CTA) for H_q <= 8.
    Returns:
        (out, lse) matching q's leading shape with D_v = 512.
    """
    row_bytes = mx_mla_row_bytes(group_size)
    orig_ndim = q.ndim
    broadcast_idx = False
    if orig_ndim == 4:
        B, S_q, H_q, D = q.shape
        q_3d = q.reshape(B * S_q, H_q, D)
        if indices.ndim == 3 and indices.shape[0] == B and indices.shape[1] == 1:
            broadcast_idx = True
            idx_2d = indices.reshape(B, indices.shape[-1])
        else:
            idx_2d = indices.reshape(B * S_q, indices.shape[-1])
    elif orig_ndim == 3:
        B = q.shape[0]
        S_q = 1
        q_3d = q
        idx_2d = indices
        H_q = q.shape[1]
        D = q.shape[2]
    else:
        raise ValueError(f"Expected 3D or 4D q, got shape={tuple(q.shape)}")

    assert q_3d.dtype == torch.bfloat16 and D >= 512 and q_3d.stride(2) == 1
    cache_u8, total_slots, block_size, block_stride = _kv_cache_block_layout(
        kv_cache, row_bytes
    )
    if idx_2d.dtype != torch.int32 or not idx_2d.is_contiguous():
        idx_2d = idx_2d.to(torch.int32).contiguous()
    num_q = q_3d.shape[0]
    topk = idx_2d.shape[1]
    if broadcast_idx:
        if idx_2d.ndim != 2 or idx_2d.shape[0] != B:
            raise ValueError("Expected one broadcast index row per batch request")
        idx_stride_req = topk
    else:
        if idx_2d.ndim != 2 or idx_2d.shape[0] != num_q:
            raise ValueError("Expected one row of indices per query")
        idx_stride_req = S_q * topk

    arch = get_arch_info(q_3d.device)
    is_cg = bool(torch.cuda.is_current_stream_capturing())
    page_padded = (block_stride - block_size * row_bytes) > 0
    q_pack, selected_splits = select_mx_mla_int4_config(
        batch_size=B,
        seq_len_q=S_q,
        num_heads=H_q,
        topk=topk,
        group_size=group_size,
        orig_ndim=orig_ndim,
        shared_indices=shared_indices,
        broadcast_idx=broadcast_idx,
        page_stride_padded=page_padded,
        arch=arch.family,
        device_name=arch.device_name,
        is_cudagraph=is_cg,
        force_q_pack=force_q_pack,
    )
    if num_splits is None:
        num_splits = selected_splits

    dev = q_3d.device
    if out is None:
        out = torch.empty((num_q, H_q, 512), dtype=torch.bfloat16, device=dev)
    if out_lse is None:
        out_lse = torch.empty((num_q, H_q), dtype=torch.float32, device=dev)

    if num_q == 0:
        if orig_ndim == 4:
            return out.view(B, S_q, H_q, 512), out_lse.view(B, S_q, H_q)
        return out, out_lse

    if num_splits > 1:
        if partial_o is None:
            partial_o = torch.empty(
                (num_q, num_splits, H_q, 512), dtype=torch.float32, device=dev
            )
        if partial_lse is None:
            partial_lse = torch.empty(
                (num_q, num_splits, H_q), dtype=torch.float32, device=dev
            )
        po_ptr = partial_o.data_ptr()
        pl_ptr = partial_lse.data_ptr()
    else:
        po_ptr = 0
        pl_ptr = 0

    lib = LIBRARY.load()
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = lib.launch_mx_mla_int4_sparse_decode_v3(
        q_3d.data_ptr(),
        cache_u8.data_ptr(),
        idx_2d.data_ptr(),
        po_ptr,
        pl_ptr,
        out.data_ptr(),
        out_lse.data_ptr(),
        float(softmax_scale),
        num_q,
        H_q,
        topk,
        num_splits,
        q_3d.stride(0),
        q_3d.stride(1),
        total_slots,
        block_size,
        block_stride - block_size * row_bytes,
        group_size,
        q_pack,
        S_q,
        idx_stride_req,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_mx_mla_int4_sparse_decode_v3 failed with rc={rc}")

    if orig_ndim == 4:
        return out.view(B, S_q, H_q, 512), out_lse.view(B, S_q, H_q)
    return out, out_lse
