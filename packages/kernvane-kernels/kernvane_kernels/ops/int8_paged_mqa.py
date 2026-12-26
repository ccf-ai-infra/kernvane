# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Standalone DeepGEMM-compatible INT8 Paged MQA Logits operator (C550 xcore1000)."""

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
    debug_reject,
    format_int8_paged_mqa_shape_key,
    is_op_enabled,
    lookup_dispatch,
)

OP_NAME = "int8_paged_mqa"
MAX_ROWS = 256

_CSRC_ROOT = resolve_csrc_root()
_CSRC = _CSRC_ROOT / "attention" / "int8_paged_mqa.cu"
_COMMON_INC = _CSRC_ROOT / "common"
_PREBUILT = Path(__file__).resolve().parent / "_int8_paged_mqa.so"


def _configure(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.launch_fast_int8_paged_mqa_logits_v4.argtypes = [
        ctypes.c_void_p,  # q_ptr
        ctypes.c_void_p,  # kv_cache_ptr
        ctypes.c_void_p,  # weights_ptr
        ctypes.c_void_p,  # context_lens
        ctypes.c_void_p,  # block_table
        ctypes.c_void_p,  # req_indices
        ctypes.c_void_p,  # logits_ptr
        ctypes.c_int,  # B
        ctypes.c_int,  # next_n
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # num_kv_blocks
        ctypes.c_int,  # bt_stride_0
        ctypes.c_int,  # weights_stride_0
        ctypes.c_int64,  # kv_stride_0_bytes
        ctypes.c_int,  # max_context_len
        ctypes.c_int,  # ctx_2d
        ctypes.c_int,  # clean_logits
        ctypes.c_int,  # num_sms
        ctypes.c_void_p,  # stream
    ]
    lib.launch_fast_int8_paged_mqa_logits_v4.restype = ctypes.c_int
    return lib


LIBRARY = KernelLibrary(
    OP_NAME,
    _CSRC,
    include_dirs=(_COMMON_INC,),
    prebuilt_path=_PREBUILT,
    configure_fn=_configure,
)


@lru_cache(maxsize=1)
def int8_paged_mqa_source_version() -> str:
    """Return cached recursive SHA-256 hash of int8_paged_mqa native sources."""
    if _CSRC.is_file():
        return compute_source_hash(_CSRC, (_COMMON_INC,))
    return "prebuilt"


def can_use_int8_paged_mqa_logits(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    *,
    indices: torch.Tensor | None = None,
) -> bool:
    """Host-metadata-only eligibility check (100% CUDAGraph-safe)."""
    if not is_op_enabled(OP_NAME):
        return debug_reject(OP_NAME, "disabled_by_env")
    if not q.is_cuda:
        return debug_reject(OP_NAME, "non_cuda")
    arch = get_arch_info(q.device)
    if not arch.is_xcore1000:
        return debug_reject(OP_NAME, "requires_xcore1000")
    if (
        max_model_len <= 0
        or q.ndim != 4
        or q.dtype != torch.int8
        or not q.is_contiguous()
        or kv_cache.ndim != 4
        or kv_cache.dtype not in (torch.uint8, torch.int8)
        or kv_cache.shape[1] != 64
        or kv_cache.shape[2] != 1
        or kv_cache.shape[3] != 132
        or kv_cache.stride(-1) != 1
        or kv_cache.stride(1) != 132
        or weights.ndim != 2
        or weights.stride(-1) != 1
        or weights.dtype not in (torch.float32, torch.bfloat16)
        or context_lens.dtype != torch.int32
        or not context_lens.is_contiguous()
        or block_tables.ndim != 2
        or block_tables.dtype != torch.int32
        or block_tables.stride(-1) != 1
    ):
        return debug_reject(OP_NAME, "layout_mismatch")

    batch_size, next_n, num_heads, head_dim = q.shape
    rows = batch_size * next_n
    if (
        num_heads not in (32, 64)
        or head_dim != 128
        or rows <= 0
        or rows > MAX_ROWS
        or weights.shape[0] < rows
        or weights.shape[1] != num_heads
        or block_tables.shape[0] < batch_size
    ):
        return debug_reject(OP_NAME, "shape_bounds")

    is_cg = (
        bool(torch.cuda.is_current_stream_capturing())
        if torch.cuda.is_available()
        else False
    )
    padded_kv = int(kv_cache.stride(0)) > int(kv_cache.shape[1] * kv_cache.shape[3])
    shape_key = format_int8_paged_mqa_shape_key(
        num_heads,
        batch_size,
        next_n,
        max_model_len,
        varlen=(indices is not None),
        padded_kv_stride=padded_kv,
        clean_logits=False,
        is_cudagraph=is_cg,
    )
    override = lookup_dispatch(
        OP_NAME,
        arch.family,
        "int8",
        shape_key,
        expected_op_version=int8_paged_mqa_source_version(),
        expected_device_name=arch.device_name,
        require_verified=True,
    )
    if override is not None and override.get("backend") == "fallback":
        return debug_reject(OP_NAME, "autotune_fallback")

    if indices is not None:
        return (
            indices.is_cuda
            and indices.ndim == 1
            and indices.dtype == torch.int32
            and indices.is_contiguous()
            and indices.numel() >= rows
            and next_n == 1
            and context_lens.numel() >= rows
        )
    return next_n >= 2


def try_int8_paged_mqa_logits(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    *,
    clean_logits: bool = False,
    indices: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Execute native C550 INT8 paged MQA logits or return ``None`` for fallback."""
    if not can_use_int8_paged_mqa_logits(
        q, kv_cache, weights, context_lens, block_tables, max_model_len, indices=indices
    ):
        return None
    lib = LIBRARY.load()
    if lib is None:
        return None

    batch_size, next_n, num_heads, _ = q.shape
    rows = batch_size * next_n
    logits = torch.empty((rows, max_model_len), device=q.device, dtype=torch.float32)
    if clean_logits:
        logits.fill_(float("-inf"))

    weights_f32 = weights if weights.dtype == torch.float32 else weights.float()
    kv_i8 = kv_cache.view(torch.int8)
    arch = get_arch_info(q.device)

    rc = lib.launch_fast_int8_paged_mqa_logits_v4(
        q.data_ptr(),
        kv_i8.data_ptr(),
        weights_f32.data_ptr(),
        context_lens.data_ptr(),
        block_tables.data_ptr(),
        indices.data_ptr() if indices is not None else 0,
        logits.data_ptr(),
        batch_size,
        next_n,
        num_heads,
        kv_i8.shape[0],
        block_tables.stride(0),
        weights_f32.stride(0),
        kv_i8.stride(0),
        max_model_len,
        1 if context_lens.ndim == 2 else 0,
        1 if clean_logits else 0,
        arch.num_sms,
        torch.cuda.current_stream(q.device).cuda_stream,
    )
    return logits if rc == 0 else None


def int8_paged_mqa_logits(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    *,
    clean_logits: bool = False,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Strict entrypoint raising ``RuntimeError`` if inputs or hardware are unsupported."""
    out = try_int8_paged_mqa_logits(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        max_model_len,
        clean_logits=clean_logits,
        indices=indices,
    )
    if out is None:
        raise RuntimeError(
            "kernvane_kernels.int8_paged_mqa_logits: unsupported shape/dtype/device "
            "(set KERNVANE_KERNELS_DEBUG=1 for rejection details)"
        )
    return out
