# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Standalone Multi-CTA Split-L Exact Wave64 Radix Top-K for MetaX C550."""

from __future__ import annotations

import ctypes
from pathlib import Path

import torch

from kernvane_kernels.runtime.arch import get_arch_info
from kernvane_kernels.runtime.jit import KernelLibrary, resolve_csrc_root
from kernvane_kernels.runtime.policy import (
    debug_reject,
    get_op_policy_param,
    is_op_enabled,
    lookup_dispatch,
)

OP_NAME = "wave64_radix_topk"
NUM_BINS_11 = 2048
META_STRIDE = 8
TIE_CAP = 8192

_CSRC_ROOT = resolve_csrc_root()
_CSRC = _CSRC_ROOT / "attention" / "wave64_radix_topk.cu"
_COMMON_INC = _CSRC_ROOT / "common"
_PREBUILT = Path(__file__).resolve().parent / "_wave64_radix_topk.so"

# Per-device reusable scratchpool (CUDAGraph-safe: grows monotonically,
# g_hist is zeroed in-place by Pass 2 so replays are 100% stateless).
_WORKSPACE: dict[
    int, tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def _configure(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.launch_wave64_radix_topk_decode.argtypes = [
        ctypes.c_void_p,  # logits_ptr
        ctypes.c_void_p,  # seq_lens_ptr
        ctypes.c_void_p,  # out_idx_ptr
        ctypes.c_void_p,  # g_hist_ptr
        ctypes.c_void_p,  # g_meta_ptr
        ctypes.c_void_p,  # tie_keys_ptr
        ctypes.c_void_p,  # tie_idx_ptr
        ctypes.c_int64,  # logits_stride
        ctypes.c_int64,  # out_stride
        ctypes.c_int,  # rows
        ctypes.c_int,  # max_cols
        ctypes.c_int,  # topk
        ctypes.c_int,  # width
        ctypes.c_int,  # next_n
        ctypes.c_int,  # ctx_2d
        ctypes.c_int,  # tie_cap
        ctypes.c_int,  # num_sms
        ctypes.c_int,  # skip_hist
        ctypes.c_void_p,  # stream
    ]
    lib.launch_wave64_radix_topk_decode.restype = ctypes.c_int

    lib.launch_wave64_radix_topk_with_blkmax.argtypes = [
        ctypes.c_void_p,  # logits_ptr
        ctypes.c_void_p,  # block_max_ptr
        ctypes.c_void_p,  # seq_lens_ptr
        ctypes.c_void_p,  # out_idx_ptr
        ctypes.c_void_p,  # g_hist_ptr
        ctypes.c_void_p,  # g_meta_ptr
        ctypes.c_void_p,  # tie_keys_ptr
        ctypes.c_void_p,  # tie_idx_ptr
        ctypes.c_int64,  # logits_stride
        ctypes.c_int64,  # bmax_stride
        ctypes.c_int64,  # out_stride
        ctypes.c_int,  # rows
        ctypes.c_int,  # max_cols
        ctypes.c_int,  # topk
        ctypes.c_int,  # width
        ctypes.c_int,  # next_n
        ctypes.c_int,  # ctx_2d
        ctypes.c_int,  # tie_cap
        ctypes.c_int,  # num_sms
        ctypes.c_void_p,  # stream
    ]
    lib.launch_wave64_radix_topk_with_blkmax.restype = ctypes.c_int
    return lib


LIBRARY = KernelLibrary(
    OP_NAME,
    _CSRC,
    include_dirs=(_COMMON_INC,),
    prebuilt_path=_PREBUILT,
    configure_fn=_configure,
)


def _get_workspace(
    device: torch.device, rows: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    entry = _WORKSPACE.get(dev_idx)
    if entry is not None and entry[0] >= rows:
        return entry[1], entry[2], entry[3], entry[4]
    # Never allocate module-global workspace tensors inside a CUDAGraph capture:
    # tensors allocated inside one graph's private memory pool become invalid or
    # aliased when replayed from other graphs!
    if torch.cuda.is_current_stream_capturing():
        return None
    cap_rows = max(rows, 256)
    g_hist = torch.zeros((cap_rows, NUM_BINS_11), dtype=torch.int32, device=device)
    g_meta = torch.zeros((cap_rows, META_STRIDE), dtype=torch.int32, device=device)
    tie_keys = torch.empty((cap_rows, TIE_CAP), dtype=torch.int32, device=device)
    tie_idx = torch.empty((cap_rows, TIE_CAP), dtype=torch.int32, device=device)
    _WORKSPACE[dev_idx] = (cap_rows, g_hist, g_meta, tie_keys, tie_idx)
    return g_hist, g_meta, tie_keys, tie_idx


MAX_POLICY_ROWS = 16
MIN_POLICY_COLS = 32768


def can_use_wave64_radix_topk(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    out_indices: torch.Tensor,
    topk: int,
    next_n: int = 1,
    *,
    max_seq_len: int | None = None,
    force: bool = False,
) -> bool:
    """Host-metadata-only eligibility check (100% CUDAGraph-safe)."""
    if not is_op_enabled(OP_NAME):
        return debug_reject(OP_NAME, "disabled_by_env")
    if not logits.is_cuda:
        return debug_reject(OP_NAME, "non_cuda")
    arch = get_arch_info(logits.device)
    if not arch.is_xcore1000:
        return debug_reject(OP_NAME, "requires_xcore1000")
    if (
        logits.ndim != 2
        or logits.dtype != torch.float32
        or logits.stride(1) != 1
        or out_indices.ndim != 2
        or out_indices.dtype != torch.int32
        or out_indices.stride(1) != 1
        or seq_lens.dtype != torch.int32
        or not seq_lens.is_contiguous()
        or topk <= 0
        or next_n <= 0
    ):
        return debug_reject(OP_NAME, "layout_mismatch")
    rows, max_cols = logits.shape
    if (
        rows <= 0
        or max_cols <= 0
        or out_indices.shape[0] < rows
        or out_indices.shape[1] < topk
    ):
        return debug_reject(OP_NAME, "shape_mismatch")
    # Eagerly pre-allocate persistent workspace outside CUDAGraph capture so
    # subsequent CUDAGraph captures share a valid, non-graph-pool buffer.
    if not torch.cuda.is_current_stream_capturing():
        _get_workspace(logits.device, max(rows, MAX_POLICY_ROWS))
    eff_cols = (
        min(max_cols, max_seq_len)
        if max_seq_len is not None and max_seq_len > 0
        else max_cols
    )
    if not force:
        override = lookup_dispatch(
            OP_NAME,
            arch.family,
            "float32",
            f"rows={rows},cols={eff_cols},topk={topk}",
        )
        if override is not None:
            if override.get("backend") == "fallback":
                return debug_reject(OP_NAME, "autotune_fallback")
        else:
            max_rows = int(
                get_op_policy_param(OP_NAME, arch.family, "max_rows", MAX_POLICY_ROWS)
            )
            min_cols = int(
                get_op_policy_param(OP_NAME, arch.family, "min_cols", MIN_POLICY_COLS)
            )
            if rows > max_rows or eff_cols < min_cols:
                return debug_reject(OP_NAME, "outside_win_envelope")
    if seq_lens.ndim not in (1, 2):
        return debug_reject(OP_NAME, "seq_lens_ndim")
    if seq_lens.numel() != rows and seq_lens.numel() * next_n < rows:
        return debug_reject(OP_NAME, "seq_lens_too_small")
    return True


def try_wave64_radix_topk(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    out_indices: torch.Tensor,
    topk: int,
    *,
    next_n: int = 1,
    max_seq_len: int | None = None,
    force: bool = False,
) -> bool:
    """Run exact multi-CTA Split-L Wave64 Radix Top-K if eligible, else False."""
    if not can_use_wave64_radix_topk(
        logits,
        seq_lens,
        out_indices,
        topk,
        next_n,
        max_seq_len=max_seq_len,
        force=force,
    ):
        return False
    lib = LIBRARY.load()
    if lib is None:
        return debug_reject(OP_NAME, "library_unavailable")

    rows, max_cols = logits.shape
    ws = _get_workspace(logits.device, rows)
    if ws is None:
        return debug_reject(OP_NAME, "workspace_unavailable_in_capture")
    g_hist, g_meta, tie_keys, tie_idx = ws
    ctx_2d = 1 if seq_lens.numel() == rows else 0
    num_sms = get_arch_info(logits.device).num_sms
    stream = torch.cuda.current_stream(logits.device).cuda_stream

    rc = lib.launch_wave64_radix_topk_decode(
        logits.data_ptr(),
        seq_lens.data_ptr(),
        out_indices.data_ptr(),
        g_hist.data_ptr(),
        g_meta.data_ptr(),
        tie_keys.data_ptr(),
        tie_idx.data_ptr(),
        int(logits.stride(0)),
        int(out_indices.stride(0)),
        int(rows),
        int(max_cols),
        int(topk),
        int(out_indices.shape[1]),
        int(next_n),
        int(ctx_2d),
        int(TIE_CAP),
        int(num_sms),
        0,
        stream,
    )
    if rc != 0:
        return debug_reject(OP_NAME, f"launch_rc_{rc}")
    return True
