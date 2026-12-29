# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Standalone Fused KDA Decode Megakernel (conv1d + L2Norm + gate + recurrent + RMSNormGated)."""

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
    dtype_name,
    format_kda_shape_key,
    is_op_enabled,
    lookup_dispatch,
)

OP_NAME = "kda_decode_fused"
HEAD_DIM = 128
CONV_WIDTH = 4
MAX_T_SEQ = 8
# Pure-CUDAGraph verified win threshold on C550 (104 CUs):
#   - 3-in-1 Megakernel (1 CTA per (seq, head)) wins at N * H >= 80 (1.09x-1.26x)
#   - Split-V 2-kernel wins at plain decode T_seq == 1 (1.07x)
MIN_MK3IN1_CTAS = 80

_CSRC_ROOT = resolve_csrc_root()
_CSRC = _CSRC_ROOT / "linear_attn" / "kda_decode.cu"
_COMMON_INC = _CSRC_ROOT / "common"
_PREBUILT = Path(__file__).resolve().parent / "_kda_decode.so"


def _supports_state_abi(lib: ctypes.CDLL) -> bool:
    return all(
        hasattr(lib, name)
        for name in (
            "launch_fast_conv_kda_splitv_v3",
            "launch_fast_kda_megakernel_3in1_v3",
            "launch_fast_onorm_and_cs_update_v2",
        )
    )


def _check_launch(stage: str, rc: int) -> bool:
    # A failed second launch may already have modified recurrent state.
    # Replaying the unfused path would then advance it twice.
    if rc:
        raise RuntimeError(f"KDA {stage} launch failed (MACA rc={rc})")
    return True


def _configure(lib: ctypes.CDLL) -> ctypes.CDLL:
    # The extra state dtype argument changed the native ABI. Never bind a
    # prebuilt v2 entry point as v3, even when source hashes are unavailable.
    if not _supports_state_abi(lib):
        return lib
    lib.launch_fast_conv_kda_splitv_v3.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,  # state_is_bf16
        ctypes.c_void_p,
    ]
    lib.launch_fast_conv_kda_splitv_v3.restype = ctypes.c_int

    lib.launch_fast_onorm_and_cs_update_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.launch_fast_onorm_and_cs_update_v2.restype = ctypes.c_int

    lib.launch_fast_kda_megakernel_3in1_v3.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,  # state_is_bf16
        ctypes.c_void_p,
    ]
    lib.launch_fast_kda_megakernel_3in1_v3.restype = ctypes.c_int
    return lib


LIBRARY = KernelLibrary(
    OP_NAME,
    _CSRC,
    include_dirs=(_COMMON_INC,),
    prebuilt_path=_PREBUILT,
    configure_fn=_configure,
)


@lru_cache(maxsize=1)
def kda_source_version() -> str:
    """Return cached recursive SHA-256 hash of KDA native sources."""
    if _CSRC.is_file():
        return compute_source_hash(_CSRC, (_COMMON_INC,))
    return "prebuilt"


def select_kda_decode_mode(
    num_seqs: int,
    num_heads: int,
    t_seq: int,
    *,
    arch: str = "xcore1000",
    state_dtype: torch.dtype | str | None = None,
    is_spec: bool | None = None,
    is_cudagraph: bool = True,
    device_name: str | None = None,
) -> str | None:
    """Host-metadata-only CUDAGraph-safe exact-match routing policy.

    Looks up an exact, verified, version-bound dispatch entry keyed by
    (state_dtype, num_seqs, num_heads, t_seq, AR/MTP, Graph/Eager).
    Never extrapolates a global threshold from single winning points.
    On missing/stale/unverified tables or unmeasured shapes, falls back to the
    pre-#94 baseline dispatch (BF16 state -> original Triton path).
    """
    if num_seqs <= 0 or num_heads <= 0 or t_seq <= 0 or t_seq > MAX_T_SEQ:
        return None
    sd = dtype_name(state_dtype)
    if sd not in ("float32", "bfloat16"):
        return None
    spec_flag = (t_seq > 1) if is_spec is None else bool(is_spec)
    shape_key = format_kda_shape_key(
        num_seqs,
        num_heads,
        t_seq,
        state_dtype=sd,
        is_spec=spec_flag,
        is_cudagraph=is_cudagraph,
    )
    override = lookup_dispatch(
        OP_NAME,
        arch,
        f"state_{sd}",
        shape_key,
        expected_op_version=kda_source_version(),
        expected_device_name=device_name,
        require_verified=True,
    )
    if override is not None:
        backend = override.get("backend")
        if backend in ("mk3in1", "splitv"):
            return str(backend)
        if backend == "fallback":
            return None

    # Pre-#94 safe default dispatch: never blindly route unmeasured BF16 state
    # shapes to mk3in1 without a verified dispatch entry.
    if sd == "bfloat16":
        return None
    if num_seqs * num_heads >= MIN_MK3IN1_CTAS:
        return "mk3in1"
    if t_seq == 1 and not spec_flag:
        return "splitv"
    return None


def can_use_kda_decode_fused(
    qkv_raw: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    beta: torch.Tensor,
    o_norm_w: torch.Tensor,
    h_state: torch.Tensor,
    state_indices: torch.Tensor,
    conv_indices: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    num_seqs: int,
    t_seq: int,
    num_heads: int,
    is_spec: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    num_accepted: torch.Tensor | None = None,
    force_mode: str | None = None,
) -> bool:
    """Host-metadata-only eligibility check (100% CUDAGraph-safe)."""
    if not is_op_enabled(OP_NAME):
        return debug_reject(OP_NAME, "disabled_by_env")
    if not qkv_raw.is_cuda:
        return debug_reject(OP_NAME, "non_cuda")
    arch = get_arch_info(qkv_raw.device)
    if not arch.is_xcore1000:
        return debug_reject(OP_NAME, "requires_xcore1000")
    is_cg = bool(torch.cuda.is_current_stream_capturing())
    mode = force_mode or select_kda_decode_mode(
        num_seqs,
        num_heads,
        t_seq,
        arch=arch.family,
        state_dtype=h_state.dtype,
        is_spec=is_spec,
        is_cudagraph=is_cg,
        device_name=arch.device_name,
    )
    if mode is None:
        return debug_reject(OP_NAME, "outside_win_envelope")
    expected_qkv_dim = 3 * num_heads * HEAD_DIM
    if (
        qkv_raw.ndim != 2
        or qkv_raw.dtype != torch.bfloat16
        or qkv_raw.stride(1) != 1
        or qkv_raw.shape[1] != expected_qkv_dim
        or conv_state.ndim != 3
        or conv_state.dtype != torch.bfloat16
        or conv_weight.ndim != 2
        or conv_weight.dtype != torch.bfloat16
        or conv_weight.shape != (expected_qkv_dim, CONV_WIDTH)
        or not conv_weight.is_contiguous()
        or g1.dtype != torch.bfloat16
        or not g1.is_contiguous()
        or g2.dtype != torch.bfloat16
        or not g2.is_contiguous()
        or beta.dtype != torch.bfloat16
        or o_norm_w.dtype != torch.bfloat16
        or not o_norm_w.is_contiguous()
        or o_norm_w.numel() != HEAD_DIM
        or h_state.dtype not in (torch.float32, torch.bfloat16)
        or h_state.shape[-2:] != (HEAD_DIM, HEAD_DIM)
        or state_indices.dtype != torch.int32
        or conv_indices.dtype != torch.int32
        or a_log.dtype != torch.float32
        or dt_bias.dtype != torch.bfloat16
    ):
        return debug_reject(OP_NAME, "layout_mismatch")
    if is_spec and state_indices.ndim != 2:
        return debug_reject(OP_NAME, "spec_state_indices_ndim")
    if cu_seqlens is not None and (
        cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_contiguous()
    ):
        return debug_reject(OP_NAME, "cu_seqlens_dtype_or_layout")
    if num_accepted is not None and (
        num_accepted.dtype != torch.int32 or not num_accepted.is_contiguous()
    ):
        return debug_reject(OP_NAME, "num_accepted_dtype_or_layout")
    return True


def try_kda_decode_fused(
    qkv_raw: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    beta: torch.Tensor,
    o_norm_w: torch.Tensor,
    o_out: torch.Tensor,
    h_state: torch.Tensor,
    state_indices: torch.Tensor,
    conv_indices: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    num_seqs: int,
    t_seq: int,
    num_heads: int,
    scale: float,
    lower_bound: float = -5.0,
    eps: float = 1e-6,
    cu_seqlens: torch.Tensor | None = None,
    num_accepted: torch.Tensor | None = None,
    is_spec: bool = False,
    o_mid_scratch: torch.Tensor | None = None,
    force_mode: str | None = None,
) -> bool:
    """Run C550 fused KDA decode (3-in-1 Megakernel or Split-V 2-kernel)."""
    if not can_use_kda_decode_fused(
        qkv_raw,
        conv_state,
        conv_weight,
        g1,
        g2,
        beta,
        o_norm_w,
        h_state,
        state_indices,
        conv_indices,
        a_log,
        dt_bias,
        num_seqs=num_seqs,
        t_seq=t_seq,
        num_heads=num_heads,
        is_spec=is_spec,
        cu_seqlens=cu_seqlens,
        num_accepted=num_accepted,
        force_mode=force_mode,
    ):
        return False
    lib = LIBRARY.load()
    if lib is None or not _supports_state_abi(lib):
        return debug_reject(OP_NAME, "library_unavailable_or_stale")

    arch = get_arch_info(qkv_raw.device)
    is_cg = bool(torch.cuda.is_current_stream_capturing())
    mode = force_mode or select_kda_decode_mode(
        num_seqs,
        num_heads,
        t_seq,
        arch=arch.family,
        state_dtype=h_state.dtype,
        is_spec=is_spec,
        is_cudagraph=is_cg,
        device_name=arch.device_name,
    )
    state_is_bf16 = 1 if h_state.dtype == torch.bfloat16 else 0
    stream = torch.cuda.current_stream(qkv_raw.device).cuda_stream
    s_seq, s_tok = (
        (int(state_indices.stride(0)), 0)
        if state_indices.ndim == 1
        else (int(state_indices.stride(0)), int(state_indices.stride(1)))
    )
    conv_idx_stride = int(conv_indices.stride(0))
    beta_stride_t = int(beta.stride(1)) if beta.ndim == 3 else int(beta.stride(0))
    cu_ptr = cu_seqlens.data_ptr() if cu_seqlens is not None else 0
    acc_ptr = num_accepted.data_ptr() if num_accepted is not None else 0

    if mode == "mk3in1":
        rc = lib.launch_fast_kda_megakernel_3in1_v3(
            qkv_raw.data_ptr(),
            conv_state.data_ptr(),
            conv_weight.data_ptr(),
            g1.data_ptr(),
            g2.data_ptr(),
            beta.data_ptr(),
            o_norm_w.data_ptr(),
            o_out.data_ptr(),
            h_state.data_ptr(),
            cu_ptr,
            state_indices.data_ptr(),
            conv_indices.data_ptr(),
            acc_ptr,
            a_log.data_ptr(),
            dt_bias.data_ptr(),
            float(scale),
            float(lower_bound),
            float(eps),
            int(num_seqs),
            int(t_seq),
            int(num_heads),
            int(qkv_raw.stride(0)),
            beta_stride_t,
            int(conv_state.stride(0)),
            int(conv_state.stride(1)),
            int(conv_state.stride(2)),
            int(h_state.stride(0)),
            s_seq,
            s_tok,
            conv_idx_stride,
            1 if is_spec else 0,
            1,  # cfg_id=1: HW32xR4 (1024t)
            1,  # nt_store=1
            state_is_bf16,
            stream,
        )
        return _check_launch("mk3in1", rc)

    # Split-V 2-kernel path (plain decode T=1, or BF16 state small-batch MTP T=1..8)
    o_mid = o_mid_scratch if o_mid_scratch is not None else torch.empty_like(o_out)
    rc1 = lib.launch_fast_conv_kda_splitv_v3(
        qkv_raw.data_ptr(),
        conv_state.data_ptr(),
        conv_weight.data_ptr(),
        g1.data_ptr(),
        beta.data_ptr(),
        o_mid.data_ptr(),
        h_state.data_ptr(),
        cu_ptr,
        state_indices.data_ptr(),
        conv_indices.data_ptr(),
        acc_ptr,
        a_log.data_ptr(),
        dt_bias.data_ptr(),
        float(scale),
        float(lower_bound),
        int(num_seqs),
        int(t_seq),
        int(num_heads),
        int(qkv_raw.stride(0)),
        beta_stride_t,
        int(conv_state.stride(0)),
        int(conv_state.stride(1)),
        int(conv_state.stride(2)),
        int(h_state.stride(0)),
        s_seq,
        s_tok,
        conv_idx_stride,
        1 if is_spec else 0,
        0,  # cfg_id=0: SV0_4x1
        1,  # nt_store=1
        state_is_bf16,
        stream,
    )
    _check_launch("splitv", rc1)
    num_rows = o_mid.numel() // HEAD_DIM
    rc2 = lib.launch_fast_onorm_and_cs_update_v2(
        o_mid.data_ptr(),
        g2.data_ptr(),
        o_norm_w.data_ptr(),
        o_out.data_ptr(),
        int(num_rows),
        float(eps),
        qkv_raw.data_ptr(),
        conv_state.data_ptr(),
        cu_ptr,
        conv_indices.data_ptr(),
        acc_ptr,
        int(num_seqs),
        int(t_seq),
        int(qkv_raw.shape[1]),
        int(qkv_raw.stride(0)),
        int(conv_state.stride(0)),
        int(conv_state.stride(1)),
        int(conv_state.stride(2)),
        conv_idx_stride,
        1 if is_spec else 0,
        stream,
    )
    return _check_launch("norm/update", rc2)
