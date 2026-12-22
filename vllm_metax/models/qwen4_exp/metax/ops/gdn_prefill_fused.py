# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Strictly 0-bit-diff Fused causal_conv1d_fwd + post_conv_prep for Qwen4 GDN prefill.

Replaces causal_conv1d_fn (BLOCK_M=8, BLOCK_N=256) + fused_post_conv_prep (268MB conv_out
HBM roundtrip + 30 extra Triton launches) with a single 128-bit coalesced [16, 128] kernel
matching both kernels' exact BF16*BF16->FP32 accumulation, SiLU->BF16 rounding, and [16, 128]
num_warps=4 L2-norm reduction order (0 bit diffs across all shapes and seqlen >= 1).
"""

from __future__ import annotations

import os

import numpy as np
import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

_F2_PINNED_SLOTS = 8
_F2_PINNED_RING: list[torch.Tensor | None] = [None] * _F2_PINNED_SLOTS
_F2_PINNED_EVENTS: list[torch.cuda.Event | None] = [None] * _F2_PINNED_SLOTS
_F2_PINNED_IDX = 0

_F2_V2_RESOLVED = False
_F2_V2_FN = None
_F2_V3_FN = None
_F2_V4_FN = None
_F2_V3_ENABLED = os.environ.get("VLLM_METAX_GDN_F2_C550_V3", "1") != "0"
_F2_V4_ENABLED = os.environ.get("VLLM_METAX_GDN_F2_C550_V4", "1") != "0"
_F2_V3_FAST_RCP = os.environ.get("VLLM_METAX_GDN_F2_V3_FAST_RCP", "0") == "1"
_F2_SCRATCH_MAX_L = 4096
_F2_SCRATCH: dict[
    tuple[torch.dtype, torch.device],
    tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


def _get_f2_v2_fn():
    global _F2_V2_RESOLVED, _F2_V2_FN, _F2_V3_FN, _F2_V4_FN
    if not _F2_V2_RESOLVED:
        from vllm_metax.ops.c550_qwen4_ops import (
            get_gdn_prefill_c550_ops,
        )

        gdn_ext = get_gdn_prefill_c550_ops()
        if gdn_ext is not None:
            _F2_V2_FN = getattr(gdn_ext, "fused_conv1d_post_conv_f2_v2_c550", None)
            _F2_V3_FN = getattr(gdn_ext, "fused_conv1d_post_conv_f2_v3_c550", None)
            _F2_V4_FN = getattr(gdn_ext, "fused_conv1d_post_conv_f2_v4_c550", None)
        _F2_V2_RESOLVED = True
    return _F2_V2_FN


def _alloc_f2_outputs(
    L: int, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        L <= _F2_SCRATCH_MAX_L
        and os.environ.get("VLLM_METAX_GDN_F2_SCRATCH", "1") != "0"
        and not torch.cuda.is_current_stream_capturing()
        and not torch.compiler.is_compiling()
    ):
        key = (dtype, device)
        entry = _F2_SCRATCH.get(key)
        if entry is None or entry[0] < L:
            cap_L = min(_F2_SCRATCH_MAX_L, max(L, 512))
            entry = (
                cap_L,
                torch.empty((cap_L, 16, 128), dtype=dtype, device=device),
                torch.empty((cap_L, 16, 128), dtype=dtype, device=device),
                torch.empty((cap_L, 32, 128), dtype=dtype, device=device),
                torch.empty((cap_L, 32), dtype=torch.float32, device=device),
                torch.empty((cap_L, 32), dtype=torch.float32, device=device),
            )
            _F2_SCRATCH[key] = entry
        _, qb, kb, vb, gb, bb = entry
        return qb[:L], kb[:L], vb[:L], gb[:L], bb[:L]
    return (
        torch.empty((L, 16, 128), dtype=dtype, device=device),
        torch.empty((L, 16, 128), dtype=dtype, device=device),
        torch.empty((L, 32, 128), dtype=dtype, device=device),
        torch.empty((L, 32), dtype=torch.float32, device=device),
        torch.empty((L, 32), dtype=torch.float32, device=device),
    )


def _get_pinned_i32(n: int, device: torch.device) -> tuple[torch.Tensor, int]:
    """Acquire a pinned staging slice, synchronizing its prior async H2D if still active."""
    global _F2_PINNED_IDX
    want_pinned = device.type == "cuda"
    if want_pinned and torch.cuda.is_current_stream_capturing():
        return (
            torch.empty(n, dtype=torch.int32, pin_memory=torch.cuda.is_available()),
            -1,
        )
    slot = _F2_PINNED_IDX
    _F2_PINNED_IDX = (slot + 1) % _F2_PINNED_SLOTS
    ev = _F2_PINNED_EVENTS[slot]
    if ev is not None and not ev.query():
        ev.synchronize()
    buf = _F2_PINNED_RING[slot]
    if buf is None or buf.numel() < n or (want_pinned and not buf.is_pinned()):
        buf = torch.empty(max(n, 2048), dtype=torch.int32, pin_memory=want_pinned)
        _F2_PINNED_RING[slot] = buf
    return buf[:n], slot


def _record_f2_pinned_slot_event(slot: int, device: torch.device) -> None:
    if slot < 0 or device.type != "cuda" or torch.cuda.is_current_stream_capturing():
        return
    ev = _F2_PINNED_EVENTS[slot]
    if ev is None:
        ev = torch.cuda.Event()
        _F2_PINNED_EVENTS[slot] = ev
    ev.record(torch.cuda.current_stream(device))


def build_gdn_f2_plan(
    q_lens_cpu: list[int] | np.ndarray, device: torch.device
) -> tuple[int, int, torch.Tensor, torch.Tensor] | None:
    """Build (num_chunks, BLOCK_M, batch_ptr_gpu, chunk_off_gpu) on CPU with 1 pinned H2D copy."""
    if os.environ.get("VLLM_METAX_GDN_FUSED_CONV_POST", "1") == "0":
        return None
    if len(q_lens_cpu) == 0:
        return None
    total_toks = int(sum(int(x) for x in q_lens_cpu))
    f2_min_len = int(os.environ.get("VLLM_METAX_GDN_F2_MIN_LEN", "1"))
    if total_toks < f2_min_len:
        return None
    if os.environ.get("VLLM_METAX_GDN_F2_C550_V2", "1") != "0":
        block_m = 64 if (_F2_V4_ENABLED and total_toks >= 4096) else 16
    elif total_toks >= 6144:
        block_m = 64
    elif total_toks >= 2048:
        block_m = 32
    else:
        block_m = 16

    batch_ids: list[int] = []
    chunk_offs: list[int] = []
    for r, sl in enumerate(q_lens_cpu):
        s_int = int(sl)
        if s_int <= 0:
            continue
        n_c = (s_int + block_m - 1) // block_m
        batch_ids.extend([r] * n_c)
        chunk_offs.extend(range(n_c))
    n_chunks = len(batch_ids)
    if n_chunks == 0:
        return None

    n_chunks_aligned = (n_chunks + 3) & ~3
    flat_cpu, pin_slot = _get_pinned_i32(n_chunks_aligned * 2, device)
    flat_np = flat_cpu.numpy()
    flat_np[:n_chunks] = batch_ids
    flat_np[n_chunks_aligned : n_chunks_aligned + n_chunks] = chunk_offs
    flat_gpu = (
        flat_cpu.clone()
        if device.type == "cpu"
        else flat_cpu.to(device=device, non_blocking=True)
    )
    _record_f2_pinned_slot_event(pin_slot, device)
    return (
        n_chunks,
        block_m,
        flat_gpu[:n_chunks],
        flat_gpu[n_chunks_aligned : n_chunks_aligned + n_chunks],
    )


# Only scalar-read 1D metadata pointers go in do_not_specialize so mixed-batch
# slices (e.g. has_initial_state[7:], cache_indices[7:]) never explode Triton
# pointer-divisibility specializations; ALL data tensors and stride_* stay
# fully specialized for 128-bit dwordx4 vectorization.
@triton.jit(
    do_not_specialize=[
        "cache_indices_ptr",
        "has_initial_state_ptr",
        "query_start_loc_ptr",
        "batch_ptr",
        "token_chunk_offset_ptr",
    ]
)
def _fused_conv1d_post_conv_f2_kernel(
    x_ptr,  # [L, 8192] bf16
    w_ptr,  # [8192, 4] bf16
    conv_states_ptr,  # [num_slots, 8192, 3] bf16 (arbitrary strides)
    cache_indices_ptr,  # [N] int32
    has_initial_state_ptr,  # [N] bool
    query_start_loc_ptr,  # [N + 1] int32
    batch_ptr,  # [num_chunks] int32
    token_chunk_offset_ptr,  # [num_chunks] int32
    a_ptr,  # [L, 32]
    b_ptr,  # [L, 32]
    A_log_ptr,  # [32]
    dt_bias_ptr,  # [32]
    q_ptr,  # [L, 16, 128]
    k_ptr,  # [L, 16, 128]
    v_ptr,  # [L, 32, 128]
    g_ptr,  # [L, 32] fp32
    beta_ptr,  # [L, 32] fp32
    stride_x_tok,
    stride_w_dim,
    stride_w_width,
    stride_istate_seq,
    stride_istate_dim,
    stride_istate_tok,
    stride_a_tok,
    stride_b_tok,
    stride_q_tok,
    stride_k_tok,
    stride_v_tok,
    pad_slot_id: tl.constexpr,
    null_block_id: tl.constexpr,
    HAS_NULL_BLOCK: tl.constexpr,
    APPLY_L2NORM: tl.constexpr,
    L2NORM_EPS: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    idx_chunk = tl.program_id(0)
    idx_blk = tl.program_id(1)  # 0=Q, 1=K, 2=V[0:16]+g/b, 3=V[16:32]+g/b

    idx_seq = tl.load(batch_ptr + idx_chunk)
    if idx_seq == pad_slot_id:
        return
    chunk_offset = tl.load(token_chunk_offset_ptr + idx_chunk)
    cache_idx = tl.load(cache_indices_ptr + idx_seq)
    if cache_idx == pad_slot_id:
        return
    if HAS_NULL_BLOCK:
        if cache_idx == null_block_id:
            return

    seq_start = tl.load(query_start_loc_ptr + idx_seq).to(tl.int64)
    seq_end = tl.load(query_start_loc_ptr + idx_seq + 1).to(tl.int64)
    seqlen = seq_end - seq_start
    token_offset = chunk_offset.to(tl.int64) * BLOCK_M
    if token_offset >= seqlen:
        return
    segment_len = tl.minimum(BLOCK_M, seqlen - token_offset)

    h16 = tl.arange(0, 16)[:, None]
    d128 = tl.arange(0, 128)[None, :]
    local_off = h16 * 128 + d128
    feat_off = idx_blk * 2048 + local_off

    x_base = x_ptr + seq_start * stride_x_tok + feat_off
    w_base = w_ptr + feat_off * stride_w_dim
    cs_base = (
        conv_states_ptr
        + cache_idx.to(tl.int64) * stride_istate_seq
        + feat_off * stride_istate_dim
    )

    w0 = tl.load(w_base + 0 * stride_w_width)
    w1 = tl.load(w_base + 1 * stride_w_width)
    w2 = tl.load(w_base + 2 * stride_w_width)
    w3 = tl.load(w_base + 3 * stride_w_width)

    if chunk_offset == 0:
        load_init = tl.load(has_initial_state_ptr + idx_seq).to(tl.int1)
        if load_init:
            col0 = tl.load(cs_base + 0 * stride_istate_tok)
            col1 = tl.load(cs_base + 1 * stride_istate_tok)
            col2 = tl.load(cs_base + 2 * stride_istate_tok)
        else:
            col0 = tl.zeros((16, 128), dtype=x_ptr.dtype.element_ty)
            col1 = tl.zeros((16, 128), dtype=x_ptr.dtype.element_ty)
            col2 = tl.zeros((16, 128), dtype=x_ptr.dtype.element_ty)

        # Update conv_state (state_len = 3); col0/col1/col2 already zeroed when !load_init
        tl.debug_barrier()
        if seqlen >= 3:
            tl.store(
                cs_base + 0 * stride_istate_tok,
                tl.load(x_base + (seqlen - 3) * stride_x_tok),
            )
            tl.store(
                cs_base + 1 * stride_istate_tok,
                tl.load(x_base + (seqlen - 2) * stride_x_tok),
            )
            tl.store(
                cs_base + 2 * stride_istate_tok,
                tl.load(x_base + (seqlen - 1) * stride_x_tok),
            )
        else:
            if seqlen == 2:
                tl.store(cs_base + 0 * stride_istate_tok, col2)
                tl.store(
                    cs_base + 1 * stride_istate_tok, tl.load(x_base + 0 * stride_x_tok)
                )
                tl.store(
                    cs_base + 2 * stride_istate_tok, tl.load(x_base + 1 * stride_x_tok)
                )
            else:
                tl.store(cs_base + 0 * stride_istate_tok, col1)
                tl.store(cs_base + 1 * stride_istate_tok, col2)
                tl.store(
                    cs_base + 2 * stride_istate_tok, tl.load(x_base + 0 * stride_x_tok)
                )
    else:
        prior = x_base + (token_offset - 1) * stride_x_tok
        col2 = tl.load(prior, cache_modifier=".ca")
        col1 = tl.load(prior - 1 * stride_x_tok, cache_modifier=".ca")
        col0 = tl.load(prior - 2 * stride_x_tok, cache_modifier=".ca")

    x_chunk_base = x_base + token_offset * stride_x_tok
    tok_global_base = seq_start + token_offset

    for idx_t in range(segment_len):
        cur_x = tl.load(x_chunk_base + idx_t * stride_x_tok)
        acc = tl.zeros((16, 128), dtype=tl.float32)
        acc += col0 * w0
        acc += col1 * w1
        acc += col2 * w2
        acc += cur_x * w3
        col0 = col1
        col1 = col2
        col2 = cur_x

        acc = acc / (1.0 + tl.exp(-acc))
        out_bf16 = acc.to(x_ptr.dtype.element_ty)
        t_glob = tok_global_base + idx_t

        if idx_blk == 0:
            if APPLY_L2NORM:
                qf = out_bf16.to(tl.float32)
                q_inv = 1.0 / tl.sqrt(tl.sum(qf * qf, axis=1) + L2NORM_EPS)
                out_bf16 = (qf * q_inv[:, None]).to(q_ptr.dtype.element_ty)
            tl.store(q_ptr + t_glob * stride_q_tok + local_off, out_bf16)
        elif idx_blk == 1:
            if APPLY_L2NORM:
                kf = out_bf16.to(tl.float32)
                k_inv = 1.0 / tl.sqrt(tl.sum(kf * kf, axis=1) + L2NORM_EPS)
                out_bf16 = (kf * k_inv[:, None]).to(k_ptr.dtype.element_ty)
            tl.store(k_ptr + t_glob * stride_k_tok + local_off, out_bf16)
        else:
            v_off = (idx_blk - 2) * 2048 + local_off
            tl.store(v_ptr + t_glob * stride_v_tok + v_off, out_bf16)

    if idx_blk >= 2:
        hv_base = (idx_blk - 2) * 16
        hv16 = hv_base + tl.arange(0, 16)
        A_log_v = tl.load(A_log_ptr + hv16).to(tl.float32)
        dt_bias_v = tl.load(dt_bias_ptr + hv16).to(tl.float32)
        neg_exp_A = -tl.exp(A_log_v)
        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < segment_len
        t_vec = tok_global_base + offs_m
        a_2d = tl.load(
            a_ptr + t_vec[:, None] * stride_a_tok + hv16[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        b_2d = tl.load(
            b_ptr + t_vec[:, None] * stride_b_tok + hv16[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        x_sp = a_2d + dt_bias_v[None, :]
        sp = tl.where(
            x_sp > 0, x_sp + tl.log(1.0 + tl.exp(-x_sp)), tl.log(1.0 + tl.exp(x_sp))
        )
        sp = tl.where(x_sp <= SOFTPLUS_THRESHOLD, sp, x_sp)
        g_2d = neg_exp_A[None, :] * sp
        beta_2d = tl.sigmoid(b_2d)
        tl.store(
            g_ptr + t_vec[:, None] * 32 + hv16[None, :], g_2d, mask=mask_m[:, None]
        )
        tl.store(
            beta_ptr + t_vec[:, None] * 32 + hv16[None, :],
            beta_2d,
            mask=mask_m[:, None],
        )


def fused_conv1d_post_conv_f2(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    f2_plan: tuple[int, int, torch.Tensor, torch.Tensor],
    apply_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    L = mixed_qkv.shape[0]
    dtype = mixed_qkv.dtype
    device = mixed_qkv.device
    q, k, v, g, beta = _alloc_f2_outputs(L, dtype, device)

    n_chunks, block_m, batch_ptr, chunk_off_ptr = f2_plan
    f2_v2_fn = (
        _get_f2_v2_fn()
        if os.environ.get("VLLM_METAX_GDN_F2_C550_V2", "1") != "0"
        else None
    )
    if (
        f2_v2_fn is not None
        and dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and conv_states.dtype == torch.bfloat16
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and A_log.dtype == torch.float32
        and (dt_bias.dtype == torch.bfloat16 or dt_bias.dtype == torch.float32)
        and mixed_qkv.ndim == 2
        and mixed_qkv.shape[1] == 8192
        and weight.shape == (8192, 4)
        and conv_states.ndim == 3
        and conv_states.shape[1] == 8192
        and a.ndim == 2
        and b.ndim == 2
        and cache_indices.ndim == 1
        and has_initial_state.ndim == 1
        and cache_indices.dtype == torch.int32
        and has_initial_state.dtype == torch.bool
        and query_start_loc.dtype == torch.int32
        and batch_ptr.dtype == torch.int32
        and chunk_off_ptr.dtype == torch.int32
        and not torch.compiler.is_compiling()
    ):
        mqs0, mqs1 = mixed_qkv.stride()
        cs0, cs1, cs2 = conv_states.stride()
        if (
            mqs1 == 1
            and (mqs0 & 7) == 0
            and ((mixed_qkv.data_ptr() | weight.data_ptr()) & 15) == 0
            and (cs1 != 1 or (((conv_states.data_ptr() & 15) | ((cs0 | cs2) & 7)) == 0))
            and a.stride(1) == 1
            and b.stride(1) == 1
            and A_log.is_contiguous()
            and dt_bias.is_contiguous()
            and query_start_loc.is_contiguous()
            and batch_ptr.is_contiguous()
            and chunk_off_ptr.is_contiguous()
        ):
            hpc = 4 if L <= 1024 else 16
            if (
                _F2_V4_ENABLED
                and _F2_V4_FN is not None
                and weight.is_contiguous()
                and cs1 == 1
                and ((cs0 | cs2) & 7) == 0
                and (
                    (
                        conv_states.data_ptr()
                        | q.data_ptr()
                        | k.data_ptr()
                        | v.data_ptr()
                    )
                    & 15
                )
                == 0
                and q.is_contiguous()
                and k.is_contiguous()
                and v.is_contiguous()
                and g.is_contiguous()
                and beta.is_contiguous()
            ):
                _F2_V4_FN(
                    mixed_qkv,
                    weight,
                    conv_states,
                    cache_indices,
                    has_initial_state,
                    query_start_loc,
                    batch_ptr,
                    chunk_off_ptr,
                    a,
                    b,
                    A_log,
                    dt_bias,
                    q,
                    k,
                    v,
                    g,
                    beta,
                    int(n_chunks),
                    int(block_m),
                    int(PAD_SLOT_ID),
                    int(NULL_BLOCK_ID),
                    bool(apply_l2norm),
                    int(hpc),
                )
                return q, k, v, g, beta
            if (
                _F2_V3_ENABLED
                and _F2_V3_FN is not None
                and weight.is_contiguous()
                and cs1 == 1
                and ((cs0 | cs2) & 7) == 0
                and (
                    (
                        conv_states.data_ptr()
                        | q.data_ptr()
                        | k.data_ptr()
                        | v.data_ptr()
                    )
                    & 15
                )
                == 0
                and q.is_contiguous()
                and k.is_contiguous()
                and v.is_contiguous()
                and g.is_contiguous()
                and beta.is_contiguous()
            ):
                _F2_V3_FN(
                    mixed_qkv,
                    weight,
                    conv_states,
                    cache_indices,
                    has_initial_state,
                    query_start_loc,
                    batch_ptr,
                    chunk_off_ptr,
                    a,
                    b,
                    A_log,
                    dt_bias,
                    q,
                    k,
                    v,
                    g,
                    beta,
                    int(n_chunks),
                    int(block_m),
                    int(PAD_SLOT_ID),
                    int(NULL_BLOCK_ID),
                    bool(apply_l2norm),
                    int(hpc),
                    bool(_F2_V3_FAST_RCP),
                )
                return q, k, v, g, beta
            f2_v2_fn(
                mixed_qkv,
                weight,
                conv_states,
                cache_indices,
                has_initial_state,
                query_start_loc,
                batch_ptr,
                chunk_off_ptr,
                a,
                b,
                A_log,
                dt_bias,
                q,
                k,
                v,
                g,
                beta,
                int(n_chunks),
                int(block_m),
                int(PAD_SLOT_ID),
                int(NULL_BLOCK_ID),
                bool(apply_l2norm),
                int(hpc),
            )
            return q, k, v, g, beta

    _fused_conv1d_post_conv_f2_kernel[(n_chunks, 4)](
        mixed_qkv,
        weight,
        conv_states,
        cache_indices,
        has_initial_state,
        query_start_loc,
        batch_ptr,
        chunk_off_ptr,
        a,
        b,
        A_log,
        dt_bias,
        q,
        k,
        v,
        g,
        beta,
        mixed_qkv.stride(0),
        weight.stride(0),
        weight.stride(1),
        conv_states.stride(0),
        conv_states.stride(1),
        conv_states.stride(2),
        a.stride(0),
        b.stride(0),
        q.stride(0),
        k.stride(0),
        v.stride(0),
        pad_slot_id=PAD_SLOT_ID,
        null_block_id=NULL_BLOCK_ID,
        HAS_NULL_BLOCK=True,
        APPLY_L2NORM=apply_l2norm,
        L2NORM_EPS=1e-6,
        SOFTPLUS_THRESHOLD=20.0,
        BLOCK_M=block_m,
        num_warps=4,
        num_stages=2,
    )
    return q, k, v, g, beta
