# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""C550-tuned WY-GDN (K-tiled BK=64) + 1-launch 30L Deferred Deterministic-SR Commit.

Features:
1. K-tiled BK=64 FP16 Tensor-Core WY Verify (`_gdn_wy_verify_fp16_k64_kernel`) with
   strict FP32 triangular inverse `M_inv` (`allow_tf32=False`) and TF32 `delta`/`out_intra`.
   Zero state HBM writes during target verify (`T=2..16`, FULL CUDAGraph safe).
2. 1-launch 30-layer Deferred State Commit (`_gdn_wy_commit_all_layers_kernel`) hooked
   into `MambaHybridModelState.postprocess_state` BEFORE `run_fused_postprocess_align`:
   - Deterministic batch-invariant fused Triton Stochastic Rounding (FP32 -> FP16/BF16)
     seeded purely by `(logical_token_pos, layer_id)` — zero VGPR spill, zero Blackwell `cvt.rs`.
   - Supports `num_speculative_blocks = 0` (`VLLM_METAX_GDN_WY_SPEC_BLKS0=1`): commits
     the accepted state in-place into the running block AND writes exact `k_align`
     block-boundary checkpoints directly into `block_table[dest_block_idx]` with the
     exact boundary `aligned_pos` SR seed!
3. Padded-row-safe RMSNormGated epilogue (`_gdn_mtp_epilogue_flat_kernel`) compatible
   with Patch 14 `torch.empty(core_attn_out)`.
4. Env toggles for clean A/B validation:
   - `VLLM_METAX_WY_GDN` (default "1")
   - `VLLM_METAX_GDN_FP16_SR` (default "1")
   - `VLLM_METAX_GDN_WY_SPEC_BLKS0` (default "0", opt-in)
"""

from __future__ import annotations

import os
import regex as re
import zlib

import torch

from vllm.triton_utils import tl, triton
from vllm_metax import envs as metax_envs
from vllm_metax.patch.bugfix.triton_support.chunk_delta_h import (
    _sr_f32_to_bf16,
    _sr_f32_to_f16,
    _sr_mix_seed,
)


def wy_gdn_enabled() -> bool:
    return (
        metax_envs.VLLM_METAX_WY_GDN
        and os.environ.get("VLLM_METAX_GDN_WY_DEFERRED", "1") != "0"
    )


def gdn_fp16_sr_enabled() -> bool:
    return metax_envs.VLLM_METAX_GDN_FP16_SR


def wy_spec_blks0_enabled() -> bool:
    return wy_gdn_enabled() and metax_envs.VLLM_METAX_GDN_WY_SPEC_BLKS0


def parse_layer_id(layer_name: str | None) -> int:
    if not layer_name:
        return 0
    m = re.search(r"layers\.(\d+)\.", layer_name)
    if m:
        return int(m.group(1))
    return zlib.crc32(layer_name.encode("utf-8")) & 0x7FFFFFFF


@triton.jit
def _store_state_by_code(
    state_base,
    slot,
    stride_slot,
    state_head_offs,
    b_h,
    seed_u32,
    elem_idx_u32,
    STATE_DTYPE_CODE: tl.constexpr,  # 0=fp32, 1=fp16, 2=bf16
    USE_SR: tl.constexpr,
):
    dst_ptr = state_base + slot * stride_slot + state_head_offs
    if STATE_DTYPE_CODE == 0:
        tl.store(dst_ptr, b_h)
    elif STATE_DTYPE_CODE == 1:
        if USE_SR:
            tl.store(dst_ptr, _sr_f32_to_f16(b_h, seed_u32, elem_idx_u32))
        else:
            tl.store(
                dst_ptr, tl.minimum(tl.maximum(b_h, -65504.0), 65504.0).to(tl.float16)
            )
    else:
        if USE_SR:
            tl.store(dst_ptr, _sr_f32_to_bf16(b_h, seed_u32, elem_idx_u32))
        else:
            tl.store(dst_ptr, b_h.to(tl.bfloat16))


# =============================================================================
# Direct-Register V-Split Kernel (fallback when WY deferred is disabled)
# =============================================================================


@triton.jit
def _gdn_mtp_direct_vsplit_kernel(
    mixed_qkv_ptr,
    a_ptr,
    b_ptr,
    a_log_ptr,
    dt_bias_ptr,
    state_ptr,
    state_indices_ptr,
    cu_seqlens_ptr,
    num_accepted_ptr,
    seq_lens_ptr,
    out_ptr,
    sum_sq_ptr,
    stride_qkv_row,
    stride_a_row,
    stride_b_row,
    stride_state_slot,
    stride_indices_row,
    num_indices_per_row,
    scale,
    layer_id: tl.int32,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    HAS_SEQ_LENS: tl.constexpr,
    USE_SR: tl.constexpr,
    WRITE_SUM_SQ: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_hv = tl.program_id(2)
    NV: tl.constexpr = V // BV
    GQA_RATIO: tl.constexpr = HV // H
    i_h = i_hv // GQA_RATIO

    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    num_tokens = eos - bos
    if num_tokens <= 0:
        return

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    out_base = out_ptr + (bos * HV + i_hv) * V + o_v
    if WRITE_SUM_SQ:
        sum_sq_base = sum_sq_ptr + (bos * HV + i_hv) * NV + i_v

    accepted = tl.load(num_accepted_ptr + i_n).to(tl.int64)
    has_src = (accepted > 0) & (accepted <= num_indices_per_row)
    src = tl.load(
        state_indices_ptr + i_n * stride_indices_row + accepted - 1,
        mask=has_src,
        other=0,
    ).to(tl.int64)

    if src <= 0:
        zeros = tl.zeros((BV,), dtype=out_ptr.dtype.element_ty)
        for t in range(num_tokens):
            tl.store(out_base + t * HV * V, zeros)
            if WRITE_SUM_SQ:
                tl.store(sum_sq_base + t * HV * NV, 0.0)
        return

    state_head_offs = i_hv * (V * K) + o_v[:, None] * K + o_k[None, :]
    src_state_ptr = state_ptr + src * stride_state_slot
    b_h = tl.load(src_state_ptr + state_head_offs).to(tl.float32)

    neg_A = -tl.exp(tl.load(a_log_ptr + i_hv).to(tl.float32))
    bias = tl.load(dt_bias_ptr + i_hv).to(tl.float32)
    base_pos = (
        tl.load(seq_lens_ptr + i_n).to(tl.int32) - num_tokens.to(tl.int32)
        if HAS_SEQ_LENS
        else tl.full((), 0, tl.int32)
    )
    elem_idx_u32 = (i_hv * (V * K) + o_v[:, None] * K + o_k[None, :]).to(tl.uint32)
    dst_ty: tl.constexpr = state_ptr.dtype.element_ty

    for t in range(num_tokens):
        row = bos + t
        qkv_row = mixed_qkv_ptr + row * stride_qkv_row
        b_q = tl.load(qkv_row + i_h * K + o_k).to(tl.float32)
        b_k = tl.load(qkv_row + (H + i_h) * K + o_k).to(tl.float32)
        b_v = tl.load(qkv_row + (2 * H * K) + i_hv * V + o_v).to(tl.float32)

        x = tl.load(a_ptr + row * stride_a_row + i_hv).to(tl.float32) + bias
        sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        decay = tl.exp(neg_A * sp)
        beta = tl.sigmoid(tl.load(b_ptr + row * stride_b_row + i_hv).to(tl.float32))

        b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)

        b_h = b_h * decay
        hk = tl.sum(b_h * b_k[None, :], axis=1)
        delta = (b_v - hk) * beta
        b_h = b_h + delta[:, None] * b_k[None, :]

        b_o_out = tl.sum(b_h * b_q[None, :], axis=1).to(out_ptr.dtype.element_ty)
        tl.store(out_base + t * HV * V, b_o_out)
        if WRITE_SUM_SQ:
            b_o_f32 = b_o_out.to(tl.float32)
            tl.store(sum_sq_base + t * HV * NV, tl.sum(b_o_f32 * b_o_f32))

        dst = tl.load(
            state_indices_ptr + i_n * stride_indices_row + t,
            mask=(t < num_indices_per_row),
            other=0,
        ).to(tl.int64)
        if dst > 0:
            dst_state_ptr = state_ptr + dst * stride_state_slot + state_head_offs
            if USE_SR and (dst_ty == tl.float16):
                seed_t = _sr_mix_seed(
                    base_pos + t.to(tl.int32) + 1,  # type: ignore[attr-defined]
                    layer_id,
                )
                tl.store(dst_state_ptr, _sr_f32_to_f16(b_h, seed_t, elem_idx_u32))
            elif USE_SR and (dst_ty == tl.bfloat16):
                seed_t = _sr_mix_seed(
                    base_pos + t.to(tl.int32) + 1,  # type: ignore[attr-defined]
                    layer_id,
                )
                tl.store(dst_state_ptr, _sr_f32_to_bf16(b_h, seed_t, elem_idx_u32))
            else:
                tl.store(dst_state_ptr, b_h.to(dst_ty))


# =============================================================================
# WY-Chunked K-Tiled BK=64 FP16 Verify Kernel (Patch 1 + 7 + 11D, strict FP32 M_inv)
# =============================================================================


@triton.jit(
    do_not_specialize=["num_requests", "stride_indices_row", "num_indices_per_row"]
)
def _gdn_wy_verify_fp16_k64_kernel(
    mixed_qkv_ptr,
    a_ptr,
    b_ptr,
    a_log_ptr,
    dt_bias_ptr,
    state_ptr,
    state_indices_ptr,
    cu_seqlens_ptr,
    num_accepted_ptr,
    batch_indices_ptr,
    seq_lens_ptr,
    out_ptr,
    sum_sq_ptr,
    rep_k_ptr,
    rep_delta_ptr,
    rep_log_g_ptr,
    pending_num_reqs_ptr,
    saved_src_ptr,
    saved_dst_ptr,
    saved_bos_ptr,
    saved_num_toks_ptr,
    saved_batch_idx_ptr,
    saved_seq_lens_ptr,
    stride_qkv_row,
    stride_a_row,
    stride_b_row,
    stride_state_slot,
    stride_indices_row,
    num_indices_per_row,
    num_requests,
    scale,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
    BT: tl.constexpr,
    IS_FIRST_LAYER: tl.constexpr,
    NEED_L4: tl.constexpr,
    NEED_L8: tl.constexpr,
    INPLACE_SPEC_SLOT: tl.constexpr,
    HAS_BATCH_INDICES: tl.constexpr,
    HAS_SEQ_LENS: tl.constexpr,
    WRITE_SUM_SQ: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_hv = tl.program_id(2)
    NV: tl.constexpr = V // BV
    GQA_RATIO: tl.constexpr = HV // H
    i_h = i_hv // GQA_RATIO

    if IS_FIRST_LAYER and (i_v == 0) and (i_hv == 0) and (i_n == 0):
        tl.store(pending_num_reqs_ptr, num_requests)

    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    num_tokens = eos - bos
    if num_tokens <= 0:
        if (i_v == 0) and (i_hv == 0):
            tl.store(saved_src_ptr + i_n, 0)
            if IS_FIRST_LAYER:
                tl.store(saved_num_toks_ptr + i_n, 0)
                tl.store(saved_batch_idx_ptr + i_n, -1)
        return

    o_v = i_v * BV + tl.arange(0, BV)
    o_t = tl.arange(0, BT)
    t_mask = o_t < num_tokens
    rows = bos + o_t

    if INPLACE_SPEC_SLOT:
        src = tl.load(state_indices_ptr + i_n * stride_indices_row).to(tl.int64)
    else:
        accepted = tl.load(num_accepted_ptr + i_n).to(tl.int64)
        has_src = (accepted > 0) & (accepted <= num_indices_per_row)
        src = tl.load(
            state_indices_ptr + i_n * stride_indices_row + accepted - 1,
            mask=has_src,
            other=0,
        ).to(tl.int64)

    if (i_v == 0) and (i_hv == 0):
        tl.store(saved_src_ptr + i_n, src)
        if not INPLACE_SPEC_SLOT:
            dst_vals = tl.load(
                state_indices_ptr + i_n * stride_indices_row + o_t,
                mask=(o_t < num_indices_per_row),
                other=0,
            ).to(tl.int64)
            tl.store(saved_dst_ptr + i_n * BT + o_t, dst_vals)
        if IS_FIRST_LAYER:
            tl.store(saved_bos_ptr + i_n, bos)
            tl.store(saved_num_toks_ptr + i_n, num_tokens)
            bidx = (
                tl.load(batch_indices_ptr + i_n).to(tl.int32)
                if HAS_BATCH_INDICES
                else i_n.to(tl.int32)
            )
            tl.store(saved_batch_idx_ptr + i_n, bidx)
            slen = (
                tl.load(seq_lens_ptr + i_n).to(tl.int32)
                if HAS_SEQ_LENS
                else num_tokens.to(tl.int32)
            )
            tl.store(saved_seq_lens_ptr + i_n, slen)

    if src <= 0:
        tl.store(
            out_ptr + (rows[:, None] * HV + i_hv) * V + o_v[None, :],
            tl.zeros((BT, BV), dtype=out_ptr.dtype.element_ty),
            mask=t_mask[:, None],
        )
        if WRITE_SUM_SQ:
            tl.store(
                sum_sq_ptr + (rows * HV + i_hv) * NV + i_v,
                tl.zeros((BT,), dtype=tl.float32),
                mask=t_mask,
            )
        return

    # K=128 tiled into 2 x BK=64 chunks: avoids holding [BV, 128] state in regs,
    # runs FP16 Tensor Core dots (11-bit significand, zero cast on FP16 state).
    q_ptrs0 = mixed_qkv_ptr + rows[:, None] * stride_qkv_row + i_h * K
    k_ptrs0 = mixed_qkv_ptr + rows[:, None] * stride_qkv_row + (H + i_h) * K
    ok0 = tl.arange(0, BK)
    ok1 = BK + tl.arange(0, BK)

    k0 = tl.load(k_ptrs0 + ok0[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    k1 = tl.load(k_ptrs0 + ok1[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    k_rstd = tl.rsqrt(tl.sum(k0 * k0, axis=1) + tl.sum(k1 * k1, axis=1) + 1e-6)[:, None]
    k0 = k0 * k_rstd
    k1 = k1 * k_rstd
    if (i_v == 0) and ((i_hv % GQA_RATIO) == 0):
        tl.store(
            rep_k_ptr + (rows[:, None] * H + i_h) * K + ok0[None, :],
            k0,
            mask=t_mask[:, None],
        )
        tl.store(
            rep_k_ptr + (rows[:, None] * H + i_h) * K + ok1[None, :],
            k1,
            mask=t_mask[:, None],
        )
    k0_16 = k0.to(tl.float16)
    k1_16 = k1.to(tl.float16)

    q0 = tl.load(q_ptrs0 + ok0[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    q1 = tl.load(q_ptrs0 + ok1[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    q_rstd = tl.rsqrt(tl.sum(q0 * q0, axis=1) + tl.sum(q1 * q1, axis=1) + 1e-6)[:, None]
    q0_16 = (q0 * q_rstd).to(tl.float16)
    q1_16 = (q1 * q_rstd).to(tl.float16)

    kk = tl.dot(k0_16, tl.trans(k0_16), out_dtype=tl.float32) + tl.dot(
        k1_16, tl.trans(k1_16), out_dtype=tl.float32
    )
    qk = (
        tl.dot(q0_16, tl.trans(k0_16), out_dtype=tl.float32)
        + tl.dot(q1_16, tl.trans(k1_16), out_dtype=tl.float32)
    ) * scale

    st_base = state_ptr + src * stride_state_slot + i_hv * (V * K) + o_v[:, None] * K
    h0 = tl.load(st_base + ok0[None, :]).to(tl.float16)
    hk0_t = tl.dot(h0, tl.trans(k0_16), out_dtype=tl.float32)
    hq0_t = tl.dot(h0, tl.trans(q0_16), out_dtype=tl.float32)
    h1 = tl.load(st_base + ok1[None, :]).to(tl.float16)
    hk0 = tl.trans(hk0_t + tl.dot(h1, tl.trans(k1_16), out_dtype=tl.float32))
    hq0 = tl.trans(hq0_t + tl.dot(h1, tl.trans(q1_16), out_dtype=tl.float32)) * scale

    v_ptrs = (
        mixed_qkv_ptr
        + rows[:, None] * stride_qkv_row
        + (2 * H * K)
        + i_hv * V
        + o_v[None, :]
    )
    b_v = tl.load(v_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)

    neg_A = -tl.exp(tl.load(a_log_ptr + i_hv).to(tl.float32))
    bias = tl.load(dt_bias_ptr + i_hv).to(tl.float32)
    x = (
        tl.load(a_ptr + rows * stride_a_row + i_hv, mask=t_mask, other=0.0).to(
            tl.float32
        )
        + bias
    )
    sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    log_d = tl.where(t_mask, neg_A * sp, 0.0)
    log_G = tl.cumsum(log_d, axis=0)
    if i_v == 0:
        tl.store(rep_log_g_ptr + rows * HV + i_hv, log_G, mask=t_mask)
    G = tl.exp(log_G)
    beta = tl.where(
        t_mask,
        tl.sigmoid(
            tl.load(b_ptr + rows * stride_b_row + i_hv, mask=t_mask, other=0.0).to(
                tl.float32
            )
        ),
        0.0,
    )

    causal = o_t[:, None] >= o_t[None, :]
    strict_lower = o_t[:, None] > o_t[None, :]
    D = tl.where(causal, tl.exp(tl.minimum(log_G[:, None] - log_G[None, :], 0.0)), 0.0)

    # Strict FP32 triangular inverse (I + L1)^{-1} via repeated squaring
    L1 = tl.where(strict_lower, beta[:, None] * D * kk, 0.0)
    I_mat = tl.where(o_t[:, None] == o_t[None, :], 1.0, 0.0)
    L2 = tl.dot(L1, L1, allow_tf32=False)
    M_inv = tl.dot(I_mat - L1, I_mat + L2, allow_tf32=False)
    if NEED_L4:
        L4 = tl.dot(L2, L2, allow_tf32=False)
        M_inv = tl.dot(M_inv, I_mat + L4, allow_tf32=False)
        if NEED_L8:
            L8 = tl.dot(L4, L4, allow_tf32=False)
            M_inv = tl.dot(M_inv, I_mat + L8, allow_tf32=False)

    rhs = beta[:, None] * (b_v - G[:, None] * hk0)
    delta = tl.dot(M_inv, rhs, allow_tf32=True)
    tl.store(
        rep_delta_ptr + (rows[:, None] * HV + i_hv) * V + o_v[None, :],
        delta,
        mask=t_mask[:, None],
    )
    out_intra = tl.dot(qk * D, delta, allow_tf32=True)

    b_o = G[:, None] * hq0 + out_intra
    b_o_out = b_o.to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + (rows[:, None] * HV + i_hv) * V + o_v[None, :],
        b_o_out,
        mask=t_mask[:, None],
    )
    if WRITE_SUM_SQ:
        b_o_f32 = b_o_out.to(tl.float32)
        tl.store(
            sum_sq_ptr + (rows * HV + i_hv) * NV + i_v,
            tl.sum(b_o_f32 * b_o_f32, axis=1),
            mask=t_mask,
        )


# =============================================================================
# WY-Chunked Full-K TF32/FP32 Verify Kernel (for FP32/BF16 state or FP16_FAST=0)
# =============================================================================


@triton.jit(
    do_not_specialize=["num_requests", "stride_indices_row", "num_indices_per_row"]
)
def _gdn_wy_verify_kernel(
    mixed_qkv_ptr,
    a_ptr,
    b_ptr,
    a_log_ptr,
    dt_bias_ptr,
    state_ptr,
    state_indices_ptr,
    cu_seqlens_ptr,
    num_accepted_ptr,
    batch_indices_ptr,
    seq_lens_ptr,
    out_ptr,
    sum_sq_ptr,
    rep_k_ptr,
    rep_delta_ptr,
    rep_log_g_ptr,
    pending_num_reqs_ptr,
    saved_src_ptr,
    saved_dst_ptr,
    saved_bos_ptr,
    saved_num_toks_ptr,
    saved_batch_idx_ptr,
    saved_seq_lens_ptr,
    stride_qkv_row,
    stride_a_row,
    stride_b_row,
    stride_state_slot,
    stride_indices_row,
    num_indices_per_row,
    num_requests,
    scale,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BT: tl.constexpr,
    IS_FIRST_LAYER: tl.constexpr,
    DOT_MODE: tl.constexpr,  # 0=fp32, 1=tf32, 2=bf16
    NEED_L4: tl.constexpr,
    NEED_L8: tl.constexpr,
    INPLACE_SPEC_SLOT: tl.constexpr,
    HAS_BATCH_INDICES: tl.constexpr,
    HAS_SEQ_LENS: tl.constexpr,
    WRITE_SUM_SQ: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_hv = tl.program_id(2)
    NV: tl.constexpr = V // BV
    GQA_RATIO: tl.constexpr = HV // H
    i_h = i_hv // GQA_RATIO

    if IS_FIRST_LAYER and (i_v == 0) and (i_hv == 0) and (i_n == 0):
        tl.store(pending_num_reqs_ptr, num_requests)

    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    num_tokens = eos - bos
    if num_tokens <= 0:
        if (i_v == 0) and (i_hv == 0):
            tl.store(saved_src_ptr + i_n, 0)
            if IS_FIRST_LAYER:
                tl.store(saved_num_toks_ptr + i_n, 0)
                tl.store(saved_batch_idx_ptr + i_n, -1)
        return

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    o_t = tl.arange(0, BT)
    t_mask = o_t < num_tokens
    rows = bos + o_t

    if INPLACE_SPEC_SLOT:
        src = tl.load(state_indices_ptr + i_n * stride_indices_row).to(tl.int64)
    else:
        accepted = tl.load(num_accepted_ptr + i_n).to(tl.int64)
        has_src = (accepted > 0) & (accepted <= num_indices_per_row)
        src = tl.load(
            state_indices_ptr + i_n * stride_indices_row + accepted - 1,
            mask=has_src,
            other=0,
        ).to(tl.int64)

    if (i_v == 0) and (i_hv == 0):
        tl.store(saved_src_ptr + i_n, src)
        if not INPLACE_SPEC_SLOT:
            dst_vals = tl.load(
                state_indices_ptr + i_n * stride_indices_row + o_t,
                mask=(o_t < num_indices_per_row),
                other=0,
            ).to(tl.int64)
            tl.store(saved_dst_ptr + i_n * BT + o_t, dst_vals)
        if IS_FIRST_LAYER:
            tl.store(saved_bos_ptr + i_n, bos)
            tl.store(saved_num_toks_ptr + i_n, num_tokens)
            bidx = (
                tl.load(batch_indices_ptr + i_n).to(tl.int32)
                if HAS_BATCH_INDICES
                else i_n.to(tl.int32)
            )
            tl.store(saved_batch_idx_ptr + i_n, bidx)
            slen = (
                tl.load(seq_lens_ptr + i_n).to(tl.int32)
                if HAS_SEQ_LENS
                else num_tokens.to(tl.int32)
            )
            tl.store(saved_seq_lens_ptr + i_n, slen)

    if src <= 0:
        tl.store(
            out_ptr + (rows[:, None] * HV + i_hv) * V + o_v[None, :],
            tl.zeros((BT, BV), dtype=out_ptr.dtype.element_ty),
            mask=t_mask[:, None],
        )
        if WRITE_SUM_SQ:
            tl.store(
                sum_sq_ptr + (rows * HV + i_hv) * NV + i_v,
                tl.zeros((BT,), dtype=tl.float32),
                mask=t_mask,
            )
        return

    q_ptrs = mixed_qkv_ptr + rows[:, None] * stride_qkv_row + i_h * K + o_k[None, :]
    k_ptrs = (
        mixed_qkv_ptr + rows[:, None] * stride_qkv_row + (H + i_h) * K + o_k[None, :]
    )
    v_ptrs = (
        mixed_qkv_ptr
        + rows[:, None] * stride_qkv_row
        + (2 * H * K)
        + i_hv * V
        + o_v[None, :]
    )

    b_q = tl.load(q_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
    b_k = tl.load(k_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
    b_v = tl.load(v_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)

    b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q, axis=1)[:, None] + 1e-6) * scale
    b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, axis=1)[:, None] + 1e-6)

    neg_A = -tl.exp(tl.load(a_log_ptr + i_hv).to(tl.float32))
    bias = tl.load(dt_bias_ptr + i_hv).to(tl.float32)
    x = (
        tl.load(a_ptr + rows * stride_a_row + i_hv, mask=t_mask, other=0.0).to(
            tl.float32
        )
        + bias
    )
    sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    log_d = tl.where(t_mask, neg_A * sp, 0.0)
    log_G = tl.cumsum(log_d, axis=0)
    G = tl.exp(log_G)
    beta = tl.where(
        t_mask,
        tl.sigmoid(
            tl.load(b_ptr + rows * stride_b_row + i_hv, mask=t_mask, other=0.0).to(
                tl.float32
            )
        ),
        0.0,
    )

    causal = o_t[:, None] >= o_t[None, :]
    strict_lower = o_t[:, None] > o_t[None, :]
    D = tl.where(causal, tl.exp(tl.minimum(log_G[:, None] - log_G[None, :], 0.0)), 0.0)

    if DOT_MODE == 2:
        kk = tl.dot(
            b_k.to(tl.bfloat16), tl.trans(b_k.to(tl.bfloat16)), out_dtype=tl.float32
        )
        qk = tl.dot(
            b_q.to(tl.bfloat16), tl.trans(b_k.to(tl.bfloat16)), out_dtype=tl.float32
        )
    elif DOT_MODE == 1:
        kk = tl.dot(b_k, tl.trans(b_k), allow_tf32=True)
        qk = tl.dot(b_q, tl.trans(b_k), allow_tf32=True)
    else:
        kk = tl.dot(b_k, tl.trans(b_k), allow_tf32=False)
        qk = tl.dot(b_q, tl.trans(b_k), allow_tf32=False)

    L1 = tl.where(strict_lower, beta[:, None] * D * kk, 0.0)
    I_mat = tl.where(o_t[:, None] == o_t[None, :], 1.0, 0.0)
    L2 = tl.dot(L1, L1, allow_tf32=False)
    M_inv = tl.dot(I_mat - L1, I_mat + L2, allow_tf32=False)
    if NEED_L4:
        L4 = tl.dot(L2, L2, allow_tf32=False)
        M_inv = tl.dot(M_inv, I_mat + L4, allow_tf32=False)
        if NEED_L8:
            L8 = tl.dot(L4, L4, allow_tf32=False)
            M_inv = tl.dot(M_inv, I_mat + L8, allow_tf32=False)

    state_head_offs = i_hv * (V * K) + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(state_ptr + src * stride_state_slot + state_head_offs).to(tl.float32)

    if DOT_MODE == 2:
        h_bf16 = b_h.to(tl.bfloat16)
        hk0 = tl.trans(
            tl.dot(h_bf16, tl.trans(b_k.to(tl.bfloat16)), out_dtype=tl.float32)
        )
        hq0 = tl.trans(
            tl.dot(h_bf16, tl.trans(b_q.to(tl.bfloat16)), out_dtype=tl.float32)
        )
    elif DOT_MODE == 1:
        hk0 = tl.trans(tl.dot(b_h, tl.trans(b_k), allow_tf32=True))
        hq0 = tl.trans(tl.dot(b_h, tl.trans(b_q), allow_tf32=True))
    else:
        hk0 = tl.trans(tl.dot(b_h, tl.trans(b_k), allow_tf32=False))
        hq0 = tl.trans(tl.dot(b_h, tl.trans(b_q), allow_tf32=False))

    rhs = beta[:, None] * (b_v - G[:, None] * hk0)
    if DOT_MODE == 2:
        delta = tl.dot(M_inv.to(tl.bfloat16), rhs.to(tl.bfloat16), out_dtype=tl.float32)
        out_intra = tl.dot(
            (qk * D).to(tl.bfloat16), delta.to(tl.bfloat16), out_dtype=tl.float32
        )
    elif DOT_MODE == 1:
        delta = tl.dot(M_inv, rhs, allow_tf32=True)
        out_intra = tl.dot(qk * D, delta, allow_tf32=True)
    else:
        delta = tl.dot(M_inv, rhs, allow_tf32=False)
        out_intra = tl.dot(qk * D, delta, allow_tf32=False)

    b_o = G[:, None] * hq0 + out_intra
    b_o_out = b_o.to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + (rows[:, None] * HV + i_hv) * V + o_v[None, :],
        b_o_out,
        mask=t_mask[:, None],
    )
    if WRITE_SUM_SQ:
        b_o_f32 = b_o_out.to(tl.float32)
        tl.store(
            sum_sq_ptr + (rows * HV + i_hv) * NV + i_v,
            tl.sum(b_o_f32 * b_o_f32, axis=1),
            mask=t_mask,
        )

    if (i_v == 0) and ((i_hv % GQA_RATIO) == 0):
        tl.store(
            rep_k_ptr + (rows[:, None] * H + i_h) * K + o_k[None, :],
            b_k,
            mask=t_mask[:, None],
        )
    if i_v == 0:
        tl.store(rep_log_g_ptr + rows * HV + i_hv, log_G, mask=t_mask)
    tl.store(
        rep_delta_ptr + (rows[:, None] * HV + i_hv) * V + o_v[None, :],
        delta,
        mask=t_mask[:, None],
    )


# =============================================================================
# 1-Launch 30-Layer Deferred Deterministic-SR Commit Kernel (Align-Boundary Exact!)
# =============================================================================


@triton.jit
def _gdn_wy_commit_all_layers_kernel(
    state_ptrs_ptr,
    state_strides_ptr,
    layer_ids_ptr,
    layer_bt_ptrs_ptr,
    rep_k_ptr,
    rep_delta_ptr,
    rep_log_g_ptr,
    pending_num_reqs_ptr,
    saved_src_ptr,
    saved_dst_ptr,
    saved_bos_ptr,
    saved_num_toks_ptr,
    saved_batch_idx_ptr,
    saved_seq_lens_ptr,
    num_accepted_tokens_gpu_ptr,
    idx_mapping_ptr,
    num_computed_tokens_gpu_ptr,
    wy_committed_req_mask_ptr,
    bt_stride_req: tl.int64,
    idx_mapping_len: tl.int64,
    max_tok_per_layer,
    MAX_REQS: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BT: tl.constexpr,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    STATE_DTYPE_CODE: tl.constexpr,  # 0=fp32, 1=fp16, 2=bf16
    USE_SR: tl.constexpr,
    USE_BF16_COMMIT: tl.constexpr,
    COMMIT_TF32: tl.constexpr,
    INPLACE_SPEC_SLOT: tl.constexpr,
    HAS_COMPUTED_TOKENS: tl.constexpr,
    HAS_ALIGN_BT: tl.constexpr,
    HAS_COMMITTED_MASK: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    lh = tl.program_id(2)
    i_l = lh // HV
    i_hv = lh % HV
    GQA_RATIO: tl.constexpr = HV // H
    i_h = i_hv // GQA_RATIO

    pending = tl.load(pending_num_reqs_ptr)
    if i_n >= pending:
        return
    src = tl.load(saved_src_ptr + i_l * MAX_REQS + i_n).to(tl.int64)
    if src <= 0:
        return
    batch_idx = tl.load(saved_batch_idx_ptr + i_n).to(tl.int64)
    if (batch_idx < 0) | (batch_idx >= idx_mapping_len):
        return
    req_slot = tl.load(idx_mapping_ptr + batch_idx).to(tl.int64)
    if req_slot < 0:
        return
    acc = tl.load(num_accepted_tokens_gpu_ptr + req_slot).to(tl.int64)
    max_t = tl.load(saved_num_toks_ptr + i_n).to(tl.int64)
    acc = tl.minimum(acc, max_t)
    if acc <= 0:
        return

    if INPLACE_SPEC_SLOT:
        dst = src
    else:
        dst = tl.load(saved_dst_ptr + (i_l * MAX_REQS + i_n) * BT + (acc - 1)).to(
            tl.int64
        )
        if dst <= 0:
            return

    bos = tl.load(saved_bos_ptr + i_n).to(tl.int64)
    stride_slot = tl.load(state_strides_ptr + i_l).to(tl.int64)
    layer_id = tl.load(layer_ids_ptr + i_l).to(tl.int32)

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    o_t = tl.arange(0, BT)
    rows = bos + o_t

    k_base = rep_k_ptr + i_l * max_tok_per_layer * H * K
    d_base = rep_delta_ptr + i_l * max_tok_per_layer * HV * V
    g_base = rep_log_g_ptr + i_l * max_tok_per_layer * HV

    acc_mask = o_t < acc
    b_k = tl.load(
        k_base + (rows[:, None] * H + i_h) * K + o_k[None, :],
        mask=acc_mask[:, None],
        other=0.0,
    )
    b_delta = tl.load(
        d_base + (rows[:, None] * HV + i_hv) * V + o_v[None, :],
        mask=acc_mask[:, None],
        other=0.0,
    )
    log_g = tl.load(g_base + rows * HV + i_hv, mask=acc_mask, other=0.0)

    state_head_offs = i_hv * (V * K) + o_v[:, None] * K + o_k[None, :]
    elem_idx_u32 = state_head_offs.to(tl.uint32)

    if STATE_DTYPE_CODE == 0:
        state_base = tl.load(state_ptrs_ptr + i_l).to(tl.pointer_type(tl.float32))
        b_h0 = tl.load(state_base + src * stride_slot + state_head_offs)
    elif STATE_DTYPE_CODE == 1:
        state_base = tl.load(state_ptrs_ptr + i_l).to(tl.pointer_type(tl.float16))
        b_h0 = tl.load(state_base + src * stride_slot + state_head_offs).to(tl.float32)
    else:
        state_base = tl.load(state_ptrs_ptr + i_l).to(tl.pointer_type(tl.bfloat16))
        b_h0 = tl.load(state_base + src * stride_slot + state_head_offs).to(tl.float32)

    # Exact post-step logical token position for deterministic SR seed & align checkpoint
    if HAS_COMPUTED_TOKENS:
        new_num_computed = tl.load(num_computed_tokens_gpu_ptr + req_slot).to(tl.int64)
    else:
        new_num_computed = tl.load(saved_seq_lens_ptr + i_n).to(tl.int64) - max_t + acc

    # Step A: If crossing a Mamba align block boundary with k_align < acc, write the
    # exact intermediate checkpoint state at `aligned_pos` directly to its prefix-cache block!
    crossed_align = False
    k_align = acc
    align_dst = tl.full((), 0, tl.int64)
    if HAS_ALIGN_BT and HAS_COMPUTED_TOKENS and (MAMBA_BLOCK_SIZE > 0):
        num_tokens_running = new_num_computed - acc + 1
        aligned_pos = (new_num_computed // MAMBA_BLOCK_SIZE) * MAMBA_BLOCK_SIZE
        crossed_align = (aligned_pos >= num_tokens_running) & (aligned_pos > 0)
        if crossed_align:
            k_align = aligned_pos - num_tokens_running + 1
            dest_col = aligned_pos // MAMBA_BLOCK_SIZE - 1
            if INPLACE_SPEC_SLOT:
                bt_addr = tl.load(layer_bt_ptrs_ptr + i_l)
                if bt_addr != 0:
                    bt_ptr = bt_addr.to(tl.pointer_type(tl.int32))
                    align_dst = tl.load(
                        bt_ptr + req_slot * bt_stride_req + dest_col
                    ).to(tl.int64)
            else:
                align_dst = tl.load(
                    saved_dst_ptr + (i_l * MAX_REQS + i_n) * BT + (k_align - 1)
                ).to(tl.int64)

            if (k_align > 0) & (k_align < acc) & (align_dst > 0):
                al_mask = o_t < k_align
                log_g_al_end = tl.load(g_base + (bos + k_align - 1) * HV + i_hv)
                g_al_end = tl.exp(log_g_al_end)
                scale_al = tl.where(
                    al_mask, tl.exp(tl.minimum(log_g_al_end - log_g, 0.0)), 0.0
                )
                delta_al = b_delta * scale_al[:, None]
                k_al = tl.where(al_mask[:, None], b_k, 0.0)
                if USE_BF16_COMMIT:
                    upd_al = tl.dot(
                        tl.trans(delta_al.to(tl.bfloat16)),
                        k_al.to(tl.bfloat16),
                        out_dtype=tl.float32,
                    )
                elif COMMIT_TF32:
                    upd_al = tl.dot(tl.trans(delta_al), k_al, allow_tf32=True)
                else:
                    upd_al = tl.dot(tl.trans(delta_al), k_al, allow_tf32=False)
                b_h_al = b_h0 * g_al_end + upd_al
                seed_al = _sr_mix_seed(aligned_pos.to(tl.int32), layer_id)
                _store_state_by_code(
                    state_base,
                    align_dst,
                    stride_slot,
                    state_head_offs,
                    b_h_al,
                    seed_al,
                    elem_idx_u32,
                    STATE_DTYPE_CODE=STATE_DTYPE_CODE,
                    USE_SR=USE_SR,
                )

    # Step B: Commit the accepted state `acc`
    log_g_end = tl.load(g_base + (bos + acc - 1) * HV + i_hv)
    g_end = tl.exp(log_g_end)
    scale_t = tl.where(acc_mask, tl.exp(tl.minimum(log_g_end - log_g, 0.0)), 0.0)
    delta_scaled = b_delta * scale_t[:, None]

    if USE_BF16_COMMIT:
        upd = tl.dot(
            tl.trans(delta_scaled.to(tl.bfloat16)),
            b_k.to(tl.bfloat16),
            out_dtype=tl.float32,
        )
    elif COMMIT_TF32:
        upd = tl.dot(tl.trans(delta_scaled), b_k, allow_tf32=True)
    else:
        upd = tl.dot(tl.trans(delta_scaled), b_k, allow_tf32=False)

    b_h = b_h0 * g_end + upd
    seed_acc = _sr_mix_seed(new_num_computed.to(tl.int32), layer_id)
    _store_state_by_code(
        state_base,
        dst,
        stride_slot,
        state_head_offs,
        b_h,
        seed_acc,
        elem_idx_u32,
        STATE_DTYPE_CODE=STATE_DTYPE_CODE,
        USE_SR=USE_SR,
    )

    # If the boundary landed exactly on token `acc` and `align_dst != dst` (INPLACE_SPEC_SLOT),
    # mirror the exact committed state into the prefix-cache checkpoint block too.
    if HAS_ALIGN_BT and INPLACE_SPEC_SLOT:  # noqa: SIM102
        if crossed_align & (k_align == acc) & (align_dst > 0) & (align_dst != dst):
            _store_state_by_code(
                state_base,
                align_dst,
                stride_slot,
                state_head_offs,
                b_h,
                seed_acc,
                elem_idx_u32,
                STATE_DTYPE_CODE=STATE_DTYPE_CODE,
                USE_SR=USE_SR,
            )

    if HAS_COMMITTED_MASK and (i_v == 0) and (lh == 0):
        tl.store(wy_committed_req_mask_ptr + req_slot, 1)


# =============================================================================
# Padded-Row-Safe RMSNormGated Epilogue (Patch 14 torch.empty compatible)
# =============================================================================


@triton.jit
def _gdn_mtp_epilogue_flat_kernel(
    out_ptr,
    sum_sq_ptr,
    z_ptr,
    norm_weight_ptr,
    cu_seqlens_ptr,
    stride_z_row,
    stride_z_hv,
    eps,
    total_rows,
    num_requests,
    HV: tl.constexpr,
    V: tl.constexpr,
    NV: tl.constexpr,
    SIGMOID_GATE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= total_rows:
        return
    row = pid // HV
    o_v = tl.arange(0, V)
    p_out = out_ptr + pid * V + o_v

    bos0 = tl.load(cu_seqlens_ptr).to(tl.int64)
    eos_last = tl.load(cu_seqlens_ptr + num_requests).to(tl.int64)
    if (row < bos0) | (row >= eos_last):
        # Cleanly zero padded CUDAGraph rows so Patch 14 torch.empty(core_attn_out) is 100% safe.
        tl.store(p_out, tl.zeros((V,), dtype=out_ptr.dtype.element_ty))
        return
    i_hv = pid % HV

    b_o = tl.load(p_out).to(tl.float32)

    o_nv = tl.arange(0, NV)
    sq_sum = tl.maximum(tl.sum(tl.load(sum_sq_ptr + pid * NV + o_nv)), 0.0)
    rstd = tl.rsqrt(sq_sum / V + eps)

    z_row_ptr = z_ptr + row * stride_z_row + i_hv * stride_z_hv
    b_z = tl.load(z_row_ptr + o_v).to(tl.float32)
    if SIGMOID_GATE:  # noqa: SIM108
        gate = tl.sigmoid(b_z)
    else:
        gate = b_z * tl.sigmoid(b_z)
    w = tl.load(norm_weight_ptr + o_v).to(tl.float32)
    tl.store(p_out, (b_o * rstd * w * gate).to(out_ptr.dtype.element_ty))


# =============================================================================
# Deferred-Commit Registry & State Buffer Manager
# =============================================================================


class _DeferredGDNState:
    MAX_LAYERS = 32
    MAX_REQS = 32
    MAX_TOKS = (
        288  # supports up to c=32 @ T=9 (MTP k=8, 288 toks) and c=8 @ T=16 (DFlash2)
    )
    BT = 16

    def __init__(self) -> None:
        self.initialized = False
        self.hook_registered = False
        self.layer_key_to_idx: dict[tuple[int, int], int] = {}
        self.num_layers = 0
        self.H = 0
        self.HV = 0
        self.K = 0
        self.V = 0
        self.state_dtype_code = 0  # 0=fp32, 1=fp16, 2=bf16
        self.inplace_spec_slot = False
        self.device: torch.device | None = None
        self.state_ptrs: torch.Tensor | None = None
        self.state_strides: torch.Tensor | None = None
        self.layer_ids: torch.Tensor | None = None
        self.layer_bt_ptrs: torch.Tensor | None = None
        self.bt_stride_req: int = 0
        self.mamba_block_size: int = 0
        self.state_ptr_to_bt_addr: dict[int, int] = {}
        self.rep_k: torch.Tensor | None = None
        self.rep_delta: torch.Tensor | None = None
        self.rep_log_g: torch.Tensor | None = None
        self.pending_num_reqs: torch.Tensor | None = None
        self.saved_src: torch.Tensor | None = None
        self.saved_dst: torch.Tensor | None = None
        self.saved_bos: torch.Tensor | None = None
        self.saved_num_toks: torch.Tensor | None = None
        self.saved_batch_idx: torch.Tensor | None = None
        self.saved_seq_lens: torch.Tensor | None = None
        self.wy_committed_req_mask: torch.Tensor | None = None
        self.max_req_slots: int = 0

    def reset_for_testing(self) -> None:
        self.initialized = False
        self.layer_key_to_idx.clear()
        self.num_layers = 0
        self.state_ptr_to_bt_addr.clear()
        self.bt_stride_req = 0
        self.mamba_block_size = 0

    def ensure_init(self, state: torch.Tensor, H: int, HV: int, K: int, V: int) -> bool:
        dtype_code = (
            0
            if state.dtype == torch.float32
            else (1 if state.dtype == torch.float16 else 2)
        )
        if not self.initialized:
            dev = state.device
            self.device = dev
            self.H, self.HV, self.K, self.V = H, HV, K, V
            self.state_dtype_code = dtype_code
            # Allocate persistent buffers outside InferenceMode so they can be
            # updated safely both inside torch.inference_mode() (model forward /
            # CUDAGraph capture) and outside it (initialize_kv_cache / postprocess).
            with torch.inference_mode(False), torch.no_grad():
                self.state_ptrs = torch.zeros(
                    self.MAX_LAYERS, dtype=torch.int64, device=dev
                )
                self.state_strides = torch.zeros(
                    self.MAX_LAYERS, dtype=torch.int64, device=dev
                )
                self.layer_ids = torch.zeros(
                    self.MAX_LAYERS, dtype=torch.int32, device=dev
                )
                self.layer_bt_ptrs = torch.zeros(
                    self.MAX_LAYERS, dtype=torch.int64, device=dev
                )
                self.rep_k = torch.empty(
                    (self.MAX_LAYERS, self.MAX_TOKS, H, K),
                    dtype=torch.float32,
                    device=dev,
                )
                self.rep_delta = torch.empty(
                    (self.MAX_LAYERS, self.MAX_TOKS, HV, V),
                    dtype=torch.float32,
                    device=dev,
                )
                self.rep_log_g = torch.empty(
                    (self.MAX_LAYERS, self.MAX_TOKS, HV),
                    dtype=torch.float32,
                    device=dev,
                )
                self.pending_num_reqs = torch.zeros(1, dtype=torch.int32, device=dev)
                self.saved_src = torch.zeros(
                    (self.MAX_LAYERS, self.MAX_REQS), dtype=torch.int64, device=dev
                )
                self.saved_dst = torch.zeros(
                    (self.MAX_LAYERS, self.MAX_REQS, self.BT),
                    dtype=torch.int64,
                    device=dev,
                )
                self.saved_bos = torch.zeros(
                    self.MAX_REQS, dtype=torch.int64, device=dev
                )
                self.saved_num_toks = torch.zeros(
                    self.MAX_REQS, dtype=torch.int64, device=dev
                )
                self.saved_batch_idx = torch.full(
                    (self.MAX_REQS,), -1, dtype=torch.int32, device=dev
                )
                self.saved_seq_lens = torch.zeros(
                    self.MAX_REQS, dtype=torch.int32, device=dev
                )
            self.initialized = True
        return (
            self.H == H
            and self.HV == HV
            and self.K == K
            and self.V == V
            and self.state_dtype_code == dtype_code
        )

    def ensure_committed_mask(
        self, max_req_slots: int, device: torch.device
    ) -> torch.Tensor:
        if self.wy_committed_req_mask is None or self.max_req_slots < max_req_slots:
            self.max_req_slots = max(max_req_slots, 64)
            with torch.inference_mode(False), torch.no_grad():
                self.wy_committed_req_mask = torch.zeros(
                    self.max_req_slots, dtype=torch.int8, device=device
                )
        return self.wy_committed_req_mask

    def attach_mamba_ctx(
        self,
        mamba_ctx: object,
        static_forward_context: dict[str, object] | None = None,
        max_num_reqs: int = 64,
        kv_cache_config: object = None,
        block_tables: object = None,
    ) -> None:
        """Bind Mamba block tables and pre-register all GDN layers before CUDAGraph capture."""
        self.hook_registered = True
        layer_name_to_bt_addr: dict[str, int] = {}
        if kv_cache_config is not None and block_tables is not None:
            bts = getattr(block_tables, "block_tables", None)
            groups = getattr(kv_cache_config, "kv_cache_groups", None)
            if bts is not None and groups is not None:
                for gid, grp in enumerate(groups):
                    if gid < len(bts):
                        bt_gpu = getattr(bts[gid], "gpu", None)
                        if bt_gpu is not None:
                            raw_ptr = int(bt_gpu.data_ptr())
                            bt_ptr = (
                                raw_ptr - (1 << 64) if raw_ptr >= (1 << 63) else raw_ptr
                            )
                            for lname in getattr(grp, "layer_names", ()):
                                layer_name_to_bt_addr[str(lname)] = bt_ptr
        if mamba_ctx is not None:
            self.bt_stride_req = int(getattr(mamba_ctx, "block_table_stride_req", 0))
            self.mamba_block_size = int(getattr(mamba_ctx, "block_size", 0))
            bt_ptrs = getattr(mamba_ctx, "block_table_ptrs", None)
            state_addrs = getattr(mamba_ctx, "state_base_addrs", None)
            state_gids = getattr(mamba_ctx, "state_group_indices", None)
            if (
                bt_ptrs is not None
                and state_addrs is not None
                and state_gids is not None
            ):
                self.state_ptr_to_bt_addr.clear()
                bt_cpu = bt_ptrs.detach().cpu().tolist()
                addrs_cpu = state_addrs.detach().cpu().tolist()
                gids_cpu = state_gids.detach().cpu().tolist()
                for addr, gid in zip(addrs_cpu, gids_cpu, strict=False):
                    if 0 <= gid < len(bt_cpu):
                        self.state_ptr_to_bt_addr[int(addr)] = int(bt_cpu[gid])
                self.ensure_committed_mask(max_num_reqs, bt_ptrs.device)

        # Eagerly register all GDN layers from static_forward_context so CUDAGraph
        # capture never sees an unregistered layer. Clear any stale registrations
        # from temporary profiling KV caches (_profile_cudagraph_memory) first so
        # commit() never indexes freed profiling KV pointers.
        if isinstance(static_forward_context, dict):
            live_layers: list[
                tuple[torch.Tensor, torch.Tensor, int | None, int, int, int, int, str]
            ] = []
            for layer_name, mod in static_forward_context.items():
                kv = getattr(mod, "kv_cache", None)
                a_log = getattr(mod, "A_log", None)
                if (
                    a_log is None
                    or kv is None
                    or not isinstance(kv, (list, tuple))
                    or len(kv) < 2
                ):
                    continue
                ssm_state = kv[1]
                if not isinstance(ssm_state, torch.Tensor) or ssm_state.ndim != 4:
                    continue
                tp_size = int(getattr(mod, "tp_size", 1))
                H = int(getattr(mod, "num_k_heads", 0)) // tp_size
                HV = int(getattr(mod, "num_v_heads", 0)) // tp_size
                K = int(getattr(mod, "head_k_dim", 0))
                V = int(getattr(mod, "head_v_dim", 0))
                if K == 128 and V == 128 and H > 0 and HV > 0:
                    live_layers.append(
                        (
                            ssm_state,
                            a_log,
                            parse_layer_id(layer_name),
                            H,
                            HV,
                            K,
                            V,
                            str(layer_name),
                        )
                    )
            if live_layers:
                self.layer_key_to_idx.clear()
                self.num_layers = 0
                if self.initialized:
                    with torch.no_grad():
                        assert (
                            self.state_ptrs is not None
                            and self.state_strides is not None
                            and self.layer_ids is not None
                            and self.layer_bt_ptrs is not None
                            and self.pending_num_reqs is not None
                            and self.saved_src is not None
                            and self.saved_dst is not None
                            and self.saved_batch_idx is not None
                        )
                        self.state_ptrs.zero_()
                        self.state_strides.zero_()
                        self.layer_ids.zero_()
                        self.layer_bt_ptrs.zero_()
                        self.pending_num_reqs.zero_()
                        self.saved_src.zero_()
                        self.saved_dst.zero_()
                        self.saved_batch_idx.fill_(-1)
                for ssm_state, a_log, lid, H, HV, K, V, lname in live_layers:
                    if self.ensure_init(ssm_state, H, HV, K, V):
                        idx = self.get_layer_idx(ssm_state, a_log, layer_id=lid)
                        if (
                            idx >= 0
                            and lname in layer_name_to_bt_addr
                            and self.layer_bt_ptrs is not None
                        ):
                            self.layer_bt_ptrs[idx] = layer_name_to_bt_addr[lname]

        # Backfill bt_ptrs only for layers not already mapped by exact layer_name
        if (
            self.initialized
            and self.layer_bt_ptrs is not None
            and self.state_ptrs is not None
            and not layer_name_to_bt_addr
        ):
            for idx in range(self.num_layers):
                sptr = int(self.state_ptrs[idx].item())
                bt_addr = self.state_ptr_to_bt_addr.get(sptr, 0)
                if bt_addr:
                    self.layer_bt_ptrs[idx] = bt_addr

    def get_layer_idx(
        self,
        state: torch.Tensor,
        a_log: torch.Tensor,
        layer_id: int | None = None,
    ) -> int:
        ptr = state.data_ptr()
        key = (ptr, a_log.data_ptr())
        idx = self.layer_key_to_idx.get(key)
        if idx is not None:
            return idx
        if (
            self.num_layers >= self.MAX_LAYERS
            or torch.cuda.is_current_stream_capturing()
        ):
            return -1
        idx = self.num_layers
        self.layer_key_to_idx[key] = idx
        self.num_layers += 1
        assert (
            self.state_ptrs is not None
            and self.state_strides is not None
            and self.layer_ids is not None
            and self.layer_bt_ptrs is not None
        )
        self.state_ptrs[idx] = ptr
        self.state_strides[idx] = state.stride(0)
        self.layer_ids[idx] = idx if layer_id is None else int(layer_id)
        bt_addr = self.state_ptr_to_bt_addr.get(ptr, 0)
        self.layer_bt_ptrs[idx] = bt_addr
        return idx

    def commit(
        self,
        num_reqs: int,
        num_accepted_tokens_gpu: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_computed_tokens_gpu: torch.Tensor | None = None,
    ) -> None:
        if not self.initialized or self.num_layers == 0 or num_reqs <= 0:
            return
        assert self.pending_num_reqs is not None
        BV = 32
        NV = self.V // BV
        use_sr = gdn_fp16_sr_enabled() and self.state_dtype_code in (1, 2)
        use_bf16_commit = os.environ.get("VLLM_METAX_GDN_WY_BF16_COMMIT", "0") == "1"
        commit_tf32 = (
            self.state_dtype_code == 1
            and not use_bf16_commit
            and os.environ.get("VLLM_METAX_GDN_WY_COMMIT_TF32", "1") != "0"
        )
        n_launch = min(num_reqs, self.MAX_REQS)

        mask_t = self.ensure_committed_mask(
            max(num_accepted_tokens_gpu.numel(), num_reqs),
            num_accepted_tokens_gpu.device,
        )
        mask_t.zero_()

        has_align_bt = self.mamba_block_size > 0 and self.bt_stride_req > 0
        if (
            self.state_dtype_code == 1
            and self.V == 128
            and self.K == 128
            and not use_bf16_commit
            and os.environ.get("VLLM_METAX_GDN_C550_COMMIT", "1") != "0"
        ):
            from vllm_metax.ops.c550_qwen4_ops import (
                get_qwen4_c550_ops,
            )

            ext = get_qwen4_c550_ops()
            if ext is not None:
                if os.environ.get(
                    "VLLM_METAX_GDN_C550_COMMIT_V3", "1"
                ) != "0" and hasattr(ext, "gdn_wy_commit_f16_uint4_v3"):
                    bv_v3 = int(
                        os.environ.get("VLLM_METAX_GDN_C550_COMMIT_V3_BV", "128")
                    )
                    nt_v3 = int(
                        os.environ.get("VLLM_METAX_GDN_C550_COMMIT_V3_NT", "128")
                    )
                    _def_m = "1" if n_launch <= 16 else "0"
                    m_v3 = int(
                        os.environ.get("VLLM_METAX_GDN_C550_COMMIT_V3_MODE", _def_m)
                    )
                    ext.gdn_wy_commit_f16_uint4_v3(
                        self.state_ptrs,
                        self.state_strides,
                        self.layer_ids,
                        self.layer_bt_ptrs,
                        self.rep_k,
                        self.rep_delta,
                        self.rep_log_g,
                        self.pending_num_reqs,
                        self.saved_src,
                        self.saved_dst,
                        self.saved_bos,
                        self.saved_num_toks,
                        self.saved_batch_idx,
                        self.saved_seq_lens,
                        num_accepted_tokens_gpu,
                        idx_mapping,
                        num_computed_tokens_gpu,
                        mask_t,
                        self.bt_stride_req,
                        self.MAX_TOKS,
                        self.MAX_REQS,
                        self.H,
                        self.HV,
                        self.BT,
                        self.mamba_block_size,
                        use_sr,
                        self.inplace_spec_slot,
                        has_align_bt,
                        n_launch,
                        self.num_layers,
                        bv_v3,
                        nt_v3,
                        m_v3,
                    )
                elif os.environ.get(
                    "VLLM_METAX_GDN_C550_COMMIT_V2", "1"
                ) != "0" and hasattr(ext, "gdn_wy_commit_f16_uint4_v2"):
                    bv_v2 = int(os.environ.get("VLLM_METAX_GDN_C550_COMMIT_BV", "32"))
                    nt_v2 = int(os.environ.get("VLLM_METAX_GDN_C550_COMMIT_NT", "128"))
                    ext.gdn_wy_commit_f16_uint4_v2(
                        self.state_ptrs,
                        self.state_strides,
                        self.layer_ids,
                        self.layer_bt_ptrs,
                        self.rep_k,
                        self.rep_delta,
                        self.rep_log_g,
                        self.pending_num_reqs,
                        self.saved_src,
                        self.saved_dst,
                        self.saved_bos,
                        self.saved_num_toks,
                        self.saved_batch_idx,
                        self.saved_seq_lens,
                        num_accepted_tokens_gpu,
                        idx_mapping,
                        num_computed_tokens_gpu,
                        mask_t,
                        self.bt_stride_req,
                        self.MAX_TOKS,
                        self.MAX_REQS,
                        self.H,
                        self.HV,
                        self.BT,
                        self.mamba_block_size,
                        use_sr,
                        self.inplace_spec_slot,
                        has_align_bt,
                        n_launch,
                        self.num_layers,
                        bv_v2,
                        nt_v2,
                    )
                else:
                    ext.gdn_wy_commit_f16_uint4(
                        self.state_ptrs,
                        self.state_strides,
                        self.layer_ids,
                        self.layer_bt_ptrs,
                        self.rep_k,
                        self.rep_delta,
                        self.rep_log_g,
                        self.pending_num_reqs,
                        self.saved_src,
                        self.saved_dst,
                        self.saved_bos,
                        self.saved_num_toks,
                        self.saved_batch_idx,
                        self.saved_seq_lens,
                        num_accepted_tokens_gpu,
                        idx_mapping,
                        num_computed_tokens_gpu,
                        mask_t,
                        self.bt_stride_req,
                        self.MAX_TOKS,
                        self.MAX_REQS,
                        self.H,
                        self.HV,
                        self.BT,
                        self.mamba_block_size,
                        use_sr,
                        self.inplace_spec_slot,
                        has_align_bt,
                        n_launch,
                        self.num_layers,
                        128,
                    )
                self.pending_num_reqs.zero_()
                return
        _gdn_wy_commit_all_layers_kernel[(NV, n_launch, self.num_layers * self.HV)](
            self.state_ptrs,
            self.state_strides,
            self.layer_ids,
            self.layer_bt_ptrs,
            self.rep_k,
            self.rep_delta,
            self.rep_log_g,
            self.pending_num_reqs,
            self.saved_src,
            self.saved_dst,
            self.saved_bos,
            self.saved_num_toks,
            self.saved_batch_idx,
            self.saved_seq_lens,
            num_accepted_tokens_gpu,
            idx_mapping,
            num_computed_tokens_gpu,
            mask_t,
            self.bt_stride_req,
            int(idx_mapping.numel()),
            self.MAX_TOKS,
            MAX_REQS=self.MAX_REQS,
            H=self.H,
            HV=self.HV,
            K=self.K,
            V=self.V,
            BV=BV,
            BT=self.BT,
            MAMBA_BLOCK_SIZE=self.mamba_block_size,
            STATE_DTYPE_CODE=self.state_dtype_code,
            USE_SR=use_sr,
            USE_BF16_COMMIT=use_bf16_commit,
            COMMIT_TF32=commit_tf32,
            INPLACE_SPEC_SLOT=self.inplace_spec_slot,
            HAS_COMPUTED_TOKENS=(num_computed_tokens_gpu is not None),
            HAS_ALIGN_BT=has_align_bt,
            HAS_COMMITTED_MASK=self.inplace_spec_slot,
            num_warps=4,
            num_stages=1,
        )
        self.pending_num_reqs.zero_()


_DEFERRED_GDN = _DeferredGDNState()


def commit_deferred_gdn_states(
    num_reqs: int,
    num_accepted_tokens_gpu: torch.Tensor,
    idx_mapping: torch.Tensor,
    num_computed_tokens_gpu: torch.Tensor | None = None,
) -> None:
    """Called by MambaHybridModelState.postprocess_state right before align copy."""
    _DEFERRED_GDN.hook_registered = True
    _DEFERRED_GDN.commit(
        num_reqs,
        num_accepted_tokens_gpu,
        idx_mapping,
        num_computed_tokens_gpu=num_computed_tokens_gpu,
    )


def get_wy_committed_req_mask() -> torch.Tensor | None:
    return _DEFERRED_GDN.wy_committed_req_mask


def clear_wy_committed_req_mask() -> None:
    if _DEFERRED_GDN.wy_committed_req_mask is not None:
        _DEFERRED_GDN.wy_committed_req_mask.zero_()


def mark_deferred_gdn_hook_ready() -> None:
    _DEFERRED_GDN.hook_registered = True


def attach_mamba_ctx_to_deferred_gdn(
    mamba_ctx: object,
    static_forward_context: dict[str, object] | None = None,
    max_num_reqs: int = 64,
    kv_cache_config: object = None,
    block_tables: object = None,
) -> None:
    _DEFERRED_GDN.attach_mamba_ctx(
        mamba_ctx,
        static_forward_context=static_forward_context,
        max_num_reqs=max_num_reqs,
        kv_cache_config=kv_cache_config,
        block_tables=block_tables,
    )


# =============================================================================
# Public Dispatch Entrypoints (Fused-Norm Decode + Mixed-Batch Raw Verify)
# =============================================================================


def _can_use_metax_triton(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
    output_gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    output_gate_activation: str = "sigmoid",
) -> tuple[bool, int, int, int, int, int, int]:
    if (
        mixed_qkv.dim() != 2
        or state.dim() != 4
        or state_indices.dim() != 2
        or out.dim() != 3
    ):
        return (False, 0, 0, 0, 0, 0, 0)

    num_tokens = mixed_qkv.shape[0]
    HV, V = out.shape[1], out.shape[2]
    K = state.shape[3]
    num_requests = cu_seqlens.numel() - 1

    if K != 128 or V != 128 or num_requests <= 0 or num_tokens <= 0:
        return (False, 0, 0, 0, 0, 0, 0)

    rem = mixed_qkv.shape[1] - HV * V
    if rem <= 0 or rem % (2 * K) != 0:
        return (False, 0, 0, 0, 0, 0, 0)
    H = rem // (2 * K)

    ok = (
        HV % H == 0
        and mixed_qkv.stride(1) == 1
        and a.shape == (num_tokens, HV)
        and b.shape == (num_tokens, HV)
        and a.stride(1) == 1
        and b.stride(1) == 1
        and A_log.is_contiguous()
        and A_log.numel() == HV
        and dt_bias.is_contiguous()
        and dt_bias.numel() == HV
        and state.shape[1] == HV
        and state.shape[2] == V
        and state.stride(1) == V * K
        and state.stride(2) == K
        and state.stride(3) == 1
        and state.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and state_indices.shape[0] == num_requests
        and state_indices.stride(1) == 1
        and cu_seqlens.is_contiguous()
        and num_accepted_tokens.is_contiguous()
        and num_accepted_tokens.numel() == num_requests
        and out.shape == (num_tokens, HV, V)
        and out.is_contiguous()
    )
    if ok and output_gate is not None:
        ok = (
            output_gate.dim() == 3
            and output_gate.shape == (num_tokens, HV, V)
            and output_gate.stride(2) == 1
            and norm_weight is not None
            and norm_weight.is_contiguous()
            and norm_weight.numel() == V
            and output_gate_activation in ("silu", "sigmoid")
        )
    return (ok, H, HV, K, V, num_tokens, num_requests)


def fused_gdn_decode_post_conv_mtp_metax(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    state: torch.Tensor,
    output_gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    scale: float = 128**-0.5,
    norm_eps: float = 1e-5,
    output_gate_activation: str = "silu",
    *,
    layer_id: int | None = None,
    batch_indices: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    max_query_len: int | None = None,
    apply_epilogue: bool = True,
    epilogue_int8_out: tuple[torch.Tensor, torch.Tensor, list[bool]] | None = None,
) -> torch.Tensor:
    if out is None:
        if output_gate is not None:
            out = torch.empty_like(output_gate)
        else:
            HV = A_log.numel()
            V = state.shape[2]
            out = torch.empty(
                (mixed_qkv.shape[0], HV, V),
                dtype=mixed_qkv.dtype,
                device=mixed_qkv.device,
            )

    ok, H, HV, K, V, num_tokens, num_requests = _can_use_metax_triton(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        state_indices,
        cu_seqlens,
        num_accepted_tokens,
        state,
        out,
        output_gate=output_gate if apply_epilogue else None,
        norm_weight=norm_weight if apply_epilogue else None,
        output_gate_activation=output_gate_activation,
    )
    if not ok:
        from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import (
            fused_gdn_decode_post_conv_mtp_triton,
        )

        return fused_gdn_decode_post_conv_mtp_triton(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            state_indices=state_indices,
            cu_seqlens=cu_seqlens,
            num_accepted_tokens=num_accepted_tokens,
            state=state,
            output_gate=output_gate,
            norm_weight=norm_weight,
            out=out,
            scale=scale,
            norm_eps=norm_eps,
            output_gate_activation=output_gate_activation,
        )

    eff_qlen = (
        max_query_len
        if max_query_len is not None
        else max(
            int(state_indices.shape[1]), (num_tokens + num_requests - 1) // num_requests
        )
    )
    # The allocation may have declined single-slot mode at the scheduler
    # limits. Even a small replay must read accepted - 1 on a multi-slot table.
    inplace_spec_slot = state_indices.shape[1] == 1

    use_wy = (
        wy_gdn_enabled()
        and _DEFERRED_GDN.hook_registered
        and num_requests <= _DeferredGDNState.MAX_REQS
        and num_tokens <= _DeferredGDNState.MAX_TOKS
        and eff_qlen <= _DeferredGDNState.BT
        and (inplace_spec_slot or eff_qlen >= 2)
    )

    prec = os.environ.get("VLLM_METAX_GDN_WY_PRECISION", "").strip().lower()
    use_fp16_k64 = (
        use_wy
        and state.dtype == torch.float16
        and K == 128
        and (
            prec == "fp16"
            or (
                prec in ("", "tf32")
                and os.environ.get("VLLM_METAX_GDN_WY_FP16_FAST", "1") != "0"
            )
        )
    )
    if use_fp16_k64:
        BV = 32 if num_requests == 1 else 64
    else:
        req_bv = int(os.environ.get("VLLM_METAX_GDN_WY_BV", "64")) if use_wy else 32
        BV = req_bv if (use_wy and req_bv in (32, 64) and V % req_bv == 0) else 32
    NV = V // BV
    sum_sq = (
        torch.empty((num_tokens, HV, NV), dtype=torch.float32, device=out.device)
        if apply_epilogue
        else out  # unused dummy pointer when WRITE_SUM_SQ=False
    )

    ran_wy = False
    if use_wy and _DEFERRED_GDN.ensure_init(state, H, HV, K, V):
        layer_idx = _DEFERRED_GDN.get_layer_idx(state, A_log, layer_id=layer_id)
        if layer_idx >= 0:
            _DEFERRED_GDN.inplace_spec_slot = inplace_spec_slot
            need_l4 = eff_qlen > 4
            need_l8 = eff_qlen > 8
            if use_fp16_k64:
                _gdn_wy_verify_fp16_k64_kernel[(NV, num_requests, HV)](
                    mixed_qkv,
                    a,
                    b,
                    A_log,
                    dt_bias,
                    state,
                    state_indices,
                    cu_seqlens,
                    num_accepted_tokens,
                    batch_indices,
                    seq_lens,
                    out,
                    sum_sq,
                    _DEFERRED_GDN.rep_k[layer_idx],  # type: ignore[index]
                    _DEFERRED_GDN.rep_delta[layer_idx],  # type: ignore[index]
                    _DEFERRED_GDN.rep_log_g[layer_idx],  # type: ignore[index]
                    _DEFERRED_GDN.pending_num_reqs,
                    _DEFERRED_GDN.saved_src[layer_idx],  # type: ignore[index]
                    _DEFERRED_GDN.saved_dst[layer_idx],  # type: ignore[index]
                    _DEFERRED_GDN.saved_bos,
                    _DEFERRED_GDN.saved_num_toks,
                    _DEFERRED_GDN.saved_batch_idx,
                    _DEFERRED_GDN.saved_seq_lens,
                    mixed_qkv.stride(0),
                    a.stride(0),
                    b.stride(0),
                    state.stride(0),
                    state_indices.stride(0),
                    state_indices.shape[1],
                    num_requests,
                    scale,
                    H=H,
                    HV=HV,
                    K=K,
                    V=V,
                    BV=BV,
                    BK=64,
                    BT=_DeferredGDNState.BT,
                    IS_FIRST_LAYER=(layer_idx == 0),
                    NEED_L4=need_l4,
                    NEED_L8=need_l8,
                    INPLACE_SPEC_SLOT=inplace_spec_slot,
                    HAS_BATCH_INDICES=(batch_indices is not None),
                    HAS_SEQ_LENS=(seq_lens is not None),
                    WRITE_SUM_SQ=apply_epilogue,
                    num_warps=1,
                    num_stages=1,
                )
            else:
                if prec == "bf16" or (
                    not prec and os.environ.get("VLLM_METAX_GDN_WY_BF16", "0") != "0"
                ):
                    dot_mode = 2
                elif prec == "fp32":
                    dot_mode = 0
                else:
                    dot_mode = 1  # TF32
                _gdn_wy_verify_kernel[(NV, num_requests, HV)](
                    mixed_qkv,
                    a,
                    b,
                    A_log,
                    dt_bias,
                    state,
                    state_indices,
                    cu_seqlens,
                    num_accepted_tokens,
                    batch_indices,
                    seq_lens,
                    out,
                    sum_sq,
                    _DEFERRED_GDN.rep_k[layer_idx],  # type: ignore[index]
                    _DEFERRED_GDN.rep_delta[layer_idx],  # type: ignore[index]
                    _DEFERRED_GDN.rep_log_g[layer_idx],  # type: ignore[index]
                    _DEFERRED_GDN.pending_num_reqs,
                    _DEFERRED_GDN.saved_src[layer_idx],  # type: ignore[index]
                    _DEFERRED_GDN.saved_dst[layer_idx],  # type: ignore[index]
                    _DEFERRED_GDN.saved_bos,
                    _DEFERRED_GDN.saved_num_toks,
                    _DEFERRED_GDN.saved_batch_idx,
                    _DEFERRED_GDN.saved_seq_lens,
                    mixed_qkv.stride(0),
                    a.stride(0),
                    b.stride(0),
                    state.stride(0),
                    state_indices.stride(0),
                    state_indices.shape[1],
                    num_requests,
                    scale,
                    H=H,
                    HV=HV,
                    K=K,
                    V=V,
                    BV=BV,
                    BT=_DeferredGDNState.BT,
                    IS_FIRST_LAYER=(layer_idx == 0),
                    DOT_MODE=dot_mode,
                    NEED_L4=need_l4,
                    NEED_L8=need_l8,
                    INPLACE_SPEC_SLOT=inplace_spec_slot,
                    HAS_BATCH_INDICES=(batch_indices is not None),
                    HAS_SEQ_LENS=(seq_lens is not None),
                    WRITE_SUM_SQ=apply_epilogue,
                    num_warps=4,
                    num_stages=1,
                )
            ran_wy = True

    if not ran_wy:
        if state_indices.shape[1] < eff_qlen and eff_qlen > 1:
            raise RuntimeError(
                "GDN direct MTP fallback requires multi-slot state_indices "
                f"(got {state_indices.shape[1]} columns for query length "
                f"{eff_qlen}, num_requests={num_requests}, "
                f"num_tokens={num_tokens}); disable VLLM_METAX_GDN_WY_SPEC_BLKS0 "
                "or keep batch within WY limits "
                f"(max_reqs={_DeferredGDNState.MAX_REQS}, "
                f"max_toks={_DeferredGDNState.MAX_TOKS})."
            )
        use_sr = gdn_fp16_sr_enabled() and state.dtype in (
            torch.float16,
            torch.bfloat16,
        )
        _gdn_mtp_direct_vsplit_kernel[(NV, num_requests, HV)](
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            state,
            state_indices,
            cu_seqlens,
            num_accepted_tokens,
            seq_lens,
            out,
            sum_sq,
            mixed_qkv.stride(0),
            a.stride(0),
            b.stride(0),
            state.stride(0),
            state_indices.stride(0),
            state_indices.shape[1],
            scale,
            0 if layer_id is None else int(layer_id),
            H=H,
            HV=HV,
            K=K,
            V=V,
            BV=BV,
            HAS_SEQ_LENS=(seq_lens is not None),
            USE_SR=use_sr,
            WRITE_SUM_SQ=apply_epilogue,
            num_warps=4,
            num_stages=1,
        )

    if apply_epilogue:
        assert output_gate is not None and norm_weight is not None
        total_rows = num_tokens * HV
        _used_c550_ep = False
        if (
            HV == 32
            and V == 128
            and out.dtype == torch.bfloat16
            and output_gate.dtype == torch.bfloat16
            and norm_weight.dtype in (torch.bfloat16, torch.float32)
            and cu_seqlens.dtype == torch.int32
            and out.is_contiguous()
            and output_gate.stride(-1) == 1
            and norm_weight.is_contiguous()
        ):
            from vllm_metax.ops.c550_qwen4_ops import (
                get_qwen4_c550_ops,
            )

            _ext = get_qwen4_c550_ops()
            if _ext is not None:
                if (
                    epilogue_int8_out is not None
                    and hasattr(_ext, "gdn_mtp_epilogue_int8_quant_c550")
                    and output_gate.stride(0) % 8 == 0
                    and output_gate.stride(1) % 8 == 0
                    and (output_gate.data_ptr() & 15) == 0
                    and epilogue_int8_out[0].shape == (num_tokens, 4096)
                    and epilogue_int8_out[0].dtype == torch.int8
                    and epilogue_int8_out[0].is_contiguous()
                    and epilogue_int8_out[1].shape == (num_tokens, 1)
                    and epilogue_int8_out[1].dtype == torch.float32
                    and epilogue_int8_out[1].is_contiguous()
                ):
                    _ext.gdn_mtp_epilogue_int8_quant_c550(
                        out,
                        sum_sq,
                        output_gate,
                        norm_weight,
                        cu_seqlens,
                        epilogue_int8_out[0],
                        epilogue_int8_out[1],
                        float(norm_eps),
                        int(num_requests),
                        int(NV),
                        output_gate_activation == "sigmoid",
                    )
                    epilogue_int8_out[2][0] = True
                    _used_c550_ep = True
                else:
                    _ext.gdn_mtp_epilogue_flat(
                        out,
                        sum_sq,
                        output_gate,
                        norm_weight,
                        cu_seqlens,
                        float(norm_eps),
                        int(total_rows),
                        int(num_requests),
                        int(NV),
                        output_gate_activation == "sigmoid",
                    )
                    _used_c550_ep = True
        if not _used_c550_ep:
            _gdn_mtp_epilogue_flat_kernel[(total_rows,)](
                out,
                sum_sq,
                output_gate,
                norm_weight,
                cu_seqlens,
                output_gate.stride(0),
                output_gate.stride(1),
                norm_eps,
                total_rows,
                num_requests,
                HV=HV,
                V=V,
                NV=NV,
                SIGMOID_GATE=(output_gate_activation == "sigmoid"),
                num_warps=1,
                num_stages=1,
            )
    return out
