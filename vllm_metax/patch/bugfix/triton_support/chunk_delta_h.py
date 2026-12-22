# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# -----------------------------------------------------------------------------
# Note: Reduce Triton `num_stages` in `chunk_delta_h` kernels to stay within
#       MACA shared-memory limits, and fuse deterministic FP32 -> FP16/BF16
#       stochastic rounding + direct paged-state scatter on final state
#       writeback (zero extra FP32 buffer, zero VGPR spill on C550).
#
# Affected versions: vLLM 0.32.0 (5df63a7203cd) / 0.33.0, reviewed 2026-12-10.
# -----------------------------------------------------------------------------

# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501

import os

import torch
from vllm.third_party.flash_linear_attention.ops.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.third_party.flash_linear_attention.ops.op import exp, exp2
from vllm.third_party.flash_linear_attention.ops.utils import (
    FLA_CHUNK_SIZE,
)
from vllm.triton_utils import tl, triton

from vllm_metax.patch.utils import patch

_GDN_C550_PREFILL_TUNE = os.environ.get("VLLM_METAX_GDN_C550_PREFILL_TUNE", "1") != "0"
_GDN_CHUNK_H_C550 = os.environ.get("VLLM_METAX_GDN_CHUNK_H_C550", "1") != "0"
_GDN_CHUNK_H_EXT = None
_GDN_CHUNK_H_EXT_TRIED = False


def _get_gdn_chunk_h_c550():
    global _GDN_CHUNK_H_EXT, _GDN_CHUNK_H_EXT_TRIED
    if not _GDN_CHUNK_H_C550:
        return None
    if not _GDN_CHUNK_H_EXT_TRIED:
        _GDN_CHUNK_H_EXT_TRIED = True
        try:
            from vllm_metax.ops.c550_qwen4_ops import (
                get_gdn_prefill_c550_ops,
            )

            ext = get_gdn_prefill_c550_ops()
            if ext is not None and hasattr(ext, "chunk_delta_h_v2_c550"):
                _GDN_CHUNK_H_EXT = ext
        except Exception:
            _GDN_CHUNK_H_EXT = None
    return _GDN_CHUNK_H_EXT


@triton.jit
def _sr_mix_seed(token_pos, layer_id):
    """Deterministic per-request, per-layer 32-bit seed (batch-invariant)."""
    s = (token_pos.to(tl.uint32) * tl.full((), 0x9E3779B9, tl.uint32)) ^ (
        layer_id.to(tl.uint32) * tl.full((), 0x85EBCA6B, tl.uint32)
    )
    s = (s ^ (s >> 16)) * tl.full((), 0x45D9F3B, tl.uint32)
    return s ^ (s >> 16)


@triton.jit
def _sr_f32_to_f16(x_f32, seed_u32, elem_idx_u32):
    """Unbiased bit-level FP32 -> FP16 stochastic rounding (zero Blackwell cvt.rs).

    Because FP32 is sign-magnitude and max finite FP16 (65504.0 = 0x477FE000) has
    all 13 LSBs equal to 0, adding a uniform 13-bit mask r13 in [0, 8191] and
    truncating & 0xFFFFE000 is unbiased for both +/- signs, exact at +/-0.0,
    overflow-proof at +/-65504.0, and converts bit-exact via .to(tl.float16).
    """
    h = seed_u32 ^ elem_idx_u32
    h = (h ^ (h >> 16)) * tl.full((), 0x45D9F3B, tl.uint32)
    h = (h ^ (h >> 16)) * tl.full((), 0x45D9F3B, tl.uint32)
    r13 = (h ^ (h >> 16)) & tl.full((), 0x1FFF, tl.uint32)
    xc = tl.minimum(tl.maximum(x_f32, -65504.0), 65504.0)
    u_sr = (xc.to(tl.uint32, bitcast=True) + r13) & tl.full((), 0xFFFFE000, tl.uint32)
    return u_sr.to(tl.float32, bitcast=True).to(tl.float16)


@triton.jit
def _sr_f32_to_bf16(x_f32, seed_u32, elem_idx_u32):
    """Unbiased bit-level FP32 -> BF16 stochastic rounding (16 truncated bits)."""
    h = seed_u32 ^ elem_idx_u32
    h = (h ^ (h >> 16)) * tl.full((), 0x45D9F3B, tl.uint32)
    h = (h ^ (h >> 16)) * tl.full((), 0x45D9F3B, tl.uint32)
    r16 = (h ^ (h >> 16)) & tl.full((), 0xFFFF, tl.uint32)
    xc = tl.minimum(tl.maximum(x_f32, -3.38953139e38), 3.38953139e38)
    u_sr = (xc.to(tl.uint32, bitcast=True) + r16) & tl.full((), 0xFFFF0000, tl.uint32)
    return u_sr.to(tl.float32, bitcast=True).to(tl.bfloat16)


@triton.jit
def _store_state_tile_sr(
    p_ht,
    b_h,
    mask_ht,
    seed_u32,
    elem_idx_u32,
    USE_SR: tl.constexpr,
):
    dst_ty: tl.constexpr = p_ht.dtype.element_ty
    if USE_SR and (dst_ty == tl.float16):
        tl.store(p_ht, _sr_f32_to_f16(b_h, seed_u32, elem_idx_u32), mask=mask_ht)
    elif USE_SR and (dst_ty == tl.bfloat16):
        tl.store(p_ht, _sr_f32_to_bf16(b_h, seed_u32, elem_idx_u32), mask=mask_ht)
    else:
        tl.store(p_ht, b_h.to(dst_ty), mask=mask_ht)


@patch(
    "vllm.third_party.flash_linear_attention.ops.chunk_delta_h",
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
)
@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "SAVE_NEW_VALUE": lambda args: args["v_new"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "HAS_INITIAL_STATE_INDICES": lambda args: args.get("h0_indices") is not None,
        "HAS_FINAL_STATE_INDICES": lambda args: args.get("ht_indices") is not None,
        "HAS_SEQ_LENS": lambda args: args.get("seq_lens") is not None,
        "HAS_CHECKPOINT": lambda args: args.get("ckpt_offsets") is not None,
    }
)
@triton.jit(do_not_specialize=["T", "layer_id"])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_EXP2: tl.constexpr,
    # Optional MetaX fused direct-scatter & deterministic SR arguments:
    h0_indices=None,
    has_initial_state_ptr=None,
    ht_indices=None,
    seq_lens=None,
    stride_h0_slot: tl.int64 = 0,
    stride_ht_slot: tl.int64 = 0,
    layer_id: tl.int32 = 0,
    HAS_INITIAL_STATE_INDICES: tl.constexpr = False,
    HAS_FINAL_STATE_INDICES: tl.constexpr = False,
    ckpt_offsets=None,
    ckpt_indices=None,
    HAS_SEQ_LENS: tl.constexpr = False,
    HAS_CHECKPOINT: tl.constexpr = False,
    USE_SR: tl.constexpr = False,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # [BV, BK] — kept strictly in FP32 registers across the entire NT chunk loop
    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([BV, 64], dtype=tl.float32)

    # calculate offset
    h += ((boh * H + i_h) * V * K).to(tl.int64)
    v += ((bos * H + i_h) * V).to(tl.int64)
    k += ((bos * Hg + i_h // (H // Hg)) * K).to(tl.int64)
    w += ((bos * H + i_h) * K).to(tl.int64)
    if SAVE_NEW_VALUE:
        v_new += ((bos * H + i_h) * V).to(tl.int64)
    stride_v = H * V
    stride_h = H * V * K
    stride_k = Hg * K
    stride_w = H * K

    # load initial state
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K

    if USE_INITIAL_STATE:
        if HAS_INITIAL_STATE_INDICES:
            do_load = tl.load(has_initial_state_ptr + i_n).to(tl.int1)
            h0_slot = tl.load(h0_indices + i_n).to(tl.int64)
            do_load = do_load & (h0_slot > 0)
            h0_base = h0 + h0_slot * stride_h0_slot + i_h.to(tl.int64) * V * K
        else:
            do_load = True
            h0_base = h0 + i_nh.to(tl.int64) * V * K
        if do_load:
            p_h0_1 = h0_base + o_v[:, None] * K + o_k1[None, :]
            m_h0_1 = m_v[:, None] & m_k1[None, :]
            b_h1 += tl.load(p_h0_1, mask=m_h0_1, other=0.0).to(tl.float32)
            if K > 64:
                p_h0_2 = h0_base + o_v[:, None] * K + o_k2[None, :]
                m_h0_2 = m_v[:, None] & m_k2[None, :]
                b_h2 += tl.load(p_h0_2, mask=m_h0_2, other=0.0).to(tl.float32)
            if K > 128:
                p_h0_3 = h0_base + o_v[:, None] * K + o_k3[None, :]
                m_h0_3 = m_v[:, None] & m_k3[None, :]
                b_h3 += tl.load(p_h0_3, mask=m_h0_3, other=0.0).to(tl.float32)
            if K > 192:
                p_h0_4 = h0_base + o_v[:, None] * K + o_k4[None, :]
                m_h0_4 = m_v[:, None] & m_k4[None, :]
                b_h4 += tl.load(p_h0_4, mask=m_h0_4, other=0.0).to(tl.float32)

    if HAS_CHECKPOINT:
        ckpt_off = tl.load(ckpt_offsets + i_n).to(tl.int64)
        ckpt_slot = tl.load(ckpt_indices + i_n).to(tl.int64)
        has_req_ckpt = (ckpt_off > 0) & (ckpt_slot > 0) & (ckpt_off < T)
        ckpt_chunk = tl.where(has_req_ckpt, (ckpt_off - 1) // BT, -1)
    else:
        ckpt_off = tl.full((), 0, tl.int64)
        ckpt_slot = tl.full((), 0, tl.int64)
        ckpt_chunk = tl.full((), -1, tl.int64)

    # main recurrence
    for i_t in tl.range(NT):
        o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
        m_t = o_t < T
        p_h1 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k1[None, :]
        m_h1 = m_v[:, None] & m_k1[None, :]
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_h1)
        if K > 64:
            p_h2 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k2[None, :]
            m_h2 = m_v[:, None] & m_k2[None, :]
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_h2)
        if K > 128:
            p_h3 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k3[None, :]
            m_h3 = m_v[:, None] & m_k3[None, :]
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=m_h3)
        if K > 192:
            p_h4 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k4[None, :]
            m_h4 = m_v[:, None] & m_k4[None, :]
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=m_h4)

        p_w = w + o_t[:, None] * stride_w + o_k1[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
        if K > 64:
            p_w = w + o_t[:, None] * stride_w + o_k2[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
        if K > 128:
            p_w = w + o_t[:, None] * stride_w + o_k3[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype))
        if K > 192:
            p_w = w + o_t[:, None] * stride_w + o_k4[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype))
        p_v = v + o_t[:, None] * stride_v + o_v[None, :]
        b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0) - b_v

        if SAVE_NEW_VALUE:
            p_v = v_new + o_t[:, None] * stride_v + o_v[None, :]
            tl.store(
                p_v, b_v.to(p_v.dtype.element_ty), mask=m_t[:, None] & m_v[None, :]
            )

        if HAS_CHECKPOINT:  # noqa: SIM102
            if i_t == ckpt_chunk:
                ckpt_last_idx = ckpt_off - 1
                m_ckpt = o_t < ckpt_off
                if USE_G:
                    b_g_ck = tl.load(g + bos * H + ckpt_last_idx * H + i_h)
                    p_g_ck = g + bos * H + i_h + o_t * H
                    b_g_v = tl.load(p_g_ck, mask=m_t, other=0.0)
                    if USE_EXP2:
                        b_v_ck = (
                            b_v
                            * tl.where(
                                m_ckpt, exp2(tl.where(m_ckpt, b_g_ck - b_g_v, 0.0)), 0.0
                            )[:, None]
                        ).to(k.dtype.element_ty)
                        b_g_ck_e = exp2(b_g_ck)
                    else:
                        b_v_ck = (
                            b_v
                            * tl.where(
                                m_ckpt, exp(tl.where(m_ckpt, b_g_ck - b_g_v, 0.0)), 0.0
                            )[:, None]
                        ).to(k.dtype.element_ty)
                        b_g_ck_e = exp(b_g_ck)
                else:
                    b_v_ck = tl.where(m_ckpt[:, None], b_v, 0.0).to(k.dtype.element_ty)
                    b_g_ck_e = 1.0

                ck_base = ht + ckpt_slot * stride_ht_slot + i_h.to(tl.int64) * V * K
                if USE_SR:
                    ck_pos = (
                        (tl.load(seq_lens + i_n) - T + ckpt_off.to(tl.int32))
                        if HAS_SEQ_LENS
                        else ckpt_off.to(tl.int32)
                    )
                    ck_seed = _sr_mix_seed(ck_pos, layer_id)
                    ck_helem = (i_h * V * K).to(tl.uint32)
                else:
                    ck_seed = tl.full((), 0, tl.uint32)
                    ck_helem = tl.full((), 0, tl.uint32)

                p_kc = k + o_k1[:, None] + o_t[None, :] * stride_k
                b_kc = tl.load(p_kc, mask=m_k1[:, None] & m_ckpt[None, :], other=0.0)
                b_h_tmp = b_h1 * b_g_ck_e + tl.trans(tl.dot(b_kc, b_v_ck))
                _store_state_tile_sr(
                    ck_base + o_v[:, None] * K + o_k1[None, :],
                    b_h_tmp,
                    m_v[:, None] & m_k1[None, :],
                    ck_seed,
                    ck_helem + (o_v[:, None] * K + o_k1[None, :]).to(tl.uint32),
                    USE_SR=USE_SR,
                )
                if K > 64:
                    p_kc = k + o_k2[:, None] + o_t[None, :] * stride_k
                    b_kc = tl.load(
                        p_kc, mask=m_k2[:, None] & m_ckpt[None, :], other=0.0
                    )
                    b_h_tmp = b_h2 * b_g_ck_e + tl.trans(tl.dot(b_kc, b_v_ck))
                    _store_state_tile_sr(
                        ck_base + o_v[:, None] * K + o_k2[None, :],
                        b_h_tmp,
                        m_v[:, None] & m_k2[None, :],
                        ck_seed,
                        ck_helem + (o_v[:, None] * K + o_k2[None, :]).to(tl.uint32),
                        USE_SR=USE_SR,
                    )
                if K > 128:
                    p_kc = k + o_k3[:, None] + o_t[None, :] * stride_k
                    b_kc = tl.load(
                        p_kc, mask=m_k3[:, None] & m_ckpt[None, :], other=0.0
                    )
                    b_h_tmp = b_h3 * b_g_ck_e + tl.trans(tl.dot(b_kc, b_v_ck))
                    _store_state_tile_sr(
                        ck_base + o_v[:, None] * K + o_k3[None, :],
                        b_h_tmp,
                        m_v[:, None] & m_k3[None, :],
                        ck_seed,
                        ck_helem + (o_v[:, None] * K + o_k3[None, :]).to(tl.uint32),
                        USE_SR=USE_SR,
                    )
                if K > 192:
                    p_kc = k + o_k4[:, None] + o_t[None, :] * stride_k
                    b_kc = tl.load(
                        p_kc, mask=m_k4[:, None] & m_ckpt[None, :], other=0.0
                    )
                    b_h_tmp = b_h4 * b_g_ck_e + tl.trans(tl.dot(b_kc, b_v_ck))
                    _store_state_tile_sr(
                        ck_base + o_v[:, None] * K + o_k4[None, :],
                        b_h_tmp,
                        m_v[:, None] & m_k4[None, :],
                        ck_seed,
                        ck_helem + (o_v[:, None] * K + o_k4[None, :]).to(tl.uint32),
                        USE_SR=USE_SR,
                    )

        last_idx = min((i_t.to(tl.int64) + 1) * BT, T) - 1
        if USE_G:
            b_g_last = tl.load(g + bos * H + last_idx * H + i_h)
            p_g = g + bos * H + i_h + o_t * H
            b_g = tl.load(p_g, mask=m_t, other=0.0)
            if USE_EXP2:
                b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
                b_g_last = exp2(b_g_last)
            else:
                b_v = b_v * tl.where(m_t, exp(b_g_last - b_g), 0)[:, None]
                b_g_last = exp(b_g_last)
            b_h1 *= b_g_last
            if K > 64:
                b_h2 *= b_g_last
            if K > 128:
                b_h3 *= b_g_last
            if K > 192:
                b_h4 *= b_g_last

        if USE_GK:
            o_k1 = tl.arange(0, 64)
            b_gk_last1 = tl.load(
                gk + (bos + last_idx) * H * K + i_h * K + o_k1,
                mask=(o_k1 < K),
                other=0.0,
            )
            if USE_EXP2:
                b_h1 *= exp2(b_gk_last1)[None, :]
            else:
                b_h1 *= exp(b_gk_last1)[None, :]
            if K > 64:
                b_gk_last2 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k2,
                    mask=(o_k2 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h2 *= exp2(b_gk_last2)[None, :]
                else:
                    b_h2 *= exp(b_gk_last2)[None, :]
            if K > 128:
                b_gk_last3 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k3,
                    mask=(o_k3 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h3 *= exp2(b_gk_last3)[None, :]
                else:
                    b_h3 *= exp(b_gk_last3)[None, :]
            if K > 192:
                b_gk_last4 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k4,
                    mask=(o_k4 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h4 *= exp2(b_gk_last4)[None, :]
                else:
                    b_h4 *= exp(b_gk_last4)[None, :]
        b_v = b_v.to(k.dtype.element_ty)

        p_k = k + o_k1[:, None] + o_t[None, :] * stride_k
        b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_h1 += tl.trans(tl.dot(b_k, b_v))
        if K > 64:
            p_k = k + o_k2[:, None] + o_t[None, :] * stride_k
            b_k = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_h2 += tl.trans(tl.dot(b_k, b_v))
        if K > 128:
            p_k = k + o_k3[:, None] + o_t[None, :] * stride_k
            b_k = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_h3 += tl.trans(tl.dot(b_k, b_v))
        if K > 192:
            p_k = k + o_k4[:, None] + o_t[None, :] * stride_k
            b_k = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_h4 += tl.trans(tl.dot(b_k, b_v))

    # epilogue: fused deterministic stochastic rounding + optional direct paged scatter
    if STORE_FINAL_STATE:
        if HAS_FINAL_STATE_INDICES:
            ht_slot = tl.load(ht_indices + i_n).to(tl.int64)
            if ht_slot <= 0:
                return
            ht_base = ht + ht_slot * stride_ht_slot + i_h.to(tl.int64) * V * K
        else:
            ht_base = ht + i_nh.to(tl.int64) * V * K

        if USE_SR:
            token_pos = tl.load(seq_lens + i_n) if HAS_SEQ_LENS else T
            seed_u32 = _sr_mix_seed(token_pos, layer_id)
            head_elem_base = (i_h * V * K).to(tl.uint32)
        else:
            seed_u32 = tl.full((), 0, tl.uint32)
            head_elem_base = tl.full((), 0, tl.uint32)

        p_ht = ht_base + o_v[:, None] * K + o_k1[None, :]
        m_ht = m_v[:, None] & m_k1[None, :]
        e_idx1 = head_elem_base + (o_v[:, None] * K + o_k1[None, :]).to(tl.uint32)
        _store_state_tile_sr(p_ht, b_h1, m_ht, seed_u32, e_idx1, USE_SR=USE_SR)
        if K > 64:
            p_ht = ht_base + o_v[:, None] * K + o_k2[None, :]
            m_ht = m_v[:, None] & m_k2[None, :]
            e_idx2 = head_elem_base + (o_v[:, None] * K + o_k2[None, :]).to(tl.uint32)
            _store_state_tile_sr(p_ht, b_h2, m_ht, seed_u32, e_idx2, USE_SR=USE_SR)
        if K > 128:
            p_ht = ht_base + o_v[:, None] * K + o_k3[None, :]
            m_ht = m_v[:, None] & m_k3[None, :]
            e_idx3 = head_elem_base + (o_v[:, None] * K + o_k3[None, :]).to(tl.uint32)
            _store_state_tile_sr(p_ht, b_h3, m_ht, seed_u32, e_idx3, USE_SR=USE_SR)
        if K > 192:
            p_ht = ht_base + o_v[:, None] * K + o_k4[None, :]
            m_ht = m_v[:, None] & m_k4[None, :]
            e_idx4 = head_elem_base + (o_v[:, None] * K + o_k4[None, :]).to(tl.uint32)
            _store_state_tile_sr(p_ht, b_h4, m_ht, seed_u32, e_idx4, USE_SR=USE_SR)


# Thread-local / step-local direct-scatter context set by qwen_gdn_linear_attn
# prefill patch so FLA chunk_gated_delta_rule writes directly into ssm_state
# with deterministic SR and zero extra FP32 final_state buffer.
_PREFILL_DIRECT_STATE_CTX: dict[str, object] = {}


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "SAVE_NEW_VALUE": lambda args: args["v_new"] is not None,
        "HAS_CKPT_INDICES": lambda args: args.get("ckpt_indices") is not None,
    }
)
@triton.jit(do_not_specialize=["layer_id"])
def chunk_gated_delta_rule_fwd_kernel_h_vseg(
    k,
    v,
    w,
    v_new,
    g,
    h,
    h0,
    ht,
    req_seg_offsets,
    seg_cu_seqlens,
    seg_chunk_offsets,
    seg_end_pos,
    seg_ckpt_req_idx,
    h0_indices,
    has_initial_state_ptr,
    ht_indices,
    ckpt_indices,
    stride_h0_slot: tl.int64,
    stride_ht_slot: tl.int64,
    layer_id: tl.int32,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    USE_EXP2: tl.constexpr,
    HAS_CKPT_INDICES: tl.constexpr,
    USE_SR: tl.constexpr,
):
    """1-launch Option B Virtual-Segment chunk_delta_h with in-register FP16-SR.

    Walks all virtual segments [seg_beg, seg_end) of request i_n sequentially in
    a single CTA, keeping b_h in FP32 registers across chunks, applying exact
    deterministic FP16-SR at every segment boundary (matching multi-pass chunked
    prefill bit-for-bit with zero HBM round-trips), writing checkpoint directly
    to ckpt_indices[ck_r] when seg_ckpt_req_idx[s] >= 0, and writing final state
    to ht_indices[i_n] on the final segment.
    """
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    i_hg = i_h // (H // Hg)

    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([BV, 64], dtype=tl.float32)

    stride_v = H * V
    stride_h = H * V * K
    stride_k = Hg * K
    stride_w = H * K

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K

    m_h1 = m_v[:, None] & m_k1[None, :]
    m_h2 = m_v[:, None] & m_k2[None, :]
    m_h3 = m_v[:, None] & m_k3[None, :]
    m_h4 = m_v[:, None] & m_k4[None, :]

    if USE_INITIAL_STATE:
        do_load = tl.load(has_initial_state_ptr + i_n).to(tl.int1)
        h0_slot = tl.load(h0_indices + i_n).to(tl.int64)
        do_load = do_load & (h0_slot > 0)
        h0_base = h0 + h0_slot * stride_h0_slot + i_h.to(tl.int64) * V * K
        if do_load:
            b_h1 += tl.load(
                h0_base + o_v[:, None] * K + o_k1[None, :], mask=m_h1, other=0.0
            ).to(tl.float32)
            if K > 64:
                b_h2 += tl.load(
                    h0_base + o_v[:, None] * K + o_k2[None, :], mask=m_h2, other=0.0
                ).to(tl.float32)
            if K > 128:
                b_h3 += tl.load(
                    h0_base + o_v[:, None] * K + o_k3[None, :], mask=m_h3, other=0.0
                ).to(tl.float32)
            if K > 192:
                b_h4 += tl.load(
                    h0_base + o_v[:, None] * K + o_k4[None, :], mask=m_h4, other=0.0
                ).to(tl.float32)

    seg_beg = tl.load(req_seg_offsets + i_n).to(tl.int32)
    seg_end = tl.load(req_seg_offsets + i_n + 1).to(tl.int32)
    ht_slot = (
        tl.load(ht_indices + i_n).to(tl.int64)
        if STORE_FINAL_STATE
        else tl.full((), 0, tl.int64)
    )
    head_elem_base = (i_h * V * K).to(tl.uint32)
    e1 = head_elem_base + (o_v[:, None] * K + o_k1[None, :]).to(tl.uint32)
    e2 = head_elem_base + (o_v[:, None] * K + o_k2[None, :]).to(tl.uint32)
    e3 = head_elem_base + (o_v[:, None] * K + o_k3[None, :]).to(tl.uint32)
    e4 = head_elem_base + (o_v[:, None] * K + o_k4[None, :]).to(tl.uint32)
    dst_ty: tl.constexpr = ht.dtype.element_ty

    for i_seg in tl.range(seg_beg, seg_end):
        bos = tl.load(seg_cu_seqlens + i_seg).to(tl.int32)
        eos = tl.load(seg_cu_seqlens + i_seg + 1).to(tl.int32)
        T_s = eos - bos
        NT_s = tl.cdiv(T_s, BT)
        boh = tl.load(seg_chunk_offsets + i_seg).to(tl.int32)

        h_s = h + ((boh.to(tl.int64) * H + i_h) * V * K)
        v_s = v + ((bos.to(tl.int64) * H + i_h) * V)
        k_s = k + ((bos.to(tl.int64) * Hg + i_hg) * K)
        w_s = w + ((bos.to(tl.int64) * H + i_h) * K)
        if SAVE_NEW_VALUE:
            v_new_s = v_new + ((bos.to(tl.int64) * H + i_h) * V)

        for i_t in tl.range(NT_s):
            o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
            m_t = o_t < T_s
            tl.store(
                h_s + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k1[None, :],
                b_h1.to(h.dtype.element_ty),
                mask=m_h1,
            )
            if K > 64:
                tl.store(
                    h_s
                    + i_t.to(tl.int64) * stride_h
                    + o_v[:, None] * K
                    + o_k2[None, :],
                    b_h2.to(h.dtype.element_ty),
                    mask=m_h2,
                )
            if K > 128:
                tl.store(
                    h_s
                    + i_t.to(tl.int64) * stride_h
                    + o_v[:, None] * K
                    + o_k3[None, :],
                    b_h3.to(h.dtype.element_ty),
                    mask=m_h3,
                )
            if K > 192:
                tl.store(
                    h_s
                    + i_t.to(tl.int64) * stride_h
                    + o_v[:, None] * K
                    + o_k4[None, :],
                    b_h4.to(h.dtype.element_ty),
                    mask=m_h4,
                )

            b_w = tl.load(
                w_s + o_t[:, None] * stride_w + o_k1[None, :],
                mask=m_t[:, None] & m_k1[None, :],
                other=0.0,
            )
            b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
            if K > 64:
                b_w = tl.load(
                    w_s + o_t[:, None] * stride_w + o_k2[None, :],
                    mask=m_t[:, None] & m_k2[None, :],
                    other=0.0,
                )
                b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
            if K > 128:
                b_w = tl.load(
                    w_s + o_t[:, None] * stride_w + o_k3[None, :],
                    mask=m_t[:, None] & m_k3[None, :],
                    other=0.0,
                )
                b_v += tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype))
            if K > 192:
                b_w = tl.load(
                    w_s + o_t[:, None] * stride_w + o_k4[None, :],
                    mask=m_t[:, None] & m_k4[None, :],
                    other=0.0,
                )
                b_v += tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype))
            b_v = (
                tl.load(
                    v_s + o_t[:, None] * stride_v + o_v[None, :],
                    mask=m_t[:, None] & m_v[None, :],
                    other=0.0,
                )
                - b_v
            )

            if SAVE_NEW_VALUE:
                tl.store(
                    v_new_s + o_t[:, None] * stride_v + o_v[None, :],
                    b_v.to(v_new.dtype.element_ty),
                    mask=m_t[:, None] & m_v[None, :],
                )

            last_idx = tl.minimum((i_t.to(tl.int64) + 1) * BT, T_s) - 1
            if USE_G:
                b_g_last = tl.load(g + (bos.to(tl.int64) + last_idx) * H + i_h)
                b_g = tl.load(
                    g + (bos.to(tl.int64) + o_t) * H + i_h, mask=m_t, other=0.0
                )
                if USE_EXP2:
                    b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
                    b_g_last = exp2(b_g_last)
                else:
                    b_v = b_v * tl.where(m_t, exp(b_g_last - b_g), 0)[:, None]
                    b_g_last = exp(b_g_last)
                b_h1 *= b_g_last
                if K > 64:
                    b_h2 *= b_g_last
                if K > 128:
                    b_h3 *= b_g_last
                if K > 192:
                    b_h4 *= b_g_last

            b_v = b_v.to(k.dtype.element_ty)
            b_k = tl.load(
                k_s + o_k1[:, None] + o_t[None, :] * stride_k,
                mask=m_k1[:, None] & m_t[None, :],
                other=0.0,
            )
            b_h1 += tl.trans(tl.dot(b_k, b_v))
            if K > 64:
                b_k = tl.load(
                    k_s + o_k2[:, None] + o_t[None, :] * stride_k,
                    mask=m_k2[:, None] & m_t[None, :],
                    other=0.0,
                )
                b_h2 += tl.trans(tl.dot(b_k, b_v))
            if K > 128:
                b_k = tl.load(
                    k_s + o_k3[:, None] + o_t[None, :] * stride_k,
                    mask=m_k3[:, None] & m_t[None, :],
                    other=0.0,
                )
                b_h3 += tl.trans(tl.dot(b_k, b_v))
            if K > 192:
                b_k = tl.load(
                    k_s + o_k4[:, None] + o_t[None, :] * stride_k,
                    mask=m_k4[:, None] & m_t[None, :],
                    other=0.0,
                )
                b_h4 += tl.trans(tl.dot(b_k, b_v))

        # Segment boundary: exact deterministic FP16-SR in-register!
        end_pos_s = tl.load(seg_end_pos + i_seg)
        seed_s = (
            _sr_mix_seed(end_pos_s, layer_id) if USE_SR else tl.full((), 0, tl.uint32)
        )
        if USE_SR and (dst_ty == tl.float16):
            q1 = _sr_f32_to_f16(b_h1, seed_s, e1)
            if K > 64:
                q2 = _sr_f32_to_f16(b_h2, seed_s, e2)
            if K > 128:
                q3 = _sr_f32_to_f16(b_h3, seed_s, e3)
            if K > 192:
                q4 = _sr_f32_to_f16(b_h4, seed_s, e4)
        elif USE_SR and (dst_ty == tl.bfloat16):
            q1 = _sr_f32_to_bf16(b_h1, seed_s, e1)
            if K > 64:
                q2 = _sr_f32_to_bf16(b_h2, seed_s, e2)
            if K > 128:
                q3 = _sr_f32_to_bf16(b_h3, seed_s, e3)
            if K > 192:
                q4 = _sr_f32_to_bf16(b_h4, seed_s, e4)
        else:
            q1 = b_h1.to(dst_ty)
            if K > 64:
                q2 = b_h2.to(dst_ty)
            if K > 128:
                q3 = b_h3.to(dst_ty)
            if K > 192:
                q4 = b_h4.to(dst_ty)

        if HAS_CKPT_INDICES and STORE_FINAL_STATE:
            ck_r = tl.load(seg_ckpt_req_idx + i_seg).to(tl.int32)
            if ck_r >= 0:
                ck_slot = tl.load(ckpt_indices + ck_r).to(tl.int64)
                if ck_slot > 0:
                    ck_base = ht + ck_slot * stride_ht_slot + i_h.to(tl.int64) * V * K
                    tl.store(ck_base + o_v[:, None] * K + o_k1[None, :], q1, mask=m_h1)
                    if K > 64:
                        tl.store(
                            ck_base + o_v[:, None] * K + o_k2[None, :], q2, mask=m_h2
                        )
                    if K > 128:
                        tl.store(
                            ck_base + o_v[:, None] * K + o_k3[None, :], q3, mask=m_h3
                        )
                    if K > 192:
                        tl.store(
                            ck_base + o_v[:, None] * K + o_k4[None, :], q4, mask=m_h4
                        )

        if STORE_FINAL_STATE:  # noqa: SIM102
            if i_seg == seg_end - 1:  # noqa: SIM102
                if ht_slot > 0:
                    ht_base = ht + ht_slot * stride_ht_slot + i_h.to(tl.int64) * V * K
                    tl.store(ht_base + o_v[:, None] * K + o_k1[None, :], q1, mask=m_h1)
                    if K > 64:
                        tl.store(
                            ht_base + o_v[:, None] * K + o_k2[None, :], q2, mask=m_h2
                        )
                    if K > 128:
                        tl.store(
                            ht_base + o_v[:, None] * K + o_k3[None, :], q3, mask=m_h3
                        )
                    if K > 192:
                        tl.store(
                            ht_base + o_v[:, None] * K + o_k4[None, :], q4, mask=m_h4
                        )

        # Carry quantized state in-register to next virtual segment (zero HBM round-trip!)
        b_h1 = q1.to(tl.float32)
        if K > 64:
            b_h2 = q2.to(tl.float32)
        if K > 128:
            b_h3 = q3.to(tl.float32)
        if K > 192:
            b_h4 = q4.to(tl.float32)


def set_prefill_direct_state_ctx(
    ssm_state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
    has_initial_state: torch.Tensor | None,
    seq_lens: torch.Tensor | None,
    layer_id: int,
    ckpt_offsets: torch.Tensor | None = None,
    ckpt_indices: torch.Tensor | None = None,
    vseg_plan: dict[str, object] | None = None,
) -> None:
    if ssm_state is None:
        _PREFILL_DIRECT_STATE_CTX.clear()
        return
    _PREFILL_DIRECT_STATE_CTX["ssm_state"] = ssm_state
    _PREFILL_DIRECT_STATE_CTX["state_indices"] = state_indices
    _PREFILL_DIRECT_STATE_CTX["has_initial_state"] = has_initial_state
    _PREFILL_DIRECT_STATE_CTX["seq_lens"] = seq_lens
    _PREFILL_DIRECT_STATE_CTX["layer_id"] = int(layer_id)
    _PREFILL_DIRECT_STATE_CTX["ckpt_offsets"] = ckpt_offsets
    _PREFILL_DIRECT_STATE_CTX["ckpt_indices"] = ckpt_indices
    _PREFILL_DIRECT_STATE_CTX["vseg_plan"] = vseg_plan


def pop_prefill_direct_state_ctx() -> dict[str, object] | None:
    if not _PREFILL_DIRECT_STATE_CTX:
        return None
    ctx = dict(_PREFILL_DIRECT_STATE_CTX)
    _PREFILL_DIRECT_STATE_CTX.clear()
    return ctx


@patch(
    "vllm.third_party.flash_linear_attention.ops.chunk_delta_h",
    "chunk_gated_delta_rule_fwd_h",
)
def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = FLA_CHUNK_SIZE,
    save_new_value: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    use_exp2: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    B, T, Hg, K = k.shape
    V = u.shape[-1]
    H = u.shape[-2]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        assert chunk_indices is not None
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    h = k.new_empty(B, NT, H, V, K)
    v_new = torch.empty_like(u) if save_new_value else None

    ctx = pop_prefill_direct_state_ctx()
    use_sr_env = os.environ.get("VLLM_METAX_GDN_FP16_SR", "1") != "0"

    # Option B: 1-launch Virtual-Segment chunk_delta_h (when cu_seqlens holds
    # N_seg virtual segments belonging to N_req real requests!).
    vseg_plan = ctx.get("vseg_plan") if ctx is not None else None
    if (
        isinstance(vseg_plan, dict)
        and ctx is not None
        and output_final_state
        and gk is None
        and ctx["ssm_state"] is not None
        and ctx["state_indices"] is not None
        and ctx["has_initial_state"] is not None
        and isinstance(ctx["state_indices"], torch.Tensor)
    ):
        vseg_ssm_state: torch.Tensor = ctx["ssm_state"]  # type: ignore[assignment]
        vseg_state_indices: torch.Tensor = ctx["state_indices"]  # type: ignore[assignment]
        vseg_has_init: torch.Tensor = ctx["has_initial_state"]  # type: ignore[assignment]
        vseg_layer_id: int = ctx["layer_id"]  # type: ignore[assignment]
        vseg_ckpt_idx_raw = ctx.get("ckpt_indices")
        n_req = int(vseg_state_indices.numel())
        use_sr = use_sr_env and vseg_ssm_state.dtype in (torch.float16, torch.bfloat16)
        req_seg_offsets_t: torch.Tensor = vseg_plan["req_seg_offsets"]
        seg_cu_t: torch.Tensor = vseg_plan["seg_cu_seqlens"]
        seg_coff_t: torch.Tensor = vseg_plan["seg_chunk_offsets"]
        seg_epos_t: torch.Tensor = vseg_plan["seg_end_pos"]
        seg_ckreq_t: torch.Tensor = vseg_plan["seg_ckpt_req_idx"]
        vseg_ckpt_idx_t = (
            vseg_ckpt_idx_raw
            if (
                isinstance(vseg_ckpt_idx_raw, torch.Tensor)
                and vseg_ckpt_idx_raw.numel() == n_req
            )
            else None
        )
        # Prefer native C550 Wave64 vseg kernel when available!
        _vseg_c550_done = False
        _vseg_min_n = int(os.environ.get("VLLM_METAX_GDN_VSEG_C550_MIN_N", "1"))
        if (
            n_req >= _vseg_min_n
            and B == 1
            and K == 128
            and V == 128
            and BT == 64
            and (H % Hg == 0)
            and n_req * H <= 65535
            and g is not None
            and not use_exp2
            and save_new_value
            and v_new is not None
            and k.dtype == torch.bfloat16
            and u.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16
            and g.dtype == torch.float32
            and k.is_contiguous()
            and u.is_contiguous()
            and w.is_contiguous()
            and v_new.is_contiguous()
            and g.is_contiguous()
            and vseg_ssm_state.is_cuda
            and vseg_ssm_state.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and os.environ.get("VLLM_METAX_GDN_CHUNK_H_C550", "1") != "0"
        ):
            try:
                from vllm_metax.ops.c550_qwen4_ops import (
                    get_gdn_prefill_c550_ops,
                )

                _pext = get_gdn_prefill_c550_ops()
                _vseg_fn = (
                    getattr(_pext, "chunk_delta_h_v2_vseg_c550", None)
                    if _pext is not None
                    else None
                )
            except Exception:
                _vseg_fn = None
            if _vseg_fn is not None:
                _ck_arg = (
                    vseg_ckpt_idx_t
                    if vseg_ckpt_idx_t is not None
                    else vseg_state_indices[:0]
                )
                _vseg_fn(
                    k,
                    w,
                    u,
                    g,
                    h,
                    v_new,
                    vseg_ssm_state,
                    vseg_state_indices,
                    vseg_has_init,
                    req_seg_offsets_t,
                    seg_cu_t,
                    seg_coff_t,
                    seg_epos_t,
                    seg_ckreq_t,
                    _ck_arg,
                    int(vseg_layer_id),
                    bool(use_sr),
                )
                _vseg_c550_done = True
        if not _vseg_c550_done:
            BV = 32 if V >= 32 else triton.next_power_of_2(V)
            grid = (triton.cdiv(V, BV), n_req * H)
            chunk_gated_delta_rule_fwd_kernel_h_vseg[grid](
                k=k,
                v=u,
                w=w,
                v_new=v_new,
                g=g,
                h=h,
                h0=vseg_ssm_state,
                ht=vseg_ssm_state,
                req_seg_offsets=req_seg_offsets_t,
                seg_cu_seqlens=seg_cu_t,
                seg_chunk_offsets=seg_coff_t,
                seg_end_pos=seg_epos_t,
                seg_ckpt_req_idx=seg_ckreq_t,
                h0_indices=vseg_state_indices,
                has_initial_state_ptr=vseg_has_init,
                ht_indices=vseg_state_indices,
                ckpt_indices=vseg_ckpt_idx_t,
                stride_h0_slot=vseg_ssm_state.stride(0),
                stride_ht_slot=vseg_ssm_state.stride(0),
                layer_id=vseg_layer_id,
                H=H,
                Hg=Hg,
                K=K,
                V=V,
                BT=BT,
                BV=BV,
                USE_EXP2=use_exp2,
                USE_SR=use_sr,
                num_warps=4,
                num_stages=1,
            )
        return h, v_new, None

    if (
        ctx is not None
        and output_final_state
        and ctx["ssm_state"] is not None
        and ctx["state_indices"] is not None
        and ctx["has_initial_state"] is not None
        and isinstance(ctx["state_indices"], torch.Tensor)
        and ctx["state_indices"].numel() == N
    ):
        ssm_state: torch.Tensor = ctx["ssm_state"]  # type: ignore[assignment]
        state_indices: torch.Tensor = ctx["state_indices"]  # type: ignore[assignment]
        has_init: torch.Tensor = ctx["has_initial_state"]  # type: ignore[assignment]
        seq_lens_t: torch.Tensor | None = ctx["seq_lens"]  # type: ignore[assignment]
        layer_id: int = ctx["layer_id"]  # type: ignore[assignment]
        ckpt_offs_raw = ctx.get("ckpt_offsets")
        ckpt_idx_raw = ctx.get("ckpt_indices")
        ckpt_offs_t: torch.Tensor | None = (
            ckpt_offs_raw
            if (
                gk is None
                and isinstance(ckpt_offs_raw, torch.Tensor)
                and isinstance(ckpt_idx_raw, torch.Tensor)
                and ckpt_offs_raw.numel() == N
                and ckpt_idx_raw.numel() == N
            )
            else None
        )
        ckpt_idx_t: torch.Tensor | None = (
            ckpt_idx_raw if ckpt_offs_t is not None else None
        )
        use_sr = use_sr_env and ssm_state.dtype in (torch.float16, torch.bfloat16)

        if (
            N >= 2
            and B == 1
            and K == 128
            and V == 128
            and BT == 64
            and (H % Hg == 0)
            and N * H <= 65535
            and g is not None
            and gk is None
            and not use_exp2
            and save_new_value
            and v_new is not None
            and cu_seqlens is not None
            and chunk_offsets is not None
            and cu_seqlens.dtype == torch.int32
            and chunk_offsets.dtype == torch.int32
            and cu_seqlens.is_contiguous()
            and chunk_offsets.is_contiguous()
            and k.dtype == torch.bfloat16
            and u.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16
            and g.dtype == torch.float32
            and k.is_contiguous()
            and u.is_contiguous()
            and w.is_contiguous()
            and v_new.is_contiguous()
            and g.is_contiguous()
            and h.is_contiguous()
            and ssm_state.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and ssm_state.dim() == 4
            and ssm_state.size(1) == H
            and ssm_state.size(2) == 128
            and ssm_state.size(3) == 128
            and ssm_state.stride(1) == 128 * 128
            and ssm_state.stride(2) == 128
            and ssm_state.stride(3) == 1
            and (ssm_state.stride(0) & 3) == 0
            and (
                (
                    k.data_ptr()
                    | u.data_ptr()
                    | w.data_ptr()
                    | v_new.data_ptr()
                    | h.data_ptr()
                    | ssm_state.data_ptr()
                )
                & 15
            )
            == 0
            and state_indices.dtype == torch.int32
            and state_indices.is_contiguous()
            and has_init.dtype in (torch.bool, torch.uint8)
            and has_init.is_contiguous()
            and (
                seq_lens_t is None
                or (
                    seq_lens_t.dtype == torch.int32
                    and seq_lens_t.is_contiguous()
                    and seq_lens_t.numel() == N
                )
            )
            and (
                ckpt_offs_t is None
                or (
                    ckpt_offs_t.dtype == torch.int32
                    and ckpt_offs_t.is_contiguous()
                    and ckpt_idx_t is not None
                    and ckpt_idx_t.dtype == torch.int32
                    and ckpt_idx_t.is_contiguous()
                )
            )
        ):
            _ch_ext = _get_gdn_chunk_h_c550()
            if _ch_ext is not None:
                _ch_ext.chunk_delta_h_v2_c550(
                    k,
                    u,
                    w,
                    v_new,
                    g,
                    h,
                    ssm_state,
                    ssm_state,
                    cu_seqlens,
                    chunk_offsets,
                    state_indices,
                    has_init,
                    state_indices,
                    seq_lens_t,
                    ckpt_offs_t,
                    ckpt_idx_t,
                    layer_id,
                    use_sr,
                )
                return h, v_new, None

        BV = 32 if V >= 32 else triton.next_power_of_2(V)
        grid = (triton.cdiv(V, BV), N * H)
        _nw = (
            2
            if (
                2 <= N <= 3
                and T >= 2048
                and V == 128
                and ckpt_offs_t is None
                and _GDN_C550_PREFILL_TUNE
            )
            else 4
        )

        chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
            k=k,
            v=u,
            w=w,
            v_new=v_new,
            g=g,
            gk=gk,
            h=h,
            h0=ssm_state,
            ht=ssm_state,
            cu_seqlens=cu_seqlens,
            chunk_offsets=chunk_offsets,
            T=T,
            H=H,
            Hg=Hg,
            K=K,
            V=V,
            BT=BT,
            BV=BV,
            USE_EXP2=use_exp2,
            h0_indices=state_indices,
            has_initial_state_ptr=has_init,
            ht_indices=state_indices,
            seq_lens=seq_lens_t,
            stride_h0_slot=ssm_state.stride(0),
            stride_ht_slot=ssm_state.stride(0),
            layer_id=layer_id,
            ckpt_offsets=ckpt_offs_t,
            ckpt_indices=ckpt_idx_t,
            USE_SR=use_sr,
            num_warps=_nw,
            num_stages=1,
        )
        # Sentinel None indicates direct-scattered into ssm_state already.
        return h, v_new, None

    final_state = (
        k.new_empty(N, H, V, K, dtype=torch.float32) if output_final_state else None
    )

    if (
        N >= 2
        and B == 1
        and K == 128
        and V == 128
        and BT == 64
        and (H % Hg == 0)
        and N * H <= 65535
        and g is not None
        and gk is None
        and not use_exp2
        and save_new_value
        and v_new is not None
        and cu_seqlens is not None
        and chunk_offsets is not None
        and cu_seqlens.dtype == torch.int32
        and chunk_offsets.dtype == torch.int32
        and cu_seqlens.is_contiguous()
        and chunk_offsets.is_contiguous()
        and k.dtype == torch.bfloat16
        and u.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and g.dtype == torch.float32
        and k.is_contiguous()
        and u.is_contiguous()
        and w.is_contiguous()
        and v_new.is_contiguous()
        and g.is_contiguous()
        and h.is_contiguous()
        and (
            (
                k.data_ptr()
                | u.data_ptr()
                | w.data_ptr()
                | v_new.data_ptr()
                | h.data_ptr()
            )
            & 15
        )
        == 0
        and (
            initial_state is None
            or (
                initial_state.is_contiguous()
                and initial_state.dtype
                in (torch.float32, torch.float16, torch.bfloat16)
                and initial_state.shape == (N, H, 128, 128)
                and (initial_state.data_ptr() & 15) == 0
                and (final_state is None or initial_state.dtype == final_state.dtype)
            )
        )
        and (
            final_state is None
            or (
                final_state.is_contiguous()
                and final_state.dtype in (torch.float32, torch.float16, torch.bfloat16)
                and final_state.shape == (N, H, 128, 128)
                and (final_state.data_ptr() & 15) == 0
            )
        )
    ):
        _ch_ext = _get_gdn_chunk_h_c550()
        if _ch_ext is not None:
            _ch_ext.chunk_delta_h_v2_c550(
                k,
                u,
                w,
                v_new,
                g,
                h,
                initial_state,
                final_state,
                cu_seqlens,
                chunk_offsets,
                None,
                None,
                None,
                None,
                None,
                None,
                0,
                False,
            )
            return h, v_new, final_state

    BV = 32 if V >= 32 else triton.next_power_of_2(V)
    grid = (triton.cdiv(V, BV), N * H)
    _nw = (
        2
        if (
            (N >= 4 or (T >= 6144 and N >= 2))
            and V == 128
            and os.environ.get("VLLM_METAX_GDN_C550_PREFILL_TUNE", "1") != "0"
        )
        else 4
    )

    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BV=BV,
        USE_EXP2=use_exp2,
        USE_SR=False,
        num_warps=_nw,
        num_stages=1,
    )
    return h, v_new, final_state
