# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Opt-in Prefill kernels for GLM-5 Next / Sage21 on MACA."""

import os
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vllm.triton_utils import tl, triton


# =============================================================================
# Kernel 1: Fused RMSNormGated (replaces unfused eager PyTorch ops on MACA)
# =============================================================================
@triton.jit
def _fused_rms_norm_gated_kernel(
    X_ptr,
    G_ptr,
    W_ptr,
    Out_ptr,
    n_rows,
    eps: tl.constexpr,
    D: tl.constexpr,
    IS_SIGMOID: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_offs = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = row_offs < n_rows
    col_offs = tl.arange(0, D)
    offs = row_offs[:, None] * D + col_offs[None, :]

    x = tl.load(X_ptr + offs, mask=row_mask[:, None], other=0.0).to(tl.float32)
    g = tl.load(G_ptr + offs, mask=row_mask[:, None], other=0.0).to(tl.float32)

    var = tl.sum(x * x, axis=1) * (1.0 / D)
    rstd = tl.math.rsqrt(var + eps)
    y = x * rstd[:, None]
    if HAS_WEIGHT:
        w = tl.load(W_ptr + col_offs).to(tl.float32)
        y = y * w[None, :]

    sig = tl.sigmoid(g)
    if IS_SIGMOID:
        y = y * sig
    else:
        y = y * g * sig

    tl.store(Out_ptr + offs, y.to(Out_ptr.dtype.element_ty), mask=row_mask[:, None])


def fused_rms_norm_gated_maca(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-5,
    activation: str = "sigmoid",
) -> torch.Tensor:
    orig_shape = x.shape
    D = orig_shape[-1]
    x_2d = x.contiguous().view(-1, D)
    g_2d = g.contiguous().view(-1, D)
    out = torch.empty_like(x_2d)
    n_rows = x_2d.shape[0]
    if n_rows == 0:
        return out.view(orig_shape)
    if n_rows >= 65536:
        rows_per_cta, num_warps = 16, 4
    else:
        rows_per_cta, num_warps = 4, 2
    grid = (triton.cdiv(n_rows, rows_per_cta),)
    _fused_rms_norm_gated_kernel[grid](
        x_2d,
        g_2d,
        weight if weight is not None else x_2d,
        out,
        n_rows,
        eps=eps,
        D=D,
        IS_SIGMOID=(activation == "sigmoid"),
        HAS_WEIGHT=(weight is not None),
        ROWS_PER_CTA=rows_per_cta,
        num_warps=num_warps,
    )
    return out.view(orig_shape)


# =============================================================================
# Kernel 2: Balanced 10-pair Tensor-Core KDA Intra-Chunk KKT
# =============================================================================
@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=[
        triton.Config({"BK": BK}, num_warps=w, num_stages=s)
        for BK in [64, 128]
        for w in [2, 4, 8]
        for s in [1, 2]
    ],
    key=["H", "K", "BT"],
)
@triton.jit(do_not_specialize=["T"])
def _fused_kda_kkt_v2_kernel(
    q,
    k,
    g,
    beta,
    A,
    Aqk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    pair_id = tl.program_id(1)
    i_bh = tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
    else:
        bos = i_b * T

    # 10 lower-triangular (i_i, i_j) pairs for NC=4 (BT=64, BC=16)
    i_i = tl.where(
        pair_id == 0,
        0,
        tl.where(pair_id <= 2, 1, tl.where(pair_id <= 5, 2, 3)),
    )
    i_j = tl.where(
        pair_id == 0,
        0,
        tl.where(
            pair_id <= 2,
            pair_id - 1,
            tl.where(pair_id <= 5, pair_id - 3, pair_id - 6),
        ),
    )

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    A += (bos * H + i_h) * BT
    Aqk += (bos * H + i_h) * BT

    r = tl.arange(0, BC)
    row_base = i_t * BT + i_i * BC
    col_base = i_t * BT + i_j * BC

    # Zero the mirrored upper-triangular block (i_j, i_i) even when the lower
    # block (i_i, i_j) falls past T on a partial tail chunk.
    if i_j < i_i and col_base < T:
        o_iu = col_base + r
        m_iu = o_iu < T
        o_juA = i_i * BC + r
        m_Au = m_iu[:, None] & (o_juA[None, :] < BT)
        z = tl.zeros([BC, BC], dtype=A.dtype.element_ty)
        tl.store(A + o_iu[:, None] * (H * BT) + o_juA[None, :], z, mask=m_Au)
        tl.store(Aqk + o_iu[:, None] * (H * BT) + o_juA[None, :], z, mask=m_Au)

    if row_base >= T:
        return

    o_i = row_base + r
    m_i = o_i < T
    b_b = tl.load(beta + (bos + o_i) * H + i_h, mask=m_i, other=0.0).to(tl.float32)

    o_jA = i_j * BC + r
    m_A = m_i[:, None] & (o_jA[None, :] < BT)
    p_A = A + o_i[:, None] * (H * BT) + o_jA[None, :]
    p_Aqk = Aqk + o_i[:, None] * (H * BT) + o_jA[None, :]

    b_A = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk = tl.zeros([BC, BC], dtype=tl.float32)

    if i_j < i_i:
        o_j = col_base + r
        m_j = o_j < T
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_qk = m_i[:, None] & m_k[None, :]
            m_kj = m_k[:, None] & m_j[None, :]

            b_gn = tl.load(g + row_base * (H * K) + o_k, mask=m_k, other=0.0).to(
                tl.float32
            )
            b_gi = tl.load(
                g + o_i[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0
            ).to(tl.float32)
            b_e_i = tl.math.exp2(b_gi - b_gn[None, :])

            b_ki = (
                tl.load(
                    k + o_i[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0
                ).to(tl.float32)
                * b_e_i
            )
            b_qi = (
                tl.load(
                    q + o_i[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0
                ).to(tl.float32)
                * b_e_i
                * scale
            )

            b_gj = tl.load(
                g + o_k[:, None] + o_j[None, :] * (H * K), mask=m_kj, other=0.0
            ).to(tl.float32)
            b_kj = tl.load(
                k + o_k[:, None] + o_j[None, :] * (H * K), mask=m_kj, other=0.0
            ).to(tl.float32)
            b_ktg = b_kj * tl.math.exp2(b_gn[:, None] - b_gj)

            b_A += tl.dot(b_ki, b_ktg)
            b_Aqk += tl.dot(b_qi, b_ktg)

        b_A *= b_b[:, None]
        tl.store(p_A, b_A.to(A.dtype.element_ty), mask=m_A)
        tl.store(p_Aqk, b_Aqk.to(Aqk.dtype.element_ty), mask=m_A)
    else:
        last_row = tl.minimum(row_base + BC - 1, T - 1)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_qk = m_i[:, None] & m_k[None, :]

            g_first = tl.load(g + row_base * (H * K) + o_k, mask=m_k, other=0.0).to(
                tl.float32
            )
            g_last = tl.load(g + last_row * (H * K) + o_k, mask=m_k, other=0.0).to(
                tl.float32
            )
            g_mid = 0.5 * (g_first + g_last)

            b_gi = tl.load(
                g + o_i[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0
            ).to(tl.float32)
            b_ki_raw = tl.load(
                k + o_i[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0
            ).to(tl.float32)
            b_qi_raw = tl.load(
                q + o_i[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0
            ).to(tl.float32)

            b_ep = tl.math.exp2(b_gi - g_mid[None, :])
            b_em = tl.math.exp2(g_mid[None, :] - b_gi)

            b_ki = b_ki_raw * b_ep
            b_qi = b_qi_raw * b_ep * scale
            b_ktg = tl.trans(b_ki_raw * b_em)

            b_A += tl.dot(b_ki, b_ktg)
            b_Aqk += tl.dot(b_qi, b_ktg)

        b_A = tl.where(r[:, None] > r[None, :], b_A * b_b[:, None], 0.0)
        b_Aqk = tl.where(r[:, None] >= r[None, :], b_Aqk, 0.0)
        tl.store(p_A, b_A.to(A.dtype.element_ty), mask=m_A)
        tl.store(p_Aqk, b_Aqk.to(Aqk.dtype.element_ty), mask=m_A)


def fused_kda_kkt_maca(
    q: torch.Tensor,
    k: torch.Tensor,
    gk: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    NT: int,
    chunk_size: int = 64,
    output_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K = k.shape
    A = torch.empty(B, T, H, chunk_size, device=k.device, dtype=output_dtype)
    Aqk = torch.empty(B, T, H, chunk_size, device=k.device, dtype=output_dtype)
    if NT > 0:
        grid = (NT, 10, B * H)
        _fused_kda_kkt_v2_kernel[grid](
            q,
            k,
            gk,
            beta,
            A,
            Aqk,
            scale,
            cu_seqlens,
            chunk_indices,
            T=T,
            H=H,
            K=K,
            BT=chunk_size,
            BC=16,
        )
    return A, Aqk


# =============================================================================
# Kernel 3: Fused mHC Post + Sqrsum (IEEE FMA) + BF16 Prenorm GEMM
# =============================================================================
@triton.jit
def _mhc_post_sqrsum_kernel(
    comb_ptr,
    res_in_ptr,
    post_ptr,
    x_ptr,
    res_out_ptr,
    sqr_ptr,
    T,
    H: tl.constexpr,
    BH: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BH)
    p0 = tl.load(post_ptr + t * 4 + 0).to(tl.float32)
    p1 = tl.load(post_ptr + t * 4 + 1).to(tl.float32)
    p2 = tl.load(post_ptr + t * 4 + 2).to(tl.float32)
    p3 = tl.load(post_ptr + t * 4 + 3).to(tl.float32)

    c00 = tl.load(comb_ptr + t * 16 + 0)
    c01 = tl.load(comb_ptr + t * 16 + 1)
    c02 = tl.load(comb_ptr + t * 16 + 2)
    c03 = tl.load(comb_ptr + t * 16 + 3)
    c10 = tl.load(comb_ptr + t * 16 + 4)
    c11 = tl.load(comb_ptr + t * 16 + 5)
    c12 = tl.load(comb_ptr + t * 16 + 6)
    c13 = tl.load(comb_ptr + t * 16 + 7)
    c20 = tl.load(comb_ptr + t * 16 + 8)
    c21 = tl.load(comb_ptr + t * 16 + 9)
    c22 = tl.load(comb_ptr + t * 16 + 10)
    c23 = tl.load(comb_ptr + t * 16 + 11)
    c30 = tl.load(comb_ptr + t * 16 + 12)
    c31 = tl.load(comb_ptr + t * 16 + 13)
    c32 = tl.load(comb_ptr + t * 16 + 14)
    c33 = tl.load(comb_ptr + t * 16 + 15)

    r_base = t * (4 * H)
    x_base = t * H
    sqr_acc = tl.zeros([BH], dtype=tl.float32)

    for hb in range(0, H, BH):
        offs = hb + c
        xv = tl.load(x_ptr + x_base + offs).to(tl.float32)
        r0 = tl.load(res_in_ptr + r_base + 0 * H + offs).to(tl.float32)
        r1 = tl.load(res_in_ptr + r_base + 1 * H + offs).to(tl.float32)
        r2 = tl.load(res_in_ptr + r_base + 2 * H + offs).to(tl.float32)
        r3 = tl.load(res_in_ptr + r_base + 3 * H + offs).to(tl.float32)

        v0 = tl.math.fma(
            c30,
            r3,
            tl.math.fma(c20, r2, tl.math.fma(c10, r1, tl.math.fma(c00, r0, p0 * xv))),
        )
        v1 = tl.math.fma(
            c31,
            r3,
            tl.math.fma(c21, r2, tl.math.fma(c11, r1, tl.math.fma(c01, r0, p1 * xv))),
        )
        v2 = tl.math.fma(
            c32,
            r3,
            tl.math.fma(c22, r2, tl.math.fma(c12, r1, tl.math.fma(c02, r0, p2 * xv))),
        )
        v3 = tl.math.fma(
            c33,
            r3,
            tl.math.fma(c23, r2, tl.math.fma(c13, r1, tl.math.fma(c03, r0, p3 * xv))),
        )

        o0 = v0.to(tl.bfloat16)
        o1 = v1.to(tl.bfloat16)
        o2 = v2.to(tl.bfloat16)
        o3 = v3.to(tl.bfloat16)

        tl.store(res_out_ptr + r_base + 0 * H + offs, o0)
        tl.store(res_out_ptr + r_base + 1 * H + offs, o1)
        tl.store(res_out_ptr + r_base + 2 * H + offs, o2)
        tl.store(res_out_ptr + r_base + 3 * H + offs, o3)

        f0 = o0.to(tl.float32)
        f1 = o1.to(tl.float32)
        f2 = o2.to(tl.float32)
        f3 = o3.to(tl.float32)
        sqr_acc += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3

    tl.store(sqr_ptr + t, tl.sum(sqr_acc, axis=0))


# One projection weight per mHC layer, so the cache holds one entry per layer and
# is bounded. Entries are keyed by object identity and guarded by a weak
# reference: a freed tensor's id can be handed to a later allocation, and a stale
# entry would then return the transpose of a different weight.
_FN_BF16_CACHE: dict[int, tuple[weakref.ref, int, torch.Tensor]] = {}
_FN_BF16_CACHE_LIMIT = 128


def _cached_fn_bf16_t(
    fn: torch.Tensor, hc_mult: int, hidden_size: int, mix_size: int
) -> torch.Tensor:
    """FP32 `fn` transposed to a contiguous BF16 [hc_mult * hidden_size, mix_size]."""
    shape = (hc_mult * hidden_size, mix_size)
    hit = _FN_BF16_CACHE.get(id(fn))
    if hit is not None:
        ref, version, cached = hit
        owner = ref()
        if owner is fn and version == owner._version and cached.shape == shape:
            return cached
    if len(_FN_BF16_CACHE) >= _FN_BF16_CACHE_LIMIT:
        for key in [k for k, (ref, _, _) in _FN_BF16_CACHE.items() if ref() is None]:
            del _FN_BF16_CACHE[key]
        while len(_FN_BF16_CACHE) >= _FN_BF16_CACHE_LIMIT:
            del _FN_BF16_CACHE[next(iter(_FN_BF16_CACHE))]
    fn_bf16_t = fn.to(torch.bfloat16).t().contiguous()
    _FN_BF16_CACHE[id(fn)] = (weakref.ref(fn), fn._version, fn_bf16_t)
    return fn_bf16_t


def fast_mhc_post_and_prenorm(
    comb_res_mix: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    x: torch.Tensor,
    fn: torch.Tensor,
    *,
    try_c550_mma: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if try_c550_mma:
        from vllm_metax.ops.c550_prefill_ops import try_mhc_post_and_prenorm_c550

        fused = try_mhc_post_and_prenorm_c550(
            comb_res_mix, residual, post_layer_mix, x, fn
        )
        if fused is not None:
            return fused

    num_tokens, hc_mult, hidden_size = residual.shape
    mix_size = fn.shape[0]
    residual_cur = torch.empty_like(residual)
    sqrsum = torch.empty((1, num_tokens), dtype=torch.float32, device=residual.device)
    mixes = torch.empty(
        (1, num_tokens, mix_size), dtype=torch.float32, device=residual.device
    )

    _mhc_post_sqrsum_kernel[(num_tokens,)](
        comb_res_mix.contiguous(),
        residual,
        post_layer_mix.view(num_tokens, hc_mult).contiguous(),
        x.contiguous(),
        residual_cur,
        sqrsum[0],
        num_tokens,
        H=hidden_size,
        BH=512,
        num_warps=4,
    )

    fn_bf16_t = _cached_fn_bf16_t(fn, hc_mult, hidden_size, mix_size)

    mm_bf16 = torch.matmul(
        residual_cur.view(num_tokens, hc_mult * hidden_size), fn_bf16_t
    )
    mixes[0].copy_(mm_bf16)
    return residual_cur, mixes, sqrsum


# =============================================================================
# Kernel 4: Fast MoE Top-8 Sum (vectorized BH=512)
# =============================================================================
@triton.jit
def _moe_sum8_kernel(X_ptr, Out_ptr, T, H: tl.constexpr, BLOCK_H: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    c = blk * BLOCK_H + tl.arange(0, BLOCK_H)
    base = row * (8 * H) + c
    acc = tl.load(X_ptr + base).to(tl.float32)
    acc += tl.load(X_ptr + base + 1 * H).to(tl.float32)
    acc += tl.load(X_ptr + base + 2 * H).to(tl.float32)
    acc += tl.load(X_ptr + base + 3 * H).to(tl.float32)
    acc += tl.load(X_ptr + base + 4 * H).to(tl.float32)
    acc += tl.load(X_ptr + base + 5 * H).to(tl.float32)
    acc += tl.load(X_ptr + base + 6 * H).to(tl.float32)
    acc += tl.load(X_ptr + base + 7 * H).to(tl.float32)
    tl.store(Out_ptr + row * H + c, acc.to(tl.bfloat16))


def fast_moe_sum8(inp: torch.Tensor, out: torch.Tensor) -> None:
    T = inp.shape[0]
    if T == 0:
        return
    _moe_sum8_kernel[(T, 4096 // 512)](inp, out, T, H=4096, BLOCK_H=512, num_warps=4)


# =============================================================================
# Kernel 5: Parallel 4-block 16x16 Triangular Inverse + Merge (BT=64)
# =============================================================================
@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.jit(do_not_specialize=["T"])
def _fast_solve_tril_64_kernel(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1)
    i_b = i_bh // H
    i_h = i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_b * T

    o_i = tl.arange(0, 16)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    stride_t = H * BT
    base_A = A + (bos * H + i_h) * BT
    base_Ai = Ai + (bos * H + i_h) * BT

    t0 = i_t * BT + o_i
    t1 = t0 + 16
    t2 = t0 + 32
    t3 = t0 + 48

    b11 = -tl.where(
        m_A,
        tl.load(
            base_A + t0[:, None] * stride_t + o_i[None, :],
            mask=(t0[:, None] < T),
            other=0.0,
        ).to(tl.float32),
        0.0,
    )
    b22 = -tl.where(
        m_A,
        tl.load(
            base_A + t1[:, None] * stride_t + (o_i[None, :] + 16),
            mask=(t1[:, None] < T),
            other=0.0,
        ).to(tl.float32),
        0.0,
    )
    b33 = -tl.where(
        m_A,
        tl.load(
            base_A + t2[:, None] * stride_t + (o_i[None, :] + 32),
            mask=(t2[:, None] < T),
            other=0.0,
        ).to(tl.float32),
        0.0,
    )
    b44 = -tl.where(
        m_A,
        tl.load(
            base_A + t3[:, None] * stride_t + (o_i[None, :] + 48),
            mask=(t3[:, None] < T),
            other=0.0,
        ).to(tl.float32),
        0.0,
    )

    rem = T - i_t * BT
    for i in range(2, 16):
        mask_row = (o_i == i)[:, None]
        if i < rem:
            r1 = -tl.load(base_A + (i_t * BT + i) * stride_t + o_i).to(tl.float32)
            r1 = r1 + tl.sum(r1[:, None] * b11, axis=0)
            b11 = tl.where(mask_row, r1[None, :], b11)
        if i + 16 < rem:
            r2 = -tl.load(base_A + (i_t * BT + i + 16) * stride_t + (o_i + 16)).to(
                tl.float32
            )
            r2 = r2 + tl.sum(r2[:, None] * b22, axis=0)
            b22 = tl.where(mask_row, r2[None, :], b22)
        if i + 32 < rem:
            r3 = -tl.load(base_A + (i_t * BT + i + 32) * stride_t + (o_i + 32)).to(
                tl.float32
            )
            r3 = r3 + tl.sum(r3[:, None] * b33, axis=0)
            b33 = tl.where(mask_row, r3[None, :], b33)
        if i + 48 < rem:
            r4 = -tl.load(base_A + (i_t * BT + i + 48) * stride_t + (o_i + 48)).to(
                tl.float32
            )
            r4 = r4 + tl.sum(r4[:, None] * b44, axis=0)
            b44 = tl.where(mask_row, r4[None, :], b44)

    b11 = b11 + m_I
    b22 = b22 + m_I
    b33 = b33 + m_I
    b44 = b44 + m_I

    a21 = tl.load(
        base_A + t1[:, None] * stride_t + o_i[None, :],
        mask=(t1[:, None] < T),
        other=0.0,
    ).to(tl.float32)
    a31 = tl.load(
        base_A + t2[:, None] * stride_t + o_i[None, :],
        mask=(t2[:, None] < T),
        other=0.0,
    ).to(tl.float32)
    a32 = tl.load(
        base_A + t2[:, None] * stride_t + (o_i[None, :] + 16),
        mask=(t2[:, None] < T),
        other=0.0,
    ).to(tl.float32)
    a41 = tl.load(
        base_A + t3[:, None] * stride_t + o_i[None, :],
        mask=(t3[:, None] < T),
        other=0.0,
    ).to(tl.float32)
    a42 = tl.load(
        base_A + t3[:, None] * stride_t + (o_i[None, :] + 16),
        mask=(t3[:, None] < T),
        other=0.0,
    ).to(tl.float32)
    a43 = tl.load(
        base_A + t3[:, None] * stride_t + (o_i[None, :] + 32),
        mask=(t3[:, None] < T),
        other=0.0,
    ).to(tl.float32)

    b21 = -tl.dot(tl.dot(b22, a21), b11)
    b32 = -tl.dot(tl.dot(b33, a32), b22)
    b43 = -tl.dot(tl.dot(b44, a43), b33)
    b31 = -tl.dot(b33, tl.dot(a31, b11) + tl.dot(a32, b21))
    b42 = -tl.dot(b44, tl.dot(a42, b22) + tl.dot(a43, b32))
    b41 = -tl.dot(b44, tl.dot(a41, b11) + tl.dot(a42, b21) + tl.dot(a43, b31))

    z16 = tl.zeros([16, 16], dtype=Ai.dtype.element_ty)
    dt = Ai.dtype.element_ty
    tl.store(
        base_Ai + t0[:, None] * stride_t + o_i[None, :],
        b11.to(dt),
        mask=(t0[:, None] < T),
    )
    tl.store(
        base_Ai + t0[:, None] * stride_t + (o_i[None, :] + 16),
        z16,
        mask=(t0[:, None] < T),
    )
    tl.store(
        base_Ai + t0[:, None] * stride_t + (o_i[None, :] + 32),
        z16,
        mask=(t0[:, None] < T),
    )
    tl.store(
        base_Ai + t0[:, None] * stride_t + (o_i[None, :] + 48),
        z16,
        mask=(t0[:, None] < T),
    )

    tl.store(
        base_Ai + t1[:, None] * stride_t + o_i[None, :],
        b21.to(dt),
        mask=(t1[:, None] < T),
    )
    tl.store(
        base_Ai + t1[:, None] * stride_t + (o_i[None, :] + 16),
        b22.to(dt),
        mask=(t1[:, None] < T),
    )
    tl.store(
        base_Ai + t1[:, None] * stride_t + (o_i[None, :] + 32),
        z16,
        mask=(t1[:, None] < T),
    )
    tl.store(
        base_Ai + t1[:, None] * stride_t + (o_i[None, :] + 48),
        z16,
        mask=(t1[:, None] < T),
    )

    tl.store(
        base_Ai + t2[:, None] * stride_t + o_i[None, :],
        b31.to(dt),
        mask=(t2[:, None] < T),
    )
    tl.store(
        base_Ai + t2[:, None] * stride_t + (o_i[None, :] + 16),
        b32.to(dt),
        mask=(t2[:, None] < T),
    )
    tl.store(
        base_Ai + t2[:, None] * stride_t + (o_i[None, :] + 32),
        b33.to(dt),
        mask=(t2[:, None] < T),
    )
    tl.store(
        base_Ai + t2[:, None] * stride_t + (o_i[None, :] + 48),
        z16,
        mask=(t2[:, None] < T),
    )

    tl.store(
        base_Ai + t3[:, None] * stride_t + o_i[None, :],
        b41.to(dt),
        mask=(t3[:, None] < T),
    )
    tl.store(
        base_Ai + t3[:, None] * stride_t + (o_i[None, :] + 16),
        b42.to(dt),
        mask=(t3[:, None] < T),
    )
    tl.store(
        base_Ai + t3[:, None] * stride_t + (o_i[None, :] + 32),
        b43.to(dt),
        mask=(t3[:, None] < T),
    )
    tl.store(
        base_Ai + t3[:, None] * stride_t + (o_i[None, :] + 48),
        b44.to(dt),
        mask=(t3[:, None] < T),
    )


def fast_solve_tril_64(
    A: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    B, T, H, BT = A.shape
    assert BT == 64
    if chunk_indices is None and cu_seqlens is not None:
        from vllm.third_party.flash_linear_attention.ops.index import (
            prepare_chunk_indices,
        )

        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    if cu_seqlens is None:
        NT = triton.cdiv(T, BT)
    else:
        assert chunk_indices is not None
        NT = len(chunk_indices)
    Ai = torch.empty((B, T, H, BT), dtype=output_dtype, device=A.device)
    _fast_solve_tril_64_kernel[(NT, B * H)](
        A,
        Ai,
        cu_seqlens,
        chunk_indices,
        T,
        H=H,
        BT=BT,
        num_warps=2,
        num_stages=2,
    )
    return Ai


# =============================================================================
# Kernel 6: Native xcore1000 Block-Skipping Masked MHA D=256 (CTK64)
# =============================================================================
_MASKED_MHA_EXT: Any = None


def _get_masked_mha_ext() -> Any:
    global _MASKED_MHA_EXT
    if _MASKED_MHA_EXT is not None:
        return _MASKED_MHA_EXT
    from vllm_metax.ops.attention.mla import load_masked_mha_ctk64_ext

    _MASKED_MHA_EXT = load_masked_mha_ctk64_ext()
    return _MASKED_MHA_EXT


# row_req / row_qtile / req_indices / qo_tile_indices are a pure function of the
# per-request query lengths, and every sparse-attention layer of one Prefill step
# calls the wrapper below with the same list. Rebuilding them costs 1.0 ms for a
# single request and up to 4.0 ms for 32, so the last two sets are reused. The
# extension only reads these tensors.
_MHA_INDEX_CACHE: dict[tuple[tuple[int, ...], int, str], tuple[Any, ...]] = {}
_MHA_INDEX_CACHE_LIMIT = 2


def _masked_mha_index_metadata(
    q_lens: list[int], total_q: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Per-row request ids and query-tile maps for one Masked MHA step."""
    key = (tuple(q_lens), total_q, str(device))
    cached = _MHA_INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    if len(q_lens) == 1:
        n_q_tiles = (total_q + 127) // 128
        row_req = torch.zeros((total_q,), dtype=torch.int32, device=device)
        row_qtile = torch.arange(total_q, dtype=torch.int32, device=device) >> 7
        req_indices = torch.zeros((n_q_tiles,), dtype=torch.int32, device=device)
        qo_tile_indices = torch.arange(n_q_tiles, dtype=torch.int32, device=device)
    else:
        req_idx_list: list[int] = []
        qtile_list: list[int] = []
        row_req_arr = np.empty(total_q, dtype=np.int32)
        row_qtile_arr = np.empty(total_q, dtype=np.int32)
        tile_base = 0
        row_base = 0
        for b, ql in enumerate(q_lens):
            nt = (ql + 127) // 128
            req_idx_list.extend([b] * nt)
            qtile_list.extend(range(nt))
            row_req_arr[row_base : row_base + ql] = b
            row_qtile_arr[row_base : row_base + ql] = tile_base + (
                np.arange(ql, dtype=np.int32) >> 7
            )
            tile_base += nt
            row_base += ql
        n_q_tiles = tile_base
        row_req = torch.from_numpy(row_req_arr).to(device=device, non_blocking=True)
        row_qtile = torch.from_numpy(row_qtile_arr).to(device=device, non_blocking=True)
        req_indices = torch.tensor(req_idx_list, dtype=torch.int32, device=device)
        qo_tile_indices = torch.tensor(qtile_list, dtype=torch.int32, device=device)
    if len(_MHA_INDEX_CACHE) >= _MHA_INDEX_CACHE_LIMIT:
        del _MHA_INDEX_CACHE[next(iter(_MHA_INDEX_CACHE))]
    value = (row_req, row_qtile, req_indices, qo_tile_indices, n_q_tiles)
    _MHA_INDEX_CACHE[key] = value
    return value


def run_sage21_masked_mha_ctk64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    topk_per_req: list[torch.Tensor],
    q_lens: list[int],
    sm_scale: float,
    causal: bool,
    return_softmax_lse: bool = False,
    topk_mask_workspace: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    ext = _get_masked_mha_ext()
    device = q.device
    total_q = q.shape[0]
    num_heads = q.shape[1]

    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()

    if total_q == 0:
        out = torch.empty_like(q)
        if return_softmax_lse:
            return out, torch.empty((num_heads, 0), dtype=torch.float32, device=device)
        return out

    max_k_tiles = (max_seqlen_k + 63) // 64
    num_words = max_k_tiles * 2

    if len(q_lens) == 1:
        topk_cat = topk_per_req[0]
        if not topk_cat.is_contiguous():
            topk_cat = topk_cat.contiguous()
    else:
        topk_cat = torch.cat(topk_per_req, dim=0).contiguous()
    row_req, row_qtile, req_indices, qo_tile_indices, n_q_tiles = (
        _masked_mha_index_metadata(q_lens, total_q, device)
    )

    mask_numel = total_q * num_words
    bmap_numel = n_q_tiles * max_k_tiles
    total_ws = mask_numel + 2 * bmap_numel + n_q_tiles
    if topk_mask_workspace is not None and topk_mask_workspace.numel() >= total_ws:
        off = 0
        mask = topk_mask_workspace[off : off + mask_numel].view(total_q, num_words)
        off += mask_numel
        bmap = topk_mask_workspace[off : off + bmap_numel].view(n_q_tiles, max_k_tiles)
        off += bmap_numel
        active_tiles = topk_mask_workspace[off : off + bmap_numel].view(
            n_q_tiles, max_k_tiles
        )
        off += bmap_numel
        active_counts = topk_mask_workspace[off : off + n_q_tiles]
    else:
        mask = torch.empty((total_q, num_words), dtype=torch.int32, device=device)
        bmap = torch.empty((n_q_tiles, max_k_tiles), dtype=torch.int32, device=device)
        active_tiles = torch.empty(
            (n_q_tiles, max_k_tiles), dtype=torch.int32, device=device
        )
        active_counts = torch.empty((n_q_tiles,), dtype=torch.int32, device=device)

    cu_q_i32 = (
        cu_seqlens_q.to(torch.int32)
        if cu_seqlens_q.dtype != torch.int32
        else cu_seqlens_q
    )
    cu_k_i32 = (
        cu_seqlens_k.to(torch.int32)
        if cu_seqlens_k.dtype != torch.int32
        else cu_seqlens_k
    )

    ext.build_sparse_mask_tiles_varlen(
        topk_cat,
        row_req,
        row_qtile,
        req_indices,
        qo_tile_indices,
        cu_k_i32,
        mask,
        bmap,
        active_tiles,
        active_counts,
        causal,
    )

    out = torch.empty_like(q)
    lse = (
        torch.empty((num_heads, total_q), dtype=torch.float32, device=device)
        if return_softmax_lse
        else None
    )
    ext.sparse_ctk64_fwd(
        q,
        k,
        v,
        out,
        lse,
        mask,
        active_tiles,
        active_counts,
        cu_q_i32,
        cu_k_i32,
        req_indices,
        qo_tile_indices,
        sm_scale,
        causal,
    )
    if return_softmax_lse:
        assert lse is not None
        return out, lse
    return out
