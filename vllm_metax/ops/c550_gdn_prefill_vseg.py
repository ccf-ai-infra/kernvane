# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""C550 Wave64 & Virtual-Segment GDN chunk_delta_h prefill dispatch and Triton fallback."""

import os
from typing import Any

import torch
from vllm.third_party.flash_linear_attention.ops.op import exp, exp2
from vllm.triton_utils import tl, triton

from vllm_metax import envs as metax_envs
from vllm_metax.patch.bugfix.triton_support.chunk_delta_h import (
    _sr_f32_to_bf16,
    _sr_f32_to_f16,
    _sr_mix_seed,
)

_GDN_CHUNK_H_EXT: Any = None
_GDN_CHUNK_H_EXT_TRIED = False


def get_gdn_chunk_h_c550_ext() -> Any | None:
    """Return compiled C550 GDN chunk_delta_h extension when enabled."""
    global _GDN_CHUNK_H_EXT, _GDN_CHUNK_H_EXT_TRIED
    if not metax_envs.VLLM_METAX_GDN_CHUNK_H_C550:
        return None
    if not _GDN_CHUNK_H_EXT_TRIED:
        _GDN_CHUNK_H_EXT_TRIED = True
        try:
            from vllm_metax.ops.c550_qwen4_ops import get_gdn_prefill_c550_ops

            ext = get_gdn_prefill_c550_ops()
            if ext is not None and hasattr(ext, "chunk_delta_h_v2_c550"):
                _GDN_CHUNK_H_EXT = ext
        except Exception:
            _GDN_CHUNK_H_EXT = None
    return _GDN_CHUNK_H_EXT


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
    stride_h0_idx: tl.int64 = 1,
    stride_ht_idx: tl.int64 = 1,
    stride_has_init: tl.int64 = 1,
    stride_ckpt_idx: tl.int64 = 1,
    num_state_slots: tl.int64 = 0,
    layer_id: tl.int32 = 0,
    H: tl.constexpr = 32,
    Hg: tl.constexpr = 16,
    K: tl.constexpr = 128,
    V: tl.constexpr = 128,
    BT: tl.constexpr = 64,
    BV: tl.constexpr = 32,
    USE_G: tl.constexpr = True,
    USE_INITIAL_STATE: tl.constexpr = True,
    STORE_FINAL_STATE: tl.constexpr = True,
    SAVE_NEW_VALUE: tl.constexpr = True,
    USE_EXP2: tl.constexpr = False,
    HAS_CKPT_INDICES: tl.constexpr = False,
    USE_SR: tl.constexpr = False,
):
    """1-launch Option B Virtual-Segment chunk_delta_h with in-register FP16-SR.

    Walks all virtual segments [seg_beg, seg_end) of request i_n sequentially in
    a single CTA, keeping b_h in FP32 registers across chunks, applying exact
    deterministic FP16-SR at every segment boundary (matching multi-pass chunked
    prefill bit-for-bit with zero HBM round-trips), writing checkpoint directly
    to ckpt_indices[ck_r] when seg_ckpt_req_idx[s] >= 0, and writing final state
    to ht_indices[i_n] on the final segment. Respects arbitrary 1D index strides
    and slot-count bounds.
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
        do_load = tl.load(has_initial_state_ptr + i_n * stride_has_init).to(tl.int1)
        h0_slot = tl.load(h0_indices + i_n * stride_h0_idx).to(tl.int64)
        in_bounds = (h0_slot > 0) & (
            (num_state_slots <= 0) | (h0_slot < num_state_slots)
        )
        do_load = do_load & in_bounds
        if do_load:
            h0_base = h0 + h0_slot * stride_h0_slot + i_h.to(tl.int64) * V * K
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
        tl.load(ht_indices + i_n * stride_ht_idx).to(tl.int64)
        if STORE_FINAL_STATE
        else tl.full((), 0, tl.int64)
    )
    ht_in_bounds = (ht_slot > 0) & (
        (num_state_slots <= 0) | (ht_slot < num_state_slots)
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
                ck_slot = tl.load(ckpt_indices + ck_r * stride_ckpt_idx).to(tl.int64)
                ck_in_bounds = (ck_slot > 0) & (
                    (num_state_slots <= 0) | (ck_slot < num_state_slots)
                )
                if ck_in_bounds:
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
                if ht_in_bounds:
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

        b_h1 = q1.to(tl.float32)
        if K > 64:
            b_h2 = q2.to(tl.float32)
        if K > 128:
            b_h3 = q3.to(tl.float32)
        if K > 192:
            b_h4 = q4.to(tl.float32)


def run_chunk_delta_h_vseg(
    *,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None,
    h: torch.Tensor,
    v_new: torch.Tensor | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    has_init: torch.Tensor,
    ckpt_idx_t: torch.Tensor | None,
    vseg_plan: dict[str, Any],
    layer_id: int,
    B: int,
    H: int,
    Hg: int,
    K: int,
    V: int,
    BT: int,
    save_new_value: bool,
    use_exp2: bool,
    use_sr: bool,
) -> None:
    """Execute Virtual-Segment chunk_delta_h via native C550 Wave64 or Triton."""
    n_req = int(state_indices.numel())
    req_seg_offsets_t: torch.Tensor = vseg_plan["req_seg_offsets"]
    seg_cu_t: torch.Tensor = vseg_plan["seg_cu_seqlens"]
    seg_coff_t: torch.Tensor = vseg_plan["seg_chunk_offsets"]
    seg_epos_t: torch.Tensor = vseg_plan["seg_end_pos"]
    seg_ckreq_t: torch.Tensor = vseg_plan["seg_ckpt_req_idx"]

    vseg_min_n = int(os.environ.get("KERNVANE_C550_GDN_VSEG_MIN_N", "1"))
    if (
        n_req >= vseg_min_n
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
        and h.is_contiguous()
        and ssm_state.is_cuda
        and ssm_state.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and ssm_state.dim() == 4
        and ssm_state.size(1) == H
        and ssm_state.size(2) == 128
        and ssm_state.size(3) == 128
        and ssm_state.stride(1) == 128 * 128
        and ssm_state.stride(2) == 128
        and ssm_state.stride(3) == 1
        and state_indices.dtype == torch.int32
        and state_indices.is_contiguous()
        and has_init.dtype in (torch.bool, torch.uint8)
        and has_init.is_contiguous()
        and (
            ckpt_idx_t is None
            or (ckpt_idx_t.dtype == torch.int32 and ckpt_idx_t.is_contiguous())
        )
    ):
        ext = get_gdn_chunk_h_c550_ext()
        vseg_fn = (
            getattr(ext, "chunk_delta_h_v2_vseg_c550", None)
            if ext is not None
            else None
        )
        if vseg_fn is not None:
            ck_arg = ckpt_idx_t if ckpt_idx_t is not None else state_indices[:0]
            vseg_fn(
                k,
                w,
                u,
                g,
                h,
                v_new,
                ssm_state,
                state_indices,
                has_init,
                req_seg_offsets_t,
                seg_cu_t,
                seg_coff_t,
                seg_epos_t,
                seg_ckreq_t,
                ck_arg,
                int(layer_id),
                bool(use_sr),
            )
            return

    BV = 32 if V >= 32 else triton.next_power_of_2(V)
    grid = (triton.cdiv(V, BV), n_req * H)
    chunk_gated_delta_rule_fwd_kernel_h_vseg[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        h=h,
        h0=ssm_state,
        ht=ssm_state,
        req_seg_offsets=req_seg_offsets_t,
        seg_cu_seqlens=seg_cu_t,
        seg_chunk_offsets=seg_coff_t,
        seg_end_pos=seg_epos_t,
        seg_ckpt_req_idx=seg_ckreq_t,
        h0_indices=state_indices,
        has_initial_state_ptr=has_init,
        ht_indices=state_indices,
        ckpt_indices=ckpt_idx_t,
        stride_h0_slot=ssm_state.stride(0),
        stride_ht_slot=ssm_state.stride(0),
        stride_h0_idx=state_indices.stride(0),
        stride_ht_idx=state_indices.stride(0),
        stride_has_init=has_init.stride(0),
        stride_ckpt_idx=ckpt_idx_t.stride(0) if ckpt_idx_t is not None else 1,
        num_state_slots=ssm_state.shape[0],
        layer_id=layer_id,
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


def try_chunk_delta_h_direct_c550(
    *,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None,
    gk: torch.Tensor | None,
    h: torch.Tensor,
    v_new: torch.Tensor | None,
    ssm_state: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    chunk_offsets: torch.Tensor | None,
    state_indices: torch.Tensor,
    has_init: torch.Tensor,
    seq_lens_t: torch.Tensor | None,
    ckpt_offs_t: torch.Tensor | None,
    ckpt_idx_t: torch.Tensor | None,
    layer_id: int,
    B: int,
    N: int,
    H: int,
    Hg: int,
    K: int,
    V: int,
    BT: int,
    save_new_value: bool,
    use_exp2: bool,
    use_sr: bool,
) -> bool:
    """Try native C550 Wave64 direct-state chunk_delta_h; return False on fallback."""
    if not (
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
        return False

    ext = get_gdn_chunk_h_c550_ext()
    if ext is None:
        return False
    ext.chunk_delta_h_v2_c550(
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
    return True


def try_chunk_delta_h_standalone_c550(
    *,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None,
    gk: torch.Tensor | None,
    h: torch.Tensor,
    v_new: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    final_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    chunk_offsets: torch.Tensor | None,
    B: int,
    N: int,
    H: int,
    Hg: int,
    K: int,
    V: int,
    BT: int,
    save_new_value: bool,
    use_exp2: bool,
) -> bool:
    """Try native C550 Wave64 standalone chunk_delta_h; return False on fallback."""
    if not (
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
        return False

    ext = get_gdn_chunk_h_c550_ext()
    if ext is None:
        return False
    ext.chunk_delta_h_v2_c550(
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
    return True
