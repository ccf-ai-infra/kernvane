# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

"""MCTLASS MoE expert filtering contract.

filter_expert=True handles -1 expert IDs in processed blocks. False requires
those blocks to have nonnegative expert IDs; otherwise the kernel can crash.
Unused -1 tail blocks beyond num_tokens_post_padded do not require filtering.
Alignment without an expert map, or with ignore_invalid_experts=True, leaves
only nonnegative expert IDs in processed blocks.
"""

import os
from typing import Any

import torch
import contextlib
from vllm.utils.torch_utils import direct_register_custom_op, is_torch_equal_or_newer
from vllm_metax.ops.c550_moe_kda_ops import try_fast_w8a8_moe_gemm

# support W4A8 Per-Channel start
# Init FusedMoeGEMM instance
mctlass_moe_gemm = None
mctlass_scaled_gemm = None
with contextlib.suppress(ImportError):
    if mctlass_moe_gemm is None:
        from mctlassEx import FusedMoeGEMM

        mctlass_moe_gemm = FusedMoeGEMM()

    if mctlass_scaled_gemm is None:
        from mctlassEx import ScaledGEMM

        mctlass_scaled_gemm = ScaledGEMM()


# GEMM
def mctlassEx_fused_moe_w4a8_gemm_per_channel(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    filter_expert: bool = True,
) -> torch.Tensor:
    assert mctlass_moe_gemm is not None, "mctlassMoeGEMM is not imported correctly"
    mctlass_moe_gemm(
        batch_size,
        N,
        K,
        num_experts,
        EM,
        topk,
        a,
        b,
        c,
        a_scales,
        b_scales,
        b_bias,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        filter_expert=filter_expert,
    )
    return c


# Fake
def mctlassEx_fused_moe_w4a8_gemm_per_channel_fake(
    batch_size,
    N,
    K,
    num_experts,
    EM,
    topk,
    a,
    b,
    c,
    a_scales,
    b_scales,
    b_bias,
    topk_weights,
    token_ids,
    expert_ids,
    num_tokens_post_padded,
    mul_routed_weight,
    filter_expert: bool = True,
) -> torch.Tensor:
    return c


direct_register_custom_op(
    op_name="mctlassEx_fused_moe_w4a8_gemm_per_channel",
    op_func=mctlassEx_fused_moe_w4a8_gemm_per_channel,
    mutates_args=["c"],
    fake_impl=mctlassEx_fused_moe_w4a8_gemm_per_channel_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


#  get Kernel M
def mctlassEx_fused_moe_w4a8_get_kernel_m_per_channel(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    topk: int,
) -> int:
    assert mctlass_moe_gemm is not None, "mctlassOp is not imported correctly"
    return mctlass_moe_gemm.get_kernel_m(a, b, c, num_experts, batch_size, N, K, topk)


# end


def mctlassEx_fused_moe_w4a16_get_kernel_m(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    topk: int,
    group_size: int,
) -> int:
    assert mctlass_moe_gemm is not None, "mctlass op is not imported correctly"
    return mctlass_moe_gemm.get_kernel_m(
        a,
        b,
        c,
        num_experts,
        batch_size,
        N,
        K,
        topk,
        is_blockwise=True,
        group_size=group_size,
    )


def mctlassEx_fused_moe_w4a16_gemm(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor | None,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    group_size: int,
    b_zp: torch.Tensor | None,
    filter_expert: bool = True,
) -> torch.Tensor:
    assert mctlass_moe_gemm is not None, "mctlass op is not imported correctly"
    mctlass_moe_gemm(
        batch_size,
        N,
        K,
        num_experts,
        EM,
        topk,
        a,
        b,
        c,
        a_scales,
        b_scales,
        b_bias,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        is_blockwise=True,
        group_size=group_size,
        zp_b=b_zp,
        filter_expert=filter_expert,
    )
    return c


def mctlassEx_fused_moe_w4a16_gemm_fake(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor | None,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    group_size: int,
    b_zp: torch.Tensor | None,
    filter_expert: bool = True,
) -> torch.Tensor:
    return c


direct_register_custom_op(
    op_name="mctlassEx_fused_moe_w4a16_gemm",
    op_func=mctlassEx_fused_moe_w4a16_gemm,
    mutates_args=["c"],
    fake_impl=mctlassEx_fused_moe_w4a16_gemm_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


def mctlassEx_fused_moe_bf16_get_kernel_m(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    topk: int,
) -> int:
    assert mctlass_moe_gemm is not None, "mctlass op is not imported correctly"
    kernel_m = mctlass_moe_gemm.get_kernel_m(
        A, B, C, num_experts, batch_size, N, K, topk
    )
    return kernel_m


def mctlassEx_fused_moe_bf16_gemm(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    scale_a: torch.Tensor | None,
    scale_b: torch.Tensor | None,
    bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    filter_expert: bool = True,
) -> torch.Tensor:
    assert mctlass_moe_gemm is not None, "mctlass op is not imported correctly"
    mctlass_moe_gemm(
        batch_size,
        N,
        K,
        num_experts,
        EM,
        topk,
        A,
        B,
        C,
        scale_a,
        scale_b,
        bias,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        filter_expert=filter_expert,
    )
    return C


def mctlassEx_fused_moe_bf16_gemm_fake(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    scale_a: torch.Tensor | None,
    scale_b: torch.Tensor | None,
    bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    filter_expert: bool = True,
) -> torch.Tensor:
    return C


direct_register_custom_op(
    op_name="mctlassEx_fused_moe_bf16_gemm",
    op_func=mctlassEx_fused_moe_bf16_gemm,
    mutates_args=["C"],
    fake_impl=mctlassEx_fused_moe_bf16_gemm_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


def _select_prefill_w8a8_scaled_mm_key(
    M: int,
    N: int,
    K: int,
    out_dtype: torch.dtype,
    a_dtype: torch.dtype,
    b_dtype: torch.dtype,
    bias: torch.Tensor | None,
    azp_adj: torch.Tensor | None,
    azp: torch.Tensor | None,
) -> str:
    """Select L1-verified strict 0-bit-diff mctlassEx ScaledGEMM key for prefill/mixed M>=700."""
    if (
        M < 700
        or bias is not None
        or azp_adj is not None
        or azp is not None
        or out_dtype is not torch.bfloat16
        or a_dtype is not torch.int8
        or b_dtype is not torch.int8
        or os.environ.get("VLLM_METAX_PREFILL_SCALED_MM_KEYS", "1") == "0"
    ):
        return ""
    if K == 2048 and (N == 12288 or N == 9216 or (N == 1024 and M >= 3800)):
        return "KERNELKEY_GEMM_I8_TN_128X128X256"
    return ""


def _select_prefill_w8a8_moe_key(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    topk: int,
    mul_routed_weight: bool,
    out_dtype: torch.dtype,
) -> str:
    """Select L1-verified strict 0-bit-diff mctlassEx FusedMoeGEMM key for prefill/mixed M>=400.

    Matches identical kernel_m across w13 & w2 (km=64 for 400<=M<=800, km=128 for M>=3000)
    so fast_moe_align runs once with consistent BLOCK_SIZE_M.
    """
    if (
        num_experts != 256
        or out_dtype is not torch.bfloat16
        or os.environ.get("VLLM_METAX_PREFILL_MOE_KEYS", "1") == "0"
    ):
        return ""
    if not mul_routed_weight and topk == 8 and N == 1024 and K == 2048:
        if 400 <= batch_size <= 800:
            return "GEMM_I8_TN_64X128X256"
        if batch_size >= 3000:
            return "GEMM_I8_TN_128X128X128_2STAGE"
    elif mul_routed_weight and topk == 1 and N == 2048 and K == 512:
        if 3200 <= batch_size <= 6400 and (batch_size & 7) == 0:
            return "GEMM_I8_TN_64X128X128"
    return ""


# w8a8 scaled mm
def mctlassEx_w8a8_scaled_mm_azp(
    out_dtype: torch.dtype,
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: torch.Tensor | None = None,
    azp_adj: torch.Tensor | None = None,
    azp: torch.Tensor | None = None,
) -> torch.Tensor:
    out = torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)
    if bias is not None and bias.dim() == 1:
        bias = bias.unsqueeze(0)

    assert mctlass_scaled_gemm is not None, "mctlass scale op is not imported correctly"
    _, K = a.shape
    M, N = out.shape
    if scale_a.ndim == 1:
        scale_a = scale_a.unsqueeze(1)
    if scale_b.ndim == 1:
        scale_b = scale_b.unsqueeze(1)
    b = b.T.contiguous().T
    kkey = ""
    if (
        azp_adj is None
        and azp is None
        and out_dtype is torch.bfloat16
        and a.dtype is torch.int8
        and b.dtype is torch.int8
        and 40 <= M <= 72
        and os.environ.get("VLLM_METAX_SCALED_GEMM_KEY_OPT", "1") != "0"
    ):
        is_12288x2048 = N == 12288 and K == 2048
        is_2048x4096 = N == 2048 and K == 4096 and M <= 56
        if is_12288x2048 or is_2048x4096:
            from vllm_metax.ops.c550_qwen4_ops import is_w9_full_decode_ctx

            if is_w9_full_decode_ctx():
                kkey = (
                    "KERNELKEY_GEMM_I8_TN_64X128X256_32X64X256"
                    if is_12288x2048
                    else "KERNELKEY_GEMM_I8_TN_16X32X256"
                )
    if not kkey:
        kkey = _select_prefill_w8a8_scaled_mm_key(
            M, N, K, out_dtype, a.dtype, b.dtype, bias, azp_adj, azp
        )
    if kkey:
        mctlass_scaled_gemm(
            [M, N, K],
            a,
            b,
            out,
            scale_a,
            scale_b.T,
            bias,
            azp_adj=azp_adj,
            azp=azp,
            kernel_key=kkey,
        )
    else:
        mctlass_scaled_gemm(
            [M, N, K], a, b, out, scale_a, scale_b.T, bias, azp_adj=azp_adj, azp=azp
        )
    return out


def mctlassEx_w8a8_scaled_mm_azp_fake(
    out_dtype: torch.dtype,
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: torch.Tensor | None = None,
    azp_adj: torch.Tensor | None = None,
    azp: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)


direct_register_custom_op(
    op_name="mctlassEx_w8a8_scaled_mm_azp",
    op_func=mctlassEx_w8a8_scaled_mm_azp,
    mutates_args=[],
    fake_impl=mctlassEx_w8a8_scaled_mm_azp_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


# fp8 scaled mm
def mctlass_fp8_block_scaled_mm(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    out_dtype: torch.dtype,
    group_size: int = 128,
) -> torch.Tensor:
    M = A.shape[0]
    N = B.shape[0]
    K = B.shape[1]
    C = torch.zeros((M, N), dtype=out_dtype, device=A.device)
    if group_size not in (32, 128):
        raise ValueError(f"Unsupported FP8 group_size: {group_size}")
    if group_size == 32:
        if As.dtype != torch.float32 or Bs.dtype != torch.float32:
            raise ValueError("Block-32 scales must be FP32")
        if K % 32 or As.shape != (M, K // 32):
            raise ValueError("Expected A_scale shape [M, K/32]")
        if Bs.shape != ((N + 31) // 32, K // 32):
            raise ValueError("Expected B_scale shape [ceil(N/32), K/32]")

    scale_a_trans = As.T.contiguous()
    scale_b_trans = Bs.T.contiguous()
    assert mctlass_scaled_gemm is not None, "mctlass scale op is not imported correctly"
    mctlass_scaled_gemm(
        [M, N, K],
        A,
        B,
        C,
        scale_a_trans,
        scale_b_trans,
        None,
        is_blockwise=True,
        use_fp8=True,
        is_scale_a_1d=True,
        is_scale_b_1d=False,
        scale_a_layout="m-major",
        scale_b_layout="n-major",
        group_size=group_size,
    )
    return C


def mctlass_fp8_block_scaled_mm_fake(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    out_dtype: torch.dtype,
    group_size: int = 128,
) -> torch.Tensor:
    M = A.shape[0]
    N = B.shape[0]
    return torch.empty((M, N), dtype=out_dtype, device=A.device)


direct_register_custom_op(
    op_name="mctlass_fp8_block_scaled_mm",
    op_func=mctlass_fp8_block_scaled_mm,
    fake_impl=mctlass_fp8_block_scaled_mm_fake,
)


# w8a8 fused moe
def mctlassEx_fused_moe_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    filter_expert: bool = True,
) -> torch.Tensor:
    assert mctlass_moe_gemm is not None, "mctlass op is not imported correctly"
    c1 = c.view(-1, c.size(-1)).contiguous()

    if try_fast_w8a8_moe_gemm(
        a,
        b,
        c1,
        a_scales,
        b_scales,
        bias,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk,
        mul_routed_weight,
    ):
        from vllm_metax.diagnostics.precision_audit import (
            is_shadow_enabled,
            report_shadow_diff,
        )

        shadow_pt = "moe.w8a8_w2_sdot4" if mul_routed_weight else "moe.w8a8_w13_sdot4"
        if is_shadow_enabled(shadow_pt):
            ref_c1 = torch.empty_like(c1)
            mctlass_moe_gemm(
                a.size(0),
                b.size(1),
                a.size(1),
                b.size(0),
                EM,
                topk,
                a,
                b,
                ref_c1,
                a_scales,
                b_scales,
                bias,
                topk_weights,
                token_ids,
                expert_ids,
                num_tokens_post_padded,
                mul_routed_weight,
                filter_expert=filter_expert,
            )
            report_shadow_diff(
                shadow_pt,
                c1,
                ref_c1,
                extra={
                    "M": int(a.size(0)),
                    "N": int(b.size(1)),
                    "K": int(a.size(1)),
                    "topk": int(topk),
                },
            )
        return c1.reshape(c.shape)

    moe_kkey = (
        _select_prefill_w8a8_moe_key(
            a.size(0),
            b.size(1),
            a.size(1),
            b.size(0),
            topk,
            mul_routed_weight,
            c1.dtype,
        )
        if (bias is None and a.dtype is torch.int8 and b.dtype is torch.int8)
        else ""
    )
    if moe_kkey:
        mctlass_moe_gemm(
            a.size(0),
            b.size(1),
            a.size(1),
            b.size(0),
            EM,
            topk,
            a,
            b,
            c1,
            a_scales,
            b_scales,
            bias,
            topk_weights,
            token_ids,
            expert_ids,
            num_tokens_post_padded,
            mul_routed_weight,
            filter_expert=filter_expert,
            kernel_key=moe_kkey,
        )
    else:
        mctlass_moe_gemm(
            a.size(0),
            b.size(1),
            a.size(1),
            b.size(0),
            EM,
            topk,
            a,
            b,
            c1,
            a_scales,
            b_scales,
            bias,
            topk_weights,
            token_ids,
            expert_ids,
            num_tokens_post_padded,
            mul_routed_weight,
            filter_expert=filter_expert,
        )
    return c1.reshape(c.shape)


def mctlassEx_fused_moe_gemm_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    filter_expert: bool = True,
) -> torch.Tensor:
    return c


direct_register_custom_op(
    op_name="mctlassEx_fused_moe_gemm",
    op_func=mctlassEx_fused_moe_gemm,
    mutates_args=["c"],
    fake_impl=mctlassEx_fused_moe_gemm_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


# w4a8 fused moe
def mctlassEx_fused_moe_w4a8_get_kernel_m(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    num_valid_tokens: int,
    topk: int,
    group_size: int,
) -> int:
    assert mctlass_moe_gemm is not None, "mctlassMoeGEMM is not imported correctly"
    return mctlass_moe_gemm.get_kernel_m(
        a,
        b,
        c,
        num_experts,
        batch_size,
        N,
        K,
        topk,
        num_valid_tokens=num_valid_tokens,
        is_blockwise=True,
        group_size=group_size,
    )


def mctlassEx_fused_moe_w4a8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    num_valid_tokens: int,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool = True,
) -> torch.Tensor:
    assert mctlass_moe_gemm is not None, "mctlassMoeGEMM is not imported correctly"
    mctlass_moe_gemm(
        batch_size,
        N,
        K,
        num_experts,
        EM,
        topk,
        a,
        b,
        c,
        a_scales,
        b_scales,
        None,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        is_blockwise=True,
        group_size=group_size,
        filter_expert=filter_expert,
    )
    return c


def mctlassEx_fused_moe_w4a8_gemm_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    num_valid_tokens: int,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool = True,
) -> torch.Tensor:
    return c


direct_register_custom_op(
    op_name="mctlassEx_fused_moe_w4a8_gemm",
    op_func=mctlassEx_fused_moe_w4a8_gemm,
    mutates_args=["c"],
    fake_impl=mctlassEx_fused_moe_w4a8_gemm_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


# w4a8 fused_moe pergroup 32


def mctlassEx_fused_moe_w4a8_gemm_group32(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    num_valid_tokens: int,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool = True,
) -> torch.Tensor:
    assert mctlass_moe_gemm is not None, "mctlassMoeGEMM is not imported correctly"
    mctlass_moe_gemm(
        batch_size,
        N,
        K,
        num_experts,
        EM,
        topk,
        a,
        b,
        c,
        a_scales,
        b_scales,
        None,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        is_blockwise=True,
        group_size=group_size,
        is_scale_a_1d=True,
        is_scale_b_1d=True,
        filter_expert=filter_expert,
    )
    return c


def mctlassEx_fused_moe_w4a8_gemm_group32_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    num_valid_tokens: int,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool = True,
) -> torch.Tensor:
    return c


direct_register_custom_op(
    op_name="mctlassEx_fused_moe_w4a8_gemm_group32",
    op_func=mctlassEx_fused_moe_w4a8_gemm_group32,
    mutates_args=["c"],
    fake_impl=mctlassEx_fused_moe_w4a8_gemm_group32_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


def cutlass_moe_w4a8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    num_valid_tokens: int,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool = True,
) -> torch.Tensor:
    if group_size == 32:
        kernel = torch.ops.vllm.mctlassEx_fused_moe_w4a8_gemm_group32
    else:
        kernel = torch.ops.vllm.mctlassEx_fused_moe_w4a8_gemm

    return kernel(
        a,
        b,
        c,
        a_scales,
        b_scales,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_experts,
        batch_size,
        N,
        K,
        num_valid_tokens,
        EM,
        topk,
        mul_routed_weight,
        group_size,
        filter_expert=filter_expert,
    )


# w8a8 fp8 fused moe
def mctlassEx_fused_moe_w8a8_fp8_get_kernel_m(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    topk: int,
    block_shape: list[int] | None = None,
) -> int:
    assert mctlass_moe_gemm is not None, "mctlassMoeGEMM is not imported correctly"
    c1 = c.view(-1, c.size(-1))
    assert c1.is_contiguous(), "fused moe output buffer is not contiguous"
    kernel_m_kwargs: dict[str, Any] = {"use_fp8": True}
    if block_shape is not None:
        kernel_m_kwargs.update(
            is_blockwise=True,
            group_size=block_shape[1],
        )
    return mctlass_moe_gemm.get_kernel_m(
        a,
        b,
        c1,
        b.shape[0],  # num_experts
        a.shape[0],  # batch_size
        b.shape[1],  # N
        a.shape[1],  # k
        topk,
        **kernel_m_kwargs,
    )


def mctlassEx_fused_moe_w8a8_fp8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    block_shape: list[int] | None = None,
    filter_expert: bool = True,
) -> None:
    assert mctlass_moe_gemm is not None, "mctlassMoeGEMM is not imported correctly"
    c1 = c.view(-1, c.size(-1))
    assert c1.is_contiguous(), "fused moe output buffer is not contiguous"
    fp8_kwargs: dict[str, Any] = {
        "filter_expert": filter_expert,
        "use_fp8": True,
    }
    if block_shape is not None:
        a_scales = a_scales.T.contiguous()
        b_scales = b_scales.transpose(1, 2).contiguous()
        fp8_kwargs.update(
            is_blockwise=True,
            group_size=block_shape[1],
            is_scale_a_1d=True,
            is_scale_b_1d=False,
            scale_a_layout="m-major",
            scale_b_layout="n-major",
        )
    mctlass_moe_gemm(
        a.shape[0],  # m
        b.shape[1],  # n
        a.shape[1],  # k
        b.shape[0],  # num_expert
        EM,
        topk,
        a,
        b,
        c1,
        a_scales,
        b_scales,
        None,  # bias
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        **fp8_kwargs,
    )


def mctlassEx_fused_moe_w8a8_fp8_gemm_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    block_shape: list[int] | None = None,
    filter_expert: bool = True,
) -> None:
    return


direct_register_custom_op(
    op_name="mctlassEx_fused_moe_w8a8_fp8",
    op_func=mctlassEx_fused_moe_w8a8_fp8_gemm,
    mutates_args=["c"],
    fake_impl=mctlassEx_fused_moe_w8a8_fp8_gemm_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


def cutlass_moe_w8a8_fp8(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    block_shape: list[int] | None = None,
    filter_expert: bool = True,
) -> torch.Tensor:
    torch.ops.vllm.mctlassEx_fused_moe_w8a8_fp8(
        a,
        b,
        c,
        a_scales,
        b_scales,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        EM,
        topk,
        mul_routed_weight,
        block_shape,
        filter_expert,
    )

    return c


# -------------------------------------------------
# Note:
#
# It invokes mctlassEx python API directly.
# -------------------------------------------------
def cutlass_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    assert out_dtype is torch.bfloat16 or out_dtype is torch.float16
    assert bias is None or bias.numel() == b.shape[1] and bias.dtype == out_dtype

    # Massage the input to be 2D
    target_shape = (*a.shape[:-1], b.shape[1])
    a = a.view(-1, a.shape[-1])

    # out = torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)

    out = torch.ops.vllm.mctlassEx_w8a8_scaled_mm_azp(
        out_dtype, a, b, scale_a, scale_b, bias
    )

    return out.view(*target_shape)


# -------------------------------------------------
# Note:
#
# It invokes mctlassEx python API directly.
# -------------------------------------------------
def cutlass_scaled_mm_azp(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    azp_adj: torch.Tensor,
    azp: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    assert b.shape[0] % 16 == 0 and b.shape[1] % 16 == 0
    assert out_dtype is torch.bfloat16 or out_dtype is torch.float16
    assert bias is None or bias.numel() == b.shape[1] and bias.dtype == out_dtype

    # Massage the input to be 2D
    target_shape = (*a.shape[:-1], b.shape[1])
    a = a.view(-1, a.shape[-1])
    assert azp is None or azp.numel() == a.shape[0]

    # out = torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)
    out = torch.ops.vllm.mctlassEx_w8a8_scaled_mm_azp(
        out_dtype, a, b, scale_a, scale_b, bias, azp_adj, azp
    )

    return out.view(*target_shape)


# -------------------------------------------------
# Note:
#
# This is only supported in `_python_api_ops.py`.
# It invokes mctlassEx python API directly.
# -------------------------------------------------
def cutlass_fp8_block_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    group_size: int = 128,
) -> torch.Tensor:
    return torch.ops.vllm.mctlass_fp8_block_scaled_mm(
        a, b, scale_a, scale_b, out_dtype, group_size
    )


# -------------------------------------------------
# Note:
#
# It invokes mctlassEx python API directly.
# -------------------------------------------------
def cutlass_moe_mm_w8a8_get_kernel_m(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, topk: int
) -> int:
    assert mctlass_moe_gemm is not None, "mctlass op is not imported correctly"
    qa = a.to(torch.int8)
    qb = b.to(torch.int8)
    c1 = c.view(-1, c.size(-1)).contiguous()  # noqa: F841
    batch_size = qa.size(0)
    K = qa.size(1)
    num_experts = qb.size(0)
    N = qb.size(1)
    moe_kkey = _select_prefill_w8a8_moe_key(
        batch_size, N, K, num_experts, topk, False, c1.dtype
    )
    if moe_kkey:
        # mctlassEx get_kernel_m_basic rejects explicit kernel_key strings;
        # parse tile M (64/128) directly from "GEMM_I8_TN_<M>X...".
        return int(moe_kkey.split("_")[3].split("X")[0])
    return mctlass_moe_gemm.get_kernel_m(
        qa, qb, c1, num_experts, batch_size, N, K, topk
    )


# -------------------------------------------------
# Note:
#
# It invokes mctlassEx python API directly.
# -------------------------------------------------
def cutlass_moe_mm_w8a8(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    bias: torch.Tensor | None,
    moe_weight: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    filter_expert: bool = True,
) -> torch.Tensor:
    assert bias is None, "mctlass api not support w8a8 with bias currently."
    torch.ops.vllm.mctlassEx_fused_moe_gemm(
        a,
        b,
        c,
        a_scales,
        b_scales,
        bias,
        moe_weight,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        EM,
        topk,
        mul_routed_weight,
        filter_expert=filter_expert,
    )


# support W4A8 Per-Channel  start
# Kernel M
def cutlass_moe_mm_w4a8_get_kernel_m_per_channel(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    K: int,
    num_valid_tokens: int,
    topk: int,
) -> int:
    batch_size = a.size(0)
    num_experts, N, _ = b.size()

    # a to int8
    a = a.to(torch.int8)
    b = b.view(dtype=torch.quint4x2)

    return mctlassEx_fused_moe_w4a8_get_kernel_m_per_channel(
        a=a,
        b=b,
        c=c,
        num_experts=num_experts,
        batch_size=batch_size,
        N=N,
        K=K,
        topk=topk,
    )


# support W4A8 Per-Channel
# GEMM
def cutlass_moe_mm_w4a8_per_channel(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    EM: int,
    topk: int,
    mul_routed_weight: bool,
    filter_expert: bool = True,
) -> torch.Tensor:
    batch_size = a.size(0)
    num_experts = b.size(0)
    N = b.size(1)
    K = b.size(2) * 8

    return torch.ops.vllm.mctlassEx_fused_moe_w4a8_gemm_per_channel(
        batch_size=batch_size,
        N=N,
        K=K,
        num_experts=num_experts,
        EM=EM,
        topk=topk,
        a=a,
        b=b.view(dtype=torch.quint4x2),
        c=c,
        a_scales=a_scales,
        b_scales=b_scales,
        b_bias=b_bias,
        topk_weights=topk_weights,
        token_ids=token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        mul_routed_weight=mul_routed_weight,
        filter_expert=filter_expert,
    )


# end


def cutlass_moe_mm_bf16(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    scale_a: torch.Tensor | None,
    scale_b: torch.Tensor | None,
    bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    filter_expert: bool | None = True,
) -> torch.Tensor:
    return torch.ops.vllm.mctlassEx_fused_moe_bf16_gemm(
        batch_size,
        N,
        K,
        num_experts,
        EM,
        topk,
        A,
        B,
        C,
        scale_a,
        scale_b,
        bias,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        filter_expert,
    )


def cutlass_moe_mm_w4a16_get_kernel_m(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    K: int,
    num_valid_tokens: int,
    topk: int,
    group_size: int,
) -> int:
    batch_size = a.size(0)
    num_experts, N, _ = b.size()

    return mctlassEx_fused_moe_w4a16_get_kernel_m(
        a=a,
        b=b.view(dtype=torch.quint4x2),
        c=c,
        num_experts=num_experts,
        batch_size=batch_size,
        N=N,
        K=K,
        topk=topk,
        group_size=group_size,
    )


def cutlass_moe_mm_w4a16(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    b_scales: torch.Tensor,
    b_zp: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk: int,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool = True,
) -> torch.Tensor:
    batch_size = a.size(0)
    K = a.size(1)
    num_experts, N, _ = b.size()
    EM = token_ids.size(0)

    return torch.ops.vllm.mctlassEx_fused_moe_w4a16_gemm(
        batch_size=batch_size,
        N=N,
        K=K,
        num_experts=num_experts,
        EM=EM,
        topk=topk,
        a=a,
        b=b.view(dtype=torch.quint4x2),
        c=c,
        a_scales=None,
        b_scales=b_scales,
        b_bias=None,
        topk_weights=topk_weights,
        token_ids=token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        mul_routed_weight=mul_routed_weight,
        group_size=group_size,
        b_zp=b_zp,
        filter_expert=filter_expert,
    )


def mctlassEx_fused_moe_mxfp4_w4a16_get_kernel_m(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    num_experts: int,
    batch_size: int,
    N: int,
    K: int,
    topk: int,
) -> int:
    c1 = c.view(-1, c.size(-1))
    assert c1.is_contiguous(), "fused moe output buffer is not contiguous"
    assert mctlass_moe_gemm is not None, "mctlass op is not imported correctly"
    return mctlass_moe_gemm.get_kernel_m(
        a,
        b,
        c1,
        num_experts,
        batch_size,
        N,
        K,
        topk,
        is_blockwise=True,
        group_size=32,
        is_scale_ue8m0=True,
        is_b_e2m1fp4x2=True,
    )


def mctlassEx_fused_moe_mxfp4_w4a16_gemm(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor | None,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool,
) -> torch.Tensor:
    c1 = c.view(-1, c.size(-1))
    assert c1.is_contiguous(), "fused moe output buffer is not contiguous"
    assert mctlass_moe_gemm is not None, "mctlass op is not imported correctly"
    assert a_scales is None
    # The block scales are already N-major (``[experts, K / 32, N]``):
    # ``convert_weight_to_mxfp4_moe_kernel_format`` transposes them once, while
    # the weights are converted to the kernel format, where the same transpose
    # used to run on every forward.
    assert b_scales.dim() == 3 and b_scales.shape[0] == num_experts
    assert b_scales.shape[1] == K // group_size, (
        f"mxfp4 w4a16 block scales are not N-major: got shape "
        f"{tuple(b_scales.shape)} for K={K}, N={N}, group_size={group_size}"
    )
    assert b_scales.shape[2] == N
    assert b_scales.is_contiguous(), "mxfp4 w4a16 block scales are not contiguous"
    mctlass_moe_gemm(
        batch_size,
        N,
        K,
        num_experts,
        EM,
        topk,
        a,
        b,
        c1,
        a_scales,
        b_scales,
        b_bias,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        is_blockwise=True,
        group_size=group_size,
        filter_expert=filter_expert,
        use_fp8=True,
        is_scale_a_1d=True,
        is_scale_b_1d=True,
        scale_b_layout="n-major",
        is_scale_ue8m0=True,
        is_b_e2m1fp4x2=True,
    )
    return c1.reshape(c.shape)


def mctlassEx_fused_moe_mxfp4_w4a16_gemm_fake(
    batch_size: int,
    N: int,
    K: int,
    num_experts: int,
    EM: int,
    topk: int,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor | None,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor | None,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool,
) -> torch.Tensor:
    return c


direct_register_custom_op(
    op_name="mctlassEx_fused_moe_mxfp4_w4a16_gemm",
    op_func=mctlassEx_fused_moe_mxfp4_w4a16_gemm,
    mutates_args=["c"],
    fake_impl=mctlassEx_fused_moe_mxfp4_w4a16_gemm_fake,
    tags=(
        ()
        if is_torch_equal_or_newer("2.7.0")
        else (torch.Tag.needs_fixed_stride_order,)
    ),
)


def cutlass_moe_mm_mxfp4_w4a16_get_kernel_m(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    K: int,
    topk: int,
) -> int:
    batch_size = a.size(0)
    num_experts, N, _ = b.size()

    return mctlassEx_fused_moe_mxfp4_w4a16_get_kernel_m(
        a=a,
        b=b.view(dtype=torch.quint4x2),
        c=c,
        num_experts=num_experts,
        batch_size=batch_size,
        N=N,
        K=K,
        topk=topk,
    )


def cutlass_moe_mm_mxfp4_w4a16(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    b_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk: int,
    mul_routed_weight: bool,
    group_size: int,
    filter_expert: bool = True,
) -> torch.Tensor:
    batch_size = a.size(0)
    K = a.size(1)
    num_experts, N, _ = b.size()
    EM = token_ids.size(0)

    return torch.ops.vllm.mctlassEx_fused_moe_mxfp4_w4a16_gemm(
        batch_size=batch_size,
        N=N,
        K=K,
        num_experts=num_experts,
        EM=EM,
        topk=topk,
        a=a,
        b=b.view(dtype=torch.quint4x2),
        c=c,
        a_scales=None,
        b_scales=b_scales,
        b_bias=None,
        topk_weights=topk_weights,
        token_ids=token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        mul_routed_weight=mul_routed_weight,
        group_size=group_size,
        filter_expert=filter_expert,
    )
