# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Model-agnostic MetaX C550 fused primitives (norm, activation, quant, mHC, GEMV)."""

from __future__ import annotations

from vllm_metax.ops.c550_decode_ops import (
    MAX_DECODE_M,
    MAX_FAST_MHC_DECODE_M,
    MAX_RMSNORM_H,
    MAX_SILU_D,
    MAX_SKINNY_GEMM_M,
    MAX_SKINNY_GEMM_N,
    can_use_fast_mhc_post_mma_sk64,
    can_use_fused_add_rmsnorm_int8_quant,
    can_use_rmsnorm_bf16,
    can_use_silu_and_mul_bf16,
    can_use_skinny_bf16_gemm,
    can_use_skinny_w8a8_gemm,
    fused_add_rmsnorm_int8_quant,
    fused_rmsnorm_int8_quant,
    fused_silu_mul_clamp_int8_quant,
    is_c550_fast_decode_ops_enabled,
    is_c550_fast_mhc_decode_enabled,
    is_c550_skinny_gemm_enabled,
    select_block_threads,
    try_fast_mhc_post_mma_sk64,
    try_fused_add_rmsnorm_int8_quant,
    try_rmsnorm_bf16,
    try_silu_and_mul_bf16,
    try_skinny_bf16_gemm,
    try_skinny_w8a8_gemm,
)
from vllm_metax.ops.c550_moe_kda_ops import (
    MAX_RMSNORM_GATED_NATIVE_ROWS,
    can_use_fast_rmsnorm_gated_d128_bf16,
    is_c550_fast_rmsnorm_gated_enabled,
    try_fast_rmsnorm_gated_d128_bf16,
)
from vllm_metax.ops.c550_prefill_ops import is_fast_mhc_prefill_enabled

__all__ = [
    "MAX_DECODE_M",
    "MAX_FAST_MHC_DECODE_M",
    "MAX_RMSNORM_GATED_NATIVE_ROWS",
    "MAX_RMSNORM_H",
    "MAX_SILU_D",
    "MAX_SKINNY_GEMM_M",
    "MAX_SKINNY_GEMM_N",
    "can_use_fast_mhc_post_mma_sk64",
    "can_use_fast_rmsnorm_gated_d128_bf16",
    "can_use_fused_add_rmsnorm_int8_quant",
    "can_use_rmsnorm_bf16",
    "can_use_silu_and_mul_bf16",
    "can_use_skinny_bf16_gemm",
    "can_use_skinny_w8a8_gemm",
    "fused_add_rmsnorm_int8_quant",
    "fused_rmsnorm_int8_quant",
    "fused_silu_mul_clamp_int8_quant",
    "is_c550_fast_decode_ops_enabled",
    "is_c550_fast_mhc_decode_enabled",
    "is_c550_fast_rmsnorm_gated_enabled",
    "is_c550_skinny_gemm_enabled",
    "is_fast_mhc_prefill_enabled",
    "select_block_threads",
    "try_fast_mhc_post_mma_sk64",
    "try_fast_rmsnorm_gated_d128_bf16",
    "try_fused_add_rmsnorm_int8_quant",
    "try_rmsnorm_bf16",
    "try_silu_and_mul_bf16",
    "try_skinny_bf16_gemm",
    "try_skinny_w8a8_gemm",
]
