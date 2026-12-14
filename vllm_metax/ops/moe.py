# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Model-agnostic MoE operators and feature gates for MetaX C550."""

from __future__ import annotations

from vllm_metax.ops.c550_decode_ops import (
    MAX_FAST_MOE_ALIGN_BLOCK_SIZE,
    MAX_FAST_MOE_ALIGN_ELEMS,
    MAX_FAST_MOE_ALIGN_EXPERTS,
    MAX_GATE_LINEAR_M,
    can_use_fast_moe_align_block_size,
    can_use_gate_linear_fp32,
    fused_gate_linear_fp32,
    is_c550_fast_moe_align_enabled,
    try_fast_moe_align_block_size,
    try_gate_linear_fp32,
)
from vllm_metax.ops.c550_moe_kda_ops import (
    MAX_MOE_W2_VALID_TOKENS,
    MAX_MOE_W13_M,
    can_use_fast_w8a8_moe_w2,
    can_use_fast_w8a8_moe_w13,
    is_c550_fast_moe_w8a8_w2_enabled,
    is_c550_fast_moe_w8a8_w13_enabled,
    try_fast_w8a8_moe_gemm,
)
from vllm_metax.ops.c550_prefill_ops import is_fast_moe_sum_enabled

__all__ = [
    "MAX_FAST_MOE_ALIGN_BLOCK_SIZE",
    "MAX_FAST_MOE_ALIGN_ELEMS",
    "MAX_FAST_MOE_ALIGN_EXPERTS",
    "MAX_GATE_LINEAR_M",
    "MAX_MOE_W13_M",
    "MAX_MOE_W2_VALID_TOKENS",
    "can_use_fast_moe_align_block_size",
    "can_use_fast_w8a8_moe_w13",
    "can_use_fast_w8a8_moe_w2",
    "can_use_gate_linear_fp32",
    "fused_gate_linear_fp32",
    "is_c550_fast_moe_align_enabled",
    "is_c550_fast_moe_w8a8_w13_enabled",
    "is_c550_fast_moe_w8a8_w2_enabled",
    "is_fast_moe_sum_enabled",
    "try_fast_moe_align_block_size",
    "try_fast_w8a8_moe_gemm",
    "try_gate_linear_fp32",
]
