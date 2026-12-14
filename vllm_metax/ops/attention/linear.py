# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Linear-attention family (KDA / GDN) operators and feature gates for MetaX C550."""

from __future__ import annotations

from vllm_metax.ops.c550_moe_kda_ops import (
    MAX_KDA_BMM_TOKENS,
    can_use_fast_kda_recurrent,
    is_c550_fast_kda_bmm_enabled,
    is_c550_fast_kda_recurrent_enabled,
    try_fast_kda_recurrent_k128,
)
from vllm_metax.ops.c550_prefill_ops import (
    is_fast_kda_kkt_enabled,
    is_fast_solve_tril_enabled,
)

__all__ = [
    "MAX_KDA_BMM_TOKENS",
    "can_use_fast_kda_recurrent",
    "is_c550_fast_kda_bmm_enabled",
    "is_c550_fast_kda_recurrent_enabled",
    "is_fast_kda_kkt_enabled",
    "is_fast_solve_tril_enabled",
    "try_fast_kda_recurrent_k128",
]
