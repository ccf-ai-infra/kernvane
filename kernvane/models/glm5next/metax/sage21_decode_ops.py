# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Native MetaX C550 Decode fusion ops for GLM-5 Next.

Delegates to the generic ``kernvane.ops.c550_decode_ops`` toolkit (enabled
by default when the native extension is present; disable via
``KERNVANE_C550_FAST_DECODE_OPS=0`` or ``KERNVANE_SAGE21_FAST_DECODE_OPS=0``).
"""

from __future__ import annotations

import os

from kernvane.ops import c550_decode_ops as _generic
from kernvane.ops.c550_decode_ops import (
    fused_gate_linear_fp32,
    fused_rmsnorm_int8_quant,
    fused_silu_mul_clamp_int8_quant,
    get_decode_ops_ext,
    select_block_threads,
)

__all__ = [
    "fused_gate_linear_fp32",
    "fused_rmsnorm_int8_quant",
    "fused_silu_mul_clamp_int8_quant",
    "get_decode_ops_ext",
    "is_fast_decode_ops_enabled",
    "select_block_threads",
]


def is_fast_decode_ops_enabled() -> bool:
    """Default-ON when C550 decode ops are enabled; respects legacy env override."""
    legacy = os.environ.get("KERNVANE_SAGE21_FAST_DECODE_OPS")
    if legacy is not None:
        return legacy.strip().lower() not in ("0", "false", "no", "off")
    return _generic.is_c550_fast_decode_ops_enabled()
