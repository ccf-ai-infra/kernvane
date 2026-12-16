# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""kernvane-kernels: standalone MetaX C550/C600 native GPU kernel library."""

from kernvane_kernels.ops.int8_paged_mqa import (
    can_use_int8_paged_mqa_logits,
    int8_paged_mqa_logits,
    try_int8_paged_mqa_logits,
)
from kernvane_kernels.ops.kda_decode import (
    can_use_kda_decode_fused,
    select_kda_decode_mode,
    try_kda_decode_fused,
)
from kernvane_kernels.ops.radix_topk import (
    can_use_wave64_radix_topk,
    try_wave64_radix_topk,
)
from kernvane_kernels.runtime.arch import ArchInfo, get_arch_info

__all__ = [
    "ArchInfo",
    "can_use_int8_paged_mqa_logits",
    "can_use_kda_decode_fused",
    "can_use_wave64_radix_topk",
    "get_arch_info",
    "int8_paged_mqa_logits",
    "select_kda_decode_mode",
    "try_int8_paged_mqa_logits",
    "try_kda_decode_fused",
    "try_wave64_radix_topk",
]
