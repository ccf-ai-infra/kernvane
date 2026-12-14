# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Add plugin-aware scaled-MM kernel dispatch for MetaX.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
#
# Remove at: Upstream register_linear_kernel supports fp8_block, allowing this entry to
#     move to the normal MetaX kernel registry.
# -----------------------------------------------------------------------------

from kernvane.registry.linear_kernels.fp8 import (
    MctlassFp8BlockScaledMMKernel,
)
from vllm.platforms import PlatformEnum


import vllm.model_executor.kernels.linear

vllm.model_executor.kernels.linear._POSSIBLE_FP8_BLOCK_KERNELS.setdefault(
    PlatformEnum.OOT, []
).append(MctlassFp8BlockScaledMMKernel)
