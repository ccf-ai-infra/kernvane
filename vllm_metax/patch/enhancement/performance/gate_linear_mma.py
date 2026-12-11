# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: General MoE router BF16->FP32 fast path (M <= 64) for all vLLM MoE
#     models via C550 wave64 GEMV (M <= 7) and deterministic Split-K Tensor
#     Core MMA (M >= 8). Controlled by KERNVANE_C550_FAST_DECODE_OPS (enabled
#     by default when the native decode ops extension is present; set to 0 to
#     disable).
#
# Affected versions: vLLM 0.33.0.
#
# Remove at: Upstream GateLinear exposes a platform dispatch hook for low-M
#     BF16->FP32 router GEMM.
# -----------------------------------------------------------------------------

import torch
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

from vllm_metax.ops.c550_decode_ops import try_gate_linear_fp32

_orig_gate_linear_forward = GateLinear.forward


def _kernvane_gate_linear_forward(self, x: torch.Tensor):
    out = try_gate_linear_fp32(
        x,
        self.weight,
        out_dtype=self.out_dtype,
        no_bias=self._router_gemm_no_bias,
    )
    if out is not None:
        return self._return(out)
    return _orig_gate_linear_forward(self, x)


GateLinear.forward = _kernvane_gate_linear_forward  # type: ignore[method-assign]
