# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Opt-in TP4 SwiGLU + per-route symmetric INT8 activation quantizer for W4A8 MoE."""

import torch
from torch._inductor.runtime import triton_helpers
from torch._inductor.runtime.triton_helpers import libdevice

from vllm.triton_utils import tl, triton


@triton.jit
def _clamped_swiglu_int8_multirow(
    X,
    Q,
    SCALE,
    n_rows,
    D: tl.constexpr,
    LIMIT: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    r = pid * ROWS + tl.arange(0, ROWS)
    rm = r < n_rows
    c = tl.arange(0, D)
    gate = tl.load(
        X + r[:, None] * (2 * D) + c[None, :], mask=rm[:, None], other=0.0
    ).to(tl.float32)
    up = tl.load(
        X + r[:, None] * (2 * D) + D + c[None, :], mask=rm[:, None], other=0.0
    ).to(tl.float32)
    gate = triton_helpers.minimum(gate, LIMIT)
    up = triton_helpers.minimum(triton_helpers.maximum(up, -LIMIT), LIMIT)
    act = gate / (1.0 + libdevice.exp(-gate))
    product = (act * up).to(tl.bfloat16).to(tl.float32)
    absmax = tl.max(tl.abs(product), axis=1)
    scale = tl.div_rn(absmax, 127.0)
    inv = tl.where(absmax == 0.0, 0.0, tl.div_rn(127.0, absmax))
    q = libdevice.nearbyint(product * inv[:, None])
    q = tl.minimum(tl.maximum(q, -128.0), 127.0).to(tl.int8)
    tl.store(Q + r[:, None] * D + c[None, :], q, mask=rm[:, None])
    tl.store(SCALE + r, scale, mask=rm)


def shape_supported(gate_up: torch.Tensor) -> bool:
    return (
        gate_up.ndim == 2
        and gate_up.size(1) == 1024
        and gate_up.dtype == torch.bfloat16
        and gate_up.is_cuda
        and gate_up.is_contiguous()
    )


def clamped_swiglu_int8(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Input [routed rows, 1024] BF16; output INT8 [rows, 512], FP32 [rows, 1]."""
    if not shape_supported(gate_up):
        raise ValueError("Unsupported Sage21 W4A8 gate/up layout")
    rows = gate_up.size(0)
    q = torch.empty((rows, 512), device=gate_up.device, dtype=torch.int8)
    scales = torch.empty((rows, 1), device=gate_up.device, dtype=torch.float32)
    if rows:
        rows_per_cta = 4
        grid = (triton.cdiv(rows, rows_per_cta),)
        _clamped_swiglu_int8_multirow[grid](
            gate_up,
            q,
            scales,
            rows,
            512,
            10.0,
            rows_per_cta,
            num_warps=2,
            enable_fp_fusion=False,
        )
    return q, scales
