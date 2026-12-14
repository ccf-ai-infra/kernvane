# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless fused MoE shared-expert & finalize Triton kernels for Qwen4Exp."""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _silu_mul_int8_quant_512_kernel(x_ptr, q_ptr, s_ptr, sx, sq) -> None:
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, 512)
    g = tl.load(x_ptr + row * sx + offs).to(tl.float32)
    u = tl.load(x_ptr + row * sx + 512 + offs).to(tl.float32)
    y = (g * tl.sigmoid(g)) * u
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax / 127.0, 1e-12)
    q = tl.extra.cuda.libdevice.rint(y / scale)
    q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
    tl.store(q_ptr + row * sq + offs, q)
    tl.store(s_ptr + row, scale)


def _silu_mul_int8_quant_512(
    gate_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert gate_up.ndim == 2 and gate_up.shape[1] == 1024, (
        f"Expected [N, 1024] gate_up, got {tuple(gate_up.shape)}"
    )
    if gate_up.stride(1) != 1:
        gate_up = gate_up.contiguous()
    n_rows = gate_up.shape[0]
    q = torch.empty((n_rows, 512), dtype=torch.int8, device=gate_up.device)
    s = torch.empty((n_rows, 1), dtype=torch.float32, device=gate_up.device)
    if n_rows > 0:
        if (
            gate_up.dtype == torch.bfloat16
            and gate_up.is_cuda
            and gate_up.stride(0) % 8 == 0
        ):
            from vllm_metax.ops.c550_qwen4_ops import get_qwen4_c550_ops

            ext = get_qwen4_c550_ops()
            if ext is not None:
                ext.silu_mul_int8_quant_512(gate_up, q, s)
                return q, s
        _silu_mul_int8_quant_512_kernel[(n_rows,)](
            gate_up, q, s, gate_up.stride(0), q.stride(0), num_warps=4
        )
    return q, s


def _silu_mul_int8_quant_512_fake(
    gate_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_rows = gate_up.shape[0]
    return (
        torch.empty((n_rows, 512), dtype=torch.int8, device=gate_up.device),
        torch.empty((n_rows, 1), dtype=torch.float32, device=gate_up.device),
    )


@triton.jit
def _sigmoid_mul_add_2048_kernel(
    gate_ptr, sh_ptr, rt_ptr, out_ptr, sg, ss, sr, so, BLOCK: tl.constexpr
) -> None:
    row = tl.program_id(0).to(tl.int64)
    tid = tl.program_id(1)
    g = tl.sigmoid(tl.load(gate_ptr + row * sg).to(tl.float32))
    offs = tid * BLOCK + tl.arange(0, BLOCK)
    sh = tl.load(sh_ptr + row * ss + offs).to(tl.float32)
    rt = tl.load(rt_ptr + row * sr + offs).to(tl.float32)
    tl.store(out_ptr + row * so + offs, (rt + g * sh).to(out_ptr.dtype.element_ty))


def _sigmoid_mul_add_2048(
    gate: torch.Tensor, shared_out: torch.Tensor, routed_out: torch.Tensor
) -> torch.Tensor:
    assert routed_out.ndim == 2 and routed_out.shape[1] == 2048, (
        f"Expected [N, 2048] routed_out, got {tuple(routed_out.shape)}"
    )
    assert shared_out.shape == routed_out.shape, (
        f"Shape mismatch: shared_out={tuple(shared_out.shape)} vs "
        f"routed_out={tuple(routed_out.shape)}"
    )
    if shared_out.stride(1) != 1:
        shared_out = shared_out.contiguous()
    if routed_out.stride(1) != 1:
        routed_out = routed_out.contiguous()
    n_rows = routed_out.shape[0]
    out = torch.empty_like(routed_out)
    if n_rows > 0:
        _sigmoid_mul_add_2048_kernel[(n_rows, 4)](
            gate,
            shared_out,
            routed_out,
            out,
            gate.stride(0),
            shared_out.stride(0),
            routed_out.stride(0),
            out.stride(0),
            BLOCK=512,
            num_warps=4,
        )
    return out


def _sigmoid_mul_add_2048_fake(
    gate: torch.Tensor, shared_out: torch.Tensor, routed_out: torch.Tensor
) -> torch.Tensor:
    return torch.empty_like(routed_out)


@triton.jit
def _moe_sum_sigmoid_mul_add_2048_kernel(
    exp_ptr,
    gate_ptr,
    sh_ptr,
    out_ptr,
    se_row,
    se_k,
    sg,
    ss,
    so,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    tid = tl.program_id(1)
    offs = tid * BLOCK + tl.arange(0, BLOCK)
    g = tl.sigmoid(tl.load(gate_ptr + row * sg).to(tl.float32))
    sh = tl.load(sh_ptr + row * ss + offs).to(tl.float32)
    acc = g * sh
    base = exp_ptr + row * se_row + offs
    for k in tl.static_range(8):
        acc += tl.load(base + k * se_k).to(tl.float32)
    tl.store(out_ptr + row * so + offs, acc.to(out_ptr.dtype.element_ty))


def _moe_sum_sigmoid_mul_add_2048(
    expert_output: torch.Tensor,
    gate: torch.Tensor,
    shared_out: torch.Tensor,
    output: torch.Tensor,
) -> None:
    assert expert_output.ndim == 3 and expert_output.shape[1:] == (8, 2048), (
        f"Expected [N, 8, 2048] expert_output, got {tuple(expert_output.shape)}"
    )
    assert output.ndim == 2 and output.shape == (expert_output.shape[0], 2048), (
        f"Expected [{expert_output.shape[0]}, 2048] output, got {tuple(output.shape)}"
    )
    assert shared_out.shape == output.shape, (
        f"Expected shared_out shape {tuple(output.shape)}, got {tuple(shared_out.shape)}"
    )
    assert expert_output.stride(2) == 1 and output.stride(1) == 1, (
        "moe_sum_sigmoid_mul_add_2048 requires unit inner stride"
    )
    if shared_out.stride(1) != 1:
        shared_out = shared_out.contiguous()
    n_rows = output.shape[0]
    if n_rows > 0:
        if (
            expert_output.dtype == torch.bfloat16
            and gate.dtype == torch.bfloat16
            and shared_out.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and output.is_cuda
            and expert_output.stride(1) % 8 == 0
            and shared_out.stride(0) % 8 == 0
            and output.stride(0) % 8 == 0
        ):
            from vllm_metax.ops.c550_qwen4_ops import get_qwen4_c550_ops

            ext = get_qwen4_c550_ops()
            if ext is not None:
                ext.moe_sum_sigmoid_mul_add_2048(
                    expert_output, gate, shared_out, output
                )
                return
        _moe_sum_sigmoid_mul_add_2048_kernel[(n_rows, 4)](
            expert_output,
            gate,
            shared_out,
            output,
            expert_output.stride(0),
            expert_output.stride(1),
            gate.stride(0),
            shared_out.stride(0),
            output.stride(0),
            BLOCK=512,
            num_warps=4,
        )


def _moe_sum_sigmoid_mul_add_2048_fake(
    expert_output: torch.Tensor,
    gate: torch.Tensor,
    shared_out: torch.Tensor,
    output: torch.Tensor,
) -> None:
    return None


direct_register_custom_op(
    op_name="mx_qwen4_exp_silu_mul_int8_quant_512",
    op_func=_silu_mul_int8_quant_512,
    fake_impl=_silu_mul_int8_quant_512_fake,
)
direct_register_custom_op(
    op_name="mx_qwen4_exp_sigmoid_mul_add_2048",
    op_func=_sigmoid_mul_add_2048,
    fake_impl=_sigmoid_mul_add_2048_fake,
)
direct_register_custom_op(
    op_name="mx_qwen4_exp_moe_sum_sigmoid_mul_add_2048",
    op_func=_moe_sum_sigmoid_mul_add_2048,
    mutates_args=["output"],
    fake_impl=_moe_sum_sigmoid_mul_add_2048_fake,
)


def silu_mul_int8_quant_512(
    gate_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.mx_qwen4_exp_silu_mul_int8_quant_512(gate_up)


def sigmoid_mul_add_2048(
    gate: torch.Tensor, shared_out: torch.Tensor, routed_out: torch.Tensor
) -> torch.Tensor:
    return torch.ops.vllm.mx_qwen4_exp_sigmoid_mul_add_2048(
        gate, shared_out, routed_out
    )


def moe_sum_sigmoid_mul_add_2048(
    expert_output: torch.Tensor,
    gate: torch.Tensor,
    shared_out: torch.Tensor,
    output: torch.Tensor,
) -> None:
    torch.ops.vllm.mx_qwen4_exp_moe_sum_sigmoid_mul_add_2048(
        expert_output, gate, shared_out, output
    )


_PENDING_MOE_SHARED_ADD: tuple[torch.Tensor, torch.Tensor] | None = None


def set_pending_moe_shared_add(shared_gate: torch.Tensor, sh_out: torch.Tensor) -> None:
    global _PENDING_MOE_SHARED_ADD
    _PENDING_MOE_SHARED_ADD = (shared_gate, sh_out)


def pop_pending_moe_shared_add(
    output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    global _PENDING_MOE_SHARED_ADD
    p = _PENDING_MOE_SHARED_ADD
    if p is None:
        return None
    sg, sh = p
    if (
        sg.shape[0] != output.shape[0]
        or sh.shape != output.shape
        or sh.device != output.device
        or sg.device != output.device
        or sh.dtype != output.dtype
        or sh.stride(-1) != 1
        or output.stride(-1) != 1
    ):
        return None
    _PENDING_MOE_SHARED_ADD = None
    return p


def consume_pending_moe_shared_add_if_unused() -> bool:
    global _PENDING_MOE_SHARED_ADD
    if _PENDING_MOE_SHARED_ADD is not None:
        _PENDING_MOE_SHARED_ADD = None
        return True
    return False


def clear_pending_moe_shared_add() -> None:
    global _PENDING_MOE_SHARED_ADD
    _PENDING_MOE_SHARED_ADD = None


@triton.jit
def _merged_gate_splitk_kernel(
    a_ptr,
    b_ptr,
    p_ptr,
    M,
    stride_a_m,
    stride_b_n,
    stride_p_s,
    stride_p_m,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < 272
    k_per_split = 2048 // SPLIT_K
    k_start = pid_s * k_per_split
    k_end = k_start + k_per_split
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(k_start, k_end, BK):
        a = tl.load(
            a_ptr + offs_m[:, None] * stride_a_m + (k0 + offs_k[None, :]),
            mask=mask_m[:, None],
            other=0.0,
        )
        b = tl.load(
            b_ptr + offs_n[:, None] * stride_b_n + (k0 + offs_k[None, :]),
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(a, tl.trans(b), acc=acc, out_dtype=tl.float32)
    tl.store(
        p_ptr + pid_s * stride_p_s + offs_m[:, None] * stride_p_m + offs_n[None, :],
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _reduce_splitk_gate_kernel(
    p_ptr,
    rl_ptr,
    sg_ptr,
    M,
    stride_p_s,
    stride_p_m,
    SK: tl.constexpr,
    OUT_FP32: tl.constexpr,
):
    m = tl.program_id(0)
    if m >= M:
        return
    offs = tl.arange(0, 256)
    acc = tl.zeros((256,), dtype=tl.float32)
    sg = tl.zeros((1,), dtype=tl.float32)
    for s in tl.static_range(0, SK):
        base = p_ptr + s * stride_p_s + m * stride_p_m
        acc += tl.load(base + offs)
        sg += tl.load(base + 256 + tl.arange(0, 1))
    if OUT_FP32:
        tl.store(rl_ptr + m * 256 + offs, acc.to(tl.bfloat16).to(tl.float32))
    else:
        tl.store(rl_ptr + m * 256 + offs, acc.to(tl.bfloat16))
    tl.store(sg_ptr + m + tl.arange(0, 1), sg.to(tl.bfloat16))


def merged_gate_splitk(
    x: torch.Tensor, w: torch.Tensor, out_dtype: torch.dtype | None
) -> tuple[torch.Tensor, torch.Tensor]:
    M = x.shape[0]
    rl_dtype = out_dtype if out_dtype is not None else x.dtype
    rl = torch.empty((M, 256), dtype=rl_dtype, device=x.device)
    sg = torch.empty((M, 1), dtype=torch.bfloat16, device=x.device)
    if M == 0:
        return rl, sg
    partial = torch.empty((8, M, 272), dtype=torch.float32, device=x.device)
    BM = 16 if M <= 16 else 32
    BK = 128 if M <= 32 else 64
    W = 4 if M <= 32 else 2
    grid = (triton.cdiv(M, BM), 17, 8)
    _merged_gate_splitk_kernel[grid](
        x,
        w,
        partial,
        M,
        x.stride(0),
        w.stride(0),
        partial.stride(0),
        partial.stride(1),
        BM=BM,
        BN=16,
        BK=BK,
        SPLIT_K=8,
        num_warps=W,
        num_stages=1,
    )
    _reduce_splitk_gate_kernel[(M,)](
        partial,
        rl,
        sg,
        M,
        partial.stride(0),
        partial.stride(1),
        SK=8,
        OUT_FP32=(rl_dtype == torch.float32),
        num_warps=4,
    )
    return rl, sg


_PENDING_MOE_PREQUANT_A1: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


def set_pending_moe_prequant_a1(
    a1: torch.Tensor, a1_q: torch.Tensor, a1_s: torch.Tensor
) -> None:
    global _PENDING_MOE_PREQUANT_A1
    _PENDING_MOE_PREQUANT_A1 = (a1, a1_q, a1_s)


def pop_pending_moe_prequant_a1(
    a1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    global _PENDING_MOE_PREQUANT_A1
    p = _PENDING_MOE_PREQUANT_A1
    if p is None:
        return None
    orig, aq, asc = p
    if (
        orig.data_ptr() == a1.data_ptr()
        and orig.shape == a1.shape
        and orig.dtype == a1.dtype
    ):
        _PENDING_MOE_PREQUANT_A1 = None
        return aq, asc
    return None


def clear_pending_moe_prequant_a1() -> None:
    global _PENDING_MOE_PREQUANT_A1
    _PENDING_MOE_PREQUANT_A1 = None


def silu_mul_int8_quant_512_extract_router(
    fused_out: torch.Tensor,
    router_out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused silu_mul_int8_quant(fused_out[:, :1024]) + contiguous router_logits[:, 1024:1280]."""
    n_rows = fused_out.shape[0]
    rl_dtype = router_out_dtype if router_out_dtype is not None else fused_out.dtype
    q = torch.empty((n_rows, 512), dtype=torch.int8, device=fused_out.device)
    s = torch.empty((n_rows, 1), dtype=torch.float32, device=fused_out.device)
    router = torch.empty((n_rows, 256), dtype=rl_dtype, device=fused_out.device)
    if n_rows > 0:
        if (
            fused_out.dtype == torch.bfloat16
            and fused_out.is_cuda
            and fused_out.stride(1) == 1
            and fused_out.stride(0) % 8 == 0
            and rl_dtype in (torch.bfloat16, torch.float32)
        ):
            from vllm_metax.ops.c550_qwen4_ops import get_qwen4_c550_ops

            ext = get_qwen4_c550_ops()
            if ext is not None and hasattr(
                ext, "silu_mul_int8_quant_512_extract_router"
            ):
                ext.silu_mul_int8_quant_512_extract_router(fused_out, q, s, router)
                return q, s, router
        q, s = silu_mul_int8_quant_512(fused_out[:, :1024])
        r_slice = fused_out[:, 1024:1280]
        router = (
            r_slice.to(rl_dtype).contiguous()
            if r_slice.dtype != rl_dtype
            else r_slice.contiguous()
        )
    return q, s, router
