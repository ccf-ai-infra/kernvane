# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVIDIA HyperConnection kernels for Qwen4Exp."""

import os

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


def _hc_fast_enabled() -> bool:
    return os.environ.get("VLLM_METAX_HC_FAST", "1") != "0"


@triton.jit
def _grouped_gemma_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    GROUP_DIM: tl.constexpr = DIM // NUM_GROUPS
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(GROUP_DIM)

    pid = tl.program_id(0)
    group_id = pid % NUM_GROUPS
    row = (pid // NUM_GROUPS).to(tl.int64)

    offs_g = tl.arange(0, BLOCK_SIZE)
    offsets = group_id * GROUP_DIM + offs_g
    mask = offs_g < GROUP_DIM
    # A [GROUP_DIM] affine is shared; a [DIM] affine follows the grouped
    # checkpoint layout.
    w_offs = offs_g if W_SHARED else offsets

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + w_offs, mask, other=0.0)

    rrms = tl.rsqrt(tl.sum(x * x) / GROUP_DIM + EPS)
    # Gemma's (1 + w) affine is written this way to lower to an FMA.
    y = x * rrms
    y += y * w.to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offsets, y, mask)


def _grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    N, DIM = x.shape
    assert x.stride(1) == 1, "grouped Gemma RMSNorm requires unit inner stride"
    assert weight.is_contiguous(), "grouped Gemma RMSNorm weight must be contiguous"
    assert DIM % num_groups == 0
    group_dim = DIM // num_groups
    assert weight.numel() in (group_dim, DIM)

    y = x.new_empty(x.shape)
    _grouped_gemma_rmsnorm_kernel[(N * num_groups,)](
        x,
        weight,
        y,
        x.stride(0),
        y.stride(0),
        DIM,
        num_groups,
        W_SHARED=weight.numel() == group_dim,
        EPS=eps,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return y


@triton.jit
def _hc_silu_kernel(
    x_ptr,
    y_ptr,
    stride_x,
    stride_y,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(DIM)

    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + row * stride_x + offs, mask).to(tl.float32) / HC
    y = x * tl.sigmoid(x)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs, y, mask)


def _hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    num_tokens, DIM = x.shape
    assert x.stride(1) == 1

    output = x.new_empty(x.shape)
    if num_tokens == 0:
        return output
    if (
        DIM == 256
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.stride(0) % 4 == 0
        and _hc_fast_enabled()
    ):
        from vllm_metax.ops.c550_qwen4_ops import get_qwen4_c550_ops

        ext = get_qwen4_c550_ops()
        if ext is not None:
            ext.hc_silu_256(x, output, hc_count)
            return output
    _hc_silu_kernel[(num_tokens,)](
        x,
        output,
        x.stride(0),
        output.stride(0),
        DIM=DIM,
        HC=hc_count,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return output


@triton.jit
def _hc_gate_mix_kernel(
    x_ptr,
    g_ptr,
    y_ptr,
    stride_x,
    stride_g,
    stride_y,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_DIM: tl.constexpr = DIM // HC

    row = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1)
    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_inner < HC_DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    # The constexpr loop is unrolled and keeps one stream live at a time.
    # Materializing [HC, BLOCK_SIZE] more than doubles latency at large M.
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for stream in tl.static_range(HC):
        offsets = stream * HC_DIM + offs_inner
        g = tl.load(g_ptr + row * stride_g + offsets, mask, other=0.0)
        x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0)
        acc += tl.sigmoid(g.to(tl.float32)) * x.to(tl.float32)
    acc /= HC

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs_inner, acc, mask)


@triton.jit
def _hc_gate_mix_1d_4x2048_kernel(
    x_ptr,
    g_ptr,
    y_ptr,
    stride_x,
    stride_g,
    stride_y,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    offs_inner = tl.arange(0, 2048)
    acc = tl.zeros([2048], dtype=tl.float32)
    for stream in tl.static_range(4):
        offsets = stream * 2048 + offs_inner
        g = tl.load(g_ptr + row * stride_g + offsets).to(tl.float32)
        x = tl.load(x_ptr + row * stride_x + offsets).to(tl.float32)
        acc += tl.sigmoid(g) * x
    tl.store(
        y_ptr + row * stride_y + offs_inner,
        (acc * 0.25).to(y_ptr.dtype.element_ty),
    )


def _hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    N, DIM = gate.shape
    assert x.shape == gate.shape
    assert DIM % hc_count == 0
    assert x.stride(1) == 1
    assert gate.stride(1) == 1

    HC_DIM = DIM // hc_count
    out = x.new_empty(N, HC_DIM)
    if N == 0:
        return out
    use_pdl = current_platform.is_arch_support_pdl()
    if hc_count == 4 and HC_DIM == 2048 and not use_pdl and _hc_fast_enabled():
        if (
            x.dtype == torch.bfloat16
            and gate.dtype == torch.bfloat16
            and x.is_cuda
            and x.stride(0) % 8 == 0
            and gate.stride(0) % 8 == 0
        ):
            from vllm_metax.ops.c550_qwen4_ops import get_qwen4_c550_ops

            ext = get_qwen4_c550_ops()
            if ext is not None:
                ext.hc_gate_mix_4x2048(x, gate, out)
                return out
        _hc_gate_mix_1d_4x2048_kernel[(N,)](
            x,
            gate,
            out,
            x.stride(0),
            gate.stride(0),
            out.stride(0),
            num_warps=8,
        )
        return out
    BLOCK_SIZE = 512
    _hc_gate_mix_kernel[(N, triton.cdiv(HC_DIM, BLOCK_SIZE))](
        x,
        gate,
        out,
        x.stride(0),
        gate.stride(0),
        out.stride(0),
        DIM,
        hc_count,
        BLOCK_SIZE,
        launch_pdl=use_pdl,
    )
    return out


@triton.jit
def _hc_combine_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    out_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)

    row = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1)

    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_inner = offs_inner < HC_DIM
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    offs = offs_hc[:, None] * HC_DIM + offs_inner[None, :]
    mask = mask_hc[:, None] & mask_inner[None, :]

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    if inj_ptr is not None:
        inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    res = tl.load(res_ptr + row * stride_res + offs, mask, other=0.0)

    # Keeping HC as a broadcast dimension is faster here than four separate
    # residual load/store sequences.
    if inj_ptr is not None:
        inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
        block = block.to(tl.float32)[None, :] * inj[:, None]
    out = res.to(tl.float32) + block.to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask)


def _hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    if injection_logits is not None:
        assert injection_logits.shape == (N, hc_count)
        assert injection_logits.stride(1) == 1

    stride_injection = injection_logits.stride(0) if injection_logits is not None else 0

    out = residual.new_empty(residual.shape)
    BLOCK_SIZE = 512
    _hc_combine_kernel[(N, triton.cdiv(hc_dim, BLOCK_SIZE))](
        block_output,
        residual,
        injection_logits,
        out,
        block_output.stride(0),
        residual.stride(0),
        stride_injection,
        out.stride(0),
        hc_dim,
        hc_count,
        BLOCK_SIZE,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return out


@triton.jit
def _hc_combine_norm_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    w_ptr,
    out_ptr,
    y_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    stride_y,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)

    pid = tl.program_id(0)
    row = (pid // HC).to(tl.int64)
    stream = pid % HC
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    tile_ids = tl.arange(0, NUM_TILES_PAD)
    offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    # Shared norm weights repeat across streams; per-branch weights use the
    # same flattened HC layout as the residual.
    w_offs = offs_inner if W_SHARED else offs

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    # Start the uncached residual load first, then issue the other combine
    # loads before consuming any of them.
    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    if inj_ptr is not None:
        inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(
        block_ptr + row * stride_block + offs_inner,
        mask_inner,
        other=0.0,
    )
    if inj_ptr is not None:
        inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
        block = block.to(tl.float32) * tl.sum(tl.where(offs_hc == stream, inj, 0.0))
    # Round the materialized combine result before normalization. This matches
    # the unfused combine -> RMSNorm boundary.
    out = (res.to(tl.float32) + block.to(tl.float32)).to(out_ptr.dtype.element_ty)
    if inj_ptr is None:
        w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)

    out = out.to(tl.float32)
    sum_sq = tl.sum(tl.sum(out * out, axis=1), axis=0)
    rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    if inj_ptr is not None:
        # Loading the weight earlier helps decode but keeps the tile live across
        # the reduction and regresses larger batches, so defer it to the norm.
        w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    y = out * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + row * stride_y + offs, y, mask_inner)


@triton.jit
def _hc_combine_norm_1d_4x2048_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    w_ptr,
    out_ptr,
    y_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    stride_y,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    row = (pid // 4).to(tl.int64)
    stream = pid % 4
    offs_i = tl.arange(0, 2048)
    offs = stream * 2048 + offs_i
    w_offs = offs_i if W_SHARED else offs
    res = tl.load(res_ptr + row * stride_res + offs).to(tl.float32)
    blk = tl.load(block_ptr + row * stride_block + offs_i).to(tl.float32)
    if inj_ptr is not None:
        inj = tl.load(inj_ptr + row * stride_inj + stream).to(tl.float32)
        blk = blk * (2.0 * tl.sigmoid(inj * 0.25))
    out = (res + blk).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + offs, out)
    out_f = out.to(tl.float32)
    rrms = tl.rsqrt(tl.sum(out_f * out_f, axis=0) * (1.0 / 2048.0) + EPS)
    w = tl.load(w_ptr + w_offs).to(tl.float32)
    y = out_f * rrms
    y = y + y * w
    tl.store(y_ptr + row * stride_y + offs, y.to(y_ptr.dtype.element_ty))


def _hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    if injection_logits is not None:
        assert injection_logits.shape == (N, hc_count)
        assert injection_logits.stride(1) == 1
    assert norm_weight.is_contiguous()
    assert norm_weight.numel() in (hc_dim, DIM)

    stride_injection = injection_logits.stride(0) if injection_logits is not None else 0

    out = residual.new_empty(residual.shape)
    y = residual.new_empty(residual.shape)
    if N == 0:
        return out, y
    use_pdl = current_platform.is_arch_support_pdl()
    w_shared = norm_weight.numel() == hc_dim
    if hc_count == 4 and hc_dim == 2048 and not use_pdl and _hc_fast_enabled():
        if (
            N <= 128
            and residual.dtype == torch.bfloat16
            and block_output.dtype == torch.bfloat16
            and norm_weight.dtype == torch.bfloat16
            and residual.is_cuda
            and residual.stride(0) % 8 == 0
            and block_output.stride(0) % 8 == 0
            and (injection_logits is None or injection_logits.dtype == torch.bfloat16)
        ):
            from vllm_metax.ops.c550_qwen4_ops import get_qwen4_c550_ops

            ext = get_qwen4_c550_ops()
            if ext is not None:
                ext.hc_combine_norm_4x2048(
                    block_output, residual, injection_logits, norm_weight, out, y, eps
                )
                return out, y
        if (
            N > 128
            and residual.dtype == torch.bfloat16
            and block_output.dtype == torch.bfloat16
            and norm_weight.dtype == torch.bfloat16
            and residual.is_cuda
            and residual.stride(0) % 4 == 0
            and block_output.stride(0) % 4 == 0
            and out.stride(0) % 4 == 0
            and y.stride(0) % 4 == 0
            and (residual.data_ptr() & 7) == 0
            and (block_output.data_ptr() & 7) == 0
            and (norm_weight.data_ptr() & 7) == 0
            and (out.data_ptr() & 7) == 0
            and (y.data_ptr() & 7) == 0
            and (injection_logits is None or injection_logits.dtype == torch.bfloat16)
        ):
            from vllm_metax.ops.c550_qwen4_ops import get_hc_combine_norm_exact_c550_ops

            p_ext = get_hc_combine_norm_exact_c550_ops()
            if p_ext is not None:
                p_ext.hc_combine_norm_exact_v1(
                    block_output, residual, injection_logits, norm_weight, out, y, eps
                )
                return out, y
        _hc_combine_norm_1d_4x2048_kernel[(N * 4,)](
            block_output,
            residual,
            injection_logits,
            norm_weight,
            out,
            y,
            block_output.stride(0),
            residual.stride(0),
            stride_injection,
            out.stride(0),
            y.stride(0),
            W_SHARED=w_shared,
            EPS=eps,
            num_warps=8,
        )
        return out, y
    BLOCK_SIZE = 512
    _hc_combine_norm_kernel[(N * hc_count,)](
        block_output,
        residual,
        injection_logits,
        norm_weight,
        out,
        y,
        block_output.stride(0),
        residual.stride(0),
        stride_injection,
        out.stride(0),
        y.stride(0),
        hc_dim,
        hc_count,
        W_SHARED=w_shared,
        EPS=eps,
        BLOCK_SIZE=BLOCK_SIZE,
        launch_pdl=use_pdl,
    )
    return out, y


def _same_shape_fake(x: torch.Tensor, *args) -> torch.Tensor:
    return x.new_empty(x.shape)


def _hc_gate_mix_fake(
    x: torch.Tensor, gate: torch.Tensor, hc_count: int
) -> torch.Tensor:
    del gate
    return x.new_empty((x.shape[0], x.shape[1] // hc_count))


def _hc_combine_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    del block_output, injection_logits, hc_count
    return residual.new_empty(residual.shape)


def _hc_combine_norm_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del block_output, injection_logits, norm_weight, eps, hc_count
    return residual.new_empty(residual.shape), residual.new_empty(residual.shape)


direct_register_custom_op(
    op_name="mx_qwen4_exp_grouped_gemma_rmsnorm",
    op_func=_grouped_gemma_rmsnorm,
    fake_impl=_same_shape_fake,
)
direct_register_custom_op(
    op_name="mx_qwen4_exp_hc_silu",
    op_func=_hc_silu,
    fake_impl=_same_shape_fake,
)
direct_register_custom_op(
    op_name="mx_qwen4_exp_hc_gate_mix",
    op_func=_hc_gate_mix,
    fake_impl=_hc_gate_mix_fake,
)
direct_register_custom_op(
    op_name="mx_qwen4_exp_hc_combine",
    op_func=_hc_combine,
    fake_impl=_hc_combine_fake,
)
direct_register_custom_op(
    op_name="mx_qwen4_exp_hc_combine_norm",
    op_func=_hc_combine_norm,
    fake_impl=_hc_combine_norm_fake,
)


def grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    return torch.ops.vllm.mx_qwen4_exp_grouped_gemma_rmsnorm(x, weight, eps, num_groups)


def hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    return torch.ops.vllm.mx_qwen4_exp_hc_silu(x, hc_count)


def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    return torch.ops.vllm.mx_qwen4_exp_hc_gate_mix(x, gate, hc_count)


def hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    return torch.ops.vllm.mx_qwen4_exp_hc_combine(
        residual, block_output, injection_logits, hc_count
    )


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.mx_qwen4_exp_hc_combine_norm(
        residual,
        block_output,
        injection_logits,
        norm_weight,
        eps,
        hc_count,
    )


__all__ = [
    "grouped_gemma_rmsnorm",
    "hc_combine",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_silu",
]


@triton.jit
def _hc_up_gate_mix_tc_kernel(
    lora_ptr,
    w_ptr,
    xn_ptr,
    out_ptr,
    M,
    stride_l_m,
    stride_x_m,
    stride_o_m,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    offs_k = tl.arange(0, BK)

    acc_out = tl.zeros((BM, BN), dtype=tl.float32)
    if BK == 256:
        l = tl.load(
            lora_ptr + offs_m[:, None] * stride_l_m + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        for h in tl.static_range(0, 4):
            w = tl.load(w_ptr + (h * 2048 + offs_n[:, None]) * 256 + offs_k[None, :])
            g = tl.dot(l, tl.trans(w), out_dtype=tl.float32)
            x = tl.load(
                xn_ptr + offs_m[:, None] * stride_x_m + (h * 2048 + offs_n[None, :]),
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)
            acc_out += x * tl.sigmoid(g)
    else:
        for h in tl.static_range(0, 4):
            g = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in tl.static_range(0, 256, BK):
                l = tl.load(
                    lora_ptr + offs_m[:, None] * stride_l_m + (k0 + offs_k[None, :]),
                    mask=mask_m[:, None],
                    other=0.0,
                )
                w = tl.load(
                    w_ptr + (h * 2048 + offs_n[:, None]) * 256 + (k0 + offs_k[None, :])
                )
                g = tl.dot(l, tl.trans(w), acc=g, out_dtype=tl.float32)
            x = tl.load(
                xn_ptr + offs_m[:, None] * stride_x_m + (h * 2048 + offs_n[None, :]),
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)
            acc_out += x * tl.sigmoid(g)
    tl.store(
        out_ptr + offs_m[:, None] * stride_o_m + offs_n[None, :],
        (acc_out * 0.25).to(tl.bfloat16),
        mask=mask_m[:, None],
    )


def hc_up_gate_mix(
    lora: torch.Tensor, w_up: torch.Tensor, xn: torch.Tensor
) -> torch.Tensor:
    M = lora.shape[0]
    out = torch.empty((M, 2048), dtype=torch.bfloat16, device=lora.device)
    if M == 0:
        return out
    BM = 16 if M <= 16 else 32
    BN = 16
    BK = 256 if M <= 64 else 64
    W = int(os.environ.get("VLLM_METAX_HC_UP_WARPS", "2"))
    grid = (triton.cdiv(M, BM), 2048 // BN)
    _hc_up_gate_mix_tc_kernel[grid](
        lora,
        w_up,
        xn,
        out,
        M,
        lora.stride(0),
        xn.stride(0),
        out.stride(0),
        BM=BM,
        BN=BN,
        BK=BK,
        num_warps=W,
        num_stages=1,
    )
    return out


@triton.jit
def _hc_down_bf16_tc_splitk_kernel(
    x_ptr,  # [M, 8192] bf16
    w_ptr,  # [N_TOT, 8192] bf16
    part_ptr,  # [SK, M, N_TOT] fp32
    M,
    N_TOT: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N_TOT

    k_chunk: tl.constexpr = K // SK
    k_start = pid_k * k_chunk
    offs_k = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, k_chunk, BK):
        k_idx = k_start + k0 + offs_k
        x = tl.load(
            x_ptr + offs_m[:, None] * K + k_idx[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(
            w_ptr + offs_n[:, None] * K + k_idx[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(x, tl.trans(w), acc=acc, out_dtype=tl.float32)

    out_base = part_ptr + (pid_k * M + offs_m[:, None]) * N_TOT + offs_n[None, :]
    tl.store(out_base, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _hc_up_gate_mix_w8a8_tc_kernel(
    lq_ptr,  # [M, 256] int8
    ls_ptr,  # [M] fp32
    wq_ptr,  # [8192, 256] int8
    ws_ptr,  # [8192] fp32
    xn_ptr,  # [M, 8192] bf16
    out_ptr,  # [M, 2048] bf16
    M,
    stride_x_m,
    stride_o_m,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    offs_k = tl.arange(0, 256)

    lq = tl.load(
        lq_ptr + offs_m[:, None] * 256 + offs_k[None, :],
        mask=mask_m[:, None],
        other=0,
    )
    ls = tl.load(ls_ptr + offs_m, mask=mask_m, other=0.0)
    acc_out = tl.zeros((BM, BN), dtype=tl.float32)
    for h in tl.static_range(0, 4):
        w_i8 = tl.load(wq_ptr + (h * 2048 + offs_n[:, None]) * 256 + offs_k[None, :])
        ws = tl.load(ws_ptr + h * 2048 + offs_n)
        g_i32 = tl.dot(lq, tl.trans(w_i8), out_dtype=tl.int32)
        g = g_i32.to(tl.float32) * (ls[:, None] * ws[None, :])
        x = tl.load(
            xn_ptr + offs_m[:, None] * stride_x_m + (h * 2048 + offs_n[None, :]),
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        acc_out += x * tl.sigmoid(g)
    tl.store(
        out_ptr + offs_m[:, None] * stride_o_m + offs_n[None, :],
        (acc_out * 0.25).to(tl.bfloat16),
        mask=mask_m[:, None],
    )


def hc_down_bf16_tc_decode(
    xn: torch.Tensor,
    w_down: torch.Tensor,
    hc_count: int,
    has_inject: bool,
    quant_lora: bool,
):
    """Exact BF16 TC Split-K HC Down (M<=32) + 1-launch Wave64 reduce/SiLU/inject[/quant]."""
    m, k = xn.shape
    n_tot = w_down.shape[0]
    if not xn.is_contiguous():
        xn = xn.contiguous()
    sk, bn, bk = 16, 32, 256
    bm = 16 if m <= 16 else 32
    partials = torch.empty((sk, m, n_tot), dtype=torch.float32, device=xn.device)
    grid = (triton.cdiv(n_tot, bn), sk, triton.cdiv(m, bm))
    _hc_down_bf16_tc_splitk_kernel[grid](
        xn,
        w_down,
        partials,
        m,
        N_TOT=n_tot,
        K=k,
        BM=bm,
        BN=bn,
        BK=bk,
        SK=sk,
        num_warps=4,
        num_stages=1,
    )
    from vllm_metax.ops.c550_qwen4_ops import get_qwen4_c550_ops

    ext = get_qwen4_c550_ops()
    assert ext is not None
    inj = (
        torch.empty((m, hc_count), dtype=xn.dtype, device=xn.device)
        if has_inject
        else None
    )
    if quant_lora:
        lora_q = torch.empty((m, 256), dtype=torch.int8, device=xn.device)
        lora_s = torch.empty((m,), dtype=torch.float32, device=xn.device)
        ext.hc_down_reduce_silu_inject_w9(partials, None, lora_q, lora_s, inj, hc_count)
        return lora_q, lora_s, inj
    lora_bf = torch.empty((m, 256), dtype=xn.dtype, device=xn.device)
    ext.hc_down_reduce_silu_inject_w9(partials, lora_bf, None, None, inj, hc_count)
    return lora_bf, None, inj


def hc_silu_int8_quant_256(
    x: torch.Tensor, hc_count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Wave64 hc_silu(x / hc_count) + per-row INT8 quant for dim=256."""
    m = x.shape[0]
    if x.stride(1) != 1 or x.stride(0) % 4 != 0:
        x = x.contiguous()
    q = torch.empty((m, 256), dtype=torch.int8, device=x.device)
    s = torch.empty((m,), dtype=torch.float32, device=x.device)
    if m > 0:
        from vllm_metax.ops.c550_qwen4_ops import get_qwen4_c550_ops

        ext = get_qwen4_c550_ops()
        assert ext is not None
        ext.hc_silu_int8_quant_256(x, q, s, hc_count)
    return q, s


_HC_UP_C550_RESOLVED = False
_HC_UP_C550_FN = None


def _get_hc_up_c550_fn():
    global _HC_UP_C550_RESOLVED, _HC_UP_C550_FN
    if not _HC_UP_C550_RESOLVED:
        from vllm_metax.ops.c550_qwen4_ops import get_qwen4_c550_ops

        ext = get_qwen4_c550_ops()
        if ext is not None:
            _HC_UP_C550_FN = getattr(ext, "hc_up_gate_mix_w8a8_c550", None)
        _HC_UP_C550_RESOLVED = True
    return _HC_UP_C550_FN


def hc_up_gate_mix_w8a8(
    lora_q: torch.Tensor,
    lora_s: torch.Tensor,
    w_up_q: torch.Tensor,
    w_up_s: torch.Tensor,
    xn: torch.Tensor,
) -> torch.Tensor:
    """W8A8 INT8 TC HC Up + Sigmoid Gate Mix (C550 Wave64 LDG_BSM for M<=48; Triton for M>48)."""
    m = lora_q.shape[0]
    out = xn.new_empty((m, 2048))
    if m == 0:
        return out
    if (
        m <= 48
        and os.environ.get("VLLM_METAX_HC_UP_C550", "1") != "0"
        and lora_q.is_cuda
        and lora_q.dtype == torch.int8
        and lora_s.dtype == torch.float32
        and w_up_q.dtype == torch.int8
        and w_up_s.dtype == torch.float32
        and xn.dtype == torch.bfloat16
        and lora_q.shape[1] == 256
        and w_up_q.shape == (8192, 256)
        and xn.shape[1] == 8192
        and lora_q.is_contiguous()
        and lora_s.is_contiguous()
        and w_up_q.is_contiguous()
        and w_up_s.is_contiguous()
        and xn.stride(1) == 1
        and (xn.stride(0) & 3) == 0
        and (xn.data_ptr() & 7) == 0
    ):
        fn = _get_hc_up_c550_fn()
        if fn is not None:
            fn(lora_q, lora_s, w_up_q, w_up_s, xn, out)
            return out
    bm = 16 if m <= 16 else (32 if m <= 32 else 64)
    bn = 16
    nw = (
        2
        if (m <= 16 and os.environ.get("VLLM_METAX_HC_UP_W2_SMALL", "1") != "0")
        else 4
    )
    grid = (triton.cdiv(m, bm), 2048 // bn)
    _hc_up_gate_mix_w8a8_tc_kernel[grid](
        lora_q,
        lora_s,
        w_up_q,
        w_up_s,
        xn,
        out,
        m,
        xn.stride(0),
        out.stride(0),
        BM=bm,
        BN=bn,
        num_warps=nw,
        num_stages=1,
    )
    return out


def hc_combine_norm_int8_quant(
    residual: torch.Tensor,
    block_output: torch.Tensor | None,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Wave64 HC combine+norm (or grouped norm) + row-wide INT8 quant (4x2048)."""
    m = residual.shape[0]
    if residual.stride(1) != 1 or residual.stride(0) % 8 != 0:
        residual = residual.contiguous()
    if block_output is not None and (
        block_output.stride(1) != 1 or block_output.stride(0) % 8 != 0
    ):
        block_output = block_output.contiguous()
    if injection_logits is not None and injection_logits.stride(1) != 1:
        injection_logits = injection_logits.contiguous()
    out = residual.new_empty(residual.shape) if block_output is not None else None
    y = residual.new_empty(residual.shape)
    q = torch.empty((m, 8192), dtype=torch.int8, device=residual.device)
    s = torch.empty((m, 1), dtype=torch.float32, device=residual.device)
    if m > 0:
        from vllm_metax.ops.c550_qwen4_ops import get_qwen4_c550_ops

        ext = get_qwen4_c550_ops()
        assert ext is not None
        w_shared = norm_weight.numel() == 2048
        ext.hc_combine_norm_int8_quant_4x2048(
            block_output,
            residual,
            injection_logits,
            norm_weight,
            out,
            y,
            q,
            s,
            float(eps),
            w_shared,
        )
    return out, y, q, s


def hc_combine_norm_int8_quant_v2(
    residual: torch.Tensor,
    block_output: torch.Tensor | None,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
    nthreads: int = 512,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 4-stream-parallel Wave64 HC combine+norm + row-wide INT8 quant (NT=512, M>=48)."""
    del hc_count
    m = residual.shape[0]
    if (
        residual.stride(1) != 1
        or residual.stride(0) % 8 != 0
        or (residual.data_ptr() & 15) != 0
    ):
        residual = residual.contiguous()
    if block_output is not None and (
        block_output.stride(1) != 1
        or block_output.stride(0) % 8 != 0
        or (block_output.data_ptr() & 15) != 0
    ):
        block_output = block_output.contiguous()
    if injection_logits is not None and injection_logits.stride(1) != 1:
        injection_logits = injection_logits.contiguous()
    if not norm_weight.is_contiguous():
        norm_weight = norm_weight.contiguous()
    out = residual.new_empty(residual.shape) if block_output is not None else None
    y = residual.new_empty(residual.shape)
    q = torch.empty((m, 8192), dtype=torch.int8, device=residual.device)
    s = torch.empty((m, 1), dtype=torch.float32, device=residual.device)
    if m > 0:
        from vllm_metax.ops.c550_qwen4_ops import get_qwen4_c550_ops

        ext = get_qwen4_c550_ops()
        assert ext is not None
        w_shared = norm_weight.numel() == 2048
        ext.hc_combine_norm_int8_quant_4x2048_v2(
            block_output,
            residual,
            injection_logits,
            norm_weight,
            out,
            y,
            q,
            s,
            float(eps),
            w_shared,
            int(nthreads),
        )
    return out, y, q, s
