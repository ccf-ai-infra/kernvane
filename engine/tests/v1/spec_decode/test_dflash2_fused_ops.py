# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for fused Triton ops in DFlash / DFlash2 Qwen3 drafters."""

import pytest
import torch

import vllm.envs as envs
from vllm.platforms import current_platform


@pytest.fixture()
def default_vllm_config():
    """conftest-free equivalent of tests/conftest.py::default_vllm_config."""
    from vllm.config import VllmConfig, set_current_vllm_config

    config = VllmConfig()
    with set_current_vllm_config(config):
        yield config


def test_dflash2_fused_ops_env_opt_out_guards(monkeypatch):
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Attention

    attn = DFlashQwen3Attention.__new__(DFlashQwen3Attention)
    q = torch.empty((4, 128), dtype=torch.bfloat16)
    k = torch.empty((4, 128), dtype=torch.bfloat16)
    pos = torch.arange(4, dtype=torch.int64)

    monkeypatch.setattr(envs, "VLLM_DFLASH2_FUSED_OPS", False)
    assert attn._can_use_fused_qk_norm_rope(q, k, pos) is False

    # CPU tensors also cleanly fall back when env var is enabled.
    monkeypatch.setattr(envs, "VLLM_DFLASH2_FUSED_OPS", True)
    assert attn._can_use_fused_qk_norm_rope(q, k, pos) is False


def test_dflash2_fused_ops_default_is_enabled():
    assert envs.VLLM_DFLASH2_FUSED_OPS is True


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA required")
@pytest.mark.parametrize("rows", [8, 32, 64, 512])
def test_cuda_dflash2_conv_residual_norm_custom_op_matches_unfused(rows: int):
    from vllm import _custom_ops as ops
    from vllm.model_executor.models.qwen3_dflash2 import dflash2_grouped_conv

    torch.manual_seed(42 + rows)
    width, group, taps, query = 6144, 16, 2, 8
    eps = 1e-6
    hidden = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(hidden)
    weight = torch.randn(width, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(taps, width, device="cuda", dtype=torch.bfloat16)
    delta = torch.randn(
        rows, 2, taps, width // group, device="cuda", dtype=torch.bfloat16
    )[:, 1]

    expected = dflash2_grouped_conv(hidden, delta, base, query, group)
    expected_residual = residual.clone()
    ops.fused_add_rms_norm(expected, expected_residual, weight, eps)

    actual_residual = residual.clone()
    actual = torch.ops.vllm.dflash2_conv_residual_norm(
        hidden, delta, base, actual_residual, weight, eps, query, group
    )
    torch.testing.assert_close(actual_residual, expected_residual, rtol=0.0, atol=0.0)
    torch.testing.assert_close(actual, expected, rtol=0.015625, atol=0.015625)

    if rows == 64:
        cg_res = residual.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_out = torch.ops.vllm.dflash2_conv_residual_norm(
                hidden, delta, base, cg_res, weight, eps, query, group
            )
        cg_res.copy_(residual)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(cg_res, expected_residual, rtol=0.0, atol=0.0)
        torch.testing.assert_close(cg_out, actual, rtol=0.0, atol=0.0)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA required")
@pytest.mark.parametrize("rows", [8, 32, 64, 512])
def test_cuda_dflash_qk_norm_rope_custom_op_matches_unfused(
    rows: int, default_vllm_config
):
    import vllm.model_executor.models.qwen3_dflash  # noqa: F401 - registers custom op
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.rotary_embedding import get_rope

    torch.manual_seed(99 + rows)
    q_heads, kv_heads, head_dim = 48, 8, 128
    q_size, kv_size = q_heads * head_dim, kv_heads * head_dim
    eps = 1e-6

    qkv = torch.randn(rows, q_size + 2 * kv_size, device="cuda", dtype=torch.bfloat16)
    q, k, _ = qkv.split([q_size, kv_size, kv_size], dim=-1)
    positions = torch.randint(0, 4096, (rows,), device="cuda", dtype=torch.int64)

    q_norm = RMSNorm(head_dim, eps=eps).to(device="cuda", dtype=torch.bfloat16)
    k_norm = RMSNorm(head_dim, eps=eps).to(device="cuda", dtype=torch.bfloat16)
    q_norm.weight.data.normal_()
    k_norm.weight.data.normal_()
    rope = get_rope(
        head_dim,
        max_position=8192,
        is_neox_style=True,
        rope_parameters={"rope_theta": 1000000.0},
        dtype=torch.bfloat16,
    ).to(device="cuda")

    ref_q = q_norm(q.view(rows, q_heads, head_dim)).view(rows, q_size)
    ref_k = k_norm(k.view(rows, kv_heads, head_dim)).view(rows, kv_size)
    ref_q, ref_k = rope(positions, ref_q, ref_k)

    got_q, got_k = torch.ops.vllm.dflash_qk_norm_rope(
        q,
        k,
        q_norm.weight,
        k_norm.weight,
        eps,
        positions,
        rope.cos_sin_cache,
        head_dim,
        rope.rotary_dim,
        rope.is_neox_style,
    )

    # On MetaX C550 the fused kernel keeps a wider intermediate than the
    # bf16 unfused path, so the two bf16 results legitimately differ by a few
    # ULPs. Compare both against an fp32 exact reference instead and require
    # the fused path to be at least as accurate as the unfused one.
    def _norm32(x, w):
        x32 = x.float()
        return x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * w.float()

    cs = rope.cos_sin_cache.float()

    def _rope32(x, heads):
        x = x.view(rows, heads, head_dim)
        cos = cs[positions][:, : head_dim // 2].unsqueeze(1)
        sin = cs[positions][:, head_dim // 2 :].unsqueeze(1)
        x1, x2 = x[..., : head_dim // 2], x[..., head_dim // 2 :]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).view(
            rows, heads * head_dim
        )

    q32 = _rope32(_norm32(q.view(rows, q_heads, head_dim), q_norm.weight), q_heads)
    k32 = _rope32(_norm32(k.view(rows, kv_heads, head_dim), k_norm.weight), kv_heads)

    fused_q_err = (got_q.float() - q32).abs()
    fused_k_err = (got_k.float() - k32).abs()
    ref_q_err = (ref_q.float() - q32).abs()
    ref_k_err = (ref_k.float() - k32).abs()

    assert fused_q_err.max() <= 0.0625, fused_q_err.max()
    assert fused_k_err.max() <= 0.0625, fused_k_err.max()
    assert fused_q_err.mean() <= ref_q_err.mean() * 1.05
    assert fused_k_err.mean() <= ref_k_err.mean() * 1.05
    assert (
        torch.nn.functional.cosine_similarity(
            got_q.float().flatten(), q32.flatten(), dim=0
        )
        > 0.9999
    )
    assert (
        torch.nn.functional.cosine_similarity(
            got_k.float().flatten(), k32.flatten(), dim=0
        )
        > 0.9999
    )

    if rows == 64:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_q, cg_k = torch.ops.vllm.dflash_qk_norm_rope(
                q,
                k,
                q_norm.weight,
                k_norm.weight,
                eps,
                positions,
                rope.cos_sin_cache,
                head_dim,
                rope.rotary_dim,
                rope.is_neox_style,
            )
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(cg_q, got_q, rtol=0.0, atol=0.0)
        torch.testing.assert_close(cg_k, got_k, rtol=0.0, atol=0.0)
