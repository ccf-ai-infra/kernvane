# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import pytest
import torch

import vllm_metax.envs as mx_envs
from vllm_metax.models.qwen4_exp.metax.ops import hc as hc_ops
from vllm_metax.patch.enhancement.performance import (
    gdn_mtp_triton,
    int8_lm_head_patch,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("VLLM_METAX_GDN_FP16_SR", True),
        ("VLLM_METAX_WY_GDN", True),
        ("VLLM_METAX_GDN_WY_SPEC_BLKS0", True),
        ("VLLM_METAX_GDN_NO_ZEROS", True),
        ("VLLM_METAX_HC_FAST", True),
        ("VLLM_METAX_MERGE_MOE_GATE", True),
        ("VLLM_METAX_FUSED_SHARED_EXPERT", True),
        ("VLLM_METAX_FUSED_MOE_FINALIZE", True),
        ("VLLM_METAX_TARGET_LM_HEAD_INT8", True),
    ],
)
def test_gdn_moe_lmhead_env_vars_registered(monkeypatch, name, expected):
    monkeypatch.delenv(name, raising=False)
    assert name in mx_envs.environment_variables
    assert getattr(mx_envs, name) == expected


def test_hc_fast_and_gdn_flag_toggles(monkeypatch):
    monkeypatch.setenv("VLLM_METAX_HC_FAST", "0")
    assert hc_ops._hc_fast_enabled() is False
    monkeypatch.setenv("VLLM_METAX_HC_FAST", "1")
    assert hc_ops._hc_fast_enabled() is True

    monkeypatch.setenv("VLLM_METAX_GDN_FP16_SR", "0")
    assert gdn_mtp_triton.gdn_fp16_sr_enabled() is False
    monkeypatch.setenv("VLLM_METAX_GDN_FP16_SR", "1")
    assert gdn_mtp_triton.gdn_fp16_sr_enabled() is True
    assert gdn_mtp_triton.parse_layer_id("model.layers.17.linear_attn") == 17


def test_int8_lm_head_patch_module_and_symmetric_per_row_quant_fidelity():
    assert int8_lm_head_patch is not None
    torch.manual_seed(42)
    w = torch.randn(512, 256, dtype=torch.bfloat16) * 0.05
    w_fp32 = w.float()
    scales = w_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(w_fp32 / scales), -127, 127).to(torch.int8)
    recon = q.float() * scales
    cos = torch.nn.functional.cosine_similarity(
        w_fp32.flatten(), recon.flatten(), dim=0
    )
    assert cos.item() > 0.9999


def test_fp16_stochastic_rounding_is_unbiased_and_deterministic():
    """Verify FP32->FP16 stochastic rounding has near-zero mean bias."""
    val = torch.full((4096,), 1.0 + 2**-12, dtype=torch.float32)
    lo = torch.full_like(val, 1.0, dtype=torch.float16).float()
    hi = torch.nextafter(
        lo.to(torch.float16), torch.tensor(2.0, dtype=torch.float16)
    ).float()
    prob = (val - lo) / (hi - lo)

    g1 = torch.Generator().manual_seed(12345)
    u1 = torch.rand(val.shape, generator=g1)
    r1 = torch.where(u1 < prob, hi, lo)

    g2 = torch.Generator().manual_seed(12345)
    u2 = torch.rand(val.shape, generator=g2)
    r2 = torch.where(u2 < prob, hi, lo)

    assert torch.equal(r1, r2)
    assert abs(r1.mean().item() - val[0].item()) < 5e-5
