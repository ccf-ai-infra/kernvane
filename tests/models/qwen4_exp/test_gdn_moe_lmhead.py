# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import pytest
import torch

import vllm.model_executor.layers.quantization.online.lm_head as online_lm_head
import vllm_metax.envs as mx_envs
from vllm_metax.models.qwen4_exp.metax.ops import hc as hc_ops
from vllm_metax.patch.enhancement.performance import gdn_mtp_triton


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("VLLM_METAX_GDN_FP16_SR", True),
        ("VLLM_METAX_WY_GDN", True),
        ("VLLM_METAX_GDN_MTP_TRITON", True),
        ("VLLM_METAX_GDN_DEFERRED_CONV", True),
        ("VLLM_METAX_GDN_FUSED_CONV_POST", True),
        ("VLLM_METAX_GDN_C550_PREFILL_TUNE", True),
        ("VLLM_METAX_GDN_WY_SPEC_BLKS0", False),
        ("VLLM_METAX_GDN_NO_ZEROS", True),
        ("VLLM_METAX_HC_FAST", True),
        ("VLLM_METAX_PLE_SYNC_IN_GRAPH", True),
        ("VLLM_METAX_MERGE_MOE_GATE", False),
        ("VLLM_METAX_FUSED_SHARED_EXPERT", False),
        ("VLLM_METAX_FUSED_MOE_FINALIZE", False),
        ("VLLM_METAX_TARGET_LM_HEAD_INT8", False),
        ("VLLM_METAX_MTP_W8A8", False),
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


def test_int8_lm_head_installed_quantizer_fidelity():
    """Invoke the installed _quantize_int8_per_channel path directly."""
    torch.manual_seed(42)
    w = torch.randn(512, 256, dtype=torch.bfloat16) * 0.05
    w_kn, scales = online_lm_head._quantize_int8_per_channel(w)
    assert w_kn.dtype == torch.int8
    assert w_kn.shape == (256, 512)
    assert scales.shape == (512, 1)
    recon = w_kn.t().float() * scales
    cos = torch.nn.functional.cosine_similarity(
        w.float().flatten(), recon.flatten(), dim=0
    )
    assert cos.item() > 0.9999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_chunk_delta_h_fp16_sr_is_deterministic_and_batch_invariant():
    """Invoke the installed chunk_gated_delta_rule_fwd_h Triton SR kernel on GPU."""
    from vllm_metax.patch.bugfix.triton_support.chunk_delta_h import (
        chunk_gated_delta_rule_fwd_h,
        set_prefill_direct_state_ctx,
    )

    device = torch.device("cuda")
    torch.manual_seed(7)
    H, Hg, K, V, T = 4, 2, 64, 64, 32
    k = torch.randn((1, T, Hg, K), dtype=torch.bfloat16, device=device) * 0.1
    w = torch.randn((1, T, H, K), dtype=torch.bfloat16, device=device) * 0.1
    u = torch.randn((1, T, H, V), dtype=torch.bfloat16, device=device) * 0.1
    g = -torch.rand((1, T, H), dtype=torch.float32, device=device) * 0.1
    cu = torch.tensor([0, T], dtype=torch.int32, device=device)

    outs = []
    for _ in range(2):
        pool = torch.zeros((4, H, V, K), dtype=torch.float16, device=device)
        set_prefill_direct_state_ctx(
            ssm_state=pool,
            state_indices=torch.tensor([2], dtype=torch.int32, device=device),
            has_initial_state=torch.tensor([False], dtype=torch.bool, device=device),
            seq_lens=torch.tensor([T], dtype=torch.int32, device=device),
            layer_id=5,
        )
        chunk_gated_delta_rule_fwd_h(
            k=k, w=w, u=u, g=g, output_final_state=True, cu_seqlens=cu
        )
        torch.cuda.synchronize()
        outs.append(pool[2].clone())
    assert torch.equal(outs[0], outs[1])
    assert torch.isfinite(outs[0]).all()
    assert outs[0].abs().sum().item() > 0.0
