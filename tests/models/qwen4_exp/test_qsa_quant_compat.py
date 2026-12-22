# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
from types import SimpleNamespace

import pytest
import torch

import vllm_metax.envs as mx_envs
from vllm_metax.models.qwen4_exp.metax.model import _should_unfuse_qkv_indexer
from vllm_metax.models.qwen4_exp.metax.qsa import (
    qsa_kv_cache_dtype,
)
from vllm_metax.models.qwen4_exp.metax.mtp import _remap_ignored_layers


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("VLLM_METAX_QSA_FUSED_QK_NORM", True),
        ("VLLM_METAX_QSA_FUSED_PREPARE", True),
        ("VLLM_METAX_QSA_HIST_TOPK", True),
        ("VLLM_METAX_QSA_INDEXER_FP8", None),
        ("VLLM_METAX_QSA_NVFP4_FAST3OP", True),
    ],
)
def test_qsa_env_vars_registered(monkeypatch, name, expected):
    monkeypatch.delenv(name, raising=False)
    assert name in mx_envs.environment_variables
    assert getattr(mx_envs, name) == expected


def test_should_unfuse_qkv_indexer_for_lora_and_mixed_quant():
    cfg_plain = SimpleNamespace(lora_config=None, quant_config=None)
    assert _should_unfuse_qkv_indexer(cfg_plain) is False

    cfg_lora = SimpleNamespace(lora_config=object(), quant_config=None)
    assert _should_unfuse_qkv_indexer(cfg_lora) is True

    cfg_uniform_quant = SimpleNamespace(
        lora_config=None,
        quant_config=SimpleNamespace(ignore=["lm_head", "model.visual.*"]),
    )
    assert _should_unfuse_qkv_indexer(cfg_uniform_quant) is False

    cfg_mixed_quant = SimpleNamespace(
        lora_config=None,
        quant_config=SimpleNamespace(
            ignore=[
                "lm_head",
                "model.language_model.layers.3.self_attn.indexer.index_qk_proj",
            ]
        ),
    )
    assert _should_unfuse_qkv_indexer(cfg_mixed_quant) is True


@pytest.mark.parametrize(
    "layer_type", ["indexed_attention", "qwen_sparse_attention", "full_attention"]
)
def test_qkv_indexer_quantization_checks_later_qsa_layers(layer_type):
    layers = ["linear_attention"] * 3 + [layer_type]
    prefix = "model.language_model.layers.7.self_attn"
    config = SimpleNamespace(
        lora_config=None,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(layer_types=layers * 2)
        ),
        quant_config=SimpleNamespace(ignore=[f"{prefix}.indexer.index_qk_proj"]),
    )
    assert _should_unfuse_qkv_indexer(config)

    config.quant_config.ignore.extend(
        f"{prefix}.{projection}_proj" for projection in ("q", "k", "v")
    )
    assert not _should_unfuse_qkv_indexer(config)


def test_remap_ignored_layers_handles_compressed_tensors_mtp_ignore():
    ignore = [
        "lm_head",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj",
        "mtp.fc_embedding",
        "mtp.layers.0.self_attn.indexer.index_qk_proj",
        "mtp.layers.0.mlp.gate",
    ]
    remapped = _remap_ignored_layers(ignore, mtp_start_layer_idx=40)
    assert "mtp.layers.40.self_attn.indexer.index_qk_proj" in remapped
    assert "mtp.layers.40.mlp.gate" in remapped
    assert "mtp.fc_embedding" in remapped
    assert "model.language_model.layers.3.self_attn.indexer.index_qk_proj" in remapped


@pytest.mark.parametrize(
    ("kv_cache_dtype", "skip_layers", "expected"),
    [
        ("auto", [], "auto"),
        ("fp8", [], "fp8"),
        ("fp8_e4m3", [], "fp8_e4m3"),
        ("nvfp4", [], "nvfp4"),
        ("nvfp4", ["3"], "auto"),
    ],
)
def test_qsa_kv_cache_dtype_supports_fp8_and_nvfp4(
    kv_cache_dtype, skip_layers, expected
):
    cache_cfg = SimpleNamespace(
        cache_dtype=kv_cache_dtype,
        kv_cache_dtype_skip_layers=skip_layers,
    )
    assert qsa_kv_cache_dtype(cache_cfg, "model.layers.3.self_attn") == expected


def test_nvfp4_e2m1_block16_reference_roundtrip():
    """Verify NVFP4 E2M1 + block-16 scale math preserves high cosine similarity."""
    torch.manual_seed(0)
    x = torch.randn(32, 256, dtype=torch.float32) * 0.5
    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32
    )
    blocks = x.view(-1, 16)
    scales = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 6.0
    normed = blocks / scales
    signs = normed.sign()
    idx = (normed.abs().unsqueeze(-1) - e2m1_lut).abs().argmin(dim=-1)
    recon = (signs * e2m1_lut[idx] * scales).view_as(x)
    cos = torch.nn.functional.cosine_similarity(x.flatten(), recon.flatten(), dim=0)
    assert cos.item() > 0.99
