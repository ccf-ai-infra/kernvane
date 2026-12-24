# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Compatibility tests for official Qwen4Moe* / qwen4_moe checkpoints."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import vllm_metax.models as metax_models
from vllm.config.engram import _NGRAM_LAYER_FIELDS, model_has_engram_layers
from vllm.config.speculative import SpeculativeConfig
from vllm.config.vllm import DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES
from vllm.model_executor.models.config import (
    MODELS_CONFIG_MAP,
    Qwen4ExpForCausalLMConfig,
    Qwen4ExpForConditionalGenerationConfig,
    Qwen4ExpMTPConfig,
)
from vllm.model_executor.models.registry import (
    _MULTIMODAL_MODELS,
    _SPECULATIVE_DECODING_MODELS,
    _TEXT_GENERATION_MODELS,
)
from vllm.model_executor.warmup.qwen_triton_warmup import _QWEN_MODEL_TYPES


def test_qwen4_moe_registry_and_config_maps():
    assert _TEXT_GENERATION_MODELS["Qwen4MoeForCausalLM"] == (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForCausalLM",
    )
    assert _MULTIMODAL_MODELS["Qwen4MoeForConditionalGeneration"] == (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
    )
    assert _SPECULATIVE_DECODING_MODELS["Qwen4MoeMTP"] == (
        "vllm.models.qwen4_exp",
        "Qwen4ExpMTP",
    )

    assert MODELS_CONFIG_MAP["Qwen4MoeForCausalLM"] is Qwen4ExpForCausalLMConfig
    assert (
        MODELS_CONFIG_MAP["Qwen4MoeForConditionalGeneration"]
        is Qwen4ExpForConditionalGenerationConfig
    )
    assert MODELS_CONFIG_MAP["Qwen4MoeMTP"] is Qwen4ExpMTPConfig

    for arch in (
        "Qwen4MoeForCausalLM",
        "Qwen4MoeForConditionalGeneration",
        "Qwen4MoeMTP",
    ):
        assert arch in DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES

    assert _NGRAM_LAYER_FIELDS["Qwen4MoeForCausalLM"] == "ple_layer_ids"
    assert _NGRAM_LAYER_FIELDS["Qwen4MoeForConditionalGeneration"] == "ple_layer_ids"
    fake_mc = SimpleNamespace(
        architecture="Qwen4MoeForConditionalGeneration",
        hf_text_config=SimpleNamespace(ple_layer_ids=[2]),
    )
    assert model_has_engram_layers(fake_mc) is True

    assert "qwen4_moe" in _QWEN_MODEL_TYPES
    assert "qwen4_moe_text" in _QWEN_MODEL_TYPES


@pytest.mark.parametrize("model_type", ["qwen4_moe", "qwen4_moe_text"])
def test_qwen4_moe_speculative_mtp_mapping(model_type: str):
    class _DummyConfig:
        def __init__(self, mt: str) -> None:
            self.model_type = mt
            self.architectures = ["Qwen4MoeForConditionalGeneration"]
            self.text_config = SimpleNamespace(
                num_attention_heads=16,
                hc_count=4,
                mtp_num_hidden_layers=1,
                index_share_for_mtp_iteration=True,
            )

        def get_text_config(self):
            return self.text_config

        def update(self, d: dict) -> None:
            for k, v in d.items():
                setattr(self, k, v)

    cfg = _DummyConfig(model_type)
    converted = SpeculativeConfig.hf_config_override(cfg)
    assert converted.model_type == "qwen4_exp_mtp"
    assert converted.architectures == ["Qwen4ExpMTP"]
    assert converted.hc_mult == 4
    assert converted.n_predict == 1


def test_vllm_metax_registers_qwen4_moe_architectures(monkeypatch):
    registered: dict[str, str] = {}
    monkeypatch.setattr(
        metax_models.ModelRegistry,
        "register_model",
        lambda arch, target: registered.__setitem__(arch, target),
    )

    metax_models.register_model()

    assert (
        registered["Qwen4MoeForCausalLM"]
        == "vllm_metax.models.qwen4_exp:Qwen4ExpForCausalLM"
    )
    assert (
        registered["Qwen4MoeForConditionalGeneration"]
        == "vllm_metax.models.qwen4_exp:Qwen4ExpForConditionalGeneration"
    )
    assert registered["Qwen4MoeMTP"] == "vllm_metax.models.qwen4_exp:Qwen4ExpMTP"
