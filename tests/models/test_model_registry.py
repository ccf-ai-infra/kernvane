# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import importlib

import pytest

from vllm import ModelRegistry

import kernvane.models
from kernvane.models import register_model


EXPECTED_REGISTRATIONS = {
    "CosyVoice2ForCausalLM": ("kernvane.models.cosyvoice2", "CosyVoice2ForCausalLM"),
    "DeepSeekMTPModel": ("kernvane.models.deepseek_mtp", "DeepSeekMTP"),
    "DeepseekV2ForCausalLM": ("kernvane.models.deepseek_v2", "DeepseekV2ForCausalLM"),
    "DeepseekV3ForCausalLM": ("kernvane.models.deepseek_v2", "DeepseekV3ForCausalLM"),
    "DeepseekV32ForCausalLM": ("kernvane.models.deepseek_v2", "DeepseekV3ForCausalLM"),
    "DeepseekV32MTPModel": ("kernvane.models.deepseek_mtp", "DeepSeekMTP"),
    "GlmMoeDsaForCausalLM": ("kernvane.models.deepseek_v2", "GlmMoeDsaForCausalLM"),
    "DeepseekV4ForCausalLM": ("kernvane.models.deepseek_v4", "DeepseekV4ForCausalLM"),
    "DeepSeekV4MTPModel": ("kernvane.models.deepseek_v4", "DeepSeekV4MTP"),
    "DSparkDraftModel": (
        "kernvane.models.deepseek_v4",
        "DSparkDeepseekV4ForCausalLM",
    ),
    "Step3p5MTP": ("kernvane.models.step3p5_mtp", "Step3p5MTP"),
    "Step3p5ForCausalLM": ("kernvane.models.step3p5", "Step3p5ForCausalLM"),
    "Qwen4ExpForCausalLM": ("kernvane.models.qwen4_exp", "Qwen4ExpForCausalLM"),
    "Qwen4ExpForConditionalGeneration": (
        "kernvane.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
    ),
    "Qwen4ExpMTP": ("kernvane.models.qwen4_exp", "Qwen4ExpMTP"),
    "DeepseekV41ForCausalLM": (
        "kernvane.models.deepseek_v41",
        "DeepseekV41ForCausalLM",
    ),
    "DSparkDeepseekV4ForCausalLM": (
        "kernvane.models.deepseek_v41",
        "DSparkDeepseekV4ForCausalLM",
    ),
    "DSparkV41DraftModel": (
        "kernvane.models.deepseek_v41",
        "DSparkDeepseekV4ForCausalLM",
    ),
    "Glm5NextForCausalLM": (
        "kernvane.models.glm5next",
        "Glm5NextForCausalLM",
    ),
    "Glm5NextForConditionalGeneration": (
        "kernvane.models.glm5next",
        "Glm5NextForConditionalGeneration",
    ),
    "MiniMaxM3SparseForCausalLM": (
        "kernvane.models.minimax_m3",
        "MiniMaxM3SparseForCausalLM",
    ),
    "MiniMaxM3SparseForConditionalGeneration": (
        "kernvane.models.minimax_m3",
        "MiniMaxM3SparseForConditionalGeneration",
    ),
    "MiniMaxM3MTP": ("kernvane.models.minimax_m3", "MiniMaxM3MTP"),
    "DSparkMiniMaxDraftModel": (
        "kernvane.models.minimax_m3",
        "MiniMaxM3DSparkForCausalLM",
    ),
}


@pytest.mark.parametrize(("arch", "expected"), EXPECTED_REGISTRATIONS.items())
def test_plugin_model_registration_points_to_plugin(arch, expected):
    registered = ModelRegistry.models[arch]
    assert (registered.module_name, registered.class_name) == expected


@pytest.mark.parametrize(("arch", "expected"), EXPECTED_REGISTRATIONS.items())
def test_registered_plugin_model_class_loads(arch, expected):
    registered = ModelRegistry.models[arch]
    model_class = registered.load_model_cls()
    assert model_class.__module__.startswith("kernvane.")
    assert model_class.__module__ == expected[0] or model_class.__module__.startswith(
        expected[0] + "."
    )
    assert model_class.__name__ == registered.class_name


def test_registration_function_is_idempotent_for_plugin_paths():
    before = {
        arch: (info.module_name, info.class_name)
        for arch, info in ModelRegistry.models.items()
        if info.module_name.startswith("kernvane.")
    }
    register_model()
    after = {
        arch: (info.module_name, info.class_name)
        for arch, info in ModelRegistry.models.items()
        if info.module_name.startswith("kernvane.")
    }
    assert after == before


@pytest.mark.parametrize(
    "module_name",
    [
        "kernvane.models.cosyvoice2",
        "kernvane.models.deepseek_mtp",
        "kernvane.models.deepseek_v2",
        "kernvane.models.step3p5",
        "kernvane.models.step3p5_mtp",
        "kernvane.models.minimax_m3_dspark",
        "kernvane.models.deepseek_v4",
        "kernvane.models.deepseek_v41",
        "kernvane.models.glm5next",
        "kernvane.models.minimax_m3",
        "kernvane.models.qwen4_exp",
    ],
)
def test_plugin_model_package_imports(module_name):
    module = importlib.import_module(module_name)
    assert module.__file__.startswith(str(kernvane.models.__file__).rsplit("/", 1)[0])
