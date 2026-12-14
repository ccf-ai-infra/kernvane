# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

from vllm import ModelRegistry


def register_model():
    ModelRegistry.register_model(
        "CosyVoice2ForCausalLM",
        "kernvane.models.cosyvoice2:CosyVoice2ForCausalLM",
    )

    ModelRegistry.register_model(
        "DeepSeekMTPModel", "kernvane.models.deepseek_mtp:DeepSeekMTP"
    )

    ModelRegistry.register_model(
        "DeepseekV2ForCausalLM", "kernvane.models.deepseek_v2:DeepseekV2ForCausalLM"
    )

    ModelRegistry.register_model(
        "DeepseekV3ForCausalLM", "kernvane.models.deepseek_v2:DeepseekV3ForCausalLM"
    )

    ModelRegistry.register_model(
        "DeepseekV32ForCausalLM", "kernvane.models.deepseek_v2:DeepseekV3ForCausalLM"
    )

    ModelRegistry.register_model(
        "DeepseekV32MTPModel", "kernvane.models.deepseek_mtp:DeepSeekMTP"
    )

    ModelRegistry.register_model(
        "GlmMoeDsaForCausalLM", "kernvane.models.deepseek_v2:GlmMoeDsaForCausalLM"
    )

    ModelRegistry.register_model(
        "DeepseekV4ForCausalLM",
        "kernvane.models.deepseek_v4:DeepseekV4ForCausalLM",
    )

    ModelRegistry.register_model(
        "DeepSeekV4MTPModel", "kernvane.models.deepseek_v4:DeepSeekV4MTP"
    )

    ModelRegistry.register_model(
        "DSparkDraftModel", "kernvane.models.deepseek_v4:DSparkDeepseekV4ForCausalLM"
    )

    ModelRegistry.register_model("Step3p5MTP", "kernvane.models.step3p5_mtp:Step3p5MTP")

    ModelRegistry.register_model(
        "Step3p5ForCausalLM", "kernvane.models.step3p5:Step3p5ForCausalLM"
    )

    ModelRegistry.register_model(
        "Qwen4ExpForCausalLM", "kernvane.models.qwen4_exp:Qwen4ExpForCausalLM"
    )

    ModelRegistry.register_model(
        "Qwen4ExpForConditionalGeneration",
        "kernvane.models.qwen4_exp:Qwen4ExpForConditionalGeneration",
    )

    ModelRegistry.register_model("Qwen4ExpMTP", "kernvane.models.qwen4_exp:Qwen4ExpMTP")

    ModelRegistry.register_model(
        "DeepseekV41ForCausalLM",
        "kernvane.models.deepseek_v41:DeepseekV41ForCausalLM",
    )

    ModelRegistry.register_model(
        "DSparkDeepseekV4ForCausalLM",
        "kernvane.models.deepseek_v41:DSparkDeepseekV4ForCausalLM",
    )

    ModelRegistry.register_model(
        "DSparkV41DraftModel",
        "kernvane.models.deepseek_v41:DSparkDeepseekV4ForCausalLM",
    )

    ModelRegistry.register_model(
        "Glm5NextForCausalLM",
        "kernvane.models.glm5next:Glm5NextForCausalLM",
    )

    ModelRegistry.register_model(
        "Glm5NextForConditionalGeneration",
        "kernvane.models.glm5next:Glm5NextForConditionalGeneration",
    )

    ModelRegistry.register_model(
        "Glm5NextMTPModel", "kernvane.models.glm5next.common.mtp:Glm5NextMTP"
    )

    # NOTE(metax): Own the complete NVIDIA-derived MiniMax model and draft paths.
    ModelRegistry.register_model(
        "MiniMaxM3SparseForCausalLM",
        "kernvane.models.minimax_m3:MiniMaxM3SparseForCausalLM",
    )

    ModelRegistry.register_model(
        "MiniMaxM3SparseForConditionalGeneration",
        "kernvane.models.minimax_m3:MiniMaxM3SparseForConditionalGeneration",
    )

    ModelRegistry.register_model(
        "MiniMaxM3MTP", "kernvane.models.minimax_m3:MiniMaxM3MTP"
    )

    ModelRegistry.register_model(
        "DSparkMiniMaxDraftModel",
        "kernvane.models.minimax_m3:MiniMaxM3DSparkForCausalLM",
    )
