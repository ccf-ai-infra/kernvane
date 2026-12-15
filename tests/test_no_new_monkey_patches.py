# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for the no-new-monkey-patches ratchet and Batch 1 inlined engine fixes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_checker():
    spec = importlib.util.spec_from_file_location(
        "check_no_new_monkey_patches",
        REPO_ROOT / "tools" / "pre_commit" / "check_no_new_monkey_patches.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_new_monkey_patches_ratchet_passes() -> None:
    checker = _load_checker()
    assert checker.check_repo(REPO_ROOT) == []


def test_patch_models_and_batch1_bugfixes_removed_and_inlined() -> None:
    assert not (REPO_ROOT / "vllm_metax" / "patch" / "models").exists()
    assert not (REPO_ROOT / "vllm_metax" / "patch" / "bugfix" / "int8_w8a8").exists()
    for removed in (
        "vllm_metax/patch/bugfix/parallel_state.py",
        "vllm_metax/patch/bugfix/mtp_speculator_zero_init.py",
        "vllm_metax/patch/bugfix/routed_experts_fused_weight_fix.py",
        "vllm_metax/patch/bugfix/draft_config_overrides.py",
        "vllm_metax/patch/bugfix/minimax_m3_draft_config.py",
        "vllm_metax/patch/bugfix/triton_support/fused_moe_lora_shmem.py",
        "vllm_metax/patch/bugfix/triton_support/kda.py",
    ):
        assert not (REPO_ROOT / removed).exists(), f"{removed} should be removed"

    # Spot-check inlined engine/vllm locations
    assert '"telechat3-yarn"' in (REPO_ROOT / "engine/vllm/config/model.py").read_text(
        encoding="utf-8"
    )
    assert '"joyai_llm_flash": JoyAIModelArchConfigConvertor' in (
        REPO_ROOT / "engine/vllm/transformers_utils/model_arch_config_convertor.py"
    ).read_text(encoding="utf-8")
    assert "def _dequantize_shared_expert_gate(" in (
        REPO_ROOT / "engine/vllm/model_executor/models/qwen3_5_mtp.py"
    ).read_text(encoding="utf-8")
    assert "gemm1_clamp_limit: float | None = None" in (
        REPO_ROOT / "engine/vllm/model_executor/layers/fused_moe/config.py"
    ).read_text(encoding="utf-8")
    assert "def _normalize_channel_scales(" in (
        REPO_ROOT / "engine/vllm/model_executor/layers/fused_moe/routed_experts.py"
    ).read_text(encoding="utf-8")
    assert "def _init_minimax_dspark(" in (
        REPO_ROOT / "engine/vllm/config/speculative.py"
    ).read_text(encoding="utf-8")
    assert 'current_platform.device_name == "maca"' in (
        REPO_ROOT / "engine/vllm/third_party/flash_linear_attention/ops/kda.py"
    ).read_text(encoding="utf-8")
