# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Contract and opt-in safety tests for PR 4 (engine SD/CG/FLA & opt-in decode fusions)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from vllm_metax import envs as metax_envs
from vllm_metax.ops import c550_qwen4_ops

_REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "flag",
    [
        "VLLM_METAX_ADAPTIVE_K",
        "VLLM_METAX_PRUNE_DYNAMIC_SD_CG",
        "VLLM_METAX_MTP_SKIP_DEAD_KV",
        "VLLM_METAX_GDN_FUSE_QKVZ_BA",
        "VLLM_METAX_QSA_FUSE_QKV_INDEX",
        "VLLM_METAX_MOE_FUSE_SHARED_GATE",
        "VLLM_METAX_HC_UP_W8A8",
        "VLLM_METAX_HC_DOWN_OPT",
    ],
)
def test_pr4_optin_flags_registered_and_default_false(monkeypatch, flag):
    monkeypatch.delenv(flag, raising=False)
    assert flag in metax_envs.environment_variables
    assert getattr(metax_envs, flag) is False


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("VLLM_METAX_ADAPTIVE_K_TIERS", "4,5,6,7,9,11"),
        ("VLLM_METAX_ADAPTIVE_K_MAX_BS", 8),
        ("VLLM_METAX_ADAPTIVE_K_GAMMA", 0.115),
        ("VLLM_METAX_ADAPTIVE_K_DECAY", 0.65),
        ("VLLM_METAX_ADAPTIVE_K_HYST", 0.003),
        ("VLLM_METAX_ADAPTIVE_K_PRIOR_P", 0.80),
        ("VLLM_METAX_ADAPTIVE_K_PRIOR_W", 1.5),
        ("VLLM_METAX_MTP_S1_PRUNE", True),
        ("VLLM_METAX_MTP_S1_PRUNE_PW_BYPASS", True),
        ("VLLM_METAX_FUSED_INT8_LM_HEAD_ARGMAX", True),
        ("VLLM_METAX_FAST_DRAFT_ARGMAX", True),
        ("VLLM_METAX_FAST_KV_COPY", True),
        ("VLLM_METAX_GDN_WY_FUSED_C550", True),
        ("VLLM_METAX_GDN_MERGE16_C550", True),
        ("VLLM_METAX_HC_COMBINE_NORM_QUANT_V2", True),
        ("VLLM_METAX_HC_COMBINE_NORM_QUANT_V2_NT", 512),
        ("VLLM_METAX_QSA_INDEX_QK_SPLITK", True),
        ("VLLM_METAX_QWEN4_C550_OPS", True),
    ],
)
def test_pr4_tuning_and_toggle_envs_registered_with_defaults(
    monkeypatch, name, expected
):
    monkeypatch.delenv(name, raising=False)
    assert name in metax_envs.environment_variables
    assert getattr(metax_envs, name) == expected


def test_w9_decode_helpers_noop_by_default(monkeypatch):
    for flag in (
        "VLLM_METAX_GDN_FUSE_QKVZ_BA",
        "VLLM_METAX_QSA_FUSE_QKV_INDEX",
        "VLLM_METAX_MOE_FUSE_SHARED_GATE",
        "VLLM_METAX_HC_UP_W8A8",
        "VLLM_METAX_HC_DOWN_OPT",
    ):
        monkeypatch.delenv(flag, raising=False)

    assert c550_qwen4_ops.is_w9_full_decode_ctx() is False

    called = False

    class DummyMod(torch.nn.Module):
        def _ensure_w9_hc_weights(self):
            nonlocal called
            called = True

    c550_qwen4_ops.prepare_w9_decode_weights(DummyMod())
    assert called is False


def test_reverted_or_harness_files_absent():
    """Verify reverted buggy fast_triton_launch.py and benchmark candidate_overrides.json
    are excluded from the repository."""
    assert not (_REPO_ROOT / "candidate_overrides.json").exists()
    assert not (
        _REPO_ROOT
        / "vllm_metax"
        / "patch"
        / "enhancement"
        / "performance"
        / "fast_triton_launch.py"
    ).exists()


def test_decode_hooks_are_platform_local(monkeypatch):
    from vllm.platforms.interface import UnspecifiedPlatform

    from vllm_metax.platform import MacaPlatformBase

    monkeypatch.setenv("VLLM_METAX_TARGET_LM_HEAD_INT8", "1")
    assert UnspecifiedPlatform().should_share_target_int8_lm_head() is False
    assert MacaPlatformBase.should_share_target_int8_lm_head() is True
    monkeypatch.setenv("VLLM_METAX_TARGET_LM_HEAD_INT8", "0")
    assert MacaPlatformBase.should_share_target_int8_lm_head() is False


def test_w9_prepack_is_platform_scoped_and_skips_lora(monkeypatch):
    from vllm.platforms.interface import UnspecifiedPlatform

    from vllm_metax.platform import MacaPlatformBase

    class Layer(torch.nn.Module):
        def __init__(self, lora):
            super().__init__()
            self._has_lora = lora
            self.packed = 0

        def _ensure_w9_hc_weights(self):
            self.packed += 1

    model = torch.nn.Sequential(Layer(False), Layer(True))
    monkeypatch.setenv("VLLM_METAX_HC_UP_W8A8", "1")
    # Only the device capture query requires a live GPU.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    MacaPlatformBase.prepare_oot_decode_weights(model)
    assert [layer.packed for layer in model] == [0, 0]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    UnspecifiedPlatform.prepare_oot_decode_weights(model)
    assert [layer.packed for layer in model] == [0, 0]
    MacaPlatformBase.prepare_oot_decode_weights(model)
    assert [layer.packed for layer in model] == [1, 0]
