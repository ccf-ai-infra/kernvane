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
