# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Regression tests for optional kernel-package fallbacks and hook forwarding."""

from __future__ import annotations

import builtins
import sys
from types import ModuleType

import torch

import pytest

import vllm_metax
from vllm_metax.platform import MacaPlatformBase


def test_oot_flash_attn_version_forwards_complete_engine_args(monkeypatch):
    name = "vllm_metax.v1.attention.backends.fa_utils"
    metax_fa_utils = ModuleType(name)
    monkeypatch.setitem(sys.modules, name, metax_fa_utils)

    captured: dict[str, object] = {}

    def fake_get_flash_attn_version(**kwargs):
        captured.update(kwargs)
        return 2

    monkeypatch.setattr(
        metax_fa_utils,
        "get_flash_attn_version",
        fake_get_flash_attn_version,
        raising=False,
    )

    handled, version = MacaPlatformBase.get_oot_flash_attn_version(
        requires_alibi=True,
        head_size=128,
        head_size_v=64,
        has_sinks=True,
        requires_softcap=True,
        kv_cache_block_size=128,
        supports_fa4_hd256=True,
    )

    assert handled is True
    assert version == 2
    assert captured == {
        "requires_alibi": True,
        "head_size": 128,
        "head_size_v": 64,
        "has_sinks": True,
        "kernel_block_size": 128,
    }


@pytest.mark.parametrize("enabled", [False, True])
def test_prepare_oot_decode_weights_optional_import(monkeypatch, enabled):
    for flag in (
        "VLLM_METAX_GDN_FUSE_QKVZ_BA",
        "VLLM_METAX_QSA_FUSE_QKV_INDEX",
        "VLLM_METAX_MOE_FUSE_SHARED_GATE",
        "VLLM_METAX_HC_UP_W8A8",
        "VLLM_METAX_HC_DOWN_OPT",
    ):
        monkeypatch.delenv(flag, raising=False)
    if enabled:
        monkeypatch.setenv("VLLM_METAX_HC_UP_W8A8", "1")
    real_import = builtins.__import__
    attempts = []

    def fake_import(name, *args, **kwargs):
        if name == "vllm_metax.ops.c550_qwen4_ops":
            attempts.append(name)
            raise ImportError("optional qwen4 adapter is not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    MacaPlatformBase.prepare_oot_decode_weights(torch.nn.Identity())
    assert len(attempts) == int(enabled)


@pytest.mark.parametrize(
    "missing", ["kernvane_kernels", "kernvane_kernels.runtime.c550_build"]
)
def test_platform_registration_requires_current_kernels(monkeypatch, missing):
    # Mask the submodule as well when simulating an absent parent package:
    # importlib can otherwise reuse a child cached by an earlier test.
    for name in list(sys.modules):
        if name.startswith(missing + "."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(ImportError, match="matching kernvane-kernels"):
        vllm_metax.register()


def test_draft_argmax_is_optional_and_platform_scoped(monkeypatch):
    from vllm.platforms.interface import UnspecifiedPlatform

    name = "kernvane_kernels.ops.c550_qwen4_ops"
    monkeypatch.setitem(sys.modules, name, None)
    assert MacaPlatformBase.get_oot_draft_argmax_kernels() == (None, None)

    class PartialExtension:
        argmax_bf16_vocab_c550 = object()

    adapter = ModuleType(name)
    monkeypatch.setattr(adapter, "get_qwen4_c550_ops", PartialExtension, raising=False)
    monkeypatch.setitem(sys.modules, name, adapter)
    assert UnspecifiedPlatform.get_oot_draft_argmax_kernels() == (None, None)
    assert MacaPlatformBase.get_oot_draft_argmax_kernels() == (
        None,
        PartialExtension.argmax_bf16_vocab_c550,
    )
