# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Regression tests for optional kernel-package fallbacks and hook forwarding."""

from __future__ import annotations

import builtins
import sys

import pytest

import vllm_metax
from vllm_metax.platform import MacaPlatformBase


def test_oot_flash_attn_version_forwards_complete_engine_args(monkeypatch):
    from vllm_metax.v1.attention.backends import fa_utils as metax_fa_utils

    captured: dict[str, object] = {}

    def fake_get_flash_attn_version(**kwargs):
        captured.update(kwargs)
        return 2

    monkeypatch.setattr(
        metax_fa_utils, "get_flash_attn_version", fake_get_flash_attn_version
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


def test_prepare_oot_decode_weights_skips_missing_qwen4_adapter(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "vllm_metax.ops.c550_qwen4_ops":
            raise ImportError("optional qwen4 adapter is not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    # Must not raise when the optional Qwen4/W9 package is absent.
    assert MacaPlatformBase.prepare_oot_decode_weights(None) is None


def test_platform_registration_requires_kernvane_kernels(monkeypatch):
    from vllm_metax.ops import _kernvane_kernels as bridge

    def missing():
        raise ImportError(
            "Cannot load kernvane_kernels. Install the matching kernvane-kernels wheel"
        )

    monkeypatch.setattr(bridge, "require_kernvane_kernels", missing)
    with pytest.raises(ImportError, match="kernvane-kernels"):
        vllm_metax.register()


def test_qwen4_draft_extension_is_platform_and_import_guarded(monkeypatch):
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu.spec_decode import speculator

    monkeypatch.setattr(
        current_platform,
        "is_maca",
        lambda: False,
    )
    assert speculator._get_qwen4_c550_ops_or_none() is None

    monkeypatch.setattr(
        current_platform,
        "is_maca",
        lambda: True,
    )
    monkeypatch.setitem(sys.modules, "kernvane_kernels.ops.c550_qwen4_ops", None)
    assert speculator._get_qwen4_c550_ops_or_none() is None
