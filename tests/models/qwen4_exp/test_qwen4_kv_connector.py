# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for Qwen4Exp KV connector contracts (NIXL & local CPU offloading)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from vllm_metax.models.qwen4_exp.metax import pd
from vllm_metax.models.qwen4_exp.metax.qsa import Qwen4ExpQSAFlashAttentionBackend


def _make_vllm_config(
    *,
    kv_connector: str | None = None,
    kv_connector_module_path: str | None = None,
    kv_connector_extra_config: dict[str, Any] | None = None,
    kv_buffer_device: str = "cuda",
    pipeline_parallel_size: int = 1,
    disable_hybrid_kv_cache_manager: bool = False,
    speculative_config: Any = None,
    has_transfer_config: bool = True,
) -> Any:
    transfer = (
        SimpleNamespace(
            kv_connector=kv_connector,
            kv_connector_module_path=kv_connector_module_path,
            kv_connector_extra_config=kv_connector_extra_config
            if kv_connector_extra_config is not None
            else {},
            kv_buffer_device=kv_buffer_device,
        )
        if has_transfer_config
        else None
    )
    return SimpleNamespace(
        kv_transfer_config=transfer,
        parallel_config=SimpleNamespace(pipeline_parallel_size=pipeline_parallel_size),
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=disable_hybrid_kv_cache_manager
        ),
        speculative_config=speculative_config,
    )


def test_no_kv_connector_is_allowed_and_reports_false(monkeypatch: pytest.MonkeyPatch):
    for cfg in (
        _make_vllm_config(has_transfer_config=False),
        _make_vllm_config(kv_connector=None),
    ):
        assert pd.supports_nixl_transfer(cfg) is False
        assert pd.supports_local_offloading(cfg) is False
        assert pd.supports_qwen4_kv_connector(cfg) is False
        pd.validate_pd_config(cfg)

        monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda c=cfg: c)
        assert Qwen4ExpQSAFlashAttentionBackend.supports_kv_connector() is False


@pytest.mark.parametrize(
    "extra_config",
    [
        {"cpu_bytes_to_use": 14 * (1 << 30)},
        {"cpu_bytes_to_use": 14 * (1 << 30), "spec_name": "CPUOffloadingSpec"},
    ],
)
def test_native_local_offloading_connector_allowed(
    monkeypatch: pytest.MonkeyPatch,
    extra_config: dict[str, Any],
):
    cfg = _make_vllm_config(
        kv_connector="OffloadingConnector",
        kv_connector_extra_config=extra_config,
    )
    assert pd.supports_nixl_transfer(cfg) is False
    assert pd.supports_local_offloading(cfg) is True
    assert pd.supports_qwen4_kv_connector(cfg) is True

    # Local CPU offloading does not require NIXL's VLLM_SSM_CONV_STATE_LAYOUT=DS.
    monkeypatch.setattr(
        "vllm.model_executor.layers.mamba.mamba_utils.get_conv_state_layout",
        lambda: "SD",
    )
    pd.validate_pd_config(cfg)

    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: cfg)
    assert Qwen4ExpQSAFlashAttentionBackend.supports_kv_connector() is True


def test_local_offloading_requires_hybrid_kv_cache_manager():
    cfg = _make_vllm_config(
        kv_connector="OffloadingConnector",
        kv_connector_extra_config={"cpu_bytes_to_use": 14 * (1 << 30)},
        disable_hybrid_kv_cache_manager=True,
    )
    with pytest.raises(ValueError, match="hybrid KV cache management"):
        pd.validate_pd_config(cfg)


@pytest.mark.parametrize(
    ("kv_connector", "module_path", "extra_config"),
    [
        ("OffloadingConnector", "custom.offload.connector", {}),
        (
            "OffloadingConnector",
            None,
            {"spec_name": "CustomRemoteSpec", "spec_module_path": "custom.spec"},
        ),
        ("OffloadingConnector", None, {"spec_name": "RemoteTierSpec"}),
        ("LMCacheConnectorV1", None, {}),
        ("SimpleCPUOffloadConnector", None, {}),
        ("NixlConnector", "custom.nixl.connector", {}),
    ],
)
def test_unsupported_kv_connectors_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
    kv_connector: str,
    module_path: str | None,
    extra_config: dict[str, Any],
):
    cfg = _make_vllm_config(
        kv_connector=kv_connector,
        kv_connector_module_path=module_path,
        kv_connector_extra_config=extra_config,
    )
    assert pd.supports_qwen4_kv_connector(cfg) is False
    with pytest.raises(
        ValueError, match="NixlConnector or local CPU OffloadingConnector"
    ):
        pd.validate_pd_config(cfg)

    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: cfg)
    assert Qwen4ExpQSAFlashAttentionBackend.supports_kv_connector() is False


def test_nixl_connector_contracts_remain_enforced(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "vllm.model_executor.layers.mamba.mamba_utils.get_conv_state_layout",
        lambda: "DS",
    )
    valid_nixl = _make_vllm_config(kv_connector="NixlConnector")
    assert pd.supports_nixl_transfer(valid_nixl) is True
    assert pd.supports_local_offloading(valid_nixl) is False
    assert pd.supports_qwen4_kv_connector(valid_nixl) is True
    pd.validate_pd_config(valid_nixl)

    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: valid_nixl)
    assert Qwen4ExpQSAFlashAttentionBackend.supports_kv_connector() is True

    with pytest.raises(ValueError, match="GPU-resident cache buffers"):
        pd.validate_pd_config(
            _make_vllm_config(kv_connector="NixlConnector", kv_buffer_device="cpu")
        )

    with pytest.raises(ValueError, match="pipeline_parallel_size=1"):
        pd.validate_pd_config(
            _make_vllm_config(kv_connector="NixlConnector", pipeline_parallel_size=2)
        )

    with pytest.raises(ValueError, match="hybrid KV cache management"):
        pd.validate_pd_config(
            _make_vllm_config(
                kv_connector="NixlConnector",
                disable_hybrid_kv_cache_manager=True,
            )
        )

    monkeypatch.setattr(
        "vllm.model_executor.layers.mamba.mamba_utils.get_conv_state_layout",
        lambda: "SD",
    )
    with pytest.raises(ValueError, match="VLLM_SSM_CONV_STATE_LAYOUT=DS"):
        pd.validate_pd_config(valid_nixl)


def test_qsa_supports_kv_connector_handles_missing_current_config(
    monkeypatch: pytest.MonkeyPatch,
):
    def _raise_runtime() -> Any:
        raise RuntimeError("no active config")

    def _raise_assert() -> Any:
        raise AssertionError("no active config")

    monkeypatch.setattr("vllm.config.get_current_vllm_config", _raise_runtime)
    assert Qwen4ExpQSAFlashAttentionBackend.supports_kv_connector() is False

    monkeypatch.setattr("vllm.config.get_current_vllm_config", _raise_assert)
    assert Qwen4ExpQSAFlashAttentionBackend.supports_kv_connector() is False
