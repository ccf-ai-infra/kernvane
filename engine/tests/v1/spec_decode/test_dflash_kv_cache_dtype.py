# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prevent target NVFP4 KV cache dtypes from leaking into DFlash drafters and
verify hybrid block-size alignment honors resolved draft KV cache dtypes."""

from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.config import CacheConfig, CompilationConfig, LoadConfig, ParallelConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.platforms.interface import Platform
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dflash.utils import (
    _draft_cache_config,
    load_dflash_model,
)

pytestmark = pytest.mark.cpu_test


@dataclass
class _AttentionConfig:
    backend: str | None = None
    use_non_causal: bool = False


@dataclass
class _KernelConfig:
    moe_backend: str | None = None


@dataclass
class _SpeculativeConfig:
    method: str = "dflash"
    attention_backend: str | None = None
    moe_backend: str | None = None
    kv_cache_dtype: str | None = None
    draft_model_config: object = field(
        default_factory=lambda: SimpleNamespace(
            use_mla=False,
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(
                num_hidden_layers=5,
                is_causal=True,
                layer_types=["sliding_attention"] * 5,
            ),
        )
    )
    draft_load_config: object = None
    draft_parallel_config: object = None

    apply_draft_overrides = SpeculativeConfig.apply_draft_overrides
    resolve_kv_cache_dtype = SpeculativeConfig.resolve_kv_cache_dtype


@dataclass
class _VllmConfig:
    attention_config: _AttentionConfig
    kernel_config: _KernelConfig
    cache_config: object
    speculative_config: _SpeculativeConfig
    load_config: LoadConfig = field(default_factory=LoadConfig)
    parallel_config: ParallelConfig = field(default_factory=ParallelConfig)
    model_config: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(dtype=torch.bfloat16)
    )


class _Captured(Exception):
    def __init__(self, vllm_config):
        self.vllm_config = vllm_config


def _make_config(
    target_dtype: str,
    draft_dtype: str | None = None,
    *,
    method: str = "dflash",
    kv_cache_layout: str | None = None,
    target_model_dtype: torch.dtype = torch.bfloat16,
    draft_model_dtype: torch.dtype = torch.bfloat16,
) -> _VllmConfig:
    cache_config = CacheConfig(cache_dtype=target_dtype)
    if kv_cache_layout is not None:
        cache_config.kv_cache_layout = kv_cache_layout
    spec_config = _SpeculativeConfig(
        method=method,
        kv_cache_dtype=draft_dtype,
    )
    spec_config.draft_model_config.dtype = draft_model_dtype
    return _VllmConfig(
        attention_config=_AttentionConfig(),
        kernel_config=_KernelConfig(),
        cache_config=cache_config,
        speculative_config=spec_config,
        model_config=SimpleNamespace(dtype=target_model_dtype),
    )


def _capture_dflash_load_config(vllm_config: _VllmConfig):
    def _fake_get_model(*, vllm_config, model_config):
        raise _Captured(vllm_config)

    with (
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.get_model",
            side_effect=_fake_get_model,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.get_draft_load_config",
            return_value=vllm_config.load_config,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.get_pp_safe_draft_load_config",
            side_effect=lambda cfg: cfg,
        ),
        pytest.raises(_Captured) as exc_info,
    ):
        load_dflash_model(object(), vllm_config)  # type: ignore[arg-type]
    return exc_info.value.vllm_config


def _make_dflash_speculator(vllm_config: _VllmConfig) -> DFlashSpeculator:
    spec = DFlashSpeculator.__new__(DFlashSpeculator)
    spec.vllm_config = vllm_config  # type: ignore[assignment]
    spec.requires_non_causal = True
    return spec


@pytest.mark.parametrize("target_dtype", ["nvfp4", "nvfp4_4over6"])
def test_dflash_nvfp4_falls_back_to_auto_and_preserves_cache_state(target_dtype: str):
    cfg = _make_config(target_dtype, draft_dtype=None, kv_cache_layout="HND")
    cfg.cache_config.user_specified_block_size = True

    loaded = _capture_dflash_load_config(cfg)
    assert loaded.cache_config.cache_dtype == "auto"
    assert loaded.cache_config.kv_cache_layout == "HND"
    assert loaded.cache_config.user_specified_block_size is True
    assert cfg.cache_config.cache_dtype == target_dtype

    attn_cfg = _make_dflash_speculator(cfg).attn_vllm_config
    assert attn_cfg.cache_config.cache_dtype == "auto"
    assert attn_cfg.cache_config.kv_cache_layout == "HND"
    assert attn_cfg.cache_config.user_specified_block_size is True


@pytest.mark.parametrize(
    ("target_dtype", "draft_dtype", "expected"),
    [
        ("nvfp4", "bfloat16", "bfloat16"),
        ("nvfp4", "fp8", "fp8"),
        ("fp8", None, "fp8"),
        ("auto", None, "auto"),
    ],
)
def test_dflash_explicit_or_non_nvfp4_dtype_preserved(
    target_dtype: str, draft_dtype: str | None, expected: str
):
    cfg = _make_config(target_dtype, draft_dtype=draft_dtype, kv_cache_layout="NHD")
    draft_cache_cfg = _draft_cache_config(cfg)  # type: ignore[arg-type]
    assert draft_cache_cfg.cache_dtype == expected
    assert draft_cache_cfg.kv_cache_layout == "NHD"


def test_non_dflash_method_inherits_nvfp4_when_unset():
    cfg = _make_config("nvfp4", draft_dtype=None, method="eagle3")
    assert cfg.speculative_config.resolve_kv_cache_dtype("nvfp4") == "nvfp4"
    assert cfg.speculative_config.resolve_kv_cache_dtype("nvfp4_4over6") == (
        "nvfp4_4over6"
    )


def test_dflash_resolved_dtype_accepted_by_non_nvfp4_backends():
    cfg = _make_config("nvfp4", draft_dtype=None)
    resolved = _capture_dflash_load_config(cfg).cache_config.cache_dtype

    assert not FlashAttentionBackend.supports_kv_cache_dtype("nvfp4")
    assert not TritonAttentionBackend.supports_kv_cache_dtype("nvfp4")
    assert FlashAttentionBackend.supports_kv_cache_dtype(resolved)
    assert TritonAttentionBackend.supports_kv_cache_dtype(resolved)


def test_dflash_minimal_cache_config_without_cache_dtype():
    cfg = _VllmConfig(
        attention_config=_AttentionConfig(),
        kernel_config=_KernelConfig(),
        cache_config=SimpleNamespace(),
        speculative_config=_SpeculativeConfig(kv_cache_dtype=None),
    )

    assert cfg.speculative_config.resolve_kv_cache_dtype(None) is None
    loaded = _capture_dflash_load_config(cfg)
    assert loaded.cache_config is cfg.cache_config


@pytest.mark.parametrize(
    ("method", "draft_kv_cache_dtype", "expected_block_size"),
    [
        # Qwen4-35B-A3B NVFP4 (576 B/tok) + DFlash2 BF16 (2048 B/tok for hd=256,
        # or 1024 B/tok for hd=128): using hd=128 here to match upstream #72096.
        ("dflash", None, 2112),
        ("dflash", "auto", 2112),
        ("dflash", "bfloat16", 2112),
        ("dflash", "fp8", 3776),
        ("eagle3", "bfloat16", 2112),
        ("eagle3", None, 3776),
    ],
)
def test_hybrid_block_size_honors_draft_kv_cache_dtype(
    monkeypatch,
    method: str,
    draft_kv_cache_dtype: str | None,
    expected_block_size: int,
):
    from vllm.model_executor.models import ModelRegistry
    from vllm.utils.torch_utils import get_dtype_size, nvfp4_kv_cache_full_dim

    class _MockQwen4HybridModel:
        @classmethod
        def get_mamba_state_shape_from_config(cls, vllm_config):
            return ((8192, 3), (32, 128, 128))

        @classmethod
        def get_mamba_state_dtype_from_config(cls, vllm_config):
            return (torch.bfloat16, torch.float32)

    class _MockNVFP4Backend:
        @classmethod
        def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
            if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_nvfp4:
                return spec
            return replace(
                spec,
                num_head_slots=2 * spec.num_kv_heads,
                state_content_bytes=(
                    nvfp4_kv_cache_full_dim(spec.head_size) * get_dtype_size(spec.dtype)
                ),
            )

        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec=None):
            return [MultipleOf(64)]

        @staticmethod
        def get_name():
            return "MOCK_NVFP4"

    monkeypatch.setattr(
        ModelRegistry,
        "resolve_model_cls",
        staticmethod(lambda arch, model_config=None: (_MockQwen4HybridModel, arch)),
    )
    monkeypatch.setattr(
        Platform,
        "_find_non_ssm_backends",
        classmethod(lambda cls, vllm_config: [_MockNVFP4Backend]),
    )

    cache_config = CacheConfig(
        cache_dtype="nvfp4",
        block_size=64,
        enable_prefix_caching=True,
        mamba_cache_mode="align",
    )
    model_config = SimpleNamespace(
        is_hybrid=True,
        use_mla=False,
        dtype=torch.bfloat16,
        architecture="MockQwen4Hybrid",
        get_num_kv_heads=lambda pc: 2,
        get_head_size=lambda: 256,
    )
    draft_model_config = SimpleNamespace(
        use_mla=False,
        dtype=torch.bfloat16,
        get_num_kv_heads=lambda pc: 2,
        get_head_size=lambda: 128,
    )
    vllm_config = SimpleNamespace(
        cache_config=cache_config,
        model_config=model_config,
        parallel_config=ParallelConfig(),
        compilation_config=CompilationConfig(),
        speculative_config=SimpleNamespace(
            method=method,
            kv_cache_dtype=draft_kv_cache_dtype,
            draft_model_config=draft_model_config,
            draft_parallel_config=None,
            attention_backend=None,
        ),
    )

    Platform._align_hybrid_block_size(vllm_config, _MockNVFP4Backend)  # type: ignore[arg-type]
    assert cache_config.block_size == expected_block_size
    assert cache_config.mamba_block_size == expected_block_size
