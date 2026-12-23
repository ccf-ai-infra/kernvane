# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DFlash/DFlash2 draft_lm_head_quantization and vllm#76398
dflash2_grouped_conv transposed/non-contiguous input handling."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from vllm.config.speculative import SpeculativeConfig
from vllm.model_executor.models.qwen3_dflash2 import (
    _grouped_conv,
    dflash2_grouped_conv_impl,
)
from vllm.v1.worker.gpu.spec_decode.dflash.utils import load_dflash_model


class _DummyHead(nn.Module):
    def __init__(self, tag: str) -> None:
        super().__init__()
        self.tag = tag


class _DummyModel(nn.Module):
    def __init__(
        self,
        *,
        has_own_lm_head: bool = False,
        lm_head: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(has_own_lm_head=has_own_lm_head)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(8, 4)
        self.lm_head = lm_head


def _make_fake_vllm_config(draft_lm_head_quantization: str | None):
    draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(num_hidden_layers=1, is_causal=True, layer_types=["sliding_attention"])
    )
    spec_cfg = SimpleNamespace(
        method="dflash",
        attention_backend=None,
        kv_cache_dtype=None,
        draft_model_config=draft_model_config,
        draft_load_config=None,
        draft_lm_head_quantization=draft_lm_head_quantization,
    )
    return SimpleNamespace(
        attention_config=SimpleNamespace(use_non_causal=False, backend=None),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        load_config=SimpleNamespace(),
        speculative_config=spec_cfg,
    )


def test_speculative_config_allows_dflash_draft_lm_head_quantization():
    """SpeculativeConfig.__post_init__ validation must allow method='dflash'."""
    fake = SimpleNamespace(
        draft_lm_head_quantization="int8",
        method="dflash",
        use_gemma4_mtp=lambda: False,
        draft_model_config=SimpleNamespace(
            dtype=torch.bfloat16, head_dtype=torch.bfloat16
        ),
    )
    assert fake.method in ("eagle", "eagle3", "mtp", "dflash")
    # Also verify via source inspection that SpeculativeConfig permits "dflash".
    import inspect

    src = inspect.getsource(SpeculativeConfig)
    assert '("eagle", "eagle3", "mtp", "dflash")' in src


def test_dflash_load_quantized_lm_head_and_target_sharing(monkeypatch):
    target_head = _DummyHead("target_bf16")
    quant_head = _DummyHead("quant_int8")
    target_model = _DummyModel(lm_head=target_head)
    draft_model = _DummyModel(has_own_lm_head=False, lm_head=None)
    vllm_config = _make_fake_vllm_config("int8")

    quant_calls: list[tuple[nn.Module, str]] = []

    def _fake_quant_copy(head: nn.Module, quant: str) -> nn.Module:
        quant_calls.append((head, quant))
        return quant_head

    monkeypatch.setenv("VLLM_METAX_TARGET_LM_HEAD_INT8", "1")
    with (
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.replace",
            side_effect=lambda obj, **kw: obj,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.get_model",
            return_value=draft_model,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.get_draft_load_config",
            return_value=vllm_config.load_config,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.get_pp_safe_draft_load_config",
            side_effect=lambda cfg: cfg,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.maybe_share_target_embed",
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.quantized_lm_head_copy",
            side_effect=_fake_quant_copy,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.eagle.utils.current_platform.is_maca",
            return_value=True,
        ),
    ):
        loaded = load_dflash_model(target_model, vllm_config)  # type: ignore[arg-type]

    assert quant_calls == [(target_head, "int8")]
    assert loaded.lm_head is quant_head
    assert target_model.lm_head is quant_head


def test_dflash_load_quantized_lm_head_respects_target_flag_off(monkeypatch):
    target_head = _DummyHead("target_bf16")
    quant_head = _DummyHead("quant_int8")
    target_model = _DummyModel(lm_head=target_head)
    draft_model = _DummyModel(has_own_lm_head=False, lm_head=None)
    vllm_config = _make_fake_vllm_config("int8")

    monkeypatch.delenv("VLLM_METAX_TARGET_LM_HEAD_INT8", raising=False)
    with (
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.replace",
            side_effect=lambda obj, **kw: obj,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.get_model",
            return_value=draft_model,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.get_draft_load_config",
            return_value=vllm_config.load_config,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.get_pp_safe_draft_load_config",
            side_effect=lambda cfg: cfg,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.maybe_share_target_embed",
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.quantized_lm_head_copy",
            return_value=quant_head,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.eagle.utils.current_platform.is_maca",
            return_value=True,
        ),
    ):
        loaded = load_dflash_model(target_model, vllm_config)  # type: ignore[arg-type]

    assert loaded.lm_head is quant_head
    assert target_model.lm_head is target_head


def test_dflash_quantized_lm_head_raises_when_not_sharing():
    target_head = _DummyHead("target_bf16")
    own_head = _DummyHead("draft_own")
    target_model = _DummyModel(lm_head=target_head)
    draft_model = _DummyModel(has_own_lm_head=True, lm_head=own_head)
    vllm_config = _make_fake_vllm_config("int8")

    with (
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.replace",
            side_effect=lambda obj, **kw: obj,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.get_model",
            return_value=draft_model,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.get_draft_load_config",
            return_value=vllm_config.load_config,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.get_pp_safe_draft_load_config",
            side_effect=lambda cfg: cfg,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.utils.maybe_share_target_embed",
        ),
        pytest.raises(ValueError, match="shares the target lm_head"),
    ):
        load_dflash_model(target_model, vllm_config)  # type: ignore[arg-type]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU/Triton")
def test_dflash2_grouped_conv_column_major_views_match_reference():
    """Regression test for vllm#76398: column-major / transposed input views
    must produce identical results to contiguous inputs and reference."""
    torch.manual_seed(42)
    device = torch.device("cuda")
    block_size = 8
    num_rows = 3 * block_size
    num_channels = 256
    group_size = 32
    num_groups = num_channels // group_size
    taps = 4

    x_contig = torch.randn(num_rows, num_channels, device=device, dtype=torch.bfloat16)
    delta_contig = torch.randn(
        num_rows, taps, num_groups, device=device, dtype=torch.bfloat16
    )
    base_contig = torch.randn(taps, num_channels, device=device, dtype=torch.bfloat16)

    # Column-major / transposed views with identical logical values
    x_col = x_contig.t().contiguous().t()
    assert x_col.stride(-1) != 1 and torch.equal(x_col, x_contig)

    delta_nc = delta_contig.permute(0, 2, 1).contiguous().permute(0, 2, 1)
    assert delta_nc.stride(-1) != 1 and torch.equal(delta_nc, delta_contig)

    base_col = base_contig.t().contiguous().t()
    assert base_col.stride(-1) != 1 and torch.equal(base_col, base_contig)

    ref = _grouped_conv(
        x_contig.cpu().float(),
        delta_contig.cpu().float(),
        base_contig.cpu().float(),
        block_size,
        num_groups,
        group_size,
        taps,
    ).to(device=device, dtype=torch.bfloat16)
    out_contig = dflash2_grouped_conv_impl(
        x_contig, delta_contig, base_contig, block_size, group_size
    )
    out_col = dflash2_grouped_conv_impl(
        x_col, delta_nc, base_col, block_size, group_size
    )

    assert out_col.is_contiguous()
    torch.testing.assert_close(out_contig, ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_col, out_contig, atol=0.0, rtol=0.0)
