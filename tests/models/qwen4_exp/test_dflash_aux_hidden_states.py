# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for Qwen4Exp DFlash/DSpark auxiliary hidden-state support (vllm#72364 port)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import PreTrainedConfig

from vllm.config.speculative import SpeculativeConfig
from vllm.model_executor.models.config import (
    Qwen3_5ForConditionalGenerationConfig,
    Qwen4ExpForConditionalGenerationConfig,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    SupportsEagle3,
    supports_eagle3,
)
from vllm.models.common.ops import sequence_parallel as sp_ops
from vllm_metax.models.qwen4_exp.common.hyperconnection import (
    resolve_aux_hidden_state_source,
)
from vllm_metax.models.qwen4_exp.metax import model as metax_qwen4_model
from vllm_metax.models.qwen4_exp.metax.model import (
    Qwen4ExpForCausalLM,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpModel,
)


@pytest.mark.parametrize("method", [None, "mtp", "ngram", "ngram_gpu"])
def test_resolve_aux_hidden_state_source_defaults_for_non_aux_methods(
    method: str | None,
) -> None:
    spec_config = None if method is None else SimpleNamespace(method=method)
    assert resolve_aux_hidden_state_source(spec_config) == "hc_mean"


@pytest.mark.parametrize("method", ["dflash", "dspark", "extract_hidden_states"])
@pytest.mark.parametrize("source", ["hc_mean", "hc_mix"])
def test_resolve_aux_hidden_state_source_accepts_valid_sources(
    method: str, source: str
) -> None:
    spec_config = SimpleNamespace(
        method=method,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(aux_hidden_state=source)
        ),
    )
    assert resolve_aux_hidden_state_source(spec_config) == source


@pytest.mark.parametrize("method", ["dflash", "dspark", "extract_hidden_states"])
@pytest.mark.parametrize("source", [None, "", "invalid"])
def test_resolve_aux_hidden_state_source_rejects_missing_or_invalid(
    method: str, source: str | None
) -> None:
    spec_config = SimpleNamespace(
        method=method,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(aux_hidden_state=source)
        ),
    )
    with pytest.raises(ValueError, match="aux_hidden_state"):
        resolve_aux_hidden_state_source(spec_config)


@pytest.mark.parametrize("aux_hidden_state", ["hc_mean", "hc_mix"])
def test_aux_hidden_state_dict_override_forwarded_to_draft(
    aux_hidden_state: str,
) -> None:
    composed = SpeculativeConfig.compose_draft_hf_overrides(
        {"aux_hidden_state": aux_hidden_state}
    )
    hf_config = composed(
        PreTrainedConfig(
            architectures=["DFlash2DraftModel"],
            model_type="dflash2",
            num_hidden_layers=5,
        )
    )
    assert getattr(hf_config, "aux_hidden_state", None) == aux_hidden_state


@pytest.mark.parametrize(
    ("is_cuda_alike", "is_out_of_tree", "method", "allowed"),
    [
        (False, True, "dflash", True),
        (True, False, "dflash", True),
        (True, True, "dspark", True),
        (False, True, "extract_hidden_states", True),
        (False, False, "dflash", False),
        (False, False, "dspark", False),
        (False, False, "extract_hidden_states", False),
        (False, False, "mtp", True),
        (False, False, "ngram", True),
        (False, False, "ngram_gpu", True),
        (True, True, "eagle3", False),
    ],
)
def test_qwen4_exp_config_speculative_method_gate(
    is_cuda_alike: bool,
    is_out_of_tree: bool,
    method: str,
    allowed: bool,
) -> None:
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                hc_count=4,
                ple_layer_ids=[],
                indexer_n_heads=None,
            ),
            multimodal_config=None,
        ),
        parallel_config=SimpleNamespace(
            use_sequence_parallel_moe=False,
            pipeline_parallel_size=1,
            enable_dbo=False,
            ubatch_size=1,
        ),
        speculative_config=SimpleNamespace(method=method),
    )
    with (
        patch.object(
            Qwen3_5ForConditionalGenerationConfig,
            "verify_and_update_config",
            return_value=None,
        ),
        patch(
            "vllm.platforms.current_platform.is_cuda_alike",
            return_value=is_cuda_alike,
        ),
        patch(
            "vllm.platforms.current_platform.is_out_of_tree",
            return_value=is_out_of_tree,
        ),
    ):
        if allowed:
            Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(vllm_config)
        else:
            with pytest.raises(
                NotImplementedError,
                match="supports only the following speculative decoding methods",
            ):
                Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(
                    vllm_config
                )


def test_sp_all_gather_packed_single_and_multi_width() -> None:
    t0 = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    t1 = torch.arange(24, dtype=torch.float32).reshape(3, 8) + 100.0
    t2 = torch.arange(6, dtype=torch.float32).reshape(3, 2) + 200.0

    def fake_all_gather(local: torch.Tensor) -> torch.Tensor:
        # Simulate a 2-rank gather with 1 trailing padding row (total 6 -> slice to 5).
        remote = local + 1000.0
        return torch.cat([local, remote], dim=0)

    with patch.object(sp_ops, "sp_all_gather", side_effect=fake_all_gather):
        single = sp_ops.sp_all_gather_packed([t0], num_tokens=5)
        assert len(single) == 1
        torch.testing.assert_close(single[0], fake_all_gather(t0)[:5])

        packed = sp_ops.sp_all_gather_packed([t0, t1, t2], num_tokens=5)
        assert len(packed) == 3
        for got, src in zip(packed, (t0, t1, t2), strict=True):
            torch.testing.assert_close(got, fake_all_gather(src)[:5])


def test_qwen4_exp_supports_eagle3_interface_wiring() -> None:
    assert issubclass(Qwen4ExpModel, EagleModelMixin)
    assert Qwen4ExpModel.supports_aux_hidden_states_over_pp is False
    assert SupportsEagle3 in Qwen4ExpForCausalLM.__mro__
    assert SupportsEagle3 in Qwen4ExpForConditionalGeneration.__mro__
    assert supports_eagle3(Qwen4ExpForCausalLM)
    assert supports_eagle3(Qwen4ExpForConditionalGeneration)

    inner = object.__new__(Qwen4ExpModel)
    torch.nn.Module.__init__(inner)
    inner.start_layer = 0

    causal = object.__new__(Qwen4ExpForCausalLM)
    torch.nn.Module.__init__(causal)
    assert isinstance(causal, SupportsEagle3)
    causal.model = inner
    causal.set_aux_hidden_state_layers((3, 0, 3))
    assert inner.aux_hidden_state_layers == (0, 3)

    vlm = object.__new__(Qwen4ExpForConditionalGeneration)
    torch.nn.Module.__init__(vlm)
    assert isinstance(vlm, SupportsEagle3)
    vlm.language_model = causal
    vlm.set_aux_hidden_state_layers((39, 28, 0))
    assert inner.aux_hidden_state_layers == (0, 28, 39)


def _make_stub_qwen4_model(
    *,
    aux_source: str,
    aux_layers: tuple[int, ...],
    use_sp: bool = False,
    with_mtp_buffer: bool = False,
    injection_is_none: bool = False,
) -> tuple[Qwen4ExpModel, dict[str, list]]:
    hc_count = 2
    hidden_size = 4
    num_layers = 2
    records: dict[str, list] = {
        "layer_capture_flags": [],
        "combine_calls": [],
        "final_mixer_calls": [],
    }

    class _StubHC:
        def __init__(self, layer_idx: int) -> None:
            self.layer_idx = layer_idx

        def combine(
            self,
            hidden_states: torch.Tensor,
            block_output: torch.Tensor,
            injection: torch.Tensor | None,
        ) -> torch.Tensor:
            records["combine_calls"].append((self.layer_idx, injection is None))
            return hidden_states + block_output.repeat(1, hc_count)

    class _StubLayer(torch.nn.Module):
        def __init__(self, layer_idx: int) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.ple = None
            self.mlp_hyper_connection = _StubHC(layer_idx)

        def forward(
            self,
            hidden_states: torch.Tensor,
            prev_block_output: torch.Tensor | None,
            prev_injection: torch.Tensor | None,
            positions: torch.Tensor,
            *,
            input_ids: torch.Tensor | None,
            query_start_loc: torch.Tensor | None,
            ngram_context: torch.Tensor | None,
            prune_indices: torch.Tensor | None = None,
            return_aux_hidden_state: bool = False,
        ):
            records["layer_capture_flags"].append(
                (self.layer_idx, return_aux_hidden_state)
            )
            if prev_block_output is not None:
                hidden_states = hidden_states + prev_block_output.repeat(1, hc_count)
            block_input = hidden_states.unflatten(-1, (hc_count, hidden_size)).mean(
                dim=1
            ) + float(self.layer_idx + 1)
            mlp_out = torch.full(
                (hidden_states.shape[0], hidden_size),
                float(self.layer_idx + 1) * 10.0,
                dtype=hidden_states.dtype,
            )
            injection = (
                None
                if injection_is_none
                else torch.ones(
                    (hidden_states.shape[0], hc_count), dtype=hidden_states.dtype
                )
            )
            if return_aux_hidden_state:
                return hidden_states, mlp_out, injection, block_input
            return hidden_states, mlp_out, injection

    class _StubFinalMixer:
        def combine_and_mix(
            self,
            hidden_states: torch.Tensor,
            block_output: torch.Tensor,
            injection: torch.Tensor | None,
        ):
            records["final_mixer_calls"].append(("combine_and_mix", injection is None))
            combined = hidden_states + block_output.repeat(1, hc_count)
            sample = combined.unflatten(-1, (hc_count, hidden_size)).mean(dim=1)
            return combined, sample, None

        def mix(self, hidden_states: torch.Tensor):
            records["final_mixer_calls"].append(("mix", None))
            sample = hidden_states.unflatten(-1, (hc_count, hidden_size)).mean(dim=1)
            return hidden_states, sample, None

    model = object.__new__(Qwen4ExpModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        hc_count=hc_count,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
    )
    model.use_hc_sequence_parallel = use_sp
    model.use_sequence_parallel = False
    model.start_layer = 0
    model.end_layer = num_layers
    model.layers = torch.nn.ModuleList([_StubLayer(i) for i in range(num_layers)])
    model.hyper_connection_mixer = _StubFinalMixer()
    model._aux_hidden_state_source = aux_source
    model._set_aux_hidden_state_layers(aux_layers)
    model._mtp_hidden_buffer = (
        torch.zeros((8, hc_count * hidden_size), dtype=torch.float32)
        if with_mtp_buffer
        else None
    )
    return model, records


@pytest.mark.parametrize("use_sp", [False, True])
def test_qwen4_exp_model_forward_hc_mix_captures_block_inputs_and_final(
    use_sp: bool,
) -> None:
    model, records = _make_stub_qwen4_model(
        aux_source="hc_mix",
        aux_layers=(0, 1, 2),
        use_sp=use_sp,
    )
    inputs_embeds = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    positions = torch.arange(3)
    pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)

    def fake_shard(x: torch.Tensor) -> torch.Tensor:
        return x[:2]

    def fake_all_gather(local: torch.Tensor) -> torch.Tensor:
        # Replicate rank 0 + rank 1 (pad last row to 4, then slice to full_num_tokens=3).
        return torch.cat([local, local], dim=0)

    with (
        patch.object(metax_qwen4_model, "get_pp_group", return_value=pp_group),
        patch.object(metax_qwen4_model, "sp_shard", side_effect=fake_shard),
        patch.object(sp_ops, "sp_all_gather", side_effect=fake_all_gather),
    ):
        result = model.forward(
            input_ids=None,
            positions=positions,
            inputs_embeds=inputs_embeds,
        )

    assert isinstance(result, tuple)
    sample_hidden, aux_states = result
    assert records["layer_capture_flags"] == [(0, True), (1, True)]
    assert records["combine_calls"] == []
    assert records["final_mixer_calls"] == [("combine_and_mix", False)]
    assert len(aux_states) == 3
    assert sample_hidden.shape == (3, 4)
    assert sample_hidden.is_contiguous()
    for aux in aux_states:
        assert aux.shape == (3, 4)
    # Layer 2 == num_hidden_layers taps sample_hidden_states from the final mixer.
    torch.testing.assert_close(aux_states[2], sample_hidden)
    if not use_sp:
        # Layer 0 taps block_input = mean(repeat(inputs_embeds)) + 1.
        torch.testing.assert_close(aux_states[0], inputs_embeds + 1.0)
        # Layer 1 combines layer 0 mlp_out (+10), then taps block_input = +10 + 2.
        torch.testing.assert_close(aux_states[1], inputs_embeds + 12.0)


@pytest.mark.parametrize("injection_is_none", [False, True])
def test_qwen4_exp_model_forward_hc_mean_materializes_and_uses_mix_fallback(
    injection_is_none: bool,
) -> None:
    model, records = _make_stub_qwen4_model(
        aux_source="hc_mean",
        aux_layers=(0, 1, 2),
        injection_is_none=injection_is_none,
    )
    inputs_embeds = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    positions = torch.arange(3)
    pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)

    with patch.object(metax_qwen4_model, "get_pp_group", return_value=pp_group):
        result = model.forward(
            input_ids=None,
            positions=positions,
            inputs_embeds=inputs_embeds,
        )

    assert isinstance(result, tuple)
    sample_hidden, aux_states = result
    assert records["layer_capture_flags"] == [(0, False), (1, False)]
    # Both layers materialize pending combine before tapping, including when injection=None.
    assert records["combine_calls"] == [
        (0, injection_is_none),
        (1, injection_is_none),
    ]
    # Last layer already materialized block_output=None, so final mixer falls back to mix().
    assert records["final_mixer_calls"] == [("mix", None)]
    assert len(aux_states) == 3
    torch.testing.assert_close(aux_states[0], inputs_embeds)
    torch.testing.assert_close(aux_states[1], inputs_embeds + 10.0)
    torch.testing.assert_close(aux_states[2], inputs_embeds + 30.0)
    torch.testing.assert_close(sample_hidden, inputs_embeds + 30.0)


@pytest.mark.parametrize("injection_is_none", [False, True])
def test_qwen4_exp_model_forward_without_aux_preserves_mtp_path(
    injection_is_none: bool,
) -> None:
    model, records = _make_stub_qwen4_model(
        aux_source="hc_mean",
        aux_layers=(),
        with_mtp_buffer=True,
        injection_is_none=injection_is_none,
    )
    inputs_embeds = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    positions = torch.arange(3)
    pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)

    with patch.object(metax_qwen4_model, "get_pp_group", return_value=pp_group):
        result = model.forward(
            input_ids=None,
            positions=positions,
            inputs_embeds=inputs_embeds,
        )

    assert isinstance(result, torch.Tensor)
    assert records["combine_calls"] == []
    assert records["final_mixer_calls"] == [("combine_and_mix", injection_is_none)]
    torch.testing.assert_close(result, inputs_embeds + 30.0)
    assert model._mtp_hidden_buffer is not None
    expected_multi = (inputs_embeds + 30.0).repeat(1, 2)
    torch.testing.assert_close(model._mtp_hidden_buffer[:3], expected_multi)
