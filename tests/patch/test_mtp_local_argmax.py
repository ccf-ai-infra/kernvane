# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for auto-enabling vocab-parallel local argmax reduction on TP > 1."""

from __future__ import annotations

import types

import pytest

from vllm import platforms
from vllm.platforms.interface import UnspecifiedPlatform
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm_metax.platform import MacaPlatformBase


@pytest.fixture(autouse=True)
def _maca_defaults(monkeypatch):
    monkeypatch.setattr(platforms, "_current_platform", MacaPlatformBase())
    monkeypatch.delenv("KERNVANE_C550_FAST_DECODE_OPS", raising=False)
    monkeypatch.delenv("KERNVANE_MTP_LOCAL_ARGMAX", raising=False)


class _DummySpeculator:
    """Supply only model metadata to the in-tree MACA policy, without device allocation."""

    _should_auto_enable_local_argmax_maca = (
        DraftModelSpeculator._should_auto_enable_local_argmax_maca
    )
    _validate_local_argmax_reduction = (
        DraftModelSpeculator._validate_local_argmax_reduction
    )

    def __init__(
        self,
        *,
        tp_size: int = 8,
        use_local_argmax_reduction: bool = False,
        draft_sample_method: str = "greedy",
        draft_logits: object = None,
        use_acceptance_estimator: bool = False,
        enable_adaptive_verification: bool = False,
        use_heterogeneous_vocab: bool = False,
        speculative_token_tree: str | None = None,
        draft_watermarker: object = None,
        lora_config: object = None,
        has_get_top_tokens: bool = True,
        logits_scale: float = 1.0,
    ) -> None:
        self.use_local_argmax_reduction = use_local_argmax_reduction
        self.draft_logits = draft_logits
        self.use_acceptance_estimator = use_acceptance_estimator
        self.draft_watermarker = draft_watermarker
        self.vllm_config = types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(tensor_parallel_size=tp_size),
            lora_config=lora_config,
        )
        self.speculative_config = types.SimpleNamespace(
            draft_sample_method=draft_sample_method,
            enable_adaptive_verification=enable_adaptive_verification,
            use_heterogeneous_vocab=use_heterogeneous_vocab,
            speculative_token_tree=speculative_token_tree,
        )
        lp = types.SimpleNamespace(scale=logits_scale)
        inner = types.SimpleNamespace(logits_processor=lp)
        model_attrs: dict[str, object] = {"model": inner}
        if has_get_top_tokens:
            model_attrs["get_top_tokens"] = lambda hs, spec_step_idx=0: hs
        self.model = types.SimpleNamespace(**model_attrs)


def test_auto_enables_for_tp_gt_1_greedy_draft() -> None:
    s = _DummySpeculator(tp_size=8)
    s._validate_local_argmax_reduction()
    assert s.use_local_argmax_reduction is True


def test_non_maca_does_not_auto_enable(monkeypatch) -> None:
    monkeypatch.setattr(platforms, "_current_platform", UnspecifiedPlatform())
    s = _DummySpeculator(tp_size=8)
    s._validate_local_argmax_reduction()
    assert s.use_local_argmax_reduction is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tp_size": 1},
        {"draft_sample_method": "probabilistic"},
        {"draft_logits": object()},
        {"use_acceptance_estimator": True},
        {"enable_adaptive_verification": True},
        {"use_heterogeneous_vocab": True},
        {"speculative_token_tree": "[(0,), (0, 0)]"},
        {"draft_watermarker": object()},
        {"lora_config": object()},
        {"has_get_top_tokens": False},
        {"logits_scale": -1.0},
    ],
)
def test_stays_disabled_when_ineligible(kwargs: dict[str, object]) -> None:
    s = _DummySpeculator(**kwargs)  # type: ignore[arg-type]
    s._validate_local_argmax_reduction()
    assert s.use_local_argmax_reduction is False


@pytest.mark.parametrize(
    "env_var", ["KERNVANE_MTP_LOCAL_ARGMAX", "KERNVANE_C550_FAST_DECODE_OPS"]
)
def test_env_disable_switches(monkeypatch: pytest.MonkeyPatch, env_var: str) -> None:
    monkeypatch.setenv(env_var, "0")
    s = _DummySpeculator(tp_size=8)
    s._validate_local_argmax_reduction()
    assert s.use_local_argmax_reduction is False


def test_explicit_enable_preserves_upstream_validation_error() -> None:
    s = _DummySpeculator(
        tp_size=8, use_local_argmax_reduction=True, has_get_top_tokens=False
    )
    with pytest.raises(ValueError, match="does not implement get_top_tokens"):
        s._validate_local_argmax_reduction()
