# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for auto-enabling vocab-parallel local argmax reduction on TP > 1."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PATCH_PATH = (
    REPO_ROOT / "vllm_metax/patch/enhancement/performance/mtp_local_argmax.py"
)


class _DummyLogger:
    def info(self, *_args, **_kwargs) -> None:
        pass


class _DummySpeculator:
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
        self.validated = False

    def _validate_local_argmax_reduction(self) -> None:
        self.validated = True
        if not self.use_local_argmax_reduction:
            return
        if self.speculative_config.draft_sample_method == "probabilistic":
            raise ValueError("incompatible with probabilistic")
        if not hasattr(self.model, "get_top_tokens"):
            raise ValueError("missing get_top_tokens")


def _load_patch_module(monkeypatch: pytest.MonkeyPatch):
    # Stub minimal vllm modules so the unit test runs CPU-only without vLLM installed.
    vllm_mod = types.ModuleType("vllm")
    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda _name: _DummyLogger()  # type: ignore[attr-defined]
    spec_mod = types.ModuleType("vllm.v1.worker.gpu.spec_decode.speculator")
    spec_mod.DraftModelSpeculator = _DummySpeculator  # type: ignore[attr-defined]

    for name, mod in (
        ("vllm", vllm_mod),
        ("vllm.logger", logger_mod),
        ("vllm.v1", types.ModuleType("vllm.v1")),
        ("vllm.v1.worker", types.ModuleType("vllm.v1.worker")),
        ("vllm.v1.worker.gpu", types.ModuleType("vllm.v1.worker.gpu")),
        (
            "vllm.v1.worker.gpu.spec_decode",
            types.ModuleType("vllm.v1.worker.gpu.spec_decode"),
        ),
        ("vllm.v1.worker.gpu.spec_decode.speculator", spec_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    orig_method = _DummySpeculator._validate_local_argmax_reduction
    spec = importlib.util.spec_from_file_location(
        "_test_mtp_local_argmax_mod", PATCH_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, orig_method


def test_auto_enables_for_tp_gt_1_greedy_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mod, orig = _load_patch_module(monkeypatch)
    try:
        s = _DummySpeculator(tp_size=8)
        s._validate_local_argmax_reduction()
        assert s.use_local_argmax_reduction is True
        assert s.validated is True
    finally:
        _DummySpeculator._validate_local_argmax_reduction = orig  # type: ignore[method-assign]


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
def test_stays_disabled_when_ineligible(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, object]
) -> None:
    _mod, orig = _load_patch_module(monkeypatch)
    try:
        s = _DummySpeculator(**kwargs)  # type: ignore[arg-type]
        s._validate_local_argmax_reduction()
        assert s.use_local_argmax_reduction is False
        assert s.validated is True
    finally:
        _DummySpeculator._validate_local_argmax_reduction = orig  # type: ignore[method-assign]


@pytest.mark.parametrize(
    "env_var", ["KERNVANE_MTP_LOCAL_ARGMAX", "KERNVANE_C550_FAST_DECODE_OPS"]
)
def test_env_disable_switches(
    monkeypatch: pytest.MonkeyPatch, env_var: str
) -> None:
    _mod, orig = _load_patch_module(monkeypatch)
    try:
        monkeypatch.setenv(env_var, "0")
        s = _DummySpeculator(tp_size=8)
        s._validate_local_argmax_reduction()
        assert s.use_local_argmax_reduction is False
    finally:
        _DummySpeculator._validate_local_argmax_reduction = orig  # type: ignore[method-assign]


def test_explicit_enable_preserves_upstream_validation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mod, orig = _load_patch_module(monkeypatch)
    try:
        s = _DummySpeculator(
            tp_size=8, use_local_argmax_reduction=True, has_get_top_tokens=False
        )
        with pytest.raises(ValueError, match="missing get_top_tokens"):
            s._validate_local_argmax_reduction()
    finally:
        _DummySpeculator._validate_local_argmax_reduction = orig  # type: ignore[method-assign]
