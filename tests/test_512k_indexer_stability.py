# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for 512K long-context INT8 MQA indexer stability fixes."""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEEP_GEMM_PATH = REPO_ROOT / "vllm_metax/utils/deep_gemm.py"
SPARSE_INDEXER_PATH = REPO_ROOT / "vllm_metax/models/glm5next/metax/sparse_indexer.py"


def test_int8_mqa_logits_defaults_to_maca_c_on_non_fp8() -> None:
    src = DEEP_GEMM_PATH.read_text(encoding="utf-8")
    assert 'backend="triton" if _platform_supports_fp8() else "maca_c"' in src
    assert "_patch_deep_gemm_mqa_layout_inference_mode()" in src


def test_sparse_indexer_has_bounded_q_chunking() -> None:
    src = SPARSE_INDEXER_PATH.read_text(encoding="utf-8")
    assert "max_logits_elems = 256 * 1024 * 1024" in src
    assert "for q_off in range(0, num_rows, q_step):" in src
    # Verify syntax is valid Python
    ast.parse(src)


def test_observe_cached_inference_mode_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    # Build a synthetic deep_gemm.kernels.mqa.layout module mirroring the upstream
    # _observe_cached that reads tensor._version and fails on inference tensors.
    layout_mod = types.ModuleType("deep_gemm.kernels.mqa.layout")
    calls = {"orig": 0, "observer": 0}

    def _orig_observe_cached(
        cache, tensors, observer, *, key_extra=(), capture_value=None
    ):
        calls["orig"] += 1
        _ = tuple(t._version for t in tensors)
        return observer()

    layout_mod._observe_cached = _orig_observe_cached  # type: ignore[attr-defined]
    for name, mod in (
        ("deep_gemm", types.ModuleType("deep_gemm")),
        ("deep_gemm.kernels", types.ModuleType("deep_gemm.kernels")),
        ("deep_gemm.kernels.mqa", types.ModuleType("deep_gemm.kernels.mqa")),
        ("deep_gemm.kernels.mqa.layout", layout_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    # Load only the helper function from deep_gemm.py without requiring full vllm.
    src = DEEP_GEMM_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "_patch_deep_gemm_mqa_layout_inference_mode"
    )
    ns: dict[str, object] = {"torch": torch}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(DEEP_GEMM_PATH), "exec"), ns)
    patch_fn = ns["_patch_deep_gemm_mqa_layout_inference_mode"]
    assert callable(patch_fn)
    patch_fn()

    patched = layout_mod._observe_cached  # type: ignore[attr-defined]
    assert getattr(patched, "_kernvane_inference_patched", False) is True

    def _obs() -> tuple[bool, int]:
        calls["observer"] += 1
        return (True, 1024)

    # 1. Inside inference_mode(), calling patched must NOT hit _orig (no ._version error).
    with torch.inference_mode():
        t_inf = torch.zeros(4, dtype=torch.int32)
        assert torch.is_inference(t_inf)
        res = patched({}, (t_inf,), _obs, key_extra=(4, 131072), capture_value=(False, 0))
        assert res == (True, 1024)
        assert calls["orig"] == 0
        assert calls["observer"] == 1

    # 2. Regular tensors delegate to original cached implementation.
    t_reg = torch.zeros(4, dtype=torch.int32)
    res2 = patched({}, (t_reg,), _obs, key_extra=(4, 131072), capture_value=(False, 0))
    assert res2 == (True, 1024)
    assert calls["orig"] == 1
    assert calls["observer"] == 2
