# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for default-ON C550 Prefill op flags and 32K masked MHA cap."""

from __future__ import annotations

import importlib.util
import py_compile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_prefill_ops():
    mod_path = REPO_ROOT / "vllm_metax/ops/c550_prefill_ops.py"
    spec = importlib.util.spec_from_file_location("c550_prefill_ops", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PREFILL_ENV_VARS = (
    "KERNVANE_C550_FAST_PREFILL_OPS",
    "KERNVANE_SAGE21_FAST_KDA_KKT",
    "KERNVANE_SAGE21_FAST_SOLVE_TRIL",
    "KERNVANE_SAGE21_FAST_MHC",
    "KERNVANE_SAGE21_FAST_MOE_SUM",
    "KERNVANE_PREFILL_MASKED_INT8_BITMAP",
    "KERNVANE_PREFILL_MASKED_INT8_MAX_CTX",
)


@pytest.fixture(autouse=True)
def _clean_prefill_env(monkeypatch):
    for name in PREFILL_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_all_five_prefill_ops_default_on():
    ops = _load_prefill_ops()
    assert ops.is_c550_fast_prefill_ops_enabled() is True
    assert ops.is_fast_kda_kkt_enabled() is True
    assert ops.is_fast_solve_tril_enabled() is True
    assert ops.is_fast_mhc_prefill_enabled() is True
    assert ops.is_fast_moe_sum_enabled() is True
    assert ops.is_prefill_masked_int8_bitmap_enabled() is True
    assert ops.get_prefill_masked_int8_max_ctx() == 32768


@pytest.mark.parametrize(
    ("env_name", "fn_name"),
    [
        ("KERNVANE_SAGE21_FAST_KDA_KKT", "is_fast_kda_kkt_enabled"),
        ("KERNVANE_SAGE21_FAST_SOLVE_TRIL", "is_fast_solve_tril_enabled"),
        ("KERNVANE_SAGE21_FAST_MHC", "is_fast_mhc_prefill_enabled"),
        ("KERNVANE_SAGE21_FAST_MOE_SUM", "is_fast_moe_sum_enabled"),
        (
            "KERNVANE_PREFILL_MASKED_INT8_BITMAP",
            "is_prefill_masked_int8_bitmap_enabled",
        ),
    ],
)
@pytest.mark.parametrize("falsy", ["0", "false", "FALSE", "no", "off", " 0 "])
def test_individual_prefill_switch_disable(monkeypatch, env_name, fn_name, falsy):
    ops = _load_prefill_ops()
    monkeypatch.setenv(env_name, falsy)
    assert getattr(ops, fn_name)() is False

    # Other switches remain enabled.
    all_fns = {
        "is_fast_kda_kkt_enabled",
        "is_fast_solve_tril_enabled",
        "is_fast_mhc_prefill_enabled",
        "is_fast_moe_sum_enabled",
        "is_prefill_masked_int8_bitmap_enabled",
    }
    for other in all_fns - {fn_name}:
        assert getattr(ops, other)() is True


@pytest.mark.parametrize("falsy", ["0", "false", "no", "off"])
def test_global_prefill_kill_switch_disables_all(monkeypatch, falsy):
    ops = _load_prefill_ops()
    monkeypatch.setenv("KERNVANE_C550_FAST_PREFILL_OPS", falsy)
    monkeypatch.setenv("KERNVANE_SAGE21_FAST_KDA_KKT", "1")
    monkeypatch.setenv("KERNVANE_SAGE21_FAST_SOLVE_TRIL", "1")
    monkeypatch.setenv("KERNVANE_SAGE21_FAST_MHC", "1")
    monkeypatch.setenv("KERNVANE_SAGE21_FAST_MOE_SUM", "1")
    monkeypatch.setenv("KERNVANE_PREFILL_MASKED_INT8_BITMAP", "1")

    assert ops.is_c550_fast_prefill_ops_enabled() is False
    assert ops.is_fast_kda_kkt_enabled() is False
    assert ops.is_fast_solve_tril_enabled() is False
    assert ops.is_fast_mhc_prefill_enabled() is False
    assert ops.is_fast_moe_sum_enabled() is False
    assert ops.is_prefill_masked_int8_bitmap_enabled() is False


def test_empty_env_falls_back_to_default(monkeypatch):
    ops = _load_prefill_ops()
    monkeypatch.setenv("KERNVANE_C550_FAST_PREFILL_OPS", "")
    monkeypatch.setenv("KERNVANE_SAGE21_FAST_KDA_KKT", "   ")
    monkeypatch.setenv("KERNVANE_PREFILL_MASKED_INT8_MAX_CTX", "  ")
    assert ops.is_c550_fast_prefill_ops_enabled() is True
    assert ops.is_fast_kda_kkt_enabled() is True
    assert ops.get_prefill_masked_int8_max_ctx() == 32768


def test_masked_int8_max_ctx_parsing(monkeypatch):
    ops = _load_prefill_ops()
    assert ops.get_prefill_masked_int8_max_ctx() == 32768

    monkeypatch.setenv("KERNVANE_PREFILL_MASKED_INT8_MAX_CTX", "16384")
    assert ops.get_prefill_masked_int8_max_ctx() == 16384

    monkeypatch.setenv("KERNVANE_PREFILL_MASKED_INT8_MAX_CTX", "524288")
    assert ops.get_prefill_masked_int8_max_ctx() == 524288

    monkeypatch.setenv("KERNVANE_PREFILL_MASKED_INT8_MAX_CTX", "-100")
    assert ops.get_prefill_masked_int8_max_ctx() == 0

    monkeypatch.setenv("KERNVANE_PREFILL_MASKED_INT8_MAX_CTX", "not_an_int")
    assert ops.get_prefill_masked_int8_max_ctx() == 32768


def test_call_sites_wired_and_compile():
    files = {
        "vllm_metax/ops/c550_prefill_ops.py": [
            "DEFAULT_PREFILL_MASKED_INT8_MAX_CTX = 32768",
        ],
        "vllm_metax/models/glm5next/metax/ops/third_party/kda/kernels.py": [
            "is_fast_kda_kkt_enabled()",
            "is_fast_solve_tril_enabled()",
        ],
        "vllm_metax/model_executor/kernels/mhc/tilelang.py": [
            "is_fast_mhc_prefill_enabled()",
        ],
        "vllm_metax/model_executor/layers/fused_moe/experts/triton_moe.py": [
            "is_fast_moe_sum_enabled()",
        ],
        "vllm_metax/patch/enhancement/performance/mla_int8_masked_prefill.py": [
            "is_prefill_masked_int8_bitmap_enabled()",
        ],
        "vllm_metax/model_executor/layers/attention/mla_attention.py": [
            "is_prefill_masked_int8_bitmap_enabled()",
            "KERNVANE_PREFILL_MASKED_INT8_BITMAP",
        ],
        "vllm_metax/model_executor/layers/attention/_kernvane_prefill_int8_masked_serving.py": [
            "get_prefill_masked_int8_max_ctx()",
            "long_ctx_fallback",
            "ctx <= 32768",
        ],
    }
    for rel, needles in files.items():
        path = REPO_ROOT / rel
        assert path.is_file(), f"Missing {path}"
        py_compile.compile(str(path), doraise=True)
        src = path.read_text()
        for needle in needles:
            assert needle in src, f"Expected {needle!r} in {rel}"
