# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for MetaX C550 native Prefill ops (mHC MMA + Segmented Masked MHA)."""

from __future__ import annotations

import torch

from vllm_metax.diagnostics.precision_registry import (
    PRECISION_REGISTRY,
    all_registered_env_flags,
)
from vllm_metax.ops import c550_prefill_ops


def test_prefill_feature_flag_defaults(monkeypatch) -> None:
    for key in (
        "KERNVANE_C550_FAST_PREFILL_OPS",
        "KERNVANE_SAGE21_FAST_MHC",
        "KERNVANE_C550_MHC_PREFILL_MMA",
        "KERNVANE_PREFILL_MASKED_INT8_BITMAP",
        "KERNVANE_PREFILL_MASKED_INT8_MAX_CTX",
        "KERNVANE_PREFILL_MASKED_INT8_SEG_K",
        "KERNVANE_PREFILL_MASKED_INT8_MAX_UNIQ",
    ):
        monkeypatch.delenv(key, raising=False)

    assert c550_prefill_ops.is_c550_mhc_prefill_mma_enabled() is True
    assert c550_prefill_ops.is_c550_mla_prefill_nope_fast_enabled() is True
    assert c550_prefill_ops.get_prefill_masked_int8_max_ctx() == 32768
    assert c550_prefill_ops.get_prefill_masked_int8_seg_k() == 49152
    assert c550_prefill_ops.get_prefill_masked_int8_max_uniq() == 196608

    monkeypatch.setenv("KERNVANE_C550_MHC_PREFILL_MMA", "0")
    assert c550_prefill_ops.is_c550_mhc_prefill_mma_enabled() is False

    monkeypatch.delenv("KERNVANE_C550_MHC_PREFILL_MMA", raising=False)
    monkeypatch.setenv("KERNVANE_SAGE21_FAST_MHC", "0")
    assert c550_prefill_ops.is_c550_mhc_prefill_mma_enabled() is False

    monkeypatch.setenv("KERNVANE_SAGE21_FAST_MHC", "1")
    monkeypatch.setenv("KERNVANE_C550_FAST_PREFILL_OPS", "0")
    assert c550_prefill_ops.is_c550_mhc_prefill_mma_enabled() is False


def test_select_mhc_prefill_sk() -> None:
    assert c550_prefill_ops.select_mhc_prefill_sk(256) == 16
    assert c550_prefill_ops.select_mhc_prefill_sk(1024) == 16
    assert c550_prefill_ops.select_mhc_prefill_sk(2048) == 8
    assert c550_prefill_ops.select_mhc_prefill_sk(4096) == 4
    assert c550_prefill_ops.select_mhc_prefill_sk(8192) == 1


def test_pack_mhc_fn_bf16_mma_layout() -> None:
    fn = torch.arange(24 * 16384, dtype=torch.float32).view(24, 16384) * 1e-4
    packed = c550_prefill_ops.pack_mhc_fn_bf16_mma(fn)
    assert packed.shape == (32, 2, 2, 2, 8, 4, 16, 4)
    assert packed.dtype == torch.bfloat16
    assert packed.is_contiguous()
    # Verify mapping: (it, kh, nh, sloc, kt, grp, row, v) -> fn[nh*16+row, (kh*2+sloc)*4096 + it*128 + kt*16 + grp*4 + v]
    fn_bf = fn.to(torch.bfloat16).view(24, 4, 4096)
    for it, kh, nh, sloc, kt, grp, row in [
        (0, 0, 0, 0, 0, 0, 0),
        (17, 1, 1, 1, 5, 3, 7),
        (31, 1, 0, 0, 7, 2, 15),
    ]:
        n_idx = nh * 16 + row
        s_idx = kh * 2 + sloc
        k_idx = it * 128 + kt * 16 + grp * 4
        expected = fn_bf[n_idx, s_idx, k_idx : k_idx + 4]
        actual = packed[it, kh, nh, sloc, kt, grp, row]
        assert torch.equal(actual, expected)
    # Padded rows 24..31 must be zero
    assert torch.all(packed[:, :, 1, :, :, :, 8:, :] == 0)


def test_new_flags_registered_in_precision_registry() -> None:
    assert "mhc.prefill_fused_mma" in PRECISION_REGISTRY
    assert "mla.int8_prefill_nope_fast" in PRECISION_REGISTRY
    assert "comm.prefill_sp" in PRECISION_REGISTRY
    assert "comm.prefill_sp_int8_ag" in PRECISION_REGISTRY
    registered = all_registered_env_flags()
    for flag in (
        "KERNVANE_C550_MHC_PREFILL_MMA",
        "KERNVANE_C550_MLA_PREFILL_NOPE_FAST",
        "KERNVANE_C550_PREFILL_OPS_SO",
        "KERNVANE_C550_PREFILL_OPS_AUTO_BUILD",
        "KERNVANE_PREFILL_MASKED_INT8_SEG_K",
        "KERNVANE_PREFILL_MASKED_INT8_MAX_UNIQ",
        "KERNVANE_C550_PREFILL_SP",
        "KERNVANE_C550_PREFILL_SP_INT8_AG",
        "KERNVANE_C550_PREFILL_SP_MIN_TOKENS",
    ):
        assert flag in registered


def test_prefill_sp_flag_hierarchy(monkeypatch) -> None:
    for key in (
        "KERNVANE_C550_FAST_PREFILL_OPS",
        "KERNVANE_C550_PREFILL_SP",
        "KERNVANE_C550_PREFILL_SP_INT8_AG",
        "KERNVANE_C550_PREFILL_SP_MIN_TOKENS",
    ):
        monkeypatch.delenv(key, raising=False)

    assert c550_prefill_ops.is_c550_prefill_sp_enabled() is True
    assert c550_prefill_ops.is_c550_prefill_sp_int8_ag_enabled() is True
    assert c550_prefill_ops.get_c550_prefill_sp_min_tokens() == 1024

    monkeypatch.setenv("KERNVANE_C550_PREFILL_SP_INT8_AG", "0")
    assert c550_prefill_ops.is_c550_prefill_sp_enabled() is True
    assert c550_prefill_ops.is_c550_prefill_sp_int8_ag_enabled() is False

    monkeypatch.delenv("KERNVANE_C550_PREFILL_SP_INT8_AG", raising=False)
    monkeypatch.setenv("KERNVANE_C550_PREFILL_SP", "0")
    assert c550_prefill_ops.is_c550_prefill_sp_enabled() is False
    assert c550_prefill_ops.is_c550_prefill_sp_int8_ag_enabled() is False

    monkeypatch.setenv("KERNVANE_C550_PREFILL_SP", "1")
    monkeypatch.setenv("KERNVANE_C550_FAST_PREFILL_OPS", "0")
    assert c550_prefill_ops.is_c550_prefill_sp_enabled() is False
    assert c550_prefill_ops.is_c550_prefill_sp_int8_ag_enabled() is False
