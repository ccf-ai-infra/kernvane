# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Architecture guard and build-freshness tests for kernvane.ops domain layout."""

from __future__ import annotations

import os
from pathlib import Path

from kernvane.ops import (
    _build,
    c550_decode_ops,
    c550_moe_kda_ops,
    c550_prefill_ops,
    moe,
    primitives,
)
from kernvane.ops.attention import linear, mla

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "kernvane" / "models"
OPS_CSRC_DIR = REPO_ROOT / "kernvane" / "ops" / "csrc"


def test_no_native_kernels_under_models() -> None:
    """Enforce that all custom .cu/.cuh kernels live under kernvane/ops/csrc."""
    stray = sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for p in MODELS_DIR.rglob("*")
        if p.is_file() and p.suffix in (".cu", ".cuh")
    )
    assert stray == [], (
        f"Native kernels must live under kernvane/ops/csrc/, found under models/: {stray}"
    )


def test_expected_ops_csrc_files_present() -> None:
    for rel in (
        "common/c550_primitives.cuh",
        "attention/mla/masked_mha_ctk64.cu",
        "c550_decode_ops.cu",
        "c550_moe_kda_ops.cu",
    ):
        assert (OPS_CSRC_DIR / rel).is_file(), f"Missing relocated kernel: {rel}"


def test_domain_facades_reexport_exact_callables() -> None:
    # Attention - MLA family
    assert mla.try_sparse_mla_int8_decode is c550_decode_ops.try_sparse_mla_int8_decode
    assert (
        mla.can_use_sparse_mla_int8_decode
        is c550_decode_ops.can_use_sparse_mla_int8_decode
    )
    assert (
        mla.is_prefill_masked_int8_bitmap_enabled
        is c550_prefill_ops.is_prefill_masked_int8_bitmap_enabled
    )
    assert mla.load_masked_mha_ctk64_ext is _build.load_masked_mha_ctk64_ext

    # Attention - Linear family
    assert (
        linear.try_fast_kda_recurrent_k128
        is c550_moe_kda_ops.try_fast_kda_recurrent_k128
    )
    assert linear.is_fast_kda_kkt_enabled is c550_prefill_ops.is_fast_kda_kkt_enabled
    assert (
        linear.is_fast_solve_tril_enabled is c550_prefill_ops.is_fast_solve_tril_enabled
    )

    # MoE domain
    assert moe.try_fast_w8a8_moe_gemm is c550_moe_kda_ops.try_fast_w8a8_moe_gemm
    assert (
        moe.try_fast_moe_align_block_size
        is c550_decode_ops.try_fast_moe_align_block_size
    )
    assert moe.try_gate_linear_fp32 is c550_decode_ops.try_gate_linear_fp32
    assert moe.is_fast_moe_sum_enabled is c550_prefill_ops.is_fast_moe_sum_enabled

    # Model-agnostic primitives
    assert primitives.try_rmsnorm_bf16 is c550_decode_ops.try_rmsnorm_bf16
    assert primitives.try_silu_and_mul_bf16 is c550_decode_ops.try_silu_and_mul_bf16
    assert (
        primitives.try_fast_rmsnorm_gated_d128_bf16
        is c550_moe_kda_ops.try_fast_rmsnorm_gated_d128_bf16
    )
    assert (
        primitives.try_fast_mhc_post_mma_sk64
        is c550_decode_ops.try_fast_mhc_post_mma_sk64
    )
    assert (
        primitives.is_fast_mhc_prefill_enabled
        is c550_prefill_ops.is_fast_mhc_prefill_enabled
    )


def test_source_hash_tracks_local_header_includes() -> None:
    expanded = _build.collect_local_includes(_build.DECODE_OPS_CSRC)
    names = [p.name for p in expanded]
    assert "c550_decode_ops.cu" in names
    assert "c550_primitives.cuh" in names


def test_prebuilt_so_freshness_guard(tmp_path: Path) -> None:
    hdr = tmp_path / "prim.cuh"
    cu = tmp_path / "kern.cu"
    so = tmp_path / "_kern.so"

    hdr.write_text("constexpr int X = 1;\n", encoding="utf-8")
    cu.write_text('#include "prim.cuh"\nint f() { return X; }\n', encoding="utf-8")
    so.write_bytes(b"fake-so")

    # 1. Matching sidecar -> fresh
    h1 = _build.compute_sources_sha256([cu])
    _build.write_sidecar_hash(so, h1)
    fresh, reason = _build.check_prebuilt_so_freshness(so, [cu])
    assert fresh is True
    assert reason == "sidecar_match"

    # 2. Editing included header invalidates hash -> stale
    hdr.write_text("constexpr int X = 2;\n", encoding="utf-8")
    h2 = _build.compute_sources_sha256([cu])
    assert h2 != h1
    fresh, reason = _build.check_prebuilt_so_freshness(so, [cu])
    assert fresh is False
    assert "sidecar_mismatch" in reason

    # 3. Legacy .so without sidecar falls back to mtime check
    _build.sidecar_hash_path(so).unlink()
    now = max(cu.stat().st_mtime, hdr.stat().st_mtime)
    os.utime(so, (now + 10.0, now + 10.0))
    fresh, reason = _build.check_prebuilt_so_freshness(so, [cu])
    assert fresh is True
    assert reason == "mtime_fresh"

    os.utime(so, (now - 10.0, now - 10.0))
    fresh, reason = _build.check_prebuilt_so_freshness(so, [cu])
    assert fresh is False
    assert "mtime_stale" in reason


def test_kernvane_package_has_no_vllm_metax_imports() -> None:
    """Enforce complete package migration from legacy vllm_metax to kernvane."""
    assert not (REPO_ROOT / "vllm_metax").exists()
    offenders: list[str] = []
    for py_file in (REPO_ROOT / "kernvane").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        if "vllm_metax" in text:
            offenders.append(py_file.relative_to(REPO_ROOT).as_posix())
    assert offenders == [], f"Found legacy vllm_metax references: {offenders}"

    from kernvane import cli

    assert callable(cli.main)
