# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Migration and compatibility contract tests for all C550 ops."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

from kernvane_kernels.ops import (
    c550_decode_ops,
    c550_int8_paged_mqa,
    c550_moe_kda_ops,
    c550_prefill_ops,
    c550_qwen4_ops,
)
from kernvane_kernels.runtime import c550_build

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parents[1]


def test_all_c550_csrc_sources_migrated_and_hash_tracked() -> None:
    assert c550_decode_ops.CSRC_PATH.is_file()
    assert c550_moe_kda_ops.CSRC_PATH.is_file()
    assert c550_int8_paged_mqa.CSRC_PATH.is_file()
    assert c550_prefill_ops.CSRC_PATH.is_file()
    assert c550_build.MASKED_MHA_CSRC.is_file()
    assert (c550_build.CSRC_DIR / "common" / "c550_primitives.cuh").is_file()
    for fname in (
        "c550_qwen4_ops.cu",
        "c550_qsa_prefill_ops.cu",
        "c550_qsa_decode_ops.cu",
        "c550_gdn_prefill_ops.cu",
    ):
        assert (c550_qwen4_ops._CSRC_DIR / fname).is_file(), f"Missing {fname}"

    expanded = c550_build.collect_local_includes(c550_decode_ops.CSRC_PATH)
    names = [p.name for p in expanded]
    assert "c550_decode_ops.cu" in names
    assert "c550_primitives.cuh" in names

    legacy_csrc = REPO_ROOT / "vllm_metax" / "ops" / "csrc"
    if legacy_csrc.exists():
        assert [p for p in legacy_csrc.rglob("*") if p.is_file()] == []


def test_qwen4_jit_hash_uses_shared_header_aware_helper() -> None:
    src = c550_qwen4_ops._CSRC_DIR / "c550_qwen4_ops.cu"
    assert c550_qwen4_ops._source_hash(src) == c550_build.compute_sources_sha256(
        [src], length=12
    )


def test_standalone_import_without_vllm_or_vllm_metax() -> None:
    """All migrated C550 ops must import cleanly with zero vllm/vllm_metax deps."""
    script = (
        "import sys; "
        f"sys.path.insert(0, {str(PKG_ROOT)!r}); "
        "from kernvane_kernels.ops import ("
        "  c550_decode_ops, c550_moe_kda_ops, c550_int8_paged_mqa, "
        "  c550_prefill_ops, c550_qwen4_ops"
        "); "
        "assert 'vllm' not in sys.modules; "
        "assert 'vllm_metax' not in sys.modules; "
        "assert c550_decode_ops.CSRC_PATH.is_file(); "
        "assert c550_moe_kda_ops.CSRC_PATH.is_file(); "
        "assert c550_int8_paged_mqa.CSRC_PATH.is_file(); "
        "assert c550_prefill_ops.CSRC_PATH.is_file(); "
        "assert not hasattr(c550_qwen4_ops, 'prepare_w9_decode_weights'); "
        "assert not hasattr(c550_qwen4_ops, 'is_w9_full_decode_ctx'); "
        "assert callable(c550_qwen4_ops.gemma_rmsnorm_bf16_c550); "
        "assert c550_qwen4_ops.is_c550_qwen4_ops_enabled() is True"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env={
            **os.environ,
            "KERNVANE_C550_FAST_DECODE_OPS": "1",
            "KERNVANE_C550_QWEN4_OPS": "1",
            "VLLM_METAX_GDN_FUSE_QKVZ_BA": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_legacy_vllm_metax_shims_share_native_implementations() -> None:
    """Aliases and the Qwen4 engine adapter must share the same native state."""
    if not (REPO_ROOT / "vllm_metax" / "ops").is_dir():
        return
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    assert importlib.import_module("vllm_metax.ops.c550_decode_ops") is c550_decode_ops
    assert (
        importlib.import_module("vllm_metax.ops.c550_moe_kda_ops") is c550_moe_kda_ops
    )
    assert (
        importlib.import_module("vllm_metax.ops.c550_int8_paged_mqa")
        is c550_int8_paged_mqa
    )
    assert (
        importlib.import_module("vllm_metax.ops.c550_prefill_ops") is c550_prefill_ops
    )
    adapter = importlib.import_module("vllm_metax.ops.c550_qwen4_ops")
    assert adapter.get_qwen4_c550_ops is c550_qwen4_ops.get_qwen4_c550_ops
    assert adapter._EXT_CACHE is c550_qwen4_ops._EXT_CACHE
    assert callable(adapter.is_w9_full_decode_ctx)
    assert callable(adapter.prepare_w9_decode_weights)


def test_cache_keys_survive_native_source_moves(monkeypatch, tmp_path):
    monkeypatch.setattr(c550_build, "CSRC_DIR", tmp_path)
    for old, new in (
        ("c550_decode_ops.cu", "c550/c550_decode_ops.cu"),
        ("c550_moe_kda_ops.cu", "c550/c550_moe_kda_ops.cu"),
        ("c550_int8_paged_mqa.cu", "c550/c550_int8_paged_mqa.cu"),
        ("c550_prefill_ops.cu", "c550/c550_prefill_ops.cu"),
        ("attention/mla/masked_mha_ctk64.cu", "attention/masked_mha_ctk64.cu"),
    ):
        source, migrated = tmp_path / old, tmp_path / new
        for path in (source, migrated):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("int kernel_v1;")
        old_key = c550_build.compute_sources_sha256([source])
        assert c550_build.compute_sources_sha256([migrated]) == old_key
        migrated.write_text("int kernel_v2;")
        assert c550_build.compute_sources_sha256([migrated]) != old_key


def test_qwen4_jit_hash_invalidates_on_nested_header_change(tmp_path):
    src = tmp_path / "op.cu"
    src.write_text('#include "op.cuh"')
    (tmp_path / "op.cuh").write_text('#include "common.cuh"')
    header = tmp_path / "common.cuh"
    header.write_text("#define TILE 16")
    before = c550_qwen4_ops._source_hash(src)
    header.write_text("#define TILE 32")
    assert c550_qwen4_ops._source_hash(src) != before
