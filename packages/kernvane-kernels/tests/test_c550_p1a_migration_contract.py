# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""P1a+P1b migration & anti-silent-fallback contract tests for all C550 ops."""

from __future__ import annotations

import importlib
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


def test_p1ab_standalone_import_without_vllm_or_vllm_metax() -> None:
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
        "assert c550_qwen4_ops.is_c550_qwen4_ops_enabled() is True"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_legacy_vllm_metax_shims_alias_exact_kernvane_modules() -> None:
    """vllm_metax.ops.c550_* shims must alias the exact kernvane_kernels modules."""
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
    assert importlib.import_module("vllm_metax.ops.c550_qwen4_ops") is c550_qwen4_ops
