# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""P1a migration & anti-silent-fallback contract tests for C550 decode/KDA/MQA ops."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

from kernvane_kernels.ops import (
    c550_decode_ops,
    c550_int8_paged_mqa,
    c550_moe_kda_ops,
)
from kernvane_kernels.runtime import c550_build

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parents[1]


def test_p1a_csrc_sources_and_recursive_hash_tracking() -> None:
    assert c550_decode_ops.CSRC_PATH.is_file()
    assert c550_moe_kda_ops.CSRC_PATH.is_file()
    assert c550_int8_paged_mqa.CSRC_PATH.is_file()
    assert (c550_build.CSRC_DIR / "common" / "c550_primitives.cuh").is_file()

    expanded = c550_build.collect_local_includes(c550_decode_ops.CSRC_PATH)
    names = [p.name for p in expanded]
    assert "c550_decode_ops.cu" in names
    assert "c550_primitives.cuh" in names


def test_p1a_standalone_import_without_vllm_or_vllm_metax() -> None:
    """Migrated C550 ops must import cleanly with zero vllm / vllm_metax dependency."""
    script = (
        "import sys; "
        f"sys.path.insert(0, {str(PKG_ROOT)!r}); "
        "from kernvane_kernels.ops import c550_decode_ops, c550_moe_kda_ops, c550_int8_paged_mqa; "
        "assert 'vllm' not in sys.modules; "
        "assert 'vllm_metax' not in sys.modules; "
        "assert c550_decode_ops.CSRC_PATH.is_file(); "
        "assert c550_moe_kda_ops.CSRC_PATH.is_file(); "
        "assert c550_int8_paged_mqa.CSRC_PATH.is_file()"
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
