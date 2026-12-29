# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for the P0 vllm_metax decoupling boundary ratchets."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from vllm_metax import register

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_checker():
    spec = importlib.util.spec_from_file_location(
        "check_vllm_metax_boundaries",
        REPO_ROOT / "tools" / "pre_commit" / "check_vllm_metax_boundaries.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_mini_repo(tmp_path: Path) -> Path:
    (tmp_path / "tools" / "pre_commit").mkdir(parents=True)
    (tmp_path / "vllm_metax" / "ops" / "csrc").mkdir(parents=True)
    (tmp_path / "vllm_metax" / "models").mkdir(parents=True)
    (tmp_path / "csrc").mkdir(parents=True)
    (tmp_path / "engine" / "vllm").mkdir(parents=True)

    (tmp_path / "vllm_metax" / "ops" / "csrc" / "legacy.cu").write_text("// cu\n")
    (tmp_path / "vllm_metax" / "ops" / "legacy.py").write_text("# py\n")
    (tmp_path / "csrc" / "legacy.cpp").write_text("// cpp\n")
    (tmp_path / "vllm_metax" / "models" / "legacy_model.py").write_text("# model\n")
    (tmp_path / "engine" / "vllm" / "legacy_bridge.py").write_text(
        "from vllm_metax.ops import legacy\n"
    )
    (tmp_path / "engine" / "vllm" / "clean.py").write_text("import math\n")

    manifest = {
        "description": "test",
        "legacy_ops_csrc_files": ["vllm_metax/ops/csrc/legacy.cu"],
        "legacy_ops_py_files": ["vllm_metax/ops/legacy.py"],
        "legacy_root_csrc_files": ["csrc/legacy.cpp"],
        "legacy_models_py_files": ["vllm_metax/models/legacy_model.py"],
        "legacy_engine_vllm_metax_imports": {"engine/vllm/legacy_bridge.py": 1},
    }
    (tmp_path / "tools" / "pre_commit" / "vllm_metax_boundary_ratchet.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return tmp_path


def test_real_repo_passes_boundary_ratchet() -> None:
    checker = _load_checker()
    assert checker.check_repo(REPO_ROOT) == []


def test_forbids_new_legacy_kernel_and_model_files(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _make_mini_repo(tmp_path)
    assert checker.check_repo(repo) == []

    (repo / "vllm_metax" / "ops" / "csrc" / "new_kernel.cu").write_text("// bad\n")
    (repo / "vllm_metax" / "ops" / "new_wrapper.py").write_text("# bad\n")
    (repo / "csrc" / "new_root.cu").write_text("// bad\n")
    (repo / "vllm_metax" / "models" / "new_model.py").write_text("# bad\n")

    errors = checker.check_repo(repo)
    assert len(errors) == 4
    joined = "\n".join(errors)
    assert "vllm_metax/ops/csrc/new_kernel.cu" in joined
    assert "vllm_metax/ops/new_wrapper.py" in joined
    assert "csrc/new_root.cu" in joined
    assert "vllm_metax/models/new_model.py" in joined


def test_forbids_new_or_growing_engine_vllm_metax_imports(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _make_mini_repo(tmp_path)

    (repo / "engine" / "vllm" / "clean.py").write_text(
        "import vllm_metax.envs as mx_envs\n"
    )
    (repo / "engine" / "vllm" / "legacy_bridge.py").write_text(
        "from vllm_metax.ops import legacy\nimport vllm_metax\n"
    )

    errors = checker.check_repo(repo)
    assert len(errors) == 2
    joined = "\n".join(errors)
    assert "engine/vllm/clean.py" in joined
    assert "engine/vllm/legacy_bridge.py" in joined


def test_ratchet_requires_and_supports_shrinking(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _make_mini_repo(tmp_path)

    # Remove legacy kernel and drop engine import
    (repo / "vllm_metax" / "ops" / "csrc" / "legacy.cu").unlink()
    (repo / "engine" / "vllm" / "legacy_bridge.py").write_text(
        "from kernvane_kernels.ops import legacy\n"
    )

    # Stale entries must be flagged so the ratchet actually tightens
    errors = checker.check_repo(repo)
    assert len(errors) == 2

    # --shrink-manifest removes only deleted/reduced entries
    checker.shrink_manifest(repo)
    assert checker.check_repo(repo) == []

    # Shrinking must NEVER allow new violations to slip in
    (repo / "csrc" / "sneaky.cu").write_text("// sneaky\n")
    checker.shrink_manifest(repo)
    errors_after = checker.check_repo(repo)
    assert len(errors_after) == 1
    assert "csrc/sneaky.cu" in errors_after[0]


def test_dynamic_import_literals_are_counted(tmp_path: Path) -> None:
    checker = _load_checker()
    repo = _make_mini_repo(tmp_path)
    # Even a literal import of the actual platform entry point bypasses
    # plugin discovery and must be rejected by the engine boundary.
    platform_module, _ = register().rsplit(".", 1)
    (repo / "engine" / "vllm" / "dynamic.py").write_text(
        "import importlib\n"
        "importlib.import_module('vllm_metax.ops.legacy')\n"
        f"importlib.import_module(name={platform_module!r})\n"
        "__import__('vllm_metax')\n"
        "importlib.import_module('other')\n",
        encoding="utf-8",
    )

    errors = checker.check_repo(repo)
    assert len(errors) == 1
    assert "engine/vllm/dynamic.py" in errors[0]
    assert "introduces 3 new engine/vllm -> vllm_metax import(s)" in errors[0]
