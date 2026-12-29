# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Pre-commit / CI ratchet enforcing vllm_metax decoupling boundaries (P0).

Three shrink-only boundaries are enforced against
``tools/pre_commit/vllm_metax_boundary_ratchet.json``:

1. **No new native kernels outside ``packages/kernvane-kernels/``**:
   ``vllm_metax/ops/csrc/``, ``vllm_metax/ops/**/*.py``, and root ``csrc/`` are
   frozen. New native MetaX/C550 kernels and wrappers must be added under
   ``packages/kernvane-kernels/``.
2. **No new duplicated models under ``vllm_metax/models/``**:
   ``vllm_metax/models/**/*.py`` is frozen (shrink-only). New or migrated models
   belong in ``engine/vllm/model_executor/models/`` with operator dispatch into
   ``kernvane_kernels``.
3. **No new ``engine/vllm/`` -> ``vllm_metax`` imports**:
   The allowlist of legacy ``import vllm_metax`` / ``from vllm_metax...`` sites
   under ``engine/vllm/`` is frozen (shrink-only by file and per-file count).
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_REL = Path("tools/pre_commit/vllm_metax_boundary_ratchet.json")


def load_manifest(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    path = repo_root / MANIFEST_REL
    return json.loads(path.read_text(encoding="utf-8"))


def _list_files(repo_root: Path, subdir: str, *, suffix: str | None = None) -> set[str]:
    root = repo_root / subdir
    if not root.exists():
        return set()
    files: set[str] = set()
    for p in root.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if suffix is not None and p.suffix != suffix:
            continue
        files.add(p.relative_to(repo_root).as_posix())
    return files


def count_vllm_metax_imports(py_path: Path) -> int:
    """Count static and string-literal dynamic imports of ``vllm_metax``."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "vllm_metax" or alias.name.startswith("vllm_metax."):
                    count += 1
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "vllm_metax" or mod.startswith("vllm_metax."):
                count += 1
        elif isinstance(node, ast.Call) and _is_dynamic_import_call(node):
            count += 1
    return count


def _is_vllm_metax_module_name(node: ast.AST | None) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and (node.value == "vllm_metax" or node.value.startswith("vllm_metax."))
    )


def _is_dynamic_import_call(node: ast.Call) -> bool:
    func = node.func
    is_import_helper = (
        isinstance(func, ast.Attribute) and func.attr in {"import_module", "__import__"}
    ) or (isinstance(func, ast.Name) and func.id in {"import_module", "__import__"})
    if not is_import_helper:
        return False
    target = node.args[0] if node.args else None
    if target is None:
        target = next(
            (
                keyword.value
                for keyword in node.keywords
                if keyword.arg in {"name", "module"}
            ),
            None,
        )
    return _is_vllm_metax_module_name(target)


def scan_engine_vllm_metax_imports(repo_root: Path) -> dict[str, int]:
    """Return ``{rel_path: import_count}`` for all engine files importing vllm_metax."""
    engine_root = repo_root / "engine" / "vllm"
    if not engine_root.exists():
        return {}
    found: dict[str, int] = {}
    for py_path in sorted(engine_root.rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        count = count_vllm_metax_imports(py_path)
        if count > 0:
            found[py_path.relative_to(repo_root).as_posix()] = count
    return found


def _check_file_ratchet(
    *,
    actual: set[str],
    allowlist: set[str],
    label: str,
    add_guidance: str,
) -> list[str]:
    errors: list[str] = []
    unexpected = sorted(actual - allowlist)
    if unexpected:
        errors.append(
            f"New legacy file(s) under {label} are forbidden! {add_guidance}\n"
            + "\n".join(f"  - {p}" for p in unexpected)
        )
    stale = sorted(allowlist - actual)
    if stale:
        errors.append(
            f"Removed legacy file(s) under {label} are still listed in "
            f"{MANIFEST_REL.as_posix()} (run with --shrink-manifest to ratchet down):\n"
            + "\n".join(f"  - {p}" for p in stale)
        )
    return errors


def check_repo(repo_root: Path = REPO_ROOT) -> list[str]:
    """Return policy violation messages (empty list means clean)."""
    manifest = load_manifest(repo_root)
    errors: list[str] = []

    errors.extend(
        _check_file_ratchet(
            actual=_list_files(repo_root, "vllm_metax/ops/csrc"),
            allowlist=set(manifest["legacy_ops_csrc_files"]),
            label="vllm_metax/ops/csrc/",
            add_guidance=(
                "Add new native MetaX/C550 kernels under "
                "packages/kernvane-kernels/csrc/."
            ),
        )
    )
    errors.extend(
        _check_file_ratchet(
            actual=_list_files(repo_root, "vllm_metax/ops", suffix=".py"),
            allowlist=set(manifest["legacy_ops_py_files"]),
            label="vllm_metax/ops/ (*.py)",
            add_guidance=(
                "Add new Python kernel wrappers under "
                "packages/kernvane-kernels/kernvane_kernels/ops/."
            ),
        )
    )
    errors.extend(
        _check_file_ratchet(
            actual=_list_files(repo_root, "csrc"),
            allowlist=set(manifest["legacy_root_csrc_files"]),
            label="csrc/",
            add_guidance=(
                "Add new native kernels under packages/kernvane-kernels/csrc/ "
                "instead of root csrc/."
            ),
        )
    )
    errors.extend(
        _check_file_ratchet(
            actual=_list_files(repo_root, "vllm_metax/models", suffix=".py"),
            allowlist=set(manifest["legacy_models_py_files"]),
            label="vllm_metax/models/ (*.py)",
            add_guidance=(
                "Place models in engine/vllm/model_executor/models/ and "
                "dispatch kernels via kernvane_kernels."
            ),
        )
    )

    actual_imports = scan_engine_vllm_metax_imports(repo_root)
    allowed_imports: dict[str, int] = {
        str(k): int(v) for k, v in manifest["legacy_engine_vllm_metax_imports"].items()
    }

    for rel, count in sorted(actual_imports.items()):
        allowed = allowed_imports.get(rel, 0)
        if allowed == 0:
            errors.append(
                f"{rel}: introduces {count} new engine/vllm -> vllm_metax import(s). "
                "Use kernvane_kernels or standard Platform hooks instead."
            )
        elif count > allowed:
            errors.append(
                f"{rel}: engine/vllm -> vllm_metax import count grew from "
                f"{allowed} to {count}. Use kernvane_kernels or Platform hooks instead."
            )
        elif count < allowed:
            errors.append(
                f"{rel}: engine/vllm -> vllm_metax import count shrank from "
                f"{allowed} to {count}. Shrink {MANIFEST_REL.as_posix()} "
                "(run with --shrink-manifest)."
            )

    for rel in sorted(set(allowed_imports) - set(actual_imports)):
        errors.append(
            f"{rel}: no longer imports vllm_metax! Remove it from "
            f"{MANIFEST_REL.as_posix()} (run with --shrink-manifest)."
        )

    return errors


def shrink_manifest(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Shrink allowlists in the manifest to match removed legacy items (never grows)."""
    manifest = load_manifest(repo_root)

    actual_ops_csrc = _list_files(repo_root, "vllm_metax/ops/csrc")
    actual_ops_py = _list_files(repo_root, "vllm_metax/ops", suffix=".py")
    actual_root_csrc = _list_files(repo_root, "csrc")
    actual_models_py = _list_files(repo_root, "vllm_metax/models", suffix=".py")
    actual_imports = scan_engine_vllm_metax_imports(repo_root)

    manifest["legacy_ops_csrc_files"] = sorted(
        set(manifest["legacy_ops_csrc_files"]) & actual_ops_csrc
    )
    manifest["legacy_ops_py_files"] = sorted(
        set(manifest["legacy_ops_py_files"]) & actual_ops_py
    )
    manifest["legacy_root_csrc_files"] = sorted(
        set(manifest["legacy_root_csrc_files"]) & actual_root_csrc
    )
    manifest["legacy_models_py_files"] = sorted(
        set(manifest["legacy_models_py_files"]) & actual_models_py
    )

    shrunk_imports: dict[str, int] = {}
    for rel, allowed in sorted(manifest["legacy_engine_vllm_metax_imports"].items()):
        cur = actual_imports.get(rel, 0)
        if cur > 0:
            shrunk_imports[rel] = min(int(allowed), cur)
    manifest["legacy_engine_vllm_metax_imports"] = shrunk_imports

    out_path = repo_root / MANIFEST_REL
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args == ["--shrink-manifest"]:
        shrink_manifest(REPO_ROOT)
    elif args:
        print(
            "Usage: check_vllm_metax_boundaries.py [--shrink-manifest]",
            file=sys.stderr,
        )
        return 2

    errors = check_repo(REPO_ROOT)
    if errors:
        for msg in errors:
            print(f"ERROR: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
