# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Pre-commit / CI ratchet banning new monkey patches targeting ``engine/vllm/``.

Because ``engine/vllm/`` is maintained in-tree, new features and bugfixes must
edit ``engine/vllm/`` directly (and place native kernels under
``vllm_metax/ops/`` with explicit call sites) instead of adding runtime monkey
patches under ``vllm_metax/patch/``.

This check freezes the legacy allowlist of files under ``vllm_metax/patch/``
(ratchet-only: legacy files may be removed, never added) and forbids importing
the ``patch`` decorator outside ``vllm_metax/patch/``.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
PATCH_ROOT = REPO_ROOT / "vllm_metax" / "patch"

# Frozen allowlist of legacy files under vllm_metax/patch/.
# Shrink this set whenever legacy patches are inlined into engine/vllm/.
# Do NOT add new entries targeting engine/vllm/.
LEGACY_PATCH_ALLOWLIST: frozenset[str] = frozenset(
    {
        "vllm_metax/patch/__init__.py",
        "vllm_metax/patch/bugfix/__init__.py",
        "vllm_metax/patch/bugfix/bytes_to_unicode.py",
        "vllm_metax/patch/bugfix/fused_moe_lora_expert_bounds.py",
        "vllm_metax/patch/bugfix/tokenizer.py",
        "vllm_metax/patch/bugfix/triton_support/__init__.py",
        "vllm_metax/patch/bugfix/triton_support/chunk_delta_h.py",
        "vllm_metax/patch/bugfix/triton_support/rejection_sample.py",
        "vllm_metax/patch/enhancement/MRV2/__init__.py",
        "vllm_metax/patch/enhancement/MRV2/model_runner.py",
        "vllm_metax/patch/enhancement/__init__.py",
        "vllm_metax/patch/enhancement/chores/__init__.py",
        "vllm_metax/patch/enhancement/chores/bench_serve_args.py",
        "vllm_metax/patch/enhancement/chores/maca_visible_device.py",
        "vllm_metax/patch/enhancement/chores/remove_error_log.py",
        "vllm_metax/patch/enhancement/dbo.py",
        "vllm_metax/patch/enhancement/device_allocator.py",
        "vllm_metax/patch/enhancement/distributed/__init__.py",
        "vllm_metax/patch/enhancement/distributed/cuda_wrapper.py",
        "vllm_metax/patch/enhancement/distributed/pynccl_wrapper.py",
        "vllm_metax/patch/enhancement/distributed/utils_patch.py",
        "vllm_metax/patch/enhancement/indexer_kv_dtype.py",
        "vllm_metax/patch/enhancement/performance/__init__.py",
        "vllm_metax/patch/enhancement/performance/fast_moe_align.py",
        "vllm_metax/patch/enhancement/performance/gate_linear_mma.py",
        "vllm_metax/patch/enhancement/performance/gdn_deferred_conv.py",
        "vllm_metax/patch/enhancement/performance/gdn_fp16_sr_patch.py",
        "vllm_metax/patch/enhancement/performance/gdn_mtp_triton.py",
        "vllm_metax/patch/enhancement/performance/grouped_topk_router.py",
        "vllm_metax/patch/enhancement/performance/gumbel_sample.py",
        "vllm_metax/patch/enhancement/performance/int8_lm_head_patch.py",
        "vllm_metax/patch/enhancement/performance/mla_int8_masked_prefill.py",
        "vllm_metax/patch/enhancement/performance/mooncake_early_ready.py",
        "vllm_metax/patch/enhancement/performance/mooncake_early_ready_loader.py",
        "vllm_metax/patch/enhancement/performance/mrv2_hwq_balancing.py",
        "vllm_metax/patch/enhancement/performance/mtp_local_argmax.py",
        "vllm_metax/patch/enhancement/performance/packed_moe_adapter.py",
        "vllm_metax/patch/enhancement/performance/pp_batch_balance.py",
        "vllm_metax/patch/enhancement/performance/speculative_decode_perf.py",
        "vllm_metax/patch/enhancement/precision_audit.py",
        "vllm_metax/patch/enhancement/quant_kernels/__init__.py",
        "vllm_metax/patch/enhancement/quant_kernels/fp8_block_kernel.py",
        "vllm_metax/patch/enhancement/static_eplb/__init__.py",
        "vllm_metax/patch/enhancement/static_eplb/placement.py",
        "vllm_metax/patch/enhancement/static_eplb/recorder.py",
        "vllm_metax/patch/enhancement/static_eplb/static_eplb.py",
        "vllm_metax/patch/enhancement/utils.py",
        "vllm_metax/patch/template/class_method.py",
        "vllm_metax/patch/template/module_attr.py",
        "vllm_metax/patch/torch_fix.py",
        "vllm_metax/patch/utils.py",
    }
)


def _imports_patch_decorator(py_path: Path) -> bool:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in (
            "vllm_metax.patch",
            "vllm_metax.patch.utils",
        ):
            if any(alias.name == "patch" for alias in node.names):
                return True
    return False


def check_repo(repo_root: Path = REPO_ROOT) -> list[str]:
    """Return a list of policy violation messages (empty means clean)."""
    errors: list[str] = []
    patch_root = repo_root / "vllm_metax" / "patch"
    actual_patch_files = {
        p.relative_to(repo_root).as_posix()
        for p in patch_root.rglob("*.py")
        if "__pycache__" not in p.parts
    }

    unexpected = sorted(actual_patch_files - LEGACY_PATCH_ALLOWLIST)
    if unexpected:
        errors.append(
            "New monkey-patch file(s) under vllm_metax/patch/ are forbidden! "
            "Edit engine/vllm/ directly and put native kernels in vllm_metax/ops/:\n"
            + "\n".join(f"  - {p}" for p in unexpected)
        )

    stale = sorted(LEGACY_PATCH_ALLOWLIST - actual_patch_files)
    if stale:
        errors.append(
            "Removed legacy patch file(s) still listed in LEGACY_PATCH_ALLOWLIST "
            "(shrink the ratchet in tools/pre_commit/check_no_new_monkey_patches.py):\n"
            + "\n".join(f"  - {p}" for p in stale)
        )

    vllm_metax_root = repo_root / "vllm_metax"
    for py_path in sorted(vllm_metax_root.rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        rel = py_path.relative_to(repo_root).as_posix()
        if rel.startswith("vllm_metax/patch/"):
            continue
        if _imports_patch_decorator(py_path):
            errors.append(
                f"{rel}: imports `vllm_metax.patch.patch` outside vllm_metax/patch/. "
                "Edit engine/vllm/ directly instead of runtime monkey patching."
            )

    return errors


def main() -> int:
    errors = check_repo()
    if errors:
        for msg in errors:
            print(f"ERROR: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
