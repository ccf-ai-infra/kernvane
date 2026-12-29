# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CUDAGraph-safe host-metadata dispatch policy with versioned JSON autotune tables."""

from __future__ import annotations

import json
import logging
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from kernvane_kernels.runtime.jit import cache_dir

logger = logging.getLogger(__name__)
_SEEN_DEBUG: set[str] = set()

DISPATCH_SCHEMA_VERSION = 2


def is_op_enabled(op_name: str) -> bool:
    if os.environ.get("KERNVANE_KERNELS_ENABLE", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    disabled = {
        tok.strip().lower()
        for tok in os.environ.get("KERNVANE_KERNELS_DISABLE", "").split(",")
        if tok.strip()
    }
    return op_name.lower() not in disabled


def get_runtime_stack_signature() -> dict[str, str]:
    """Return host-side runtime stack identifiers bound into dispatch table headers."""
    maca_ver = os.environ.get("MACA_AI_VERSION", "").strip()
    if not maca_ver:
        maca_path = Path(os.environ.get("MACA_PATH", "/opt/maca"))
        version_file = maca_path / "Version.txt"
        if version_file.is_file():
            try:
                first_line = version_file.read_text(encoding="utf-8").splitlines()[0]
                maca_ver = first_line.strip().split(":")[-1].strip()
            except Exception:
                maca_ver = ""
    return {
        "torch": str(getattr(torch, "__version__", "unknown")),
        "maca": maca_ver or "unknown",
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
    }


def dtype_name(dtype: torch.dtype | str | None) -> str:
    """Normalize torch.dtype or string to canonical dispatch dtype token."""
    if dtype is None:
        return "float32"
    if isinstance(dtype, str):
        tok = dtype.strip().lower()
        if tok in ("bf16", "bfloat16", "torch.bfloat16"):
            return "bfloat16"
        if tok in ("fp32", "float32", "torch.float32"):
            return "float32"
        if tok in ("fp16", "float16", "torch.float16"):
            return "float16"
        return tok
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float32:
        return "float32"
    if dtype == torch.float16:
        return "float16"
    return str(dtype).replace("torch.", "")


def format_kda_shape_key(
    num_seqs: int,
    num_heads: int,
    t_seq: int,
    *,
    state_dtype: torch.dtype | str = "float32",
    is_spec: bool | None = None,
    is_cudagraph: bool = True,
) -> str:
    """Canonical exact-match key for KDA decode dispatch.

    Distinguishes state dtype, actual executed seq count, local heads,
    verification width (t_seq), AR vs MTP mode, and Graph vs Eager mode.
    """
    spec_flag = (t_seq > 1) if is_spec is None else bool(is_spec)
    mode_tok = "mtp" if spec_flag else "ar"
    sd = dtype_name(state_dtype)
    graph_tok = 1 if is_cudagraph else 0
    return (
        f"seqs={int(num_seqs)},heads={int(num_heads)},t_seq={int(t_seq)},"
        f"state={sd},mode={mode_tok},graph={graph_tok}"
    )


def format_int8_paged_mqa_shape_key(
    num_heads: int,
    batch_size: int,
    next_n: int,
    max_model_len: int,
    *,
    varlen: bool = False,
    padded_kv_stride: bool = False,
    clean_logits: bool = False,
    is_cudagraph: bool = True,
) -> str:
    """Canonical exact-match key for INT8 paged MQA logits dispatch."""
    return (
        f"H={int(num_heads)},B={int(batch_size)},next_n={int(next_n)},"
        f"L={int(max_model_len)},varlen={1 if varlen else 0},"
        f"kvpad={1 if padded_kv_stride else 0},clean={1 if clean_logits else 0},"
        f"graph={1 if is_cudagraph else 0}"
    )


def format_mla_shape_key(
    variant: str,
    batch_size: int,
    seq_len_q: int,
    num_heads: int,
    topk: int,
    eff_topk: int | None = None,
    *,
    group_size: int | None = None,
    has_rope: bool = True,
    shared_indices: bool = False,
    page_stride_padded: bool = False,
    is_cudagraph: bool = True,
) -> str:
    """Canonical exact-match key for 656B INT8 and INT4 MLA sparse decode.

    Explicitly distinguishes variant (mla_int8_656 vs mla_int4_288/320),
    batch/seq_len_q/heads (104-CTA sides), nominal & effective TopK,
    shared vs non-shared index semantics, physical page stride padding,
    and Graph vs Eager mode.
    """
    eff = int(topk if eff_topk is None else eff_topk)
    extra = (
        f"g={int(group_size)}"
        if group_size is not None
        else f"rope={1 if has_rope else 0}"
    )
    return (
        f"var={variant},B={int(batch_size)},Sq={int(seq_len_q)},H={int(num_heads)},"
        f"topk={int(topk)},eff={eff},{extra},"
        f"shared={1 if shared_indices else 0},"
        f"pad={1 if page_stride_padded else 0},"
        f"graph={1 if is_cudagraph else 0}"
    )


def default_dispatch_table_path(arch: str) -> Path:
    """Return user cache path for an architecture's autotuned JSON dispatch table."""
    safe_arch = arch.strip().lower() or "unknown"
    return cache_dir() / f"dispatch_{safe_arch}.json"


def resolve_dispatch_table_path(arch: str | None = None) -> Path | None:
    """Resolve active JSON dispatch table: env override > user cache."""
    explicit = os.environ.get("KERNVANE_KERNELS_CONFIG", "").strip()
    if explicit:
        return Path(explicit)
    if arch:
        cand = default_dispatch_table_path(arch)
        if cand.is_file():
            return cand
    return None


def _runtime_stack_matches(table_stack: Any, current_stack: dict[str, str]) -> bool:
    if not isinstance(table_stack, dict):
        return False
    for key in ("torch", "maca", "python"):
        expected = table_stack.get(key)
        if expected in (None, "", "any"):
            continue
        if str(expected) != current_stack.get(key):
            return False
    return True


@lru_cache(maxsize=16)
def load_dispatch_table(
    arch: str | None = None,
    *,
    expected_device_name: str | None = None,
) -> dict[str, Any]:
    """Load, validate, and cache the versioned dispatch table JSON.

    Tables with mismatched schema version, arch, device, or runtime stack are
    rejected cleanly so callers fall back to the safe default dispatch path.
    """
    path = resolve_dispatch_table_path(arch)
    if path is None:
        return {}
    if not path.is_file():
        logger.warning("KERNVANE_KERNELS_CONFIG not found: %s", path)
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to parse %s: %s", path, exc)
        return {}
    if not isinstance(data, dict):
        logger.warning("Ignoring non-object dispatch table: %s", path)
        return {}

    schema_ver = data.get("schema_version")
    if schema_ver != DISPATCH_SCHEMA_VERSION:
        logger.warning(
            "Ignoring dispatch table %s: schema_version=%r (expected %d).",
            path,
            schema_ver,
            DISPATCH_SCHEMA_VERSION,
        )
        return {}

    table_arch = data.get("arch")
    if arch and (not isinstance(table_arch, str) or table_arch not in (arch, "any")):
        logger.warning(
            "Dispatch table %s targets arch=%r (current arch=%s); ignoring.",
            path,
            table_arch,
            arch,
        )
        return {}

    table_device = data.get("device_name")
    if (
        expected_device_name
        and isinstance(table_device, str)
        and table_device not in ("", "any", expected_device_name)
    ):
        logger.warning(
            "Dispatch table %s targets device=%r (current=%s); ignoring.",
            path,
            table_device,
            expected_device_name,
        )
        return {}

    table_stack = data.get("runtime_stack")
    if table_stack is not None:
        cur_stack = get_runtime_stack_signature()
        if not _runtime_stack_matches(table_stack, cur_stack):
            logger.warning(
                "Dispatch table %s runtime_stack=%r mismatches current=%r; ignoring.",
                path,
                table_stack,
                cur_stack,
            )
            return {}

    return data


def load_policy_overrides() -> dict[str, Any]:
    """Backward-compatible alias for loading explicit ``KERNVANE_KERNELS_CONFIG``."""
    return load_dispatch_table(None)


def clear_policy_cache() -> None:
    """Clear cached JSON dispatch tables (for tests or after live retuning)."""
    load_dispatch_table.cache_clear()


def lookup_dispatch(
    op_name: str,
    arch: str,
    dtype: str,
    shape_key: str,
    *,
    expected_op_version: str | None = None,
    expected_device_name: str | None = None,
    require_verified: bool = False,
) -> dict[str, Any] | None:
    """Look up an exact autotuned entry for ``(arch, op_name, dtype, shape_key)``.

    When ``expected_op_version`` is provided, the table's ``op_versions[op_name]``
    must match it exactly (preventing stale tables after kernel edits).
    When ``require_verified`` is True, candidate records (other than ``fallback``)
    must explicitly carry ``verified=True``.
    """
    table = load_dispatch_table(arch, expected_device_name=expected_device_name)
    if not table:
        return None

    if expected_op_version is not None:
        op_versions = table.get("op_versions")
        if not isinstance(op_versions, dict):
            return None
        recorded = op_versions.get(op_name)
        if recorded not in (expected_op_version, "any"):
            return None

    ops = table.get("ops")
    if not isinstance(ops, dict):
        return None
    op_entry = ops.get(op_name)
    if not isinstance(op_entry, dict):
        return None
    dtype_entry = op_entry.get(dtype)
    if not isinstance(dtype_entry, dict):
        return None
    rec = dtype_entry.get(shape_key)
    if not isinstance(rec, dict):
        return None

    if (
        require_verified
        and rec.get("backend") != "fallback"
        and rec.get("verified") is not True
    ):
        return None
    return rec


def get_op_policy_param(
    op_name: str,
    arch: str | None,
    param: str,
    default: Any,
) -> Any:
    """Read a tuned numeric/string threshold under ``ops.<op>.policy.<param>``."""
    table = load_dispatch_table(arch)
    ops = table.get("ops")
    if not isinstance(ops, dict):
        return default
    op_entry = ops.get(op_name)
    if not isinstance(op_entry, dict):
        return default
    policy_cfg = op_entry.get("policy")
    if not isinstance(policy_cfg, dict) or param not in policy_cfg:
        return default
    return policy_cfg[param]


def debug_reject(op_name: str, reason: str) -> bool:
    if os.environ.get("KERNVANE_KERNELS_DEBUG", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    ):
        key = f"{op_name}:{reason}"
        if key not in _SEEN_DEBUG:
            _SEEN_DEBUG.add(key)
            logger.info("[kernvane-kernels] %s skipped: %s", op_name, reason)
    return False
