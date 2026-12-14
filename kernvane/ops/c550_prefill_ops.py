# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Feature flags for verified-safe MetaX C550 Prefill kernel accelerations.

All five Prefill fast paths listed here are enabled by default and have been
validated across 2K-480K contexts on TP8 (0 errors, 100% NIAH exact retrieval,
zero Decode regression):

- ``KERNVANE_SAGE21_FAST_KDA_KKT``: balanced 10-pair Tensor-Core KDA KKT
- ``KERNVANE_SAGE21_FAST_SOLVE_TRIL``: parallel 4-block 16x16 triangular inverse
- ``KERNVANE_SAGE21_FAST_MHC``: fused Triton mHC post + cached BF16 prenorm GEMM
- ``KERNVANE_SAGE21_FAST_MOE_SUM``: vectorized top-8 MoE reduction (H=4096)
- ``KERNVANE_PREFILL_MASKED_INT8_BITMAP``: INT8 656B KV Masked MHA prefill
  (single-shot path capped at ``ctx <= 32768`` by default via
  ``KERNVANE_PREFILL_MASKED_INT8_MAX_CTX``)

Set ``KERNVANE_C550_FAST_PREFILL_OPS=0`` to disable all five globally, or set
any individual environment variable to ``0`` to disable a single optimization.
"""

from __future__ import annotations

import os

DEFAULT_PREFILL_MASKED_INT8_MAX_CTX = 32768
DEFAULT_INDEXER_TP_SHARD_MIN_WORK_PAIRS = 4_000_000
DEFAULT_INDEXER_TP_SHARD_MIN_ROWS_WORK_GATED = 64


def _env_flag_enabled(name: str, default: str = "1") -> bool:
    raw = os.environ.get(name)
    val = (default if raw is None or raw.strip() == "" else raw).strip().lower()
    return val not in ("0", "false", "no", "off")


def is_c550_fast_prefill_ops_enabled() -> bool:
    """Return True unless disabled via ``KERNVANE_C550_FAST_PREFILL_OPS=0``."""
    return _env_flag_enabled("KERNVANE_C550_FAST_PREFILL_OPS", "1")


def is_fast_kda_kkt_enabled() -> bool:
    """Return True when the fast KDA intra-chunk KKT kernel is enabled."""
    return is_c550_fast_prefill_ops_enabled() and _env_flag_enabled(
        "KERNVANE_SAGE21_FAST_KDA_KKT", "1"
    )


def is_fast_solve_tril_enabled() -> bool:
    """Return True when the fast parallel 4-block solve_tril kernel is enabled."""
    return is_c550_fast_prefill_ops_enabled() and _env_flag_enabled(
        "KERNVANE_SAGE21_FAST_SOLVE_TRIL", "1"
    )


def is_fast_mhc_prefill_enabled() -> bool:
    """Return True when the fused Triton mHC prefill kernel is enabled."""
    return is_c550_fast_prefill_ops_enabled() and _env_flag_enabled(
        "KERNVANE_SAGE21_FAST_MHC", "1"
    )


def is_fast_moe_sum_enabled() -> bool:
    """Return True when the vectorized top-8 MoE sum kernel is enabled."""
    return is_c550_fast_prefill_ops_enabled() and _env_flag_enabled(
        "KERNVANE_SAGE21_FAST_MOE_SUM", "1"
    )


def is_prefill_masked_int8_bitmap_enabled() -> bool:
    """Return True when INT8 656B KV Masked MHA prefill fast path is enabled."""
    return is_c550_fast_prefill_ops_enabled() and _env_flag_enabled(
        "KERNVANE_PREFILL_MASKED_INT8_BITMAP", "1"
    )


def get_prefill_masked_int8_max_ctx() -> int:
    """Return max context length for INT8 Masked MHA prefill (default 32768)."""
    raw = os.environ.get("KERNVANE_PREFILL_MASKED_INT8_MAX_CTX", "").strip()
    if not raw:
        return DEFAULT_PREFILL_MASKED_INT8_MAX_CTX
    try:
        val = int(raw)
    except ValueError:
        return DEFAULT_PREFILL_MASKED_INT8_MAX_CTX
    return max(0, val)


def is_auto_indexer_tp_shard_enabled() -> bool:
    """Return True when work-gated automatic TP row-sharding is enabled."""
    return is_c550_fast_prefill_ops_enabled() and _env_flag_enabled(
        "KERNVANE_C550_AUTO_INDEXER_TP_SHARD", "1"
    )


def get_indexer_tp_shard_min_work_pairs() -> int:
    """Return minimum MQA (query * compressed_key) pairs to trigger TP sharding."""
    raw = os.environ.get("KERNVANE_C550_INDEXER_TP_SHARD_MIN_WORK_PAIRS", "").strip()
    if not raw:
        return DEFAULT_INDEXER_TP_SHARD_MIN_WORK_PAIRS
    try:
        val = int(raw)
    except ValueError:
        return DEFAULT_INDEXER_TP_SHARD_MIN_WORK_PAIRS
    return max(1, val)
