# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Opt-in MetaX PyTorch/MCCL DCP helpers for SparseAttnIndexerKpool.

When ``KERNVANE_SAGE21_KPOOL_DCP=1`` is set on platforms without CuteDSL,
this module provides the pure PyTorch/MCCL fallback for merging per-rank
DCP local top-K candidates into global pool/token indices.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import torch

_KPOOL_DCP_ENV = "KERNVANE_SAGE21_KPOOL_DCP"


def is_kpool_dcp_enabled() -> bool:
    """Return True when opt-in MetaX KPool DCP support is enabled."""
    return os.environ.get(_KPOOL_DCP_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def merge_dcp_topk_global_pytorch(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None = None,
    all_gather_fn: Callable[..., torch.Tensor] | None = None,
) -> None:
    """Merge per-rank DCP local top-K into global top-K in-place.

    Semantics match upstream ``_merge_dcp_topk_global``: each rank packs its
    local ``(score, global_id)`` candidates, all-gathers across the DCP group,
    and selects the global top-K ids in-place (with ``-1`` for invalid/padding).
    """
    if dcp_world_size <= 1:
        return
    if all_gather_fn is None:
        from vllm.distributed import get_dcp_group

        all_gather_fn = get_dcp_group().all_gather

    valid = topk_indices >= 0
    safe_local = topk_indices.clamp(min=0)
    if row_starts is not None:
        score_col = (safe_local + row_starts.unsqueeze(1)).clamp(
            max=max(logits.shape[1] - 1, 0)
        )
    else:
        score_col = safe_local.clamp(max=max(logits.shape[1] - 1, 0))
    scores = torch.gather(logits, dim=1, index=score_col.to(torch.int64))
    scores = torch.where(valid, scores, torch.full_like(scores, float("-inf")))
    global_id = (
        (safe_local // cp_interleave) * (dcp_world_size * cp_interleave)
        + dcp_rank * cp_interleave
        + (safe_local % cp_interleave)
    )
    global_id = torch.where(valid, global_id, torch.full_like(global_id, -1))
    packed = torch.stack((scores.float(), global_id.float()), dim=-1)
    gathered = all_gather_fn(packed, dim=1)
    g_scores = gathered[..., 0]
    g_ids = gathered[..., 1].to(torch.int32)
    g_valid = (g_ids >= 0) & torch.isfinite(g_scores)
    g_safe = torch.where(g_valid, g_scores, torch.full_like(g_scores, float("-inf")))
    top_vals, top_pos = torch.topk(
        g_safe, topk_tokens, dim=-1, largest=True, sorted=False
    )
    top_ids = torch.gather(g_ids, dim=1, index=top_pos)
    top_ids = torch.where(
        torch.isfinite(top_vals), top_ids, torch.full_like(top_ids, -1)
    )
    topk_indices.copy_(top_ids)
