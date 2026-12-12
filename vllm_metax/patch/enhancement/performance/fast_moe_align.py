# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Single-CTA wave64 fast MoE align block size for all vLLM MoE models
#     (num_experts <= 512, topk_ids.numel() <= 1024, block_size <= 64, no
#     expert_map / scatter_idx). Fuses moe_align_block_size + count_and_sort
#     into one launch. Controlled by KERNVANE_C550_FAST_DECODE_OPS and
#     KERNVANE_C550_FAST_MOE_ALIGN (both default to 1; set either to 0 to
#     disable).
#
# Affected versions: vLLM 0.33.0.
#
# Remove at: Upstream _moe_C.moe_align_block_size adopts a single-CTA fused
#     fast path for small decode batches on MetaX C550.
# -----------------------------------------------------------------------------

import torch
from vllm import _custom_ops as vllm_ops

from vllm_metax.ops.c550_decode_ops import try_fast_moe_align_block_size

_orig_moe_align_block_size = vllm_ops.moe_align_block_size


def _kernvane_moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    expert_map: torch.Tensor | None = None,
    scatter_idx: torch.Tensor | None = None,
) -> None:
    if try_fast_moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        expert_map=expert_map,
        scatter_idx=scatter_idx,
    ):
        return
    _orig_moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        expert_map,
        scatter_idx,
    )


if not getattr(vllm_ops.moe_align_block_size, "__kernvane_fast_moe_align__", False):
    _kernvane_moe_align_block_size.__kernvane_fast_moe_align__ = True  # type: ignore[attr-defined]
    vllm_ops.moe_align_block_size = _kernvane_moe_align_block_size  # type: ignore[assignment]
