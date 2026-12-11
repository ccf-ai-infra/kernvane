# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Opt-in INT8 656B KV Masked MHA prefill fast path for sparse NoPE MLA
#     (GLM-5.3 / Sage-2.1 on MetaX C550, TP4 and TP8). When
#     KERNVANE_PREFILL_MASKED_INT8_BITMAP=1 is set and sparse prefill would
#     otherwise fall back to absorbed MQA under fp8_ds_mla, route pure-prefill
#     batches (single-request up to 32K or varlen multi-request) through the
#     native xcore1000 masked MHA kernel.
#
# Affected versions: vLLM 0.33.0.
#
# Remove at: Upstream MLAAttention provides a native prefill hook for quantized
#     sparse MLA caches.
# -----------------------------------------------------------------------------

import os

from vllm.model_executor.layers.attention.mla_attention import MLAAttention

from vllm_metax.model_executor.layers.attention._kernvane_prefill_int8_masked_serving import (
    attempt as _attempt_int8_masked_prefill,
)

_orig_forward_impl = MLAAttention.forward_impl


def _kernvane_forward_impl(
    self,
    q,
    k_c_normed,
    k_pe,
    kv_cache,
    attn_metadata,
    output,
    output_scale=None,
    output_block_scale=None,
    quant_group_size=None,
    quant_scale_ue8m0=None,
    quant_col_major=None,
    quant_tma_aligned=None,
    q_dcp_replicated=None,
):
    if (
        attn_metadata is not None
        and output is not None
        and output_scale is None
        and output_block_scale is None
        and q_dcp_replicated is None
        and os.environ.get("KERNVANE_PREFILL_MASKED_INT8_BITMAP") == "1"
        and getattr(self.impl, "is_sparse", False)
        and getattr(attn_metadata, "num_decode_tokens", None) == 0
        and getattr(attn_metadata, "num_actual_tokens", 0) > 0
        and not self._use_sparse_mha(attn_metadata)
    ):
        num_actual_toks = attn_metadata.num_actual_tokens
        compact_out = _attempt_int8_masked_prefill(
            self, q[:num_actual_toks, ...], kv_cache, attn_metadata
        )
        if compact_out is not None:
            output[:num_actual_toks, ...].copy_(compact_out)
            return output

    return _orig_forward_impl(
        self,
        q,
        k_c_normed,
        k_pe,
        kv_cache,
        attn_metadata,
        output,
        output_scale=output_scale,
        output_block_scale=output_block_scale,
        quant_group_size=quant_group_size,
        quant_scale_ue8m0=quant_scale_ue8m0,
        quant_col_major=quant_col_major,
        quant_tma_aligned=quant_tma_aligned,
        q_dcp_replicated=q_dcp_replicated,
    )


MLAAttention.forward_impl = _kernvane_forward_impl  # type: ignore[method-assign]
