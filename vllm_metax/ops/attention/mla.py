# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""MLA / Sparse MLA family operators and feature gates for MetaX C550.

Tensor-contract operators shared across MLA models (DeepSeek, GLM-5 Next, etc.):
- Native H=8/16 INT8 656B KV Sparse MLA (BF16 MMA and Hybrid INT8-QKt MMA)
- Native H=32/64 INT8 Paged MQA Logits for multi-step speculative decode (MTP next_n=1..5)
- Native xcore1000 Block-Skipping Masked INT8 MHA CTK64 Prefill
- Work-gated TP indexer row-sharding policy helpers
"""

from __future__ import annotations

from vllm_metax.ops._build import MASKED_MHA_CSRC, load_masked_mha_ctk64_ext
from vllm_metax.ops.c550_decode_ops import (
    MAX_SPARSE_MLA_INT8_TOKENS,
    can_use_sparse_mla_int8_decode,
    is_c550_mla_int8_decode_enabled,
    is_c550_mla_int8_nope_fast_enabled,
    is_c550_mla_int8_q_mma_enabled,
    try_sparse_mla_int8_decode,
)
from vllm_metax.ops.c550_int8_paged_mqa import (
    MAX_PAGED_MQA_ROWS,
    build_int8_paged_mqa_so,
    can_use_fast_int8_paged_mqa_logits,
    is_c550_fast_paged_mqa_enabled,
    try_fast_int8_paged_mqa_logits,
)
from vllm_metax.ops.c550_prefill_ops import (
    DEFAULT_INDEXER_TP_SHARD_MIN_ROWS_WORK_GATED,
    DEFAULT_INDEXER_TP_SHARD_MIN_WORK_PAIRS,
    DEFAULT_PREFILL_MASKED_INT8_MAX_CTX,
    get_indexer_tp_shard_min_work_pairs,
    get_prefill_masked_int8_max_ctx,
    is_auto_indexer_tp_shard_enabled,
    is_prefill_masked_int8_bitmap_enabled,
)

__all__ = [
    "DEFAULT_INDEXER_TP_SHARD_MIN_ROWS_WORK_GATED",
    "DEFAULT_INDEXER_TP_SHARD_MIN_WORK_PAIRS",
    "DEFAULT_PREFILL_MASKED_INT8_MAX_CTX",
    "MASKED_MHA_CSRC",
    "MAX_PAGED_MQA_ROWS",
    "MAX_SPARSE_MLA_INT8_TOKENS",
    "build_int8_paged_mqa_so",
    "can_use_fast_int8_paged_mqa_logits",
    "can_use_sparse_mla_int8_decode",
    "get_indexer_tp_shard_min_work_pairs",
    "get_prefill_masked_int8_max_ctx",
    "is_auto_indexer_tp_shard_enabled",
    "is_c550_fast_paged_mqa_enabled",
    "is_c550_mla_int8_decode_enabled",
    "is_c550_mla_int8_nope_fast_enabled",
    "is_c550_mla_int8_q_mma_enabled",
    "is_prefill_masked_int8_bitmap_enabled",
    "load_masked_mha_ctk64_ext",
    "try_fast_int8_paged_mqa_logits",
    "try_sparse_mla_int8_decode",
]
