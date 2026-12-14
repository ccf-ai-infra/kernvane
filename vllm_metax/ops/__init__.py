# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Model-agnostic MetaX C550 custom operators organized by capability domain.

Domain layout:
- ``vllm_metax.ops.attention.mla``: MLA / Sparse MLA decode & masked INT8 prefill
- ``vllm_metax.ops.attention.linear``: Linear attention (KDA / GDN) kernels & flags
- ``vllm_metax.ops.moe``: W8A8 sdot4 MoE GEMM, align, router gate linear, moe_sum
- ``vllm_metax.ops.primitives``: RMSNorm, SwiGLU+INT8, FusedRMSNormGated, mHC, skinny GEMV
- ``vllm_metax.ops._build``: Unified SHA-256 source-hash verification & build CLI

Legacy phase-named modules (``c550_decode_ops``, ``c550_moe_kda_ops``,
``c550_prefill_ops``) remain fully supported for backward compatibility.
"""
