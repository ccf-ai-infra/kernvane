# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Single source of truth for precision-sensitive KERNVANE fast paths.

Every ``KERNVANE_*`` environment variable in ``vllm_metax/`` and ``engine/``
must be registered here (either as a :class:`PrecisionPoint`, a master group
switch in :data:`MASTER_SWITCH_FLAGS`, or a non-precision operational flag in
:data:`NON_PRECISION_FLAGS`).  Enforced by
``tests/test_c550_precision_audit.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

VALID_RISK_LEVELS = frozenset({"quantization", "fp_reassoc", "layout_transfer"})
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    val = raw.strip().lower()
    if val in _TRUTHY:
        return True
    if val in _FALSY:
        return False
    return default


@dataclass(frozen=True)
class PrecisionPoint:
    """Declarative metadata for a precision-sensitive fast path."""

    point_id: str
    env_flag: str
    group: str
    risk_level: str
    default_enabled: bool
    fallback: str
    summary: str
    master_flags: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    min_cos: float | None = None
    max_abs_tol: float | None = None

    def is_effective_enabled(self, environ: Mapping[str, str] | None = None) -> bool:
        """Evaluate whether this fast path is active under ``environ``."""
        env = os.environ if environ is None else environ
        for master in self.master_flags:
            raw_master = env.get(master)
            if raw_master is not None and not _parse_bool(raw_master, True):
                return False

        raw = env.get(self.env_flag)
        if raw is not None:
            return _parse_bool(raw, self.default_enabled)

        for alias in self.aliases:
            raw_alias = env.get(alias)
            if raw_alias is not None and raw_alias.strip().lower() in (
                _TRUTHY | _FALSY
            ):
                return _parse_bool(raw_alias, self.default_enabled)

        return self.default_enabled


MASTER_SWITCH_FLAGS: dict[str, str] = {
    "KERNVANE_C550_FAST_DECODE_OPS": (
        "Global master switch for default-ON C550 decode kernels (0 disables all)."
    ),
    "KERNVANE_SAGE21_FAST_DECODE_OPS": (
        "Legacy alias for KERNVANE_C550_FAST_DECODE_OPS."
    ),
    "KERNVANE_C550_FAST_PREFILL_OPS": (
        "Global master switch for default-ON C550 prefill kernels (0 disables all)."
    ),
}

NON_PRECISION_FLAGS: dict[str, str] = {
    "KERNVANE_C550_AUTOTUNE_CONFIG": "Path override for C550 kernel autotune configs.",
    "KERNVANE_C550_INT8_PAGED_MQA_AUTO_BUILD": (
        "Allow JIT compilation of _c550_int8_paged_mqa."
    ),
    "KERNVANE_C550_INT8_PAGED_MQA_SO": (
        "Explicit path to prebuilt _c550_int8_paged_mqa.so."
    ),
    "KERNVANE_C550_MOE_KDA_AUTO_BUILD": "Allow JIT compilation of _c550_moe_kda_ops.",
    "KERNVANE_C550_MOE_KDA_SO": "Explicit path to prebuilt _c550_moe_kda_ops.so.",
    "KERNVANE_C550_PAGED_MQA_DEBUG": (
        "Enable one-shot debug logging for C550 INT8 paged MQA dispatch fallbacks."
    ),
    "KERNVANE_C550_PREFILL_OPS_AUTO_BUILD": (
        "Allow JIT compilation of _c550_prefill_ops."
    ),
    "KERNVANE_C550_PREFILL_OPS_SO": ("Explicit path to prebuilt _c550_prefill_ops.so."),
    "KERNVANE_C550_PREFILL_SP_MIN_TOKENS": (
        "Minimum prefill token count to activate Prefill-only Sequence Parallelism."
    ),
    "KERNVANE_C550_QWEN4_AUTO_BUILD": (
        "Allow on-demand compilation of C550 Qwen4/QSA/GDN native extensions."
    ),
    "KERNVANE_KERNELS_ENABLE": (
        "Enable optional bridge loader for standalone kernvane-kernels package."
    ),
    "KERNVANE_PREFILL_MASKED_INT8_SEG_K": (
        "KV segment length for native C550 segmented Masked MHA prefill."
    ),
    "KERNVANE_PREFILL_MASKED_INT8_MAX_UNIQ": (
        "Max compacted unique KV count before falling back to absorbed MQA."
    ),
    "KERNVANE_PRECISION_AUDIT": (
        "Enable precision diagnostics (manifest, layer_hash, shadow:<id|all>)."
    ),
    "KERNVANE_PRECISION_AUDIT_DIR": (
        "Directory for layer_hash and shadow JSONL trace outputs."
    ),
    "KERNVANE_PRECISION_AUDIT_MAX_STEPS": (
        "Optional step cap for layer_hash trace recording (default 0 = unlimited)."
    ),
    "KERNVANE_PRECISION_AUDIT_QUIET": (
        "Set to 1 to suppress the one-line startup precision manifest log."
    ),
}

_DECODE_MASTERS = (
    "KERNVANE_C550_FAST_DECODE_OPS",
    "KERNVANE_SAGE21_FAST_DECODE_OPS",
)
_PREFILL_MASTERS = ("KERNVANE_C550_FAST_PREFILL_OPS",)

PRECISION_POINTS: tuple[PrecisionPoint, ...] = (
    # --- MLA Attention & INT8 KV Cache ---
    PrecisionPoint(
        point_id="mla.int8_kv_656",
        env_flag="KERNVANE_SAGE21_INT8_KV_656",
        group="kv_cache",
        risk_level="quantization",
        default_enabled=False,
        fallback="FP8/BF16 KV cache (concat_and_cache_mla)",
        summary="Per-128-group symmetric INT8 656B MLA KV cache quantization.",
        min_cos=0.9995,
        max_abs_tol=0.05,
    ),
    PrecisionPoint(
        point_id="mla.int8_q_mma",
        env_flag="KERNVANE_C550_MLA_INT8_Q_MMA",
        group="decode",
        risk_level="quantization",
        default_enabled=True,
        master_flags=_DECODE_MASTERS,
        fallback="BF16 Q@K^T native sparse_mla_int8_decode or flash_mla_with_kvcache",
        summary="Per-128-dim dynamic INT8 Q quantization + INT8 MMA Q@K^T Sparse MLA.",
        min_cos=0.9995,
        max_abs_tol=0.05,
    ),
    PrecisionPoint(
        point_id="mla.int8_decode",
        env_flag="KERNVANE_C550_MLA_INT8_DECODE",
        group="decode",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_DECODE_MASTERS,
        aliases=("KERNVANE_C550_MLA_INT8_NOPE_FAST",),
        fallback="flash_mla_with_kvcache (64-head padded)",
        summary="Native H=8/16 C550 INT8 656B KV Sparse MLA split-KV kernel.",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    PrecisionPoint(
        point_id="mla.masked_int8_prefill",
        env_flag="KERNVANE_PREFILL_MASKED_INT8_BITMAP",
        group="prefill",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_PREFILL_MASTERS,
        aliases=("KERNVANE_PREFILL_MASKED_INT8_MAX_CTX",),
        fallback="Sparse MQA / FlashMLA prefill path",
        summary="INT8 656B KV masked bitmap MHA prefill kernel (capped by MAX_CTX).",
        min_cos=0.9998,
        max_abs_tol=0.02,
    ),
    PrecisionPoint(
        point_id="mla.masked_mha_native",
        env_flag="KERNVANE_SAGE21_MASKED_MHA",
        group="prefill",
        risk_level="fp_reassoc",
        default_enabled=False,
        aliases=(
            "KERNVANE_MASKED_MHA_COMPACT_CHUNK",
            "KERNVANE_MASKED_MHA_LONG",
        ),
        fallback="Standard sparse MQA / FlashMLA prefill",
        summary="Opt-in native block-skipping CTK64/CTA_Q128 Masked MHA prefill.",
        min_cos=0.9998,
        max_abs_tol=0.02,
    ),
    PrecisionPoint(
        point_id="mla.dense_2k",
        env_flag="KERNVANE_SAGE21_DENSE_MLA_2K",
        group="prefill",
        risk_level="fp_reassoc",
        default_enabled=False,
        fallback="Sparse FlashMLA prefill",
        summary="Opt-in dense causal FlashAttention fast path for <=2K prefix.",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    # --- MoE & GEMM ---
    PrecisionPoint(
        point_id="moe.w8a8_w2_sdot4",
        env_flag="KERNVANE_C550_FAST_MOE_W8A8_W2",
        group="moe",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_DECODE_MASTERS,
        fallback="mctlass_moe_gemm W8A8 w2",
        summary="Zero-padding active-block sdot4 W8A8 MoE w2 GEMM + topk weighting.",
        min_cos=0.9999,
        max_abs_tol=0.02,
    ),
    PrecisionPoint(
        point_id="moe.w8a8_w13_sdot4",
        env_flag="KERNVANE_C550_FAST_MOE_W8A8_W13",
        group="moe",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_DECODE_MASTERS,
        fallback="mctlass_moe_gemm W8A8 w13",
        summary="Zero-padding active-block sdot4 W8A8 MoE w13 GEMM.",
        min_cos=0.9999,
        max_abs_tol=0.02,
    ),
    PrecisionPoint(
        point_id="moe.fast_align",
        env_flag="KERNVANE_C550_FAST_MOE_ALIGN",
        group="moe",
        risk_level="layout_transfer",
        default_enabled=True,
        master_flags=_DECODE_MASTERS,
        fallback="Multi-kernel topk + moe_align_block_size + count_and_sort",
        summary="Fused single-launch MoE routing topk + block alignment.",
        min_cos=0.99999,
        max_abs_tol=1e-4,
    ),
    PrecisionPoint(
        point_id="moe.fast_sum",
        env_flag="KERNVANE_SAGE21_FAST_MOE_SUM",
        group="moe",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_PREFILL_MASTERS,
        fallback="PyTorch/vLLM moe_sum reduction",
        summary="Vectorized Triton top-8 MoE reduction (H=4096).",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    PrecisionPoint(
        point_id="moe.w4a8_a2",
        env_flag="KERNVANE_SAGE21_W4A8_A2",
        group="moe",
        risk_level="quantization",
        default_enabled=False,
        fallback="Standard BF16/W8A8 SwiGLU + MoE activation quant",
        summary="Opt-in fused SwiGLU + per-route symmetric INT8 quant for W4A8 MoE.",
        min_cos=0.999,
        max_abs_tol=0.05,
    ),
    PrecisionPoint(
        point_id="gemm.skinny_mma",
        env_flag="KERNVANE_C550_SKINNY_GEMM",
        group="decode",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_DECODE_MASTERS,
        fallback="mcBLAS skinny BF16 GEMM",
        summary="Native C550 MMA skinny GEMM for small-M router/gate projections.",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    # --- KDA Linear Attention ---
    PrecisionPoint(
        point_id="kda.fast_kkt",
        env_flag="KERNVANE_SAGE21_FAST_KDA_KKT",
        group="kda",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_PREFILL_MASTERS,
        fallback="Reference Triton intra_sub_inter + intra_sub_intra KKT kernels",
        summary="Balanced 10-pair Tensor-Core fused KDA KKT prefill kernel.",
        min_cos=0.9998,
        max_abs_tol=0.02,
    ),
    PrecisionPoint(
        point_id="kda.solve_tril",
        env_flag="KERNVANE_SAGE21_FAST_SOLVE_TRIL",
        group="kda",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_PREFILL_MASTERS,
        fallback="Reference FLA solve_tril Triton kernel",
        summary="Parallel 4-block 16x16 triangular inverse for KDA prefill.",
        min_cos=0.9998,
        max_abs_tol=0.02,
    ),
    PrecisionPoint(
        point_id="kda.fast_recurrent",
        env_flag="KERNVANE_C550_FAST_KDA_RECURRENT",
        group="kda",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_DECODE_MASTERS,
        fallback="Triton fused_recurrent_kda_fwd",
        summary="Native Wave64 C550 KDA recurrent decode kernel (K=128, V=128).",
        min_cos=0.9998,
        max_abs_tol=0.02,
    ),
    PrecisionPoint(
        point_id="kda.fast_bmm",
        env_flag="KERNVANE_C550_FAST_KDA_BMM",
        group="kda",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_DECODE_MASTERS,
        fallback="PyTorch/mcBLAS KDA batched GEMM",
        summary="Native C550 small-batch KDA BMM kernel.",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    # --- Norms & mHC ---
    PrecisionPoint(
        point_id="norm.rmsnorm_gated",
        env_flag="KERNVANE_C550_FAST_RMSNORM_GATED",
        group="decode",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_DECODE_MASTERS,
        aliases=("KERNVANE_SAGE21_FAST_RMSNORM_GATED",),
        fallback="Triton fused RMSNormGated",
        summary="Native C550 Wave64 D=128 BF16 gated RMSNorm.",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    PrecisionPoint(
        point_id="mhc.fast_decode",
        env_flag="KERNVANE_C550_FAST_MHC_DECODE",
        group="mhc",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_DECODE_MASTERS,
        fallback="TileLang/PyTorch mHC decode ops",
        summary="Native mxcc C550 mHC pre/post decode kernels.",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    PrecisionPoint(
        point_id="mhc.fast_prefill",
        env_flag="KERNVANE_SAGE21_FAST_MHC",
        group="mhc",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_PREFILL_MASTERS,
        fallback="Reference PyTorch/TileLang mHC prefill",
        summary="Fused Triton mHC post-update + cached BF16 prenorm GEMM.",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    # --- Indexer & Speculative Decode ---
    PrecisionPoint(
        point_id="indexer.auto_tp_shard",
        env_flag="KERNVANE_C550_AUTO_INDEXER_TP_SHARD",
        group="indexer",
        risk_level="layout_transfer",
        default_enabled=True,
        master_flags=_PREFILL_MASTERS,
        aliases=("KERNVANE_C550_INDEXER_TP_SHARD_MIN_WORK_PAIRS",),
        fallback="Replicated per-rank indexer scoring",
        summary="Auto TP row-sharded sparse indexer + AllGather_FC8 exchange.",
        min_cos=0.99999,
        max_abs_tol=1e-4,
    ),
    PrecisionPoint(
        point_id="indexer.kpool_dcp",
        env_flag="KERNVANE_SAGE21_KPOOL_DCP",
        group="indexer",
        risk_level="layout_transfer",
        default_enabled=False,
        fallback="Local KPool indexer without DCP exchange",
        summary="Opt-in KPool DCP fallback when CuteDSL is unavailable.",
        min_cos=0.99999,
        max_abs_tol=1e-4,
    ),
    PrecisionPoint(
        point_id="indexer.int8_paged_mqa_nextn",
        env_flag="KERNVANE_C550_FAST_PAGED_MQA_NEXTN",
        group="indexer",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_DECODE_MASTERS,
        fallback="DeepGEMM int8_paged_mqa_logits",
        summary="Native C550 Wave64 INT8 paged MQA logits kernel for next-N decoding.",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    # --- Qwen4 / QSA / GDN Native C550 Ops ---
    PrecisionPoint(
        point_id="qwen4.decode_ops",
        env_flag="KERNVANE_C550_QWEN4_OPS",
        group="decode",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_DECODE_MASTERS,
        fallback="Triton/PyTorch Qwen4 decode HC/GDN/MoE/MTP ops",
        summary="Native C550 Wave64 Qwen4 decode HC/GDN/MoE/MTP kernels.",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    PrecisionPoint(
        point_id="qsa.prefill_ops",
        env_flag="KERNVANE_C550_QSA_PREFILL_OPS",
        group="prefill",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_PREFILL_MASTERS,
        fallback="Triton QSA prefill / histogram TopK / prepare kernels",
        summary="Native C550 QSA prefill master toggle (MMA, hist TopK, prepare).",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    PrecisionPoint(
        point_id="qsa.sparse_mma",
        env_flag="KERNVANE_C550_QSA_SPARSE_MMA",
        group="prefill",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=(
            "KERNVANE_C550_FAST_PREFILL_OPS",
            "KERNVANE_C550_QSA_PREFILL_OPS",
        ),
        fallback="Triton sparse QSA prefill kernel",
        summary="Native C550 MMA sparse QSA prefill kernel.",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    PrecisionPoint(
        point_id="qsa.dense_mma",
        env_flag="KERNVANE_C550_QSA_DENSE_MMA",
        group="prefill",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=(
            "KERNVANE_C550_FAST_PREFILL_OPS",
            "KERNVANE_C550_QSA_PREFILL_OPS",
        ),
        fallback="Triton dense QSA prefill kernel",
        summary="Native C550 MMA dense causal QSA prefill kernel.",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    PrecisionPoint(
        point_id="qsa.topk_large",
        env_flag="KERNVANE_C550_QSA_TOPK_LARGE",
        group="prefill",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=(
            "KERNVANE_C550_FAST_PREFILL_OPS",
            "KERNVANE_C550_QSA_PREFILL_OPS",
        ),
        fallback="Triton QSA large-K histogram TopK kernel",
        summary="Native C550 large-context QSA histogram TopK kernel.",
        min_cos=1.0,
        max_abs_tol=0.0,
    ),
    PrecisionPoint(
        point_id="qsa.indexer_contig_fp16",
        env_flag="KERNVANE_C550_QSA_INDEXER_CONTIG_FP16",
        group="prefill",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=(
            "KERNVANE_C550_FAST_PREFILL_OPS",
            "KERNVANE_C550_QSA_PREFILL_OPS",
        ),
        fallback="Triton QSA indexer scoring kernel",
        summary="Native C550 contiguous FP16 QSA indexer prefill scoring kernel.",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    PrecisionPoint(
        point_id="qsa.indexer_mctlass",
        env_flag="KERNVANE_C550_QSA_INDEXER_MCTLASS",
        group="prefill",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=(
            "KERNVANE_C550_FAST_PREFILL_OPS",
            "KERNVANE_C550_QSA_PREFILL_OPS",
        ),
        fallback="Triton contiguous FP16 QSA indexer prefill kernel",
        summary=(
            "Native C550 MCTlass FP16 MQA + u16/tmax16 QSA indexer prefill kernel."
        ),
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    PrecisionPoint(
        point_id="hc.combine_norm_exact",
        env_flag="KERNVANE_C550_HC_COMBINE_NORM_EXACT",
        group="mhc",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_PREFILL_MASTERS,
        fallback="Triton/PyTorch HyperConnection combine + RMSNorm",
        summary="Native C550 exact HyperConnection combine + RMSNorm prefill kernel.",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    PrecisionPoint(
        point_id="qsa.decode_mma",
        env_flag="KERNVANE_C550_QSA_DECODE_MMA",
        group="decode",
        risk_level="quantization",
        default_enabled=True,
        master_flags=_DECODE_MASTERS,
        fallback="Triton QSA NVFP4/FP8 decode attention and indexer kernels",
        summary="Native C550 NVFP4 MQ MMA + FP8 MQA decode indexer kernels.",
        min_cos=0.9995,
        max_abs_tol=0.05,
    ),
    PrecisionPoint(
        point_id="gdn.prefill_ops",
        env_flag="KERNVANE_C550_GDN_PREFILL_OPS",
        group="prefill",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_PREFILL_MASTERS,
        fallback="Triton FLA GDN prefill chunk16 / F2 / WY kernels",
        summary="Native C550 GDN prefill chunk16 / F2 / WY fused kernels.",
        min_cos=0.9999,
        max_abs_tol=0.01,
    ),
    PrecisionPoint(
        point_id="mhc.prefill_fused_mma",
        env_flag="KERNVANE_C550_MHC_PREFILL_MMA",
        group="mhc",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_PREFILL_MASTERS + ("KERNVANE_SAGE21_FAST_MHC",),
        fallback="Triton _mhc_post_sqrsum_kernel + BF16 torch.matmul",
        summary=(
            "Native C550 wave64 Split-K MMA fused mHC post + sqrsum + prenorm "
            "GEMM (bit-exact residual_out, FP32 mixes)."
        ),
        min_cos=0.999999,
        max_abs_tol=1e-3,
    ),
    PrecisionPoint(
        point_id="mla.int8_prefill_nope_fast",
        env_flag="KERNVANE_C550_MLA_PREFILL_NOPE_FAST",
        group="mla",
        risk_level="quantization",
        default_enabled=True,
        master_flags=_PREFILL_MASTERS,
        fallback="sparse_mla_int8_656_decode_kernel (num_splits runtime path)",
        summary=(
            "Dedicated num_splits=1 NoPE INT8-QKt Sparse MLA prefill kernel "
            "(bit-exact vs sparse_mla_int8_decode I8_QKT, ~1.10x faster)."
        ),
        min_cos=0.9999,
        max_abs_tol=5e-2,
    ),
    PrecisionPoint(
        point_id="comm.prefill_sp",
        env_flag="KERNVANE_C550_PREFILL_SP",
        group="prefill",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_PREFILL_MASTERS,
        fallback="Replicated TP8 AllReduce across mHC/RMSNorm layers",
        summary=(
            "Prefill-only Sequence Parallelism (RS+AG around Attention/FFN so "
            "mHC and RMSNorm run on 1/TP token shards; bypassed on Decode/CG)."
        ),
        min_cos=0.99999,
        max_abs_tol=5e-3,
    ),
    PrecisionPoint(
        point_id="comm.prefill_sp_int8_ag",
        env_flag="KERNVANE_C550_PREFILL_SP_INT8_AG",
        group="prefill",
        risk_level="quantization",
        default_enabled=True,
        master_flags=_PREFILL_MASTERS + ("KERNVANE_C550_PREFILL_SP",),
        fallback="BF16 sp_all_gather before KDA in_proj and Dense MLP gate_up",
        summary=(
            "Native C550 per-token symmetric INT8+scale packed AllGather "
            "feeding W8A8 prequantized Linear kernels directly (zero extra quant)."
        ),
        min_cos=0.99999,
        max_abs_tol=5e-3,
    ),
    PrecisionPoint(
        point_id="spec_decode.mtp_local_argmax",
        env_flag="KERNVANE_MTP_LOCAL_ARGMAX",
        group="spec_decode",
        risk_level="fp_reassoc",
        default_enabled=True,
        master_flags=_DECODE_MASTERS,
        fallback="Distributed vocab AllGather + global argmax",
        summary="Local TP-sharded argmax + 8B AllGather for greedy MTP drafting.",
        min_cos=1.0,
        max_abs_tol=0.0,
    ),
)

PRECISION_REGISTRY: dict[str, PrecisionPoint] = {
    pt.point_id: pt for pt in PRECISION_POINTS
}

_MANIFEST_LOGGED = False


def get_precision_point(point_id: str) -> PrecisionPoint:
    """Return the registered :class:`PrecisionPoint` for ``point_id``."""
    return PRECISION_REGISTRY[point_id]


def all_registered_env_flags() -> frozenset[str]:
    """Return every ``KERNVANE_*`` env var known to the precision registry."""
    flags: set[str] = set(MASTER_SWITCH_FLAGS) | set(NON_PRECISION_FLAGS)
    for pt in PRECISION_POINTS:
        flags.add(pt.env_flag)
        flags.update(pt.master_flags)
        flags.update(pt.aliases)
    return frozenset(flags)


def build_manifest_records(
    environ: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Return machine-readable status records for all registered points."""
    env = os.environ if environ is None else environ
    records: list[dict[str, Any]] = []
    for pt in PRECISION_POINTS:
        active = pt.is_effective_enabled(env)
        records.append(
            {
                "point_id": pt.point_id,
                "env_flag": pt.env_flag,
                "group": pt.group,
                "risk_level": pt.risk_level,
                "active": active,
                "default_enabled": pt.default_enabled,
                "env_value": env.get(pt.env_flag),
                "min_cos": pt.min_cos,
                "max_abs_tol": pt.max_abs_tol,
                "fallback": pt.fallback,
            }
        )
    return records


def format_precision_manifest(
    environ: Mapping[str, str] | None = None,
    *,
    include_inactive: bool = False,
) -> str:
    """Format a compact startup precision manifest for logs and debugging."""
    env = os.environ if environ is None else environ
    records = build_manifest_records(env)
    active = [r for r in records if r["active"]]
    inactive = [r for r in records if not r["active"]]

    by_risk: dict[str, list[str]] = {
        "quantization": [],
        "fp_reassoc": [],
        "layout_transfer": [],
    }
    for rec in active:
        by_risk[rec["risk_level"]].append(rec["point_id"])

    audit_mode = env.get("KERNVANE_PRECISION_AUDIT", "").strip() or "off"
    lines = [
        (
            f"[Kernvane Precision Manifest] active={len(active)}/{len(records)} "
            f"audit={audit_mode} | "
            f"quantization({len(by_risk['quantization'])})="
            f"{','.join(by_risk['quantization']) or 'none'} | "
            f"fp_reassoc({len(by_risk['fp_reassoc'])})="
            f"{','.join(by_risk['fp_reassoc']) or 'none'} | "
            f"layout({len(by_risk['layout_transfer'])})="
            f"{','.join(by_risk['layout_transfer']) or 'none'}"
        )
    ]
    if include_inactive:
        lines.append(
            "  inactive=" + (",".join(r["point_id"] for r in inactive) or "none")
        )
    return "\n".join(lines)


def log_precision_manifest_once(
    environ: Mapping[str, str] | None = None,
) -> None:
    """Emit the startup precision manifest once on rank 0 (zero overhead)."""
    global _MANIFEST_LOGGED
    if _MANIFEST_LOGGED:
        return
    env = os.environ if environ is None else environ
    if _parse_bool(env.get("KERNVANE_PRECISION_AUDIT_QUIET"), False):
        _MANIFEST_LOGGED = True
        return
    local_rank = env.get("LOCAL_RANK", env.get("RANK", "0")).strip()
    if local_rank not in ("", "0"):
        _MANIFEST_LOGGED = True
        return
    audit_raw = env.get("KERNVANE_PRECISION_AUDIT", "").strip().lower()
    verbose = "manifest" in audit_raw
    logger.info(format_precision_manifest(env, include_inactive=verbose))
    _MANIFEST_LOGGED = True
