# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Generic MetaX C550 wave64 small-batch Decode ops for all vLLM models.

Enabled by default on MetaX C550 whenever the native extension is available,
with strict shape guards (small decode batch ``M <= 32``) so large-M prefill
batches transparently fall back to the standard high-throughput kernels.

Set ``KERNVANE_C550_FAST_DECODE_OPS=0`` to disable globally.
Optional per-shape ``block_threads`` dispatch table can be provided via
``KERNVANE_C550_AUTOTUNE_CONFIG=/path/to/config.json``.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import os
from pathlib import Path
from typing import Any

import torch

from kernvane_kernels.runtime import c550_build as _c550_build

logger = logging.getLogger(__name__)

CSRC_DIR = _c550_build.C550_CSRC_DIR
CSRC_PATH = _c550_build.DECODE_OPS_CSRC

_EXT: Any = None
_EXT_TRIED: bool = False
_TUNED_CFG: dict[str, int] | None = None

MAX_DECODE_M = 32
MAX_GATE_LINEAR_M = 64
MAX_RMSNORM_H = 8192
MAX_SILU_D = 8192
MAX_SPARSE_MLA_INT8_TOKENS = 65535
MAX_FAST_MOE_ALIGN_EXPERTS = 512
MAX_FAST_MOE_ALIGN_ELEMS = 1024
MAX_FAST_MOE_ALIGN_BLOCK_SIZE = 64
# On MetaX C550, fast_mhc_post_mma_h beats both TileLang+MacaHcPrenormGemm
# (2.8x-5.9x) and mhc_prefill_mma (1.4x-3.5x) up through M=256 on both
# H=4096 and H=5120, eliminating the M in (64, 256) fallback dead zone.
MAX_FAST_MHC_DECODE_M = 256
MAX_SKINNY_GEMM_M = 4
MAX_SKINNY_GEMM_N = 2048


def _env_flag_enabled(name: str, default: str = "1") -> bool:
    val = os.environ.get(name, default).strip().lower()
    return val not in ("0", "false", "no", "off")


def is_c550_fast_decode_ops_enabled() -> bool:
    """Return True unless explicitly disabled via ``KERNVANE_C550_FAST_DECODE_OPS=0``."""
    return _env_flag_enabled("KERNVANE_C550_FAST_DECODE_OPS", "1")


def is_c550_mla_int8_decode_enabled() -> bool:
    """Return True when native H=8/16 INT8 656B KV Sparse MLA kernel is enabled."""
    return is_c550_fast_decode_ops_enabled() and _env_flag_enabled(
        "KERNVANE_C550_MLA_INT8_DECODE", "1"
    )


def is_c550_mla_int8_nope_fast_enabled() -> bool:
    """Return True when high-occupancy NoPE BN=16 Sparse MLA kernel is enabled."""
    return is_c550_mla_int8_decode_enabled() and _env_flag_enabled(
        "KERNVANE_C550_MLA_INT8_NOPE_FAST", "1"
    )


def is_c550_mla_int8_q_mma_enabled() -> bool:
    """Return True when hybrid INT8-MMA Q@K^T + BF16-MMA P@V is enabled."""
    return is_c550_mla_int8_decode_enabled() and _env_flag_enabled(
        "KERNVANE_C550_MLA_INT8_Q_MMA", "1"
    )


def is_c550_fast_moe_align_enabled() -> bool:
    """Return True when single-CTA wave64 MoE align kernel is enabled."""
    return is_c550_fast_decode_ops_enabled() and _env_flag_enabled(
        "KERNVANE_C550_FAST_MOE_ALIGN", "1"
    )


def is_c550_fast_mhc_decode_enabled() -> bool:
    """Return True when native SK=64 MMA mHC decode kernel is enabled."""
    return is_c550_fast_decode_ops_enabled() and _env_flag_enabled(
        "KERNVANE_C550_FAST_MHC_DECODE", "1"
    )


def is_c550_skinny_gemm_enabled() -> bool:
    """Return True when opt-in wave64 skinny BF16/W8A8 GEMV (M<=4) is enabled."""
    return is_c550_fast_decode_ops_enabled() and _env_flag_enabled(
        "KERNVANE_C550_SKINNY_GEMM", "0"
    )


def _load_tuned_config() -> dict[str, int]:
    global _TUNED_CFG
    if _TUNED_CFG is not None:
        return _TUNED_CFG
    cfg_path = os.environ.get("KERNVANE_C550_AUTOTUNE_CONFIG", "")
    if cfg_path and Path(cfg_path).is_file():
        raw = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        _TUNED_CFG = {str(k): int(v) for k, v in raw.items()}
    else:
        _TUNED_CFG = {}
    return _TUNED_CFG


def select_block_threads(op_name: str, shape_key: str, default: int = 256) -> int:
    cfg = _load_tuned_config()
    return cfg.get(f"{op_name}:{shape_key}", cfg.get(op_name, default))


def _get_build_helper() -> Any | None:
    return _c550_build


def _try_load_cached_decode_ext(build_helper: Any) -> Any | None:
    if not CSRC_PATH.is_file():
        return None
    src_hash = build_helper.compute_sources_sha256([CSRC_PATH])
    cache_dir = build_helper.get_kernvane_cache_dir("c550_decode") / src_hash
    if not cache_dir.is_dir():
        return None
    for so_file in sorted(cache_dir.glob("_c550_decode_ops*.so")):
        spec = importlib.util.spec_from_file_location("_c550_decode_ops", so_file)
        if spec is None or spec.loader is None:
            continue
        try:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        except Exception as exc:
            logger.warning("Failed to load cached extension %s: %s", so_file, exc)
    return None


def get_decode_ops_ext() -> Any | None:
    """Return the compiled C550 decode ops extension if available.

    Prefers a source-hash-verified extension over any stale prebuilt ``.so``.
    """
    global _EXT, _EXT_TRIED
    if _EXT_TRIED:
        return _EXT
    _EXT_TRIED = True

    build_helper = _get_build_helper()
    stale_fallback: Any = None

    for mod_name in (
        "kernvane_kernels.ops._c550_decode_ops",
        "vllm_metax.ops._c550_decode_ops",
        "vllm_metax.models.glm5next.metax._sage21_decode_ops",
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        mod_file = getattr(mod, "__file__", None)
        if build_helper is not None and mod_file and CSRC_PATH.is_file():
            fresh, reason = build_helper.check_prebuilt_so_freshness(
                Path(mod_file), [CSRC_PATH]
            )
            if not fresh:
                logger.warning(
                    "Prebuilt decode extension %s is stale (%s). "
                    "Rebuild with: python -m vllm_metax.ops._build --decode --install",
                    mod_file,
                    reason,
                )
                if stale_fallback is None:
                    stale_fallback = mod
                continue
        _EXT = mod
        logger.info("C550 decode: prebuilt %s", mod_name)
        return _EXT

    if build_helper is not None:
        cached = _try_load_cached_decode_ext(build_helper)
        if cached is not None:
            _EXT = cached
            logger.info("C550 decode: source cache %s", cached.__file__)
            return _EXT

    _EXT = stale_fallback
    logger.info("C550 decode: %s", "stale prebuilt" if _EXT is not None else "fallback")
    return _EXT


def can_use_rmsnorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    residual: torch.Tensor | None = None,
) -> bool:
    if (
        weight is None
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.ndim != 2
        or not x.is_contiguous()
        or not weight.is_contiguous()
    ):
        return False
    m, h = x.shape
    if m < 1 or m > MAX_DECODE_M or h > MAX_RMSNORM_H or (h % 8 != 0):
        return False
    return residual is None or (
        residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.shape == x.shape
        and residual.is_contiguous()
    )


def try_rmsnorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """Run C550 wave64 RMSNorm (or fused add+RMSNorm) if eligible, else None."""
    if not is_c550_fast_decode_ops_enabled():
        return None
    if not can_use_rmsnorm_bf16(x, weight, residual):
        return None
    ext = get_decode_ops_ext()
    if ext is None:
        return None
    assert weight is not None
    m, h = x.shape
    if residual is not None:
        fn = getattr(ext, "fused_add_rmsnorm_bf16", None)
        if fn is None:
            return None
        bt = select_block_threads("fused_add_rmsnorm_bf16", f"M={m},H={h}")
        fn(x, residual, weight, float(eps), bt)
        return x, residual
    fn = getattr(ext, "rmsnorm_bf16", None)
    if fn is None:
        return None
    bt = select_block_threads("rmsnorm_bf16", f"M={m},H={h}")
    return fn(x, weight, float(eps), bt)


def can_use_silu_and_mul_bf16(gate_up: torch.Tensor) -> bool:
    if (
        not gate_up.is_cuda
        or gate_up.dtype != torch.bfloat16
        or gate_up.ndim != 2
        or not gate_up.is_contiguous()
    ):
        return False
    m, two_d = gate_up.shape
    d = two_d // 2
    return (
        1 <= m <= MAX_DECODE_M and (two_d % 2 == 0) and d <= MAX_SILU_D and (d % 8 == 0)
    )


def try_silu_and_mul_bf16(gate_up: torch.Tensor) -> torch.Tensor | None:
    """Run C550 wave64 SiluAndMul (BF16) if eligible, else None."""
    if not is_c550_fast_decode_ops_enabled():
        return None
    if not can_use_silu_and_mul_bf16(gate_up):
        return None
    ext = get_decode_ops_ext()
    if ext is None:
        return None
    fn = getattr(ext, "silu_and_mul_bf16", None)
    if fn is None:
        return None
    m, two_d = gate_up.shape
    bt = select_block_threads("silu_and_mul_bf16", f"M={m},D={two_d // 2}")
    return fn(gate_up, bt)


def can_use_gate_linear_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
    no_bias: bool = True,
) -> bool:
    return (
        no_bias
        and out_dtype == torch.float32
        and x.is_cuda
        and weight.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.ndim == 2
        and weight.ndim == 2
        and weight.is_contiguous()
        and 1 <= x.shape[0] <= MAX_GATE_LINEAR_M
        and x.shape[1] == weight.shape[1]
        and (x.shape[1] & 7) == 0
    )


def try_gate_linear_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
    no_bias: bool = True,
    block_threads: int | None = None,
) -> torch.Tensor | None:
    """Run C550 BF16->FP32 router linear (GEMV / MMA Split-K) if eligible."""
    if not is_c550_fast_decode_ops_enabled():
        return None
    if not can_use_gate_linear_fp32(x, weight, out_dtype=out_dtype, no_bias=no_bias):
        return None
    return fused_gate_linear_fp32(x, weight, block_threads=block_threads)


def fused_gate_linear_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    block_threads: int | None = None,
) -> torch.Tensor | None:
    ext = get_decode_ops_ext()
    if ext is None:
        return None
    bt = (
        block_threads
        if block_threads is not None
        else select_block_threads(
            "gate_linear", f"M={x.shape[0]},N={weight.shape[0]},K={x.shape[1]}"
        )
    )
    return ext.fused_gate_linear_fp32(x.contiguous(), weight, bt)


def fused_silu_mul_clamp_int8_quant(
    gate_up: torch.Tensor,
    limit: float = 0.0,
    block_threads: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    ext = get_decode_ops_ext()
    if ext is None:
        return None
    d = gate_up.shape[1] // 2
    bt = (
        block_threads
        if block_threads is not None
        else select_block_threads("silu_int8", f"M={gate_up.shape[0]},D={d}")
    )
    return ext.fused_silu_mul_clamp_int8_quant(gate_up.contiguous(), float(limit), bt)


def fused_rmsnorm_int8_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    block_threads: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    ext = get_decode_ops_ext()
    if ext is None:
        return None
    bt = (
        block_threads
        if block_threads is not None
        else select_block_threads("rmsnorm_int8", f"M={x.shape[0]},H={x.shape[1]}")
    )
    return ext.fused_rmsnorm_int8_quant(x.contiguous(), weight, float(eps), bt)


def can_use_fused_add_rmsnorm_int8_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
) -> bool:
    return (
        x.is_cuda
        and residual.is_cuda
        and weight.is_cuda
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.ndim == 2
        and residual.shape == x.shape
        and weight.ndim == 1
        and weight.shape[0] == x.shape[1]
        and x.is_contiguous()
        and residual.is_contiguous()
        and weight.is_contiguous()
        and x.shape[1] <= MAX_RMSNORM_H
        and (x.shape[1] % 8 == 0)
    )


def fused_add_rmsnorm_int8_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """3-in-1 in-place residual add + RMSNorm + dynamic symmetric INT8 quant."""
    ext = get_decode_ops_ext()
    if ext is None:
        return None
    fn = getattr(ext, "fused_add_rmsnorm_int8_quant", None)
    if fn is None:
        return None
    return fn(x.contiguous(), residual, weight.contiguous(), float(eps))


def try_fused_add_rmsnorm_int8_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not is_c550_fast_decode_ops_enabled():
        return None
    if not can_use_fused_add_rmsnorm_int8_quant(x, residual, weight):
        return None
    return fused_add_rmsnorm_int8_quant(x, residual, weight, eps)


def can_use_skinny_bf16_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> bool:
    if (
        not x.is_cuda
        or not weight.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.ndim != 2
        or weight.ndim != 2
        or not x.is_contiguous()
        or not weight.is_contiguous()
    ):
        return False
    m, k = x.shape
    n, wk = weight.shape
    if (
        m < 1
        or m > MAX_SKINNY_GEMM_M
        or k != wk
        or (k % 8 != 0)
        or n < 1
        or n > MAX_SKINNY_GEMM_N
    ):
        return False
    if bias is not None and (
        not bias.is_cuda
        or bias.dtype != torch.bfloat16
        or bias.shape != (n,)
        or not bias.is_contiguous()
    ):
        return False
    return residual is None or (
        residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.shape == (m, n)
        and residual.is_contiguous()
    )


def try_skinny_bf16_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run wave64 skinny BF16 GEMV (+bias+residual) for M<=4, small N."""
    if not is_c550_skinny_gemm_enabled():
        return None
    if not can_use_skinny_bf16_gemm(x, weight, bias=bias, residual=residual):
        return None
    ext = get_decode_ops_ext()
    if ext is None:
        return None
    fn = getattr(ext, "skinny_bf16_gemm", None)
    if fn is None:
        return None
    return fn(x, weight, bias, residual)


def can_use_skinny_w8a8_gemm(
    x_i8: torch.Tensor,
    w_i8: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> bool:
    if (
        not x_i8.is_cuda
        or not w_i8.is_cuda
        or not x_scale.is_cuda
        or not w_scale.is_cuda
        or x_i8.dtype != torch.int8
        or w_i8.dtype != torch.int8
        or x_scale.dtype != torch.float32
        or w_scale.dtype != torch.float32
        or x_i8.ndim != 2
        or w_i8.ndim != 2
        or not x_i8.is_contiguous()
        or not w_i8.is_contiguous()
        or not x_scale.is_contiguous()
        or not w_scale.is_contiguous()
    ):
        return False
    m, k = x_i8.shape
    n, wk = w_i8.shape
    if (
        m < 1
        or m > MAX_SKINNY_GEMM_M
        or k != wk
        or (k % 16 != 0)
        or n < 1
        or n > MAX_SKINNY_GEMM_N
        or x_scale.numel() != m
        or w_scale.numel() != n
    ):
        return False
    if bias is not None and (
        not bias.is_cuda
        or bias.dtype != torch.bfloat16
        or bias.shape != (n,)
        or not bias.is_contiguous()
    ):
        return False
    return residual is None or (
        residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.shape == (m, n)
        and residual.is_contiguous()
    )


def try_skinny_w8a8_gemm(
    x_i8: torch.Tensor,
    w_i8: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run wave64 skinny W8A8 INT8 GEMV (+bias+residual) for M<=4, small N."""
    if not is_c550_skinny_gemm_enabled():
        return None
    if not can_use_skinny_w8a8_gemm(
        x_i8, w_i8, x_scale, w_scale, bias=bias, residual=residual
    ):
        return None
    ext = get_decode_ops_ext()
    if ext is None:
        return None
    fn = getattr(ext, "skinny_w8a8_gemm", None)
    if fn is None:
        return None
    return fn(x_i8, w_i8, x_scale, w_scale, bias, residual)


def can_use_sparse_mla_int8_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    has_rope: bool = True,
) -> bool:
    valid_head_dim = q.size(3) == 576 or (not has_rope and q.size(3) == 512)
    return (
        q.is_cuda
        and kv_cache.is_cuda
        and topk_indices.is_cuda
        and q.ndim == 4
        and kv_cache.ndim >= 2
        and topk_indices.ndim == 3
        and q.dtype == torch.bfloat16
        and topk_indices.dtype == torch.int32
        and q.size(2) in (8, 16)
        and valid_head_dim
        and kv_cache.size(-1) == 656
        and topk_indices.size(0) == q.size(0)
        and topk_indices.size(1) in (1, q.size(1))
        and 1 <= q.size(0) * q.size(1) <= MAX_SPARSE_MLA_INT8_TOKENS
    )


def try_sparse_mla_int8_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    num_splits_override: int = 0,
    *,
    has_rope: bool = True,
    shared_indices: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run native H=8/16 INT8 656B KV Sparse MLA kernel if eligible, else None."""
    if not is_c550_mla_int8_decode_enabled():
        return None
    if not can_use_sparse_mla_int8_decode(q, kv_cache, topk_indices, has_rope=has_rope):
        return None
    ext = get_decode_ops_ext()
    if ext is None:
        return None
    fn = getattr(ext, "sparse_mla_int8_decode", None)
    if fn is None:
        return None
    use_nope_fast = (not has_rope) and is_c550_mla_int8_nope_fast_enabled()
    use_i8_q_mma = is_c550_mla_int8_q_mma_enabled()
    if use_i8_q_mma:
        try:
            return fn(
                q.contiguous(),
                kv_cache.contiguous(),
                topk_indices.contiguous(),
                float(softmax_scale),
                int(num_splits_override),
                use_nope_fast,
                True,
                bool(shared_indices),
            )
        except TypeError:
            pass
        if topk_indices.size(1) == q.size(1):
            try:
                return fn(
                    q.contiguous(),
                    kv_cache.contiguous(),
                    topk_indices.contiguous(),
                    float(softmax_scale),
                    int(num_splits_override),
                    use_nope_fast,
                    True,
                )
            except TypeError:
                pass
    if use_nope_fast:
        try:
            return fn(
                q.contiguous(),
                kv_cache.contiguous(),
                topk_indices.contiguous(),
                float(softmax_scale),
                int(num_splits_override),
                True,
            )
        except TypeError:
            # Older compiled extension without use_nope_fast parameter.
            if q.size(3) != 576:
                return None
    elif q.size(3) != 576:
        return None
    return fn(
        q.contiguous(),
        kv_cache.contiguous(),
        topk_indices.contiguous(),
        float(softmax_scale),
        int(num_splits_override),
    )


def can_use_fast_moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    expert_map: torch.Tensor | None = None,
    scatter_idx: torch.Tensor | None = None,
) -> bool:
    return (
        expert_map is None
        and scatter_idx is None
        and topk_ids.is_cuda
        and sorted_token_ids.is_cuda
        and experts_ids.is_cuda
        and num_tokens_post_pad.is_cuda
        and topk_ids.dtype in (torch.int32, torch.int64)
        and sorted_token_ids.dtype == torch.int32
        and experts_ids.dtype == torch.int32
        and num_tokens_post_pad.dtype == torch.int32
        and sorted_token_ids.is_contiguous()
        and experts_ids.is_contiguous()
        and num_tokens_post_pad.is_contiguous()
        and 0 < num_experts <= MAX_FAST_MOE_ALIGN_EXPERTS
        and 0 < block_size <= MAX_FAST_MOE_ALIGN_BLOCK_SIZE
        and 0 <= topk_ids.numel() <= MAX_FAST_MOE_ALIGN_ELEMS
    )


def try_fast_moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    expert_map: torch.Tensor | None = None,
    scatter_idx: torch.Tensor | None = None,
) -> bool:
    """Run single-CTA wave64 MoE align kernel if eligible; return True if handled."""
    if not is_c550_fast_moe_align_enabled():
        return False
    if not can_use_fast_moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        expert_map=expert_map,
        scatter_idx=scatter_idx,
    ):
        return False
    ext = get_decode_ops_ext()
    if ext is None:
        return False
    fn = getattr(ext, "fast_moe_align_block_size", None)
    if fn is None:
        return False
    fn(
        topk_ids.contiguous(),
        int(num_experts),
        int(block_size),
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
    )
    return True


def can_use_fast_mhc_post_mma_sk64(
    comb_res_mix: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    x_in: torch.Tensor,
    fn: torch.Tensor,
    *,
    num_tokens: int,
    hc_mult: int,
    hidden_size: int,
    mix_size: int,
) -> bool:
    return (
        1 <= num_tokens <= MAX_FAST_MHC_DECODE_M
        and hc_mult == 4
        and hidden_size in (4096, 5120)
        and mix_size == 24
        and comb_res_mix.shape
        in ((num_tokens, hc_mult**2), (num_tokens, hc_mult, hc_mult))
        and residual_in.shape == (num_tokens, hc_mult, hidden_size)
        and post_layer_mix.shape == (num_tokens, hc_mult)
        and x_in.shape == (num_tokens, hidden_size)
        and fn.shape == (mix_size, hc_mult * hidden_size)
        and comb_res_mix.is_cuda
        and residual_in.is_cuda
        and post_layer_mix.is_cuda
        and x_in.is_cuda
        and fn.is_cuda
        and comb_res_mix.dtype == torch.float32
        and post_layer_mix.dtype == torch.float32
        and fn.dtype == torch.float32
        and residual_in.dtype == torch.bfloat16
        and x_in.dtype == torch.bfloat16
    )


def try_fast_mhc_post_mma_sk64(
    comb_res_mix: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    x_in: torch.Tensor,
    fn: torch.Tensor,
    *,
    num_tokens: int,
    hc_mult: int,
    hidden_size: int,
    mix_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run native SK=64 MMA mHC Post+Sqrsum+Prenorm kernel if eligible, else None."""
    if not is_c550_fast_mhc_decode_enabled():
        return None
    if not can_use_fast_mhc_post_mma_sk64(
        comb_res_mix,
        residual_in,
        post_layer_mix,
        x_in,
        fn,
        num_tokens=num_tokens,
        hc_mult=hc_mult,
        hidden_size=hidden_size,
        mix_size=mix_size,
    ):
        return None
    ext = get_decode_ops_ext()
    if ext is None:
        return None
    kernel_fn = getattr(ext, "fast_mhc_post_mma_h", None)
    if kernel_fn is None:
        if hidden_size != 4096:
            return None
        kernel_fn = getattr(ext, "fast_mhc_post_mma_sk64", None)
    if kernel_fn is None:
        return None
    return kernel_fn(
        comb_res_mix.contiguous(),
        residual_in.contiguous(),
        post_layer_mix.contiguous(),
        x_in.contiguous(),
        fn.contiguous(),
    )


def try_fast_dsv4_topk_softplus_sqrt(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor | None,
    topk: int,
    renormalize: bool,
    indices_dtype: torch.dtype,
    routed_scaling_factor: float,
    *,
    is_padding: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run native Wave64 DeepSeek-V4(.1) sqrtsoftplus+bias Top-K router if eligible."""
    if not is_c550_fast_decode_ops_enabled():
        return None
    if (
        not renormalize
        or correction_bias is None
        or not gating_output.is_cuda
        or gating_output.dim() != 2
        or gating_output.dtype != torch.float32
        or correction_bias.dtype != torch.float32
        or indices_dtype not in (torch.int32, torch.int64)
        or (gating_output.shape[1], topk) not in ((384, 6), (256, 6), (128, 3))
        or correction_bias.shape != (gating_output.shape[1],)
    ):
        return None
    if is_padding is not None and (
        not is_padding.is_cuda
        or is_padding.dtype != torch.bool
        or is_padding.shape != (gating_output.shape[0],)
    ):
        return None
    if (
        bias_vl is not None
        and image_sentinel_lo > 0
        and (
            input_ids is None
            or not input_ids.is_cuda
            or input_ids.dtype not in (torch.int32, torch.int64)
            or not bias_vl.is_cuda
            or bias_vl.dtype != torch.float32
            or bias_vl.shape != (gating_output.shape[1],)
        )
    ):
        return None
    ext = get_decode_ops_ext()
    if ext is None:
        return None
    fn = getattr(ext, "fast_dsv4_topk_softplus_sqrt", None)
    if fn is None:
        return None
    return fn(
        gating_output.contiguous(),
        correction_bias.contiguous(),
        int(topk),
        float(routed_scaling_factor),
        indices_dtype == torch.int64,
        is_padding.contiguous() if is_padding is not None else None,
        input_ids.contiguous() if input_ids is not None else None,
        bias_vl.contiguous() if bias_vl is not None else None,
        int(image_sentinel_lo),
    )


def can_use_fused_dsv4_gate_topk(
    x: torch.Tensor,
    weight: torch.Tensor,
    topk: int,
) -> bool:
    """Return True if x/weight are eligible for fused Gate+Reduce+TopK."""
    if not is_c550_fast_decode_ops_enabled():
        return False
    num_experts = int(weight.shape[0])
    max_m = 64 if num_experts >= 256 else 32
    if not (
        x.is_cuda
        and weight.is_cuda
        and x.dim() == 2
        and weight.dim() == 2
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and 1 <= x.shape[0] <= max_m
        and x.shape[1] == weight.shape[1]
        and x.shape[1] % 256 == 0
        and x.shape[1] >= 2048
        and (num_experts, topk) in ((384, 6), (256, 6), (128, 3))
    ):
        return False
    ext = get_decode_ops_ext()
    return ext is not None and hasattr(ext, "fused_dsv4_gate_topk_softplus_sqrt")


def try_fused_dsv4_gate_topk_softplus_sqrt(
    x: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor | None,
    topk: int,
    renormalize: bool,
    indices_dtype: torch.dtype,
    routed_scaling_factor: float,
    *,
    is_padding: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run fused GateLinear MMA + Split-K Reduce + sqrtsoftplus Top-K."""
    if (
        not renormalize
        or correction_bias is None
        or correction_bias.dtype != torch.float32
        or indices_dtype not in (torch.int32, torch.int64)
        or correction_bias.shape != (weight.shape[0],)
        or not can_use_fused_dsv4_gate_topk(x, weight, topk)
    ):
        return None
    if is_padding is not None and (
        not is_padding.is_cuda
        or is_padding.dtype != torch.bool
        or is_padding.shape != (x.shape[0],)
    ):
        return None
    if (
        bias_vl is not None
        and image_sentinel_lo > 0
        and (
            input_ids is None
            or not input_ids.is_cuda
            or input_ids.dtype not in (torch.int32, torch.int64)
            or not bias_vl.is_cuda
            or bias_vl.dtype != torch.float32
            or bias_vl.shape != (weight.shape[0],)
        )
    ):
        return None
    ext = get_decode_ops_ext()
    if ext is None:
        return None
    fn = getattr(ext, "fused_dsv4_gate_topk_softplus_sqrt", None)
    if fn is None:
        return None
    return fn(
        x.contiguous(),
        weight.contiguous(),
        correction_bias.contiguous(),
        int(topk),
        float(routed_scaling_factor),
        indices_dtype == torch.int64,
        is_padding.contiguous() if is_padding is not None else None,
        input_ids.contiguous() if input_ids is not None else None,
        bias_vl.contiguous() if bias_vl is not None else None,
        int(image_sentinel_lo),
    )
