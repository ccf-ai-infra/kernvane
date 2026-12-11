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
import json
import os
from pathlib import Path
from typing import Any

import torch

_EXT: Any = None
_EXT_TRIED: bool = False
_TUNED_CFG: dict[str, int] | None = None

MAX_DECODE_M = 32
MAX_GATE_LINEAR_M = 64
MAX_RMSNORM_H = 8192
MAX_SILU_D = 8192


def is_c550_fast_decode_ops_enabled() -> bool:
    """Return True unless explicitly disabled via ``KERNVANE_C550_FAST_DECODE_OPS=0``."""
    val = os.environ.get("KERNVANE_C550_FAST_DECODE_OPS", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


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


def get_decode_ops_ext() -> Any | None:
    """Return the compiled C550 decode ops extension if available."""
    global _EXT, _EXT_TRIED
    if _EXT_TRIED:
        return _EXT
    _EXT_TRIED = True
    for mod_name in (
        "vllm_metax.ops._c550_decode_ops",
        "vllm_metax.models.glm5next.metax._sage21_decode_ops",
    ):
        try:
            _EXT = importlib.import_module(mod_name)
            return _EXT
        except ImportError:
            continue
    _EXT = None
    return None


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
    limit: float,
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
