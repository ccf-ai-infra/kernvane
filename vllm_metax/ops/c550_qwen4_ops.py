# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Qwen4 engine bindings. Tensor-only kernels live in kernvane-kernels."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from vllm_metax import envs as metax_envs
from vllm_metax.ops._kernvane_kernels import load_kernvane_submodule

_TARGET = load_kernvane_submodule("kernvane_kernels.ops.c550_qwen4_ops")
# The primary extension getter is imported directly by model and sampling code.
get_qwen4_c550_ops: Callable[[], Any | None] = _TARGET.get_qwen4_c550_ops


def __getattr__(name: str) -> Any:
    # Reuse the loader, extension cache and guards; do not mutate the kernel module.
    return getattr(_TARGET, name)


try:
    from vllm.utils.torch_utils import direct_register_custom_op
except ModuleNotFoundError as exc:
    if exc.name != "vllm":
        raise
    # Source-only tooling may inspect the native guards without an engine.
    direct_register_custom_op = None  # type: ignore[assignment]


def _c550_gemma_rmsnorm_bf16_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    del weight, eps
    return torch.empty_like(x)


if direct_register_custom_op is not None:
    direct_register_custom_op(
        op_name="mx_c550_gemma_rmsnorm_bf16",
        op_func=_TARGET.gemma_rmsnorm_bf16_c550,
        fake_impl=_c550_gemma_rmsnorm_bf16_fake,
    )


def gemma_rmsnorm_bf16_c550(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    if direct_register_custom_op is not None:
        return torch.ops.vllm.mx_c550_gemma_rmsnorm_bf16(x, weight, float(eps))
    return _TARGET.gemma_rmsnorm_bf16_c550(x, weight, float(eps))


def _c550_gemma_rmsnorm_int8_quant_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    del weight, eps
    m, h = x.shape
    return (
        torch.empty((m, h), dtype=torch.int8, device=x.device),
        torch.empty((m, 1), dtype=torch.float32, device=x.device),
    )


if direct_register_custom_op is not None:
    direct_register_custom_op(
        op_name="mx_c550_gemma_rmsnorm_int8_quant",
        op_func=_TARGET.gemma_rmsnorm_int8_quant_c550,
        fake_impl=_c550_gemma_rmsnorm_int8_quant_fake,
    )


def gemma_rmsnorm_int8_quant_c550(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if direct_register_custom_op is not None:
        return torch.ops.vllm.mx_c550_gemma_rmsnorm_int8_quant(x, weight, float(eps))
    return _TARGET.gemma_rmsnorm_int8_quant_c550(x, weight, float(eps))


def _any_w9_decode_fusion_enabled() -> bool:
    return bool(
        metax_envs.VLLM_METAX_GDN_FUSE_QKVZ_BA
        or metax_envs.VLLM_METAX_QSA_FUSE_QKV_INDEX
        or metax_envs.VLLM_METAX_MOE_FUSE_SHARED_GATE
        or metax_envs.VLLM_METAX_HC_UP_W8A8
        or metax_envs.VLLM_METAX_HC_DOWN_OPT
    )


def is_w9_full_decode_ctx() -> bool:
    """Return True only when an opt-in decode linear fusion is enabled AND the
    current step is a pure-decode FULL CUDAGraph warmup/capture/replay (never
    PIECEWISE or prefill)."""
    if not _any_w9_decode_fusion_enabled() or torch.compiler.is_compiling():
        return False
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    if not is_forward_context_available():
        return False
    fc = get_forward_context()
    if fc.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
        return False
    if fc.cudagraph_runtime_mode != CUDAGraphMode.FULL:
        from vllm.v1.worker.gpu.cudagraph_utils import is_capturing_full_cudagraph

        if not is_capturing_full_cudagraph():
            return False
    attn_md = fc.attn_metadata
    if isinstance(attn_md, dict) and attn_md:
        for md in attn_md.values():
            if getattr(md, "num_prefills", 0) or getattr(md, "num_prefill_tokens", 0):
                return False
    return True


def prepare_w9_decode_weights(root_module: torch.nn.Module | None) -> None:
    """Eagerly pre-pack opt-in FULL-CG decode linear fusion weights after load.

    Strictly a no-op when all opt-in decode fusion flags are off (the default)
    or when LoRA adapters are active on the module.
    """
    if (
        root_module is None
        or not _any_w9_decode_fusion_enabled()
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    pack_gdn = metax_envs.VLLM_METAX_GDN_FUSE_QKVZ_BA
    for mod in root_module.modules():
        if getattr(mod, "_has_lora", False) or hasattr(mod, "base_layer"):
            continue
        if hasattr(mod, "_ensure_w9_hc_weights"):
            mod._ensure_w9_hc_weights()
        if hasattr(mod, "_check_fused_shared_w8a8") and hasattr(
            mod, "_ensure_fused_shared_gate_w8a8"
        ):
            mod._check_fused_shared_w8a8()
            mod._ensure_fused_shared_gate_w8a8()
        if hasattr(mod, "_ensure_fused_qkv_idx_w8a8"):
            mod._ensure_fused_qkv_idx_w8a8()
        if pack_gdn and hasattr(mod, "in_proj_qkvz") and hasattr(mod, "in_proj_ba"):
            from vllm_metax.patch.enhancement.performance.gdn_fp16_sr_patch import (
                _ensure_fused_gdn_qkvz_ba,
            )

            _ensure_fused_gdn_qkvz_ba(mod)
