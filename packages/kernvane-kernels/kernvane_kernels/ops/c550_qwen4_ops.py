# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unified MetaX C550 native Qwen4/QSA/GDN operator loader and dispatch guards.

Follows Kernvane's ``vllm_metax/ops/`` native operator framework:
- Source files live under ``vllm_metax/ops/csrc/`` (packaged via ``MANIFEST.in``
  and ``setup.py``).
- Global kill switches ``KERNVANE_C550_FAST_DECODE_OPS=0`` and
  ``KERNVANE_C550_FAST_PREFILL_OPS=0`` disable decode and prefill native paths
  respectively.
- Sub-switches control each operator family independently:
  * ``KERNVANE_C550_QWEN4_OPS`` (decode Wave64 HC/GDN/MoE/MTP ops, default ``1``)
  * ``KERNVANE_C550_QSA_PREFILL_OPS`` (0-bit-diff QSA MMA / hist topk / prepare / HC exact, default ``1``)
  * ``KERNVANE_C550_QSA_DECODE_MMA`` (NVFP4 MQ MMA + FP8 MQA decode indexer, default ``1``)
  * ``KERNVANE_C550_GDN_PREFILL_OPS`` (0-bit-diff GDN prefill chunk16 / F2 / WY fused, default ``1``)
  * ``KERNVANE_C550_QWEN4_AUTO_BUILD`` (set ``0`` to disable on-demand extension build)
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, cast

import torch

from kernvane_kernels.ops.c550_decode_ops import is_c550_fast_decode_ops_enabled
from kernvane_kernels.ops.c550_prefill_ops import is_c550_fast_prefill_ops_enabled
from kernvane_kernels.runtime import c550_build as _c550_build

try:
    from vllm.utils.torch_utils import direct_register_custom_op
except ImportError:
    direct_register_custom_op = None  # type: ignore[assignment]

_CSRC_DIR = _c550_build.C550_CSRC_DIR
_EXT_CACHE: dict[str, Any] = {}
_EXT_TRIED: set[str] = set()
_FALSE_VALUES = ("0", "false", "no", "off")


def _flag_enabled(primary: str, *legacy_names: str, default: str = "1") -> bool:
    for name in (primary, *legacy_names):
        raw = os.environ.get(name)
        if raw is not None and raw != "":
            return raw.strip().lower() not in _FALSE_VALUES
    return default not in _FALSE_VALUES


def is_c550_qwen4_auto_build_enabled() -> bool:
    return _flag_enabled("KERNVANE_C550_QWEN4_AUTO_BUILD", default="1")


def is_c550_qwen4_ops_enabled() -> bool:
    return is_c550_fast_decode_ops_enabled() and _flag_enabled(
        "KERNVANE_C550_QWEN4_OPS", "VLLM_METAX_QWEN4_C550_OPS", default="1"
    )


def is_c550_qsa_prefill_ops_enabled() -> bool:
    return is_c550_fast_prefill_ops_enabled() and _flag_enabled(
        "KERNVANE_C550_QSA_PREFILL_OPS",
        "VLLM_METAX_QSA_TOPK_1024_C550",
        default="1",
    )


def is_c550_qsa_sparse_mma_enabled() -> bool:
    return is_c550_qsa_prefill_ops_enabled() and _flag_enabled(
        "KERNVANE_C550_QSA_SPARSE_MMA",
        "VLLM_METAX_QSA_SPARSE_MMA_C550",
        default="1",
    )


def is_c550_qsa_dense_mma_enabled() -> bool:
    return is_c550_qsa_prefill_ops_enabled() and _flag_enabled(
        "KERNVANE_C550_QSA_DENSE_MMA",
        "VLLM_METAX_QSA_DENSE_MMA_C550",
        default="1",
    )


def is_c550_qsa_topk_large_enabled() -> bool:
    return is_c550_qsa_prefill_ops_enabled() and _flag_enabled(
        "KERNVANE_C550_QSA_TOPK_LARGE",
        "VLLM_METAX_QSA_TOPK_LARGE_C550",
        default="1",
    )


def is_c550_qsa_indexer_contig_fp16_enabled() -> bool:
    return is_c550_qsa_prefill_ops_enabled() and _flag_enabled(
        "KERNVANE_C550_QSA_INDEXER_CONTIG_FP16",
        "VLLM_METAX_QSA_INDEXER_CONTIG_FP16",
        default="1",
    )


def is_c550_hc_combine_norm_exact_enabled() -> bool:
    return is_c550_fast_prefill_ops_enabled() and _flag_enabled(
        "KERNVANE_C550_HC_COMBINE_NORM_EXACT",
        "VLLM_METAX_HC_COMBINE_NORM_EXACT_C550",
        default="1",
    )


def is_c550_qsa_decode_mma_enabled() -> bool:
    return is_c550_fast_decode_ops_enabled() and _flag_enabled(
        "KERNVANE_C550_QSA_DECODE_MMA",
        "VLLM_METAX_QSA_DECODE_MMA_C550",
        default="1",
    )


def is_c550_gdn_prefill_ops_enabled() -> bool:
    return is_c550_fast_prefill_ops_enabled() and _flag_enabled(
        "KERNVANE_C550_GDN_PREFILL_OPS",
        "VLLM_METAX_GDN_PREFILL_C550",
        default="1",
    )


def _default_build_root() -> Path:
    explicit = os.environ.get("TORCH_EXTENSIONS_DIR", "").strip()
    if explicit:
        return Path(explicit)
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg) / "kernvane" / "c550_ext"
    return Path(tempfile.gettempdir()) / "kernvane_c550_ext"


def _ensure_maca_cuda_home() -> None:
    if not os.environ.get("CUDA_HOME"):
        maca_root = Path(os.environ.get("MACA_PATH", "/opt/maca"))
        cu_bridge = maca_root / "tools" / "cu-bridge"
        if cu_bridge.is_dir():
            os.environ["CUDA_HOME"] = str(cu_bridge)
            os.environ.setdefault("CUDA_PATH", str(cu_bridge))
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        cpp_ext = sys.modules.get("torch.utils.cpp_extension")
        if cpp_ext is not None and getattr(cpp_ext, "CUDA_HOME", None) is None:
            cast(Any, cpp_ext).CUDA_HOME = cuda_home


def _load_c550_extension(
    ext_name: str,
    cu_filename: str,
    extra_cuda_cflags: list[str] | None = None,
) -> Any | None:
    if ext_name in _EXT_TRIED:
        return _EXT_CACHE.get(ext_name)
    _EXT_TRIED.add(ext_name)

    if not torch.cuda.is_available() or not is_c550_qwen4_auto_build_enabled():
        return None

    src_path = _CSRC_DIR / cu_filename
    if not src_path.is_file():
        return None

    try:
        # Must set CUDA_HOME before importing torch.utils.cpp_extension because
        # cpp_extension caches CUDA_HOME at module import time.
        _ensure_maca_cuda_home()
        from torch.utils.cpp_extension import load

        src_hash = hashlib.sha256(src_path.read_bytes()).hexdigest()[:12]
        build_dir = _default_build_root() / f"{ext_name}_{src_hash}"
        build_dir.mkdir(parents=True, exist_ok=True)
        ext = load(
            name=f"{ext_name}_{src_hash}",
            sources=[str(src_path)],
            extra_cuda_cflags=extra_cuda_cflags or ["-O3"],
            extra_cflags=["-O3"],
            build_directory=str(build_dir),
            verbose=False,
        )
        _EXT_CACHE[ext_name] = ext
        return ext
    except Exception as exc:
        warnings.warn(f"Failed to load {ext_name} ({cu_filename}): {exc}", stacklevel=2)
        return None


def get_qwen4_c550_ops() -> Any | None:
    if not is_c550_qwen4_ops_enabled():
        return None
    return _load_c550_extension("c550_qwen4_ops", "c550_qwen4_ops.cu")


def get_qsa_prefill_c550_ops() -> Any | None:
    if not is_c550_qsa_prefill_ops_enabled():
        return None
    return _load_c550_extension("c550_qsa_prefill_ops", "c550_qsa_prefill_ops.cu")


def get_qsa_sparse_mma_c550_ops() -> Any | None:
    if not is_c550_qsa_sparse_mma_enabled():
        return None
    return _load_c550_extension("c550_qsa_prefill_ops", "c550_qsa_prefill_ops.cu")


def get_qsa_dense_mma_c550_ops() -> Any | None:
    if not is_c550_qsa_dense_mma_enabled():
        return None
    return _load_c550_extension("c550_qsa_prefill_ops", "c550_qsa_prefill_ops.cu")


def get_qsa_topk_large_c550_ops() -> Any | None:
    if not is_c550_qsa_topk_large_enabled():
        return None
    return _load_c550_extension("c550_qsa_prefill_ops", "c550_qsa_prefill_ops.cu")


def is_c550_qsa_indexer_mctlass_enabled() -> bool:
    return is_c550_qsa_prefill_ops_enabled() and _flag_enabled(
        "KERNVANE_C550_QSA_INDEXER_MCTLASS",
        "VLLM_METAX_QSA_INDEXER_MCTLASS_C550",
        default="1",
    )


def get_qsa_indexer_mctlass_c550_ops() -> Any | None:
    if not is_c550_qsa_indexer_mctlass_enabled():
        return None
    ext = _load_c550_extension("c550_qsa_prefill_ops", "c550_qsa_prefill_ops.cu")
    if ext is not None and hasattr(ext, "qsa_mqa_contig_fp16_mctlass_c550"):
        return ext
    return None


def get_qsa_indexer_dequant_c550_ops() -> Any | None:
    if not is_c550_qsa_indexer_contig_fp16_enabled():
        return None
    return _load_c550_extension("c550_qsa_prefill_ops", "c550_qsa_prefill_ops.cu")


def get_hc_combine_norm_exact_c550_ops() -> Any | None:
    if not is_c550_hc_combine_norm_exact_enabled():
        return None
    return _load_c550_extension("c550_qsa_prefill_ops", "c550_qsa_prefill_ops.cu")


def get_qsa_decode_mma_c550_ops() -> Any | None:
    if not is_c550_qsa_decode_mma_enabled():
        return None
    return _load_c550_extension("c550_qsa_decode_ops", "c550_qsa_decode_ops.cu")


def get_gdn_prefill_c550_ops() -> Any | None:
    if not is_c550_gdn_prefill_ops_enabled():
        return None
    return _load_c550_extension("c550_gdn_prefill_ops", "c550_gdn_prefill_ops.cu")


# =============================================================================
# Strict eligibility guards (can_use_*)
# =============================================================================


def can_use_gemma_rmsnorm_c550(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        is_c550_qwen4_ops_enabled()
        and x.is_cuda
        and weight.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.ndim == 2
        and weight.ndim == 1
        and x.shape[1] in (2048, 8192)
        and weight.shape[0] == x.shape[1]
        and x.stride(-1) == 1
        and (x.stride(0) % 8 == 0)
        and weight.is_contiguous()
        and (x.data_ptr() % 16 == 0)
        and (weight.data_ptr() % 16 == 0)
    )


def can_use_hc_combine_norm_c550(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    norm_weight: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
    hc_dim: int,
) -> bool:
    return (
        hc_count == 4
        and hc_dim == 2048
        and residual.is_cuda
        and block_output.is_cuda
        and norm_weight.is_cuda
        and residual.dtype == torch.bfloat16
        and block_output.dtype == torch.bfloat16
        and norm_weight.dtype == torch.bfloat16
        and residual.stride(0) % 4 == 0
        and block_output.stride(0) % 4 == 0
        and (residual.data_ptr() & 7) == 0
        and (block_output.data_ptr() & 7) == 0
        and (norm_weight.data_ptr() & 7) == 0
        and (injection_logits is None or injection_logits.dtype == torch.bfloat16)
    )


def can_use_qsa_mqa_decode_fp8(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_indices: torch.Tensor,
    decode_query_len: int,
) -> bool:
    return (
        is_c550_qsa_decode_mma_enabled()
        and decode_query_len == 1
        and k_cache.dtype == torch.uint8
        and q.is_cuda
        and k_cache.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.ndim == 3
        and q.shape[1] == 4
        and q.shape[2] == 128
        and q.stride(0) % 8 == 0
        and q.stride(1) % 8 == 0
        and (q.data_ptr() & 15) == 0
        and k_cache.stride(0) % 8 == 0
        and k_cache.stride(1) % 8 == 0
        and (k_cache.data_ptr() & 7) == 0
        and page_table.dtype == torch.int32
        and page_table.stride(1) == 1
        and visible_blocks.dtype == torch.int32
        and visible_blocks.is_contiguous()
        and block_indices.dtype == torch.int32
        and block_indices.stride(1) == 1
    )


def can_use_qsa_topk_large_c550(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_indices: torch.Tensor,
    selected: int,
    skip_le_topk: int = 0,
    tile_max: torch.Tensor | None = None,
) -> bool:
    if not (
        is_c550_qsa_topk_large_enabled()
        and logits.is_cuda
        and visible_blocks.is_cuda
        and block_indices.is_cuda
        and logits.device == visible_blocks.device == block_indices.device
        and logits.dtype == torch.float32
        and visible_blocks.dtype == torch.int32
        and block_indices.dtype == torch.int32
        and logits.ndim == 2
        and block_indices.ndim == 2
        and visible_blocks.ndim == 1
        and logits.shape[0] == visible_blocks.shape[0] == block_indices.shape[0]
        and logits.shape[1] > 2048
        and logits.stride(1) == 1
        and block_indices.stride(1) == 1
        and logits.stride(0) >= 0
        and block_indices.stride(0) >= 0
        and visible_blocks.is_contiguous()
        and 0 <= selected <= block_indices.shape[1]
        and skip_le_topk >= 0
    ):
        return False
    return tile_max is None or (
        tile_max.is_cuda
        and tile_max.device == logits.device
        and tile_max.dtype == torch.float32
        and tile_max.ndim == 2
        and tile_max.shape[0] == logits.shape[0]
        and tile_max.stride(1) == 1
        and tile_max.stride(0) >= 0
    )


def can_use_qsa_indexer_contig_fp16_c550(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    rows: int,
    logits_width: int,
    contig_max_bytes: int,
) -> bool:
    if not (
        is_c550_qsa_indexer_contig_fp16_enabled()
        and q.is_cuda
        and k_cache.is_cuda
        and page_table.is_cuda
        and q.device == k_cache.device == page_table.device
        and k_cache.dtype == torch.uint8
        and page_table.dtype == torch.int32
        and k_cache.ndim == 4
        and k_cache.shape[2] == 1
        and k_cache.shape[1] > 0
        and page_table.ndim == 2
        and k_cache.stride(-1) == 1
        and page_table.stride(-1) == 1
        and k_cache.stride(0) >= 0
        and k_cache.stride(1) >= 0
        and page_table.stride(0) >= 0
        and rows >= 64
        and logits_width >= 2048
        and 0 < page_table.shape[0] <= 65535
    ):
        return False
    head_dim = k_cache.shape[-1]
    return (
        head_dim > 0
        and (head_dim % 8) == 0
        and page_table.shape[0] * logits_width * head_dim * 2 <= contig_max_bytes
    )


# =============================================================================
# CustomOp registrations for torch.compile / CUDAGraph compatibility
# =============================================================================


def _c550_gemma_rmsnorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    y = torch.empty_like(x)
    ext = get_qwen4_c550_ops()
    assert ext is not None
    ext.gemma_rmsnorm_bf16_c550(x, weight, y, float(eps))
    return y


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
        op_func=_c550_gemma_rmsnorm_bf16,
        fake_impl=_c550_gemma_rmsnorm_bf16_fake,
    )


def gemma_rmsnorm_bf16_c550(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    if direct_register_custom_op is not None:
        return torch.ops.vllm.mx_c550_gemma_rmsnorm_bf16(x, weight, float(eps))
    return _c550_gemma_rmsnorm_bf16(x, weight, float(eps))


def _c550_gemma_rmsnorm_int8_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, h = x.shape
    q = torch.empty((m, h), dtype=torch.int8, device=x.device)
    s = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    ext = get_qwen4_c550_ops()
    assert ext is not None
    ext.gemma_rmsnorm_int8_quant_c550(x, weight, q, s, float(eps))
    return q, s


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
        op_func=_c550_gemma_rmsnorm_int8_quant,
        fake_impl=_c550_gemma_rmsnorm_int8_quant_fake,
    )


def gemma_rmsnorm_int8_quant_c550(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if direct_register_custom_op is not None:
        return torch.ops.vllm.mx_c550_gemma_rmsnorm_int8_quant(x, weight, float(eps))
    return _c550_gemma_rmsnorm_int8_quant(x, weight, float(eps))


def _any_w9_decode_fusion_enabled() -> bool:
    return any(
        os.getenv(name, "0") == "1"
        for name in (
            "VLLM_METAX_GDN_FUSE_QKVZ_BA",
            "VLLM_METAX_QSA_FUSE_QKV_INDEX",
            "VLLM_METAX_MOE_FUSE_SHARED_GATE",
            "VLLM_METAX_HC_UP_W8A8",
            "VLLM_METAX_HC_DOWN_OPT",
        )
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
    gdn_ensure = None
    try:
        from vllm_metax.patch.enhancement.performance.gdn_fp16_sr_patch import (
            _ensure_fused_gdn_qkvz_ba,
        )

        gdn_ensure = _ensure_fused_gdn_qkvz_ba
    except Exception:
        pass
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
        if (
            gdn_ensure is not None
            and hasattr(mod, "in_proj_qkvz")
            and hasattr(mod, "in_proj_ba")
        ):
            gdn_ensure(mod)
