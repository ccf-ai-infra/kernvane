# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Patch 3: Shared online symmetric per-row W8A8 INT8 lm_head for target + MTP/EAGLE.

Registers "int8" into vLLM online lm_head quantization methods, extends
SpeculativeConfig.draft_lm_head_quantization to accept "int8", and (when
VLLM_METAX_TARGET_LM_HEAD_INT8 != "0") replaces target lm_head with the
shared INT8 lm_head copy so target + MTP share one 508 MiB INT8 head and free
the ~1.02 GiB BF16 lm_head before KV cache memory profiling.
"""

from __future__ import annotations

import contextlib
import gc
import os
from typing import Literal

import pydantic
import torch
from torch.nn import Module

from vllm.logger import init_logger

logger = init_logger(__name__)


def _quantize_int8_per_channel(
    weight: torch.Tensor, chunk_rows: int = 8192
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization of weight [N, K].

    Returns column-major INT8 view [K, N] backed by contiguous [N, K] storage
    and fp32 per-row scales [N, 1].
    """
    n, k = weight.shape
    q_nk = torch.empty((n, k), dtype=torch.int8, device=weight.device)
    scales = torch.empty((n, 1), dtype=torch.float32, device=weight.device)
    for start in range(0, n, chunk_rows):
        rows = slice(start, start + chunk_rows)
        w_chunk = weight[rows].float()
        amax = w_chunk.abs().amax(dim=-1, keepdim=True)
        scale = (amax / 127.0).clamp_(min=1e-12)
        q_nk[rows] = (w_chunk / scale).round().clamp_(-127.0, 127.0).to(torch.int8)
        scales[rows] = scale
    return q_nk.t(), scales


def _resolve_int8_scaled_mm():
    try:
        from vllm_metax.model_executor.layers.quantization import (
            _python_api_ops as mctlass_ops,
        )

        return mctlass_ops.cutlass_scaled_mm
    except ImportError:
        from vllm import _custom_ops as ops

        return ops.cutlass_scaled_mm


def _install_int8_lm_head_patch() -> None:
    # 1. Register "int8" online lm_head method.
    import vllm.model_executor.layers.quantization.online.lm_head as online_lm_head
    from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
    from vllm.model_executor.utils import replace_parameter

    if "int8" not in online_lm_head._LM_HEAD_METHODS:

        class _LMHeadInt8Method(OnlineLinearBase):
            """Online symmetric per-row W8A8 INT8 lm_head using MCTLASS scaled_mm."""

            activation_quant_key = None

            def process_weights_after_loading(self, layer: Module) -> None:
                w_kn, scales = _quantize_int8_per_channel(layer.weight)
                replace_parameter(layer, "weight", w_kn)
                replace_parameter(layer, "weight_scale", scales)
                self._scaled_mm = _resolve_int8_scaled_mm()

            def apply(
                self,
                layer: Module,
                x: torch.Tensor,
                bias: torch.Tensor | None = None,
            ) -> torch.Tensor:
                from vllm import _custom_ops as ops

                orig_shape = x.shape
                x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
                x_q, x_s, _ = ops.scaled_int8_quant(x_2d, None, None, symmetric=True)
                out = self._scaled_mm(
                    x_q,
                    layer.weight,
                    scale_a=x_s,
                    scale_b=layer.weight_scale,
                    out_dtype=x.dtype,
                    bias=bias,
                )
                return out.view(*orig_shape[:-1], out.shape[-1])

        online_lm_head._LMHeadInt8Method = _LMHeadInt8Method
        online_lm_head._LM_HEAD_METHODS["int8"] = _LMHeadInt8Method

    # 2. Extend SpeculativeConfig.draft_lm_head_quantization Literal to include "int8".
    import vllm.config.speculative as spec_cfg_mod
    import vllm.config.vllm as vllm_cfg_mod

    new_ann = Literal["fp8", "nvfp4", "int8"] | None
    sc = spec_cfg_mod.SpeculativeConfig
    if sc.__annotations__.get("draft_lm_head_quantization") != new_ann:
        sc.__annotations__["draft_lm_head_quantization"] = new_ann
        if "draft_lm_head_quantization" in getattr(sc, "__dataclass_fields__", {}):
            sc.__dataclass_fields__["draft_lm_head_quantization"].type = new_ann
        pydantic.dataclasses.rebuild_dataclass(sc, force=True)
        with contextlib.suppress(Exception):
            pydantic.dataclasses.rebuild_dataclass(vllm_cfg_mod.VllmConfig, force=True)

    # 3. Hook load_eagle_model so target + MTP/EAGLE share the online INT8 lm_head.
    import vllm.v1.worker.gpu.spec_decode.eagle.utils as eagle_utils

    if not getattr(eagle_utils.load_eagle_model, "_metax_int8_lm_head_patched", False):
        _orig_load_eagle_model = eagle_utils.load_eagle_model

        def _load_eagle_model_metax(target_model, vllm_config):
            eagle_model = _orig_load_eagle_model(target_model, vllm_config)
            spec_cfg = vllm_config.speculative_config
            if (
                spec_cfg is not None
                and spec_cfg.draft_lm_head_quantization == "int8"
                and os.environ.get("VLLM_METAX_TARGET_LM_HEAD_INT8", "1") != "0"
            ):
                target_lm = (
                    target_model.get_language_model()
                    if hasattr(target_model, "get_language_model")
                    else target_model
                )
                target_lm_head = eagle_utils.get_target_lm_head(target_model, target_lm)
                installed_head = getattr(eagle_model, "lm_head", None)
                if (
                    installed_head is not None
                    and target_lm_head is not None
                    and installed_head is not target_lm_head
                ):
                    if getattr(target_lm, "lm_head", None) is target_lm_head:
                        target_lm.lm_head = installed_head
                    if getattr(target_model, "lm_head", None) is target_lm_head:
                        target_model.lm_head = installed_head
                    # Drop strong ref in online_lm_head._SOURCES so BF16 weight frees.
                    online_lm_head._SOURCES.pop(installed_head, None)
                    del target_lm_head
                    gc.collect()
                    torch.cuda.empty_cache()
                    logger.info(
                        "Replaced target lm_head with shared online INT8 lm_head "
                        "(VLLM_METAX_TARGET_LM_HEAD_INT8=1)."
                    )
            return eagle_model

        _load_eagle_model_metax._metax_int8_lm_head_patched = True  # type: ignore[attr-defined]
        eagle_utils.load_eagle_model = _load_eagle_model_metax

        for mod_name in (
            "vllm.v1.worker.gpu.spec_decode.mtp.speculator",
            "vllm.v1.worker.gpu.spec_decode.eagle.speculator",
            "vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator",
        ):
            try:
                m = __import__(mod_name, fromlist=["load_eagle_model"])
                if hasattr(m, "load_eagle_model"):
                    m.load_eagle_model = _load_eagle_model_metax  # type: ignore[attr-defined]
            except Exception:
                pass


_install_int8_lm_head_patch()
