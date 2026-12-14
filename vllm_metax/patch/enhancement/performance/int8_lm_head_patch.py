# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Online symmetric per-row W8A8 INT8 lm_head for MTP/EAGLE draft (and opt-in target share).

Registers ``"int8"`` into vLLM online ``lm_head`` quantization methods and extends
``SpeculativeConfig.draft_lm_head_quantization`` to accept ``"int8"``. Target
``lm_head`` sharing is strictly opt-in via ``VLLM_METAX_TARGET_LM_HEAD_INT8=1``
(default ``False``) and preserves reload sources for weight refresh.
"""

from __future__ import annotations

import contextlib
from typing import Literal

import pydantic
import torch
from torch.nn import Module

from vllm.logger import init_logger
import vllm.v1.worker.gpu.spec_decode.eagle.utils as _eagle_utils

from vllm_metax import envs as metax_envs
from vllm_metax.patch.utils import patch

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


def _install_int8_lm_head_registry() -> None:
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


_install_int8_lm_head_registry()

_ORIG_LOAD_EAGLE_MODEL = _eagle_utils.load_eagle_model


@patch("vllm.v1.worker.gpu.spec_decode.eagle.utils", "load_eagle_model")
def _load_eagle_model_metax(target_model, vllm_config):
    """Optionally share online INT8 draft lm_head with target when explicitly opted in."""
    eagle_model = _ORIG_LOAD_EAGLE_MODEL(target_model, vllm_config)
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    if (
        spec_cfg is not None
        and spec_cfg.draft_lm_head_quantization == "int8"
        and metax_envs.VLLM_METAX_TARGET_LM_HEAD_INT8
    ):
        target_lm = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        target_lm_head = _eagle_utils.get_target_lm_head(target_model, target_lm)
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
            # NOTE(metax): Preserve online_lm_head._SOURCES[installed_head] so
            # subsequent weight reloads / refreshes remain valid.
            logger.info(
                "Shared online INT8 lm_head with target model "
                "(VLLM_METAX_TARGET_LM_HEAD_INT8=1)."
            )
    return eagle_model
