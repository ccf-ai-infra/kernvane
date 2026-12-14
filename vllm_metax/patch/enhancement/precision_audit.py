# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Emit the one-line startup precision manifest and, only when
#     KERNVANE_PRECISION_AUDIT includes ``layer_hash``, attach per-layer
#     fingerprint hooks right after GPUModelRunner.load_model.
#
# Affected versions: Reviewed vLLM v0.33.0.
#
# Remove at: Native vLLM exposes a model-load diagnostics hook.
# -----------------------------------------------------------------------------
"""Startup precision manifest and opt-in layer_hash model-load hook."""

from collections.abc import Callable
from functools import wraps
import os
from typing import Any

from vllm.v1.worker.gpu.model_runner import GPUModelRunner as GPUModelRunnerV2
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm_metax.diagnostics.precision_audit import (
    install_layer_hash_hooks,
    is_layer_hash_enabled,
)
from vllm_metax.diagnostics.precision_registry import log_precision_manifest_once
from vllm_metax.patch.utils import patch

log_precision_manifest_once()


def _wrap_load_model(original: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(original)
    def load_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        if not is_layer_hash_enabled():
            return result
        model = getattr(self, "model", None)
        if model is not None:
            rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")) or "0")
            self._kernvane_layer_hash_handles = install_layer_hash_hooks(
                model, rank=rank
            )
        return result

    return load_model


load_model = patch("vllm.v1.worker.gpu_model_runner", "GPUModelRunner.load_model")(
    _wrap_load_model(GPUModelRunner.load_model)
)
load_model_v2 = patch("vllm.v1.worker.gpu.model_runner", "GPUModelRunner.load_model")(
    _wrap_load_model(GPUModelRunnerV2.load_model)
)
