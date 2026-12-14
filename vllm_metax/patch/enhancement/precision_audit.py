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

import os
from typing import Any

from vllm_metax.diagnostics.precision_audit import (
    install_layer_hash_hooks,
    is_layer_hash_enabled,
)
from vllm_metax.diagnostics.precision_registry import log_precision_manifest_once

log_precision_manifest_once()


def refresh_layer_hash_hooks(runner: Any) -> None:
    """Share the existing model-load patch; never stack hooks after reload."""
    for handle in getattr(runner, "_kernvane_layer_hash_handles", ()):
        handle.remove()
    runner._kernvane_layer_hash_handles = []
    if not is_layer_hash_enabled():
        return
    model = getattr(runner, "model", None)
    if model is not None:
        rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")) or "0")
        runner._kernvane_layer_hash_handles = install_layer_hash_hooks(model, rank=rank)
