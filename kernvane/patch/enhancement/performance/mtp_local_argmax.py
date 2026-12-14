# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Auto-enable vocab-parallel local argmax reduction for TP > 1 greedy
#     speculative drafting (MTP / EAGLE) when the loaded draft model implements
#     ``get_top_tokens()`` and no conflicting option is active. Eliminates the
#     per-draft-step full-vocabulary AllGather (O(2 * tp_size) vs O(vocab_size))
#     with mathematically identical greedy draft tokens for both greedy and
#     stochastic user sampling requests (under default
#     ``draft_sample_method="greedy"``).
#
#     Controlled by ``KERNVANE_MTP_LOCAL_ARGMAX`` (default ``1``; set to ``0``
#     or ``KERNVANE_C550_FAST_DECODE_OPS=0`` to disable).
#
# Affected versions: vLLM 0.33.0.
#
# Remove at: Upstream vLLM auto-enables ``use_local_argmax_reduction`` when
#     TP > 1 and the draft model supports ``get_top_tokens()``.
# -----------------------------------------------------------------------------

from __future__ import annotations

import os
from typing import Any

from vllm.logger import init_logger
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

logger = init_logger(__name__)

_FALSE_VALUES = ("0", "false", "no", "off")


def _auto_local_argmax_enabled() -> bool:
    if (
        os.environ.get("KERNVANE_C550_FAST_DECODE_OPS", "1").strip().lower()
        in _FALSE_VALUES
    ):
        return False
    return (
        os.environ.get("KERNVANE_MTP_LOCAL_ARGMAX", "1").strip().lower()
        not in _FALSE_VALUES
    )


def _has_positive_logits_scale(model: Any) -> bool:
    for owner in (model, getattr(model, "model", None)):
        lp = getattr(owner, "logits_processor", None)
        if lp is not None:
            scale = getattr(lp, "scale", 1.0)
            if scale <= 0.0 and scale != 1.0:
                return False
    return True


def should_auto_enable_local_argmax(speculator: Any) -> bool:
    """Return True when ``speculator`` can safely auto-enable local argmax."""
    if not _auto_local_argmax_enabled():
        return False
    if getattr(speculator, "use_local_argmax_reduction", False):
        return False

    vllm_config = getattr(speculator, "vllm_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if getattr(parallel_config, "tensor_parallel_size", 1) <= 1:
        return False
    if getattr(vllm_config, "lora_config", None) is not None:
        return False

    spec_cfg = getattr(speculator, "speculative_config", None)
    if spec_cfg is None:
        return False
    if getattr(spec_cfg, "draft_sample_method", "greedy") == "probabilistic":
        return False
    if getattr(speculator, "draft_logits", None) is not None:
        return False
    if getattr(speculator, "use_acceptance_estimator", False) or getattr(
        spec_cfg, "enable_adaptive_verification", False
    ):
        return False
    if getattr(spec_cfg, "use_heterogeneous_vocab", False):
        return False
    if getattr(spec_cfg, "speculative_token_tree", None) is not None:
        return False
    if getattr(speculator, "draft_watermarker", None) is not None:
        return False

    model = getattr(speculator, "model", None)
    if not callable(getattr(model, "get_top_tokens", None)):
        return False
    return _has_positive_logits_scale(model)


_orig_validate_local_argmax_reduction = (
    DraftModelSpeculator._validate_local_argmax_reduction
)


def _kernvane_validate_local_argmax_reduction(self: DraftModelSpeculator) -> None:
    if should_auto_enable_local_argmax(self):
        self.use_local_argmax_reduction = True
        logger.info(
            "Auto-enabled vocab-parallel local argmax reduction for TP=%d "
            "greedy draft generation on %s (set KERNVANE_MTP_LOCAL_ARGMAX=0 "
            "to disable).",
            self.vllm_config.parallel_config.tensor_parallel_size,
            self.model.__class__.__name__,
        )
    _orig_validate_local_argmax_reduction(self)


DraftModelSpeculator._validate_local_argmax_reduction = (  # type: ignore[method-assign]
    _kernvane_validate_local_argmax_reduction
)
