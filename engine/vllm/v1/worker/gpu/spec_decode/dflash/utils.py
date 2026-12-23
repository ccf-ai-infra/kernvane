# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy

import torch.nn as nn

from vllm.config import CacheConfig, SpeculativeConfig, VllmConfig, replace
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.online.lm_head import (
    quantized_lm_head_copy,
)
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    _maybe_share_target_int8_lm_head,
    _should_share,
    get_target_lm_head,
    maybe_share_target_embed,
)
from vllm.v1.worker.gpu.spec_decode.utils import get_pp_safe_draft_load_config

logger = init_logger(__name__)


def _draft_cache_config(vllm_config: VllmConfig) -> CacheConfig:
    cache_config = vllm_config.cache_config
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    target_cache_dtype = getattr(cache_config, "cache_dtype", None)
    draft_cache_dtype = SpeculativeConfig.resolve_kv_cache_dtype(
        speculative_config, target_cache_dtype
    )
    if draft_cache_dtype is None or draft_cache_dtype == target_cache_dtype:
        return cache_config
    if getattr(speculative_config, "kv_cache_dtype", None) is None:
        logger.info_once(
            "DFlash drafter does not inherit target NVFP4 KV cache (%s); "
            "falling back to kv_cache_dtype=%r.",
            target_cache_dtype,
            draft_cache_dtype,
        )
    # Shallow copy instead of replace(): replace() rebuilds CacheConfig and
    # drops init=False state such as kv_cache_layout and
    # user_specified_block_size.
    draft_cache_config = copy.copy(cache_config)
    draft_cache_config.cache_dtype = draft_cache_dtype
    return draft_cache_config


def load_dflash_model(target_model: nn.Module, vllm_config: VllmConfig) -> nn.Module:
    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.models.qwen3_dflash import (
        dflash_has_any_non_causal,
    )

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config
    # Select an attention backend that supports the drafter's attention: mixing
    # a non-causal layer onto a causal-only backend would fail.
    draft_vllm_config = replace(
        vllm_config,
        attention_config=replace(
            vllm_config.attention_config,
            use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),
            backend=speculative_config.attention_backend,
        ),
        cache_config=_draft_cache_config(vllm_config),
        load_config=get_pp_safe_draft_load_config(get_draft_load_config(vllm_config)),
    )
    with set_model_tag("dflash_head"):
        dflash_model = get_model(
            vllm_config=draft_vllm_config, model_config=draft_model_config
        )

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    # MuseGlimmerForCausalLM marks its inner MuseGlimmerModel as the language
    # model, so get_language_model() already returns the inner module and has
    # no .model of its own.
    target_inner = getattr(target_language_model, "model", target_language_model)
    draft_inner = dflash_model.model

    maybe_share_target_embed(dflash_model, draft_inner, target_inner)

    target_lm_head = get_target_lm_head(target_model, target_language_model)
    draft_lm_head = getattr(dflash_model, "lm_head", None)
    if (
        target_lm_head is not None
        and not getattr(dflash_model.config, "has_own_lm_head", False)
        and _should_share(
            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head
        )
    ):
        draft_head = target_lm_head
        if speculative_config.draft_lm_head_quantization is not None:
            draft_head = quantized_lm_head_copy(
                target_lm_head, speculative_config.draft_lm_head_quantization
            )
        if draft_lm_head is not None:
            del dflash_model.lm_head
        dflash_model.lm_head = draft_head
    elif speculative_config.draft_lm_head_quantization is not None:
        raise ValueError(
            "draft_lm_head_quantization needs a drafter that shares the target lm_head."
        )

    _maybe_share_target_int8_lm_head(
        target_model,
        target_language_model,
        target_lm_head,
        dflash_model,
        speculative_config,
    )

    return dflash_model
