# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_metax.models.glm5next.common.attention import (
    _register_glm5next_indexer_warmup,
)
from vllm_metax.v1.attention.backends.mla.indexer import (
    _BUILD_PREFILL_CHUNK_METADATA_KERNEL,
    _PREPARE_UNIFORM_DECODE_KERNEL,
)


def test_register_glm5next_indexer_warmup_registers_metax_kernels() -> None:
    class _KernelConfig:
        enable_jit_warmup = True

    class _Config:
        kernel_config = _KernelConfig()

    config = _Config()
    registry = JitWarmupRegistry(config)
    with registry.activate():
        _register_glm5next_indexer_warmup(config)

    registered = registry._registrations
    assert _PREPARE_UNIFORM_DECODE_KERNEL in registered
    assert _BUILD_PREFILL_CHUNK_METADATA_KERNEL in registered


def test_register_glm5next_indexer_warmup_respects_disable() -> None:
    class _KernelConfig:
        enable_jit_warmup = False

    class _Config:
        kernel_config = _KernelConfig()

    config = _Config()
    registry = JitWarmupRegistry(config)
    with registry.activate():
        _register_glm5next_indexer_warmup(config)

    assert len(registry) == 0
