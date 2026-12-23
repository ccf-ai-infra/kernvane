# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone (conftest-free) tests for the batched native context KV write path
ported from vllm#72422.

Mirrors the three `test_batched_context_kv_cache_*` cases added upstream to
`tests/kernels/attention/test_cache.py`, but keeps local `default_vllm_config` /
`dist_init` fixtures so the file also runs under `pytest --noconftest` on a
remote MetaX C550 GPU.
"""

import contextlib
import os
import tempfile

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Batched context KV updates target CUDA-alike devices",
)


@pytest.fixture()
def default_vllm_config():
    from vllm.config import VllmConfig, set_current_vllm_config

    config = VllmConfig()
    with set_current_vllm_config(config):
        yield config


@pytest.fixture()
def dist_init(default_vllm_config):
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )

    fd, temp_file = tempfile.mkstemp()
    os.close(fd)
    try:
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{temp_file}",
            local_rank=0,
            backend="gloo" if current_platform.is_cpu() else "nccl",
        )
        initialize_model_parallel(1, 1)
        yield
        cleanup_dist_env_and_memory()
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temp_file)


@pytest.mark.parametrize("num_tokens", [0, 1, 7, 129])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("per_layer", [False, True])
@torch.inference_mode()
def test_batched_context_kv_cache_matches_backend(
    default_vllm_config, dist_init, num_tokens, dtype, layout, per_layer
):
    """Batching must preserve each layer's slots and native cache bytes in graphs."""
    from vllm.config import CacheConfig
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
    from vllm.v1.attention.ops.batched_kv_cache import try_batched_kv_cache_update

    torch.manual_seed(0)
    layers, heads, dim, blocks = 3, 3, 80, 16
    attns, caches, mappings = [], [], []
    for i in range(layers):
        attn = Attention(
            2 * heads,
            dim,
            dim**-0.5,
            num_kv_heads=heads,
            cache_config=CacheConfig(cache_dtype="auto"),
            attn_backend=FlashAttentionBackend,
            prefix=f"batched_context.layers.{i}",
        )
        page = 16 * (i + 1) if per_layer else 16
        shape = (blocks, heads, page, 2 * dim + 16)
        if layout == "NHD":
            shape = (blocks, page, heads, 2 * dim + 16)
        cache = torch.zeros(shape, dtype=dtype, device="cuda")
        if layout == "NHD":
            cache = cache.transpose(1, 2)
        cache = cache[..., : 2 * dim]
        attn.bind_kv_cache(cache)
        mapping = torch.arange(num_tokens + 1, device="cuda", dtype=torch.int64)[1:]
        if per_layer:
            mapping.add_(i * page)
        mapping[1::3] = -1
        attns.append(attn)
        caches.append(cache)
        mappings.append(None if per_layer and i == 1 else mapping)
    slots = mappings if per_layer else mappings[0]
    key = torch.randn(layers, num_tokens, heads, dim, dtype=dtype, device="cuda")
    value = torch.randn_like(key)
    references = [torch.zeros_like(c) for c in caches]

    def _ref_write(cache, k, v, mapping, page):
        # Backend-independent reference: logical [blocks, heads, page, 2*dim]
        # indexing, so it is valid for both HND and NHD (transposed) views.
        for tok in range(k.shape[0]):
            slot = int(mapping[tok])
            if slot < 0:
                continue
            block, offset = slot // page, slot % page
            cache[block, :, offset, :dim] = k[tok]
            cache[block, :, offset, dim:] = v[tok]

    def reference():
        for i, (cache, mapping) in enumerate(zip(references, mappings)):
            if mapping is not None and num_tokens:
                page = caches[i].shape[2]
                _ref_write(cache, key[i], value[i], mapping, page)

    assert try_batched_kv_cache_update(attns, key, value, slots)
    reference()
    for cache, expected in zip(caches, references):
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert try_batched_kv_cache_update(attns, key, value, slots)
    key.normal_()
    value.normal_()
    for cache, expected in zip(caches, references):
        cache.zero_()
        expected.zero_()
    graph.replay()
    reference()
    for cache, expected in zip(caches, references):
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)

    rebound = [torch.zeros_like(c) for c in caches]
    for attn, cache in zip(attns, rebound):
        attn.bind_kv_cache(cache)
    assert try_batched_kv_cache_update(attns, key, value, slots)
    for cache, expected in zip(rebound, references):
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "cache_dtype,attn_type", [("fp8", "decoder"), ("auto", "encoder_only")]
)
def test_batched_context_kv_cache_preserves_backend_fallback(
    default_vllm_config, dist_init, cache_dtype, attn_type
):
    """Keep quantization and encoder-only no-write semantics with the backend."""
    from vllm.config import CacheConfig
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
    from vllm.v1.attention.ops.batched_kv_cache import try_batched_kv_cache_update

    try:
        attn = Attention(
            2,
            128,
            128**-0.5,
            num_kv_heads=1,
            cache_config=CacheConfig(cache_dtype=cache_dtype),
            attn_backend=FlashAttentionBackend,
            attn_type=attn_type,
            prefix="batched_context.quantized",
        )
    except NotImplementedError as exc:
        # Generic FlashAttention has no fp8 KV support on this device (MetaX uses
        # its own backend); the batched path's dtype guard is unaffected.
        pytest.skip(f"backend cannot build a {cache_dtype} KV attention: {exc}")
    dtype = torch.uint8 if cache_dtype == "fp8" else torch.bfloat16
    cache = torch.full((2, 1, 16, 256), 123, dtype=dtype, device="cuda")
    attn.bind_kv_cache(cache)
    key = torch.ones((1, 1, 1, 128), dtype=torch.bfloat16, device="cuda")
    slots = torch.zeros(1, dtype=torch.int64, device="cuda")
    assert not try_batched_kv_cache_update([attn], key, key, slots)
    torch.testing.assert_close(cache, torch.full_like(cache, 123), rtol=0, atol=0)


def test_batched_context_kv_cache_uses_64bit_block_offsets(
    default_vllm_config, dist_init
):
    """A packed cache's block stride can exceed the signed 32-bit element range."""
    from vllm.config import CacheConfig
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
    from vllm.v1.attention.ops.batched_kv_cache import try_batched_kv_cache_update

    attn = Attention(
        2,
        128,
        128**-0.5,
        num_kv_heads=1,
        cache_config=CacheConfig(cache_dtype="auto"),
        attn_backend=FlashAttentionBackend,
        prefix="batched_context.large_stride",
    )
    storage = torch.empty(2**31 + 4096, dtype=torch.bfloat16, device="cuda")
    cache = storage.as_strided((2, 1, 16, 256), (2**31, 4096, 256, 1))
    cache.zero_()
    attn.bind_kv_cache(cache)
    key = torch.ones((1, 1, 1, 128), dtype=torch.bfloat16, device="cuda")
    value = torch.full_like(key, 2)
    slots = torch.tensor([16], dtype=torch.int64, device="cuda")
    assert try_batched_kv_cache_update([attn], key, value, slots)
    torch.testing.assert_close(cache[1, 0, 0, :128], key[0, 0, 0], rtol=0, atol=0)
    torch.testing.assert_close(cache[1, 0, 0, 128:], value[0, 0, 0], rtol=0, atol=0)
    torch.testing.assert_close(cache[0], torch.zeros_like(cache[0]), rtol=0, atol=0)
