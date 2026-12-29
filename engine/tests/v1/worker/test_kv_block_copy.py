# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot semantics and allocation bounds for scheduler block copies."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.worker.utils import (
    _can_batch_kv_block_copies,
    copy_kv_cache_blocks_inplace,
)

DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _copies(pairs):
    return [KVCacheBlockCopy(s, d) for s, d in pairs]


def _blocks(n, width, device):
    rng = torch.Generator(device=device).manual_seed(73)
    return torch.randint(
        256, (n, width), dtype=torch.uint8, device=device, generator=rng
    )


@pytest.mark.parametrize(
    "pairs",
    [
        [(i, i + 12) for i in range(9)],
        [(0, i + 12) for i in range(9)],
        [(i, i + 1) for i in range(9)],
        [(i, (i + 1) % 9) for i in range(9)],
        [(i, i) for i in range(9)],
        [(i, i + 12) for i in range(8)] + [(0, 12)],
        [(-1, 0)] + [(i, i + 10) for i in range(1, 9)],
    ],
)
@pytest.mark.parametrize("width", [16392, 16387])
@pytest.mark.parametrize("device", DEVICES)
def test_kv_copy_snapshot(monkeypatch, pairs, width, device):
    monkeypatch.setenv("VLLM_METAX_FAST_KV_COPY", "1")
    cache = _blocks(24, width, device)
    expected = cache.clone()
    copies = _copies(pairs)
    monkeypatch.setenv("VLLM_METAX_BATCHED_KV_COPY", "0")
    copy_kv_cache_blocks_inplace([expected], 24, copies)
    monkeypatch.setenv("VLLM_METAX_BATCHED_KV_COPY", "1")
    copy_kv_cache_blocks_inplace([cache, cache], 24, copies)
    assert torch.equal(cache, expected)


@pytest.mark.parametrize(
    "srcs,dsts,safe",
    [
        ((0, 0), (2, 3), True),
        ((0, 1), (2, 2), False),
        ((0, 1), (1, 2), False),
        ((0, 1), (1, 0), False),
        ((-1, 1), (2, 3), False),
        ((0, 1), (2, -1), False),
        ((0, 4), (2, 3), False),
        ((0, 1), (2, 4), False),
    ],
)
def test_kv_copy_index_safety(srcs, dsts, safe):
    assert _can_batch_kv_block_copies(srcs, dsts, 4) is safe


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("padded", [False, True])
def test_kv_copy_packed_layers(monkeypatch, device, padded):
    # Two layer views share a row. Padding outside the cache forces the
    # virtual-block fallback, where only the selected views may change.
    monkeypatch.setenv("VLLM_METAX_FAST_KV_COPY", "1")
    monkeypatch.setenv("VLLM_METAX_BATCHED_KV_COPY", "1")
    buf = _blocks(42 if padded else 40, 256, device)
    expected = buf.clone()
    cache = buf[1:-1] if padded else buf
    rows = (expected[1:-1] if padded else expected).view(20, 2, 256)
    pairs = _copies([(i, 19 - i) for i in range(9)])
    for src, dst in pairs:
        if padded:
            rows[dst, :, :192].copy_(rows[src, :, :192])
        else:
            rows[dst].copy_(rows[src])
    copy_kv_cache_blocks_inplace([cache[:, :128], cache[:, 128:192]], 20, pairs)
    assert torch.equal(buf, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.int8, torch.bfloat16, torch.float16])
def test_kv_copy_offset_first_and_mixed_layouts(monkeypatch, device, dtype):
    """Copy the full packed row even if the first layer has an offset."""
    monkeypatch.setenv("VLLM_METAX_FAST_KV_COPY", "1")
    monkeypatch.setenv("VLLM_METAX_BATCHED_KV_COPY", "1")
    packed = _blocks(42, 16392, device)
    typed = packed.view(dtype)
    unaligned = _blocks(42, 4099, device)
    expected = [buf.clone() for buf in (packed, unaligned)]
    copies = _copies([(i // 2, 41 - i) for i in range(21)])
    for buf in expected:
        for src, dst in copies:
            buf[dst].copy_(buf[src])
    copy_kv_cache_blocks_inplace([typed[:, 16:], unaligned, typed[:, :16]], 42, copies)
    assert torch.equal(packed, expected[0])
    assert torch.equal(unaligned, expected[1])


@pytest.mark.skipif(not current_platform.is_maca(), reason="MACA allocation regression")
@pytest.mark.parametrize("n,width", [(9, 1048584), (32, 1048584), (1024, 65544)])
def test_kv_copy_bounded_peak(monkeypatch, n, width):
    """A disjoint batch must not materialize a full gather temporary."""
    monkeypatch.setenv("VLLM_METAX_FAST_KV_COPY", "1")
    monkeypatch.setenv("VLLM_METAX_BATCHED_KV_COPY", "1")
    cache = _blocks(2 * n, width, "cuda")
    pairs = _copies([(i, n + i) for i in range(n)])
    copy_kv_cache_blocks_inplace([cache], 2 * n, pairs)
    cache[n:].zero_()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    copy_kv_cache_blocks_inplace([cache], 2 * n, pairs)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    assert torch.equal(cache[:n], cache[n:])
    assert peak < width
