# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Regression tests for the automatically installed MoE alignment dispatch."""

import importlib
import sys
from types import SimpleNamespace

import pytest
import torch
from vllm import _custom_ops as ops

from vllm_metax.ops import c550_decode_ops as decode
from vllm_metax.patch.enhancement.performance import fast_moe_align as dispatch


def test_installed_fallback(monkeypatch):
    assert ops.moe_align_block_size is dispatch._kernvane_moe_align_block_size
    assert ops.moe_align_block_size is not dispatch._orig_moe_align_block_size
    monkeypatch.setenv("KERNVANE_C550_FAST_MOE_ALIGN", "0")
    calls = []
    monkeypatch.setattr(
        dispatch, "_orig_moe_align_block_size", lambda *a: calls.append(a)
    )
    ids = torch.zeros((1, 1), dtype=torch.int32)
    args = (ids, 1, 1, ids.clone(), ids.clone(), ids.clone(), ids.clone(), ids.clone())
    ops.moe_align_block_size(*args)
    assert len(calls) == 1 and all(x is y for x, y in zip(calls[0], args, strict=True))


def test_optional_binary_selection(monkeypatch):
    # Only the device and optional binary boundaries are unavailable on CPU.
    resolve = decode._moe_align_kernel.__wrapped__
    device = torch.device("cuda:0")
    name = "vllm_metax.ops._moe_align"
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "MetaX C550")
    old = SimpleNamespace(fast_moe_align_block_size=object())
    monkeypatch.setattr(decode, "get_decode_ops_ext", lambda: old)
    monkeypatch.setitem(sys.modules, name, None)
    assert resolve(device) is None
    old.checked_moe_align = True
    assert resolve(device) is old.fast_moe_align_block_size
    standalone = SimpleNamespace(
        checked_moe_align=True, fast_moe_align_block_size=object()
    )
    monkeypatch.setitem(sys.modules, name, standalone)
    assert resolve(device) is standalone.fast_moe_align_block_size
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "other")
    assert resolve(device) is None


@pytest.fixture
def native(monkeypatch):
    if (
        not torch.cuda.is_available()
        or not torch.cuda.get_device_name().upper().endswith("C550")
    ):
        pytest.skip("Requires a C550")
    if importlib.util.find_spec("vllm_metax.ops._moe_align") is None:
        pytest.skip("Build tools/build_moe_align.py --install first")
    ext = importlib.import_module("vllm_metax.ops._moe_align")
    assert ext.checked_moe_align
    assert not hasattr(ext, "fused_gate_linear_fp32")
    monkeypatch.setenv("KERNVANE_C550_FAST_MOE_ALIGN", "1")
    monkeypatch.setenv("KERNVANE_C550_FAST_DECODE_OPS", "1")
    return ext


def _guarded(size):
    pool = torch.full((size + 32,), -173, dtype=torch.int32, device="cuda")
    return pool, pool[16:-16]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("n", [1, 63, 1023, 1024])
def test_replay_preserves_neighboring_slots(native, dtype, n):
    experts, block = 97, 16
    ids = torch.arange(n, device="cuda", dtype=dtype).remainder_(experts)
    size = min(n * block, n + experts * (block - 1))
    pools, outputs = zip(*[_guarded(k) for k in (size, (size + block - 1) // block, 1)])
    assert decode._moe_align_kernel(ids.device) is native.fast_moe_align_block_size
    assert decode.try_fast_moe_align_block_size(ids, experts, block, *outputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.moe_align_block_size(ids, experts, block, *outputs)

    for concentrated in (False, True):
        if concentrated:
            ids.fill_(experts - 1)
        for pool in pools:
            pool.fill_(-173)
        graph.replay()
        tokens, blocks, padded = [t.cpu().tolist() for t in outputs]
        for pool in pools:
            assert (pool[:16] == -173).all() and (pool[-16:] == -173).all()
        routes = ids.tolist()
        expected = sum((routes.count(i) + block - 1) // block for i in set(routes))
        assert padded == [expected * block]
        assert sorted(t for t in tokens[: padded[0]] if t != n) == list(range(n))
        for j, t in enumerate(tokens[: padded[0]]):
            if t != n:
                assert routes[t] == blocks[j // block]


def test_reject_bad_workspace_before_launch(native):
    ids = torch.arange(8, device="cuda", dtype=torch.int32)
    pool, tokens = _guarded(128)
    _, blocks = _guarded(8)
    _, count = _guarded(1)
    for output in (
        (tokens[:-1], blocks, count),
        (tokens, blocks[:-1], count),
        (tokens, blocks, count[:0]),
        (tokens, tokens[:8], count),
        (pool[17:-15], blocks, count),
    ):
        with pytest.raises(RuntimeError, match="MoE align:"):
            native.fast_moe_align_block_size(ids, 8, 16, *output)
    assert (pool == -173).all()
    assert (blocks == -173).all() and count.item() == -173
    too_many = torch.zeros(1025, device="cuda", dtype=torch.int32)
    assert not decode.try_fast_moe_align_block_size(
        too_many, 8, 16, tokens, blocks, count
    )
