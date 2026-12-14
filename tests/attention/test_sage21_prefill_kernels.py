# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import weakref

import pytest
import torch

from vllm.platforms import current_platform
from kernvane.model_executor.layers.attention.mla_attention import _use_masked_mha
from kernvane.model_executor.layers.fused_moe.sage_w4a8_a2 import shape_supported


def test_use_masked_mha_requires_opt_in_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KERNVANE_SAGE21_MASKED_MHA", raising=False)
    monkeypatch.setattr(current_platform, "is_maca", lambda: True)
    assert not _use_masked_mha(
        qk_head_dim=256,
        v_head_dim=256,
        backend_name="FLASHMLA_SPARSE",
        tensor_parallel_size=4,
        query_len=8192,
        seq_len=8192,
        has_context=False,
    )


@pytest.mark.parametrize(
    ("query_len", "seq_len", "has_context", "expected"),
    [
        (8192, 8192, False, True),
        (49152, 49152, False, True),
        (65536, 65536, False, False),
        (1024, 34816, True, True),
        (512, 34816, True, False),
        (4096, 65536, True, True),
        (2048, 65536, True, False),
        (4096, 70000, True, False),
    ],
)
def test_use_masked_mha_thresholds_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
    query_len: int,
    seq_len: int,
    has_context: bool,
    expected: bool,
) -> None:
    monkeypatch.setenv("KERNVANE_SAGE21_MASKED_MHA", "1")
    monkeypatch.setattr(current_platform, "is_maca", lambda: True)
    assert (
        _use_masked_mha(
            qk_head_dim=256,
            v_head_dim=256,
            backend_name="FLASHMLA_SPARSE",
            tensor_parallel_size=4,
            query_len=query_len,
            seq_len=seq_len,
            has_context=has_context,
        )
        is expected
    )


def test_sage_w4a8_a2_rejects_cpu_or_bad_shape() -> None:
    assert not shape_supported(torch.empty((8, 1024), dtype=torch.bfloat16))
    assert not shape_supported(torch.empty((8, 512), dtype=torch.bfloat16))


def _reference_index_metadata(
    q_lens: list[int], total_q: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """The construction the wrapper used before the cache, kept as a reference."""
    if len(q_lens) == 1:
        n_q_tiles = (total_q + 127) // 128
        return (
            torch.zeros((total_q,), dtype=torch.int32, device=device),
            torch.arange(total_q, dtype=torch.int32, device=device) >> 7,
            torch.zeros((n_q_tiles,), dtype=torch.int32, device=device),
            torch.arange(n_q_tiles, dtype=torch.int32, device=device),
            n_q_tiles,
        )
    req_indices, qtile_indices = [], []
    row_req = torch.empty((total_q,), dtype=torch.int32, device=device)
    row_qtile = torch.empty((total_q,), dtype=torch.int32, device=device)
    tile_base = row_base = 0
    for b, ql in enumerate(q_lens):
        nt = (ql + 127) // 128
        req_indices.extend([b] * nt)
        qtile_indices.extend(range(nt))
        row_req[row_base : row_base + ql] = b
        row_qtile[row_base : row_base + ql] = tile_base + (
            torch.arange(ql, dtype=torch.int32) >> 7
        )
        tile_base += nt
        row_base += ql
    return (
        row_req,
        row_qtile,
        torch.tensor(req_indices, dtype=torch.int32, device=device),
        torch.tensor(qtile_indices, dtype=torch.int32, device=device),
        tile_base,
    )


@pytest.mark.parametrize(
    "q_lens",
    [
        [1],
        [512],
        [8192],
        [1024] * 8,
        [128 + 251 * i for i in range(32)],
        [129, 4096, 255],
    ],
)
def test_masked_mha_index_metadata_matches_the_uncached_construction(
    q_lens: list[int],
) -> None:
    from kernvane.models.glm5next.metax import sage21_prefill_kernels as kernels

    kernels._MHA_INDEX_CACHE.clear()
    device = torch.device("cpu")
    total_q = sum(q_lens)
    got = kernels._masked_mha_index_metadata(q_lens, total_q, device)
    ref = _reference_index_metadata(q_lens, total_q, device)
    assert got[4] == ref[4]
    for actual, expected in zip(got[:4], ref[:4]):
        assert actual.dtype == torch.int32
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_masked_mha_index_metadata_reuses_one_step_and_rebuilds_on_a_new_batch() -> None:
    from kernvane.models.glm5next.metax import sage21_prefill_kernels as kernels

    kernels._MHA_INDEX_CACHE.clear()
    device = torch.device("cpu")
    first = kernels._masked_mha_index_metadata([1024] * 8, 8192, device)
    again = kernels._masked_mha_index_metadata([1024] * 8, 8192, device)
    assert all(a is b for a, b in zip(first[:4], again[:4])) and first[4] == again[4]

    other = kernels._masked_mha_index_metadata([512, 768], 1280, device)
    assert other[4] == 4 + 6 and other[0][0].item() == 0 and other[0][-1].item() == 1
    assert len(kernels._MHA_INDEX_CACHE) <= kernels._MHA_INDEX_CACHE_LIMIT


def test_fn_bf16_cache_reuses_a_live_weight_and_follows_in_place_updates() -> None:
    from kernvane.models.glm5next.metax import sage21_prefill_kernels as kernels

    kernels._FN_BF16_CACHE.clear()
    fn = torch.randn((24, 4 * 32))
    first = kernels._cached_fn_bf16_t(fn, hc_mult=4, hidden_size=32, mix_size=24)
    assert first.shape == (4 * 32, 24)
    torch.testing.assert_close(
        first, fn.to(torch.bfloat16).t().contiguous(), rtol=0, atol=0
    )
    assert kernels._cached_fn_bf16_t(fn, hc_mult=4, hidden_size=32, mix_size=24) is first

    fn.add_(1.0)
    updated = kernels._cached_fn_bf16_t(fn, hc_mult=4, hidden_size=32, mix_size=24)
    assert updated is not first
    torch.testing.assert_close(
        updated, fn.to(torch.bfloat16).t().contiguous(), rtol=0, atol=0
    )


def test_fn_bf16_cache_does_not_return_an_entry_for_a_reused_id() -> None:
    from kernvane.models.glm5next.metax import sage21_prefill_kernels as kernels

    kernels._FN_BF16_CACHE.clear()
    stale = torch.randn((24, 4 * 32)).to(torch.bfloat16).t().contiguous()
    replacement = torch.randn((24, 4 * 32))
    dead = weakref.ref(torch.empty(1))
    # A freed tensor's id can be reused by the next allocation; the stale entry
    # must miss instead of returning the transpose of another weight.
    kernels._FN_BF16_CACHE[id(replacement)] = (dead, 0, stale)
    got = kernels._cached_fn_bf16_t(replacement, hc_mult=4, hidden_size=32, mix_size=24)
    assert got is not stale
    torch.testing.assert_close(
        got, replacement.to(torch.bfloat16).t().contiguous(), rtol=0, atol=0
    )


def test_fn_bf16_cache_stays_bounded() -> None:
    from kernvane.models.glm5next.metax import sage21_prefill_kernels as kernels

    kernels._FN_BF16_CACHE.clear()
    weights = [
        torch.randn((24, 4 * 32)) for _ in range(kernels._FN_BF16_CACHE_LIMIT + 4)
    ]
    for weight in weights:
        kernels._cached_fn_bf16_t(weight, hc_mult=4, hidden_size=32, mix_size=24)
    assert len(kernels._FN_BF16_CACHE) == kernels._FN_BF16_CACHE_LIMIT
    # A live weight that fell out of the cache is simply rebuilt, never confused
    # with another tensor.
    again = kernels._cached_fn_bf16_t(weights[0], hc_mult=4, hidden_size=32, mix_size=24)
    torch.testing.assert_close(
        again, weights[0].to(torch.bfloat16).t().contiguous(), rtol=0, atol=0
    )


@pytest.mark.skipif(
    not current_platform.is_maca() or not torch.cuda.is_available(),
    reason="requires the MetaX GPU target",
)
def test_triton_prefill_kernels_parity() -> None:
    from kernvane.models.glm5next.metax.sage21_prefill_kernels import (
        fast_moe_sum8,
        fused_rms_norm_gated_maca,
    )

    x = torch.randn((512, 16, 128), device="cuda", dtype=torch.bfloat16)
    g = torch.randn_like(x)
    w = torch.randn((128,), device="cuda", dtype=torch.bfloat16)
    got = fused_rms_norm_gated_maca(x, g, w, eps=1e-5, activation="sigmoid")
    xf = x.float()
    ref = (
        xf
        * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        * w.float()
        * torch.sigmoid(g.float())
    ).to(torch.bfloat16)
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

    moe_in = torch.randn((256, 8, 4096), device="cuda", dtype=torch.bfloat16)
    moe_out = torch.empty((256, 4096), device="cuda", dtype=torch.bfloat16)
    fast_moe_sum8(moe_in, moe_out)
    torch.testing.assert_close(
        moe_out, moe_in.float().sum(dim=1).to(torch.bfloat16), rtol=0, atol=0
    )
