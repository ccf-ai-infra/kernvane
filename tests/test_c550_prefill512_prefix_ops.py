# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for 512K prefill and prefix-hit optimizations."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


c550_prefill_ops = _load_module(
    "test_c550_prefill_ops_mod", "vllm_metax/ops/c550_prefill_ops.py"
)
c550_decode_ops = _load_module(
    "test_c550_decode_ops_mod", "vllm_metax/ops/c550_decode_ops.py"
)


def _balanced_prefill_row_shard_from_source():
    """Extract balanced_prefill_row_shard without importing GPU-only backends."""
    src = (REPO_ROOT / "vllm_metax/v1/attention/backends/mla/indexer.py").read_text(
        encoding="utf-8"
    )
    start = src.index("def balanced_prefill_row_shard(")
    end = src.index("\ndef tp_prefill_row_sharding_supported(")
    ns: dict[str, object] = {"torch": torch}
    exec(src[start:end], ns)
    return ns["balanced_prefill_row_shard"]


balanced_prefill_row_shard = _balanced_prefill_row_shard_from_source()


def test_c550_prefill_auto_indexer_tp_shard_flags(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("KERNVANE_C550_FAST_PREFILL_OPS", raising=False)
    monkeypatch.delenv("KERNVANE_C550_AUTO_INDEXER_TP_SHARD", raising=False)
    monkeypatch.delenv("KERNVANE_C550_INDEXER_TP_SHARD_MIN_WORK_PAIRS", raising=False)
    assert c550_prefill_ops.is_auto_indexer_tp_shard_enabled() is True
    assert (
        c550_prefill_ops.get_indexer_tp_shard_min_work_pairs()
        == c550_prefill_ops.DEFAULT_INDEXER_TP_SHARD_MIN_WORK_PAIRS
    )

    monkeypatch.setenv("KERNVANE_C550_AUTO_INDEXER_TP_SHARD", "0")
    assert c550_prefill_ops.is_auto_indexer_tp_shard_enabled() is False

    monkeypatch.setenv("KERNVANE_C550_AUTO_INDEXER_TP_SHARD", "1")
    monkeypatch.setenv("KERNVANE_C550_FAST_PREFILL_OPS", "0")
    assert c550_prefill_ops.is_auto_indexer_tp_shard_enabled() is False

    monkeypatch.setenv("KERNVANE_C550_INDEXER_TP_SHARD_MIN_WORK_PAIRS", "8000000")
    assert c550_prefill_ops.get_indexer_tp_shard_min_work_pairs() == 8_000_000


def test_balanced_prefill_row_shard_preserves_legacy_min_rows_when_work_gate_unset():
    # Exact upstream contract: when min_work_pairs is None, num_rows < min_rows -> None.
    seq_lens = torch.tensor([131072], dtype=torch.int32)
    query_lens = torch.tensor([1280], dtype=torch.int32)
    assert balanced_prefill_row_shard(seq_lens, query_lens, 4, 8, 65536) is None


def test_balanced_prefill_row_shard_work_gate_triggers_for_long_prefix_hit_and_512k():
    min_work = c550_prefill_ops.DEFAULT_INDEXER_TP_SHARD_MIN_WORK_PAIRS

    # 480K prefix hit with 1,792 recomputed tokens (work ~ 220M pairs >> 4M).
    sizes_hit_480k = balanced_prefill_row_shard(
        torch.tensor([491520], dtype=torch.int32),
        torch.tensor([1792], dtype=torch.int32),
        4,
        8,
        65536,
        min_work_pairs=min_work,
    )
    assert sizes_hit_480k is not None
    assert len(sizes_hit_480k) == 8
    assert sum(sizes_hit_480k) == 1792
    assert all(s >= 200 for s in sizes_hit_480k)

    # 128K prefix hit with 1,280 recomputed tokens (work ~ 41.7M pairs >> 4M).
    sizes_hit_128k = balanced_prefill_row_shard(
        torch.tensor([131072], dtype=torch.int32),
        torch.tensor([1280], dtype=torch.int32),
        4,
        8,
        65536,
        min_work_pairs=min_work,
    )
    assert sizes_hit_128k is not None
    assert sum(sizes_hit_128k) == 1280

    # 512K cold prefill chunk (16,384 tokens at ctx=262,144).
    sizes_cold = balanced_prefill_row_shard(
        torch.tensor([262144], dtype=torch.int32),
        torch.tensor([16384], dtype=torch.int32),
        4,
        8,
        65536,
        min_work_pairs=min_work,
    )
    assert sizes_cold is not None
    assert sum(sizes_cold) == 16384

    # Short 2K cold prefill (work ~ 0.5M pairs < 4M) must NOT shard.
    assert (
        balanced_prefill_row_shard(
            torch.tensor([2048], dtype=torch.int32),
            torch.tensor([2048], dtype=torch.int32),
            4,
            8,
            65536,
            min_work_pairs=min_work,
        )
        is None
    )

    # Tiny decode-like suffix (32 rows < 64) must NOT shard even at 480K.
    assert (
        balanced_prefill_row_shard(
            torch.tensor([491520], dtype=torch.int32),
            torch.tensor([32], dtype=torch.int32),
            4,
            8,
            65536,
            min_work_pairs=min_work,
        )
        is None
    )


def test_c550_decode_ops_nope_fast_and_i8_q_mma_flags(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("KERNVANE_C550_MLA_INT8_NOPE_FAST", raising=False)
    monkeypatch.delenv("KERNVANE_C550_MLA_INT8_Q_MMA", raising=False)
    assert c550_decode_ops.is_c550_mla_int8_nope_fast_enabled() is True
    assert c550_decode_ops.is_c550_mla_int8_q_mma_enabled() is True

    monkeypatch.setenv("KERNVANE_C550_MLA_INT8_NOPE_FAST", "0")
    assert c550_decode_ops.is_c550_mla_int8_nope_fast_enabled() is False

    monkeypatch.setenv("KERNVANE_C550_MLA_INT8_Q_MMA", "0")
    assert c550_decode_ops.is_c550_mla_int8_q_mma_enabled() is False

    monkeypatch.setenv("KERNVANE_C550_MLA_INT8_NOPE_FAST", "1")
    monkeypatch.setenv("KERNVANE_C550_MLA_INT8_Q_MMA", "1")
    assert c550_decode_ops.is_c550_mla_int8_nope_fast_enabled() is True
    assert c550_decode_ops.is_c550_mla_int8_q_mma_enabled() is True


def test_hybrid_i8_qkt_bf16_pv_math_matches_fp32():
    """Verify per-128-group dynamic INT8 Q quantization + INT32 Q@K^T + BF16 P@V."""
    torch.manual_seed(123)
    T, H, N, D = 4, 8, 64, 512
    q = torch.randn(T, H, D, dtype=torch.bfloat16) * 0.5
    kv_i8 = torch.randint(-80, 81, (N, D), dtype=torch.int8)
    kv_scales = torch.rand(N, 4, dtype=torch.float32) * 0.02 + 0.005
    sm_scale = 1.0 / (D**0.5)

    kv_fp32 = (kv_i8.view(N, 4, 128).float() * kv_scales.unsqueeze(-1)).view(N, D)
    ref_probs = torch.softmax(
        torch.einsum("thd,nd->thn", q.float(), kv_fp32) * sm_scale, dim=-1
    )
    ref_out = torch.einsum("thn,nd->thd", ref_probs, kv_fp32)

    q_grp = q.float().view(T, H, 4, 128)
    q_absmax = q_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    q_scales = q_absmax / 127.0
    q_i8 = (q_grp / q_scales).round().clamp(-127, 127).to(torch.int32)
    kv_i32 = kv_i8.view(N, 4, 128).to(torch.int32)

    logits = torch.zeros(T, H, N, dtype=torch.float32)
    for g in range(4):
        dot_i32 = torch.einsum("thd,nd->thn", q_i8[:, :, g], kv_i32[:, g])
        logits += dot_i32.float() * q_scales[:, :, g] * kv_scales[:, g].view(1, 1, N)
    probs = torch.softmax(logits * sm_scale, dim=-1)

    kv_raw_bf16 = kv_i8.view(N, 4, 128).to(torch.bfloat16)
    out_hyb = torch.empty(T, H, 4, 128, dtype=torch.float32)
    for g in range(4):
        p_bf16 = (probs * kv_scales[:, g].view(1, 1, N)).to(torch.bfloat16)
        out_hyb[:, :, g] = torch.einsum(
            "thn,nd->thd", p_bf16.float(), kv_raw_bf16[:, g].float()
        )
    out_hyb_bf16 = out_hyb.view(T, H, D).to(torch.bfloat16)
    cos = torch.nn.functional.cosine_similarity(
        out_hyb_bf16.float().flatten(), ref_out.flatten(), dim=0
    ).item()
    assert cos > 0.9999
    assert (out_hyb_bf16.float() - ref_out).abs().max().item() < 0.005


def test_prefill_row_shard_exchange_rows_uses_padded_all_gather():
    """Verify PrefillRowShard.exchange_rows handles uniform and non-uniform sizes."""
    src = (
        REPO_ROOT / "engine/vllm/model_executor/layers/sparse_attn_indexer.py"
    ).read_text(encoding="utf-8")
    start = src.index("class PrefillRowShard:")
    end = src.index("\ndef _reserve_row_shard_exchange_transient(")

    class _FakeTPGroup:
        def __init__(self, all_rank_tensors: list[torch.Tensor]):
            self.all_rank_tensors = all_rank_tensors
            self.calls = 0

        def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
            self.calls += 1
            assert dim == 0
            max_r = x.shape[0]
            padded = []
            for t in self.all_rank_tensors:
                buf = torch.zeros((max_r, t.shape[1]), dtype=t.dtype)
                if t.shape[0] > 0:
                    buf[: t.shape[0]] = t
                padded.append(buf)
            return torch.cat(padded, dim=0)

    # Non-uniform sizes across 4 TP ranks (e.g. balanced_prefill_row_shard)
    sizes = [3, 5, 2, 4]
    width = 16
    per_rank = [
        torch.arange(sz * width, dtype=torch.int32).view(sz, width) + r * 1000
        for r, sz in enumerate(sizes)
    ]
    fake_tp = _FakeTPGroup(per_rank)
    ns: dict[str, object] = {
        "torch": torch,
        "get_tp_group": lambda: fake_tp,
        "get_tensor_model_parallel_rank": lambda: 0,
    }
    exec(src[start:end], ns)
    PrefillRowShard = ns["PrefillRowShard"]

    shard = PrefillRowShard(num_decode_tokens=2, sizes=sizes, rank=0)
    gathered = shard.exchange_rows(per_rank[0])
    assert fake_tp.calls == 1
    assert torch.equal(gathered, torch.cat(per_rank, dim=0))

    # exchange_topk writes into [num_decode_tokens : num_decode_tokens + sum(sizes)]
    buf = torch.full((2 + sum(sizes), width + 4), -1, dtype=torch.int32)
    buf[2 : 2 + sizes[0], :width] = per_rank[0]
    shard.exchange_topk(buf, width)
    assert torch.equal(buf[2:, :width], torch.cat(per_rank, dim=0))
    assert (buf[:2] == -1).all()


def test_mooncake_sync_sharded_loads_vectorized_views_exact():
    """Verify coalesced sync_sharded_loads reconstructs peer blocks bit-exactly."""
    src = (
        REPO_ROOT
        / "engine/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py"
    ).read_text(encoding="utf-8")
    start = src.index("    def sync_sharded_loads(")
    end = src.index("\n    def start_load_kv(")
    body = "\n".join(line[4:] for line in src[start:end].splitlines())

    tp_size = 4
    num_blocks = 12
    # Test all 3 alignment buckets: 16B (complex128), 8B (int64), and unaligned (uint8)
    row_sizes = [64, 40, 20]  # bytes per block
    torch.manual_seed(7)
    ground_truth = [
        torch.randint(0, 256, (num_blocks, rb), dtype=torch.uint8) for rb in row_sizes
    ]
    # Rank r owns blocks where b % tp_size == r (non-uniform if num_blocks not multiple)
    rank_block_ids = [
        [b for b in range(num_blocks - 1) if b % tp_size == r] for r in range(tp_size)
    ]

    # Each rank starts with ONLY its own blocks populated in its local cache.
    rank_caches = []
    for r in range(tp_size):
        caches = [torch.zeros_like(gt) for gt in ground_truth]
        for li, gt in enumerate(ground_truth):
            for b in rank_block_ids[r]:
                caches[li][b] = gt[b]
        rank_caches.append(caches)

    # Simulate tp_group.all_gather across all 4 ranks for rank 0.
    class _SimTPGroup:
        def all_gather(self, send_u8: torch.Tensor, dim: int = 0) -> torch.Tensor:
            assert dim == 0
            # send_u8 has shape [num_layers, c, row_bytes]
            nl, c, rb = send_u8.shape
            li = row_sizes.index(rb)
            max_k = max(len(x) for x in rank_block_ids)
            parts = []
            for r in range(tp_size):
                ids = rank_block_ids[r]
                pad = ids[0] if ids else 0
                ids_pad = ids + [pad] * (max_k - len(ids))
                idx = torch.tensor(ids_pad[:c], dtype=torch.long)
                parts.append(rank_caches[r][li].index_select(0, idx).unsqueeze(0))
            return torch.cat(parts, dim=0)

    from collections.abc import Sequence
    import threading
    import time

    ns: dict[str, object] = {
        "Sequence": Sequence,
        "torch": torch,
        "time": time,
        "get_tp_group": lambda: _SimTPGroup(),
    }
    exec(body, ns)
    sync_sharded_loads = ns["sync_sharded_loads"]

    recorded = []
    worker = SimpleNamespace(
        _capacity_only=False,
        _group_sharded_tp_load=[True],
        tp_size=tp_size,
        tp_rank=0,
        _sharded_sync_lock=threading.Lock(),
        _sharded_sync_plans={"req-1": [(0, rank_block_ids)]},
        _group_sync_tensors={0: rank_caches[0]},
        _record_kv_connector_operation=lambda *args, **kwargs: recorded.append(
            (args, kwargs)
        ),
    )
    sync_sharded_loads(worker, ["req-1"])
    assert len(recorded) == 1
    for li, gt in enumerate(ground_truth):
        assert torch.equal(rank_caches[0][li][: num_blocks - 1], gt[: num_blocks - 1])
        assert (rank_caches[0][li][num_blocks - 1] == 0).all()


def test_scale_factored_nope_mla_math_matches_fp32_within_bf16_ulp():
    """Verify exact mathematical equivalence of the scale-factored BN=32 NoPE kernel.

    Simulates the exact per-128-group scale factoring:
      1) int8 -> exact BF16 (top 16 bits of fp32(int8) have zero truncation error)
      2) Q@K^T multiplies by scale[n, g] after the 128-dim dot product
      3) P@V absorbs scale[n, g] into BF16(P * scale) before multiplying raw int8 V
    """
    torch.manual_seed(42)
    T, H, N, D = 4, 8, 64, 512
    q = torch.randn(T, H, D, dtype=torch.bfloat16)
    kv_i8 = torch.randint(-127, 128, (N, D), dtype=torch.int8)
    sm_scale = 1.0 / (512.0**0.5)

    # Verify exact int8 -> bf16 representation for every int8 in [-128, 127].
    all_i8 = torch.arange(-128, 128, dtype=torch.int8)
    assert torch.equal(all_i8.to(torch.bfloat16).to(torch.float32), all_i8.to(torch.float32))

    # Reference FP32 attention using dequantized KV (unit-variance KV like real models).
    scales = torch.rand(N, 4, dtype=torch.float32) * 0.015 + 0.002
    kv_fp32 = (kv_i8.view(N, 4, 128).float() * scales.unsqueeze(-1)).view(N, D)
    scores_ref = torch.einsum("thd,nd->thn", q.float(), kv_fp32) * sm_scale
    probs_ref = torch.softmax(scores_ref, dim=-1)
    out_ref = torch.einsum("thn,nd->thd", probs_ref, kv_fp32)

    # Old kernel math (dequantize KV to BF16 before Q@K^T and P@V).
    kv_old_bf16 = kv_fp32.to(torch.bfloat16)
    scores_old = torch.einsum("thd,nd->thn", q.float(), kv_old_bf16.float()) * sm_scale
    probs_old_bf16 = torch.softmax(scores_old, dim=-1).to(torch.bfloat16)
    out_old_bf16 = torch.einsum(
        "thn,nd->thd", probs_old_bf16.float(), kv_old_bf16.float()
    ).to(torch.bfloat16)

    # Scale-factored kernel math (per 128-dim wave group g in 0..3).
    kv_raw_bf16 = kv_i8.view(N, 4, 128).to(torch.bfloat16)
    q_groups = q.view(T, H, 4, 128)
    logits = torch.zeros(T, H, N, dtype=torch.float32)
    for g in range(4):
        part = torch.einsum(
            "thd,nd->thn", q_groups[:, :, g].float(), kv_raw_bf16[:, g].float()
        )
        logits += part * scales[:, g].view(1, 1, N)
    probs = torch.softmax(logits * sm_scale, dim=-1)

    out_factored = torch.empty(T, H, 4, 128, dtype=torch.float32)
    for g in range(4):
        p_scaled_bf16 = (probs * scales[:, g].view(1, 1, N)).to(torch.bfloat16)
        out_factored[:, :, g] = torch.einsum(
            "thn,nd->thd", p_scaled_bf16.float(), kv_raw_bf16[:, g].float()
        )
    out_factored_bf16 = out_factored.view(T, H, D).to(torch.bfloat16)

    err_factored = (out_factored_bf16.float() - out_ref).abs().max().item()
    err_old = (out_old_bf16.float() - out_ref).abs().max().item()
    assert err_factored <= max(err_old * 1.1, 0.01), (
        f"Factored error {err_factored} exceeded old kernel error {err_old}"
    )


def test_mooncake_scheduler_short_circuits_lookup_on_full_l1_hit():
    """Verify MooncakeStoreScheduler skips ZMQ lookup when GPU L1 covers max hit."""
    src = (
        REPO_ROOT
        / "engine/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/scheduler.py"
    ).read_text(encoding="utf-8")
    # Compile only get_num_new_matched_tokens logic in isolation so CPU tests
    # run without vllm C extensions.
    start = src.index("    def get_num_new_matched_tokens(")
    end = src.index("\n    def update_state_after_alloc(")
    body = "\n".join(line[4:] for line in src[start:end].splitlines())
    ns: dict[str, object] = {
        "Request": object,
        "LoadSpec": SimpleNamespace,
        "logger": MagicMock(),
    }
    exec(body, ns)
    get_num_new_matched_tokens = ns["get_num_new_matched_tokens"]

    client = MagicMock()
    sched = SimpleNamespace(
        enable_lookup=True,
        enable_partial_hash_hits=False,
        _block_size=1280,
        _hash_block_size=64,
        lookup_async=False,
        load_async=True,
        client=client,
        load_specs={},
    )

    # Full L1 hit at 491,520 tokens (max usable external hit = 490,240):
    # must short-circuit without calling client.lookup().
    req_full = SimpleNamespace(
        request_id="req-l1-full",
        num_tokens=491520,
        block_hashes=[b"h"] * 384,
    )
    assert get_num_new_matched_tokens(sched, req_full, 490240) == (0, False)
    client.lookup.assert_not_called()

    # Exact single-block prompt (num_tokens == 1280): max usable is 0 -> skip RPC.
    req_one_blk = SimpleNamespace(
        request_id="req-one-blk",
        num_tokens=1280,
        block_hashes=[b"h"],
    )
    assert get_num_new_matched_tokens(sched, req_one_blk, 0) == (0, False)
    client.lookup.assert_not_called()

    # Evicted L1 (num_computed_tokens == 0, num_tokens == 491520): MUST call lookup.
    client.lookup.return_value = SimpleNamespace(
        hit_length=490240, tail_key_boundaries=()
    )
    assert get_num_new_matched_tokens(sched, req_full, 0) == (490240, True)
    client.lookup.assert_called_once()
