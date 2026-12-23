# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for MX-GQA-K8V4 V-Only BF16 Shield state management & coherence."""

from __future__ import annotations

import pytest
import torch

import vllm_metax.v1.attention.ops.gqa_kv_mx_k8v4 as mod


@pytest.fixture(autouse=True)
def _clean_vshield_pool(monkeypatch):
    mod._VSHIELD_POOL.clear()
    monkeypatch.setenv("KERNVANE_MX_GQA_SHIELD", "1")
    yield
    mod._VSHIELD_POOL.clear()


def test_vshield_two_zone_protects_sink_from_local_eviction():
    blk_to_vs = torch.full((256,), -1, dtype=torch.int32)
    vs_pool = torch.zeros((32, 16, 4, 128), dtype=torch.bfloat16)
    st = mod._VShieldState(
        blk_to_vshield=blk_to_vs,
        vshield_pool=vs_pool,
        kv_shape=(256, 16, 4, 208),
        max_shield=32,
    )
    assert st.sink_cap == 16

    # Pin 4 sink blocks
    newly_s = st.pin_blocks([1, 2, 3, 4], [])
    assert newly_s == [1, 2, 3, 4]
    sink_slots = {b: int(st.blk_to_vshield[b].item()) for b in [1, 2, 3, 4]}
    assert all(0 <= s < st.sink_cap for s in sink_slots.values())

    # Flood the local zone with 40 local blocks (> local_cap = 16)
    st.pin_blocks([], list(range(20, 60)))

    # Every sink block must STILL be pinned at its exact original slot!
    for b, s in sink_slots.items():
        assert int(st.blk_to_vshield[b].item()) == s
    # Evicted early local blocks must have been cleanly reset to -1
    assert int(st.blk_to_vshield[20].item()) == -1
    # Most recent 16 local blocks (44..59) must be pinned in [sink_cap, max_shield)
    for b in range(44, 60):
        slot = int(st.blk_to_vshield[b].item())
        assert st.sink_cap <= slot < st.max_shield


def test_get_vshield_state_invalidates_on_shape_change_same_ptr(monkeypatch):
    monkeypatch.setenv("KERNVANE_MX_GQA_SHIELD_BLOCKS", "64")
    # Allocate one backing buffer so two different-shaped views share data_ptr()
    backing = torch.zeros((512 * 16 * 4 * 208,), dtype=torch.uint8)
    dummy_kv = backing[: 64 * 16 * 4 * 208].view(64, 16, 4, 208)
    real_kv = backing.view(512, 16, 4, 208)
    assert dummy_kv.data_ptr() == real_kv.data_ptr()

    st_dummy = mod._get_vshield_state(dummy_kv, head_dim=128)
    assert st_dummy is not None
    assert st_dummy.blk_to_vshield.shape == (64,)

    st_real = mod._get_vshield_state(real_kv, head_dim=128)
    assert st_real is not None
    assert st_real is not st_dummy
    assert st_real.blk_to_vshield.shape == (512,)


def test_pin_prefill_vshield_skips_unwritten_and_dummy_blocks(monkeypatch):
    block_size = 16
    num_blocks = 64
    h_kv, d = 4, 128
    kv_u8 = torch.zeros((num_blocks, block_size, h_kv, 208), dtype=torch.uint8)
    st = mod._get_vshield_state(kv_u8, head_dim=d)
    assert st is not None

    write_calls = []

    def fake_write(k, v, kv, sm, *, blk_to_vshield=None, vshield_pool=None):
        write_calls.append(sm.tolist())

    monkeypatch.setattr(
        "kernvane_kernels.ops.mx_gqa_k8v4.mx_gqa_k8v4_write", fake_write
    )

    k_dummy = torch.zeros((4, h_kv, d), dtype=torch.bfloat16)
    v_dummy = torch.zeros((4, h_kv, d), dtype=torch.bfloat16)

    # 1. Dummy profiling / warmup step with slot_mapping = [-1, -1, -1, -1]
    mod._pin_prefill_vshield(
        st,
        k_dummy,
        v_dummy,
        kv_u8,
        torch.full((4,), -1, dtype=torch.int64),
        torch.tensor([[0, 0, 0, 0]], dtype=torch.int32),
        torch.tensor([0, 4], dtype=torch.int32),
    )
    assert int(st.blk_to_vshield[0].item()) == -1
    assert len(write_calls) == 0

    # 2. Prefix-cached continuation: blocks [1, 2, 3, 4] are cached (NOT in slot_mapping_p),
    #    block 5 is mid-block continuation (offsets 8..15 only, NO offset 0!),
    #    block 6 starts at offset 0 (offsets 0..7 -> eligible!).
    sm = torch.tensor(
        [5 * block_size + i for i in range(8, 16)]
        + [6 * block_size + i for i in range(0, 8)],
        dtype=torch.int64,
    )
    k_p = torch.zeros((16, h_kv, d), dtype=torch.bfloat16)
    v_p = torch.zeros((16, h_kv, d), dtype=torch.bfloat16)
    bt = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int32)
    cu_k = torch.tensor([0, 5 * block_size + 8], dtype=torch.int32)

    mod._pin_prefill_vshield(st, k_p, v_p, kv_u8, sm, bt, cu_k)

    # Blocks 1..4 (cached) and block 5 (no offset-0 write) MUST stay -1 (no zero/stale V!)
    for b in (1, 2, 3, 4, 5):
        assert int(st.blk_to_vshield[b].item()) == -1
    # Block 6 (starts at offset 0) MUST be pinned in the local zone and mirrored
    assert int(st.blk_to_vshield[6].item()) >= st.sink_cap
    assert len(write_calls) == 1


@pytest.mark.parametrize("option", ["softcap", "alibi", "sinks", "noncausal"])
def test_incompatible_attention_rejected_before_packed_read(option):
    from types import SimpleNamespace

    aux = torch.ones(4)
    q = torch.zeros((1, 4, 128), dtype=torch.bfloat16)
    # No cache is allocated: the contract check must precede any packed read.
    with pytest.raises(ValueError, match="MX-GQA"):
        mod.forward_mx_gqa_k8v4(
            q,
            q,
            q,
            torch.empty(0),
            SimpleNamespace(causal=option != "noncausal", num_actual_tokens=1),
            q,
            0.1,
            (-1, -1),
            30.0 if option == "softcap" else 0.0,
            aux if option == "alibi" else None,
            aux if option == "sinks" else None,
            2,
            None,
        )


def test_variable_continuation_including_empty_and_padded_requests():
    offsets = torch.tensor([0, 3, 3, 4, 6], dtype=torch.int32)
    context = torch.tensor([0, 10, 10, 17, 40], dtype=torch.int32)
    ids, lens = mod._build_continuation_q_meta(offsets, context, 7)
    assert ids.tolist() == [0, 0, 0, 2, 3, 3, 4]
    assert lens.tolist() == [8, 9, 10, 7, 22, 23, 0]
    assert ids.dtype == lens.dtype == torch.int32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_mixed_mtp_graph_refreshes_context(monkeypatch):
    from types import SimpleNamespace
    from kernvane_kernels.ops.mx_gqa_k8v4 import mx_gqa_k8v4_paged_decode

    monkeypatch.setenv("KERNVANE_MX_GQA_SHIELD", "1")
    # An average Q length of 2 does not imply uniform decode.
    dev = "cuda"
    q = torch.randn((4, 4, 128), device=dev, dtype=torch.bfloat16)
    kv = torch.empty((40, 1, 16, 104), device=dev, dtype=torch.bfloat16)
    bt = torch.tensor([[11], [33]], device=dev, dtype=torch.int32)
    cu_q = torch.tensor([0, 1, 4], device=dev, dtype=torch.int32)
    seq = torch.tensor([6, 9], device=dev, dtype=torch.int32)
    slots = (bt.long() * 16 + torch.arange(16, device=dev)).flatten()
    x = torch.randn((32, 1, 128), device=dev, dtype=torch.bfloat16)
    mod.concat_and_cache_mx_gqa_k8v4(x, x, kv, slots)
    meta = SimpleNamespace(
        num_actual_tokens=4,
        causal=True,
        mx_uniform_decode=False,
        query_start_loc=cu_q,
        split_decode_num_reqs=2,
        split_decode_num_tokens=4,
        split_prefill_num_reqs=0,
        split_decode_block_table=bt,
        split_decode_seq_lens=seq,
    )
    out = torch.empty_like(q)

    def run():
        mod.forward_mx_gqa_k8v4(
            q, x, x, kv, meta, out, 0.1, (-1, -1), 0.0, None, None, 2, None
        )

    run()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    seq.add_(2)
    g.replay()
    ref = mx_gqa_k8v4_paged_decode(
        q,
        kv.view(torch.uint8).transpose(1, 2),
        bt,
        seq,
        0.1,
        q_req_ids=torch.tensor([0, 1, 1, 1], device=dev, dtype=torch.int32),
        q_ctx_lens=torch.tensor([8, 9, 10, 11], device=dev, dtype=torch.int32),
    )
    torch.testing.assert_close(out, ref, atol=0.01, rtol=0.01)
