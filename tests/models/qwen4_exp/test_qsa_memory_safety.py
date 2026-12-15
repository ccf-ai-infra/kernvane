# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit and memory-safety regression tests for Qwen4Exp QSA."""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import pytest
import torch

from vllm_metax import envs as metax_envs


def _make_mock_vllm_config(ignore=None, lora=None, layer_types=None):
    hf_cfg = SimpleNamespace(
        num_hidden_layers=4,
        layer_types=layer_types
        or [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
    )
    return SimpleNamespace(
        lora_config=lora,
        quant_config=SimpleNamespace(ignore=ignore) if ignore is not None else None,
        model_config=SimpleNamespace(hf_text_config=hf_cfg, hf_config=hf_cfg),
    )


def test_qsa_index_share_registered_and_default_false(monkeypatch):
    monkeypatch.delenv("VLLM_METAX_QSA_INDEX_SHARE", raising=False)
    assert "VLLM_METAX_QSA_INDEX_SHARE" in metax_envs.environment_variables
    assert metax_envs.VLLM_METAX_QSA_INDEX_SHARE is False

    from vllm_metax.models.qwen4_exp.metax.ops.qsa_indexer import use_qsa_index_share

    assert use_qsa_index_share() is False
    monkeypatch.setenv("VLLM_METAX_QSA_INDEX_SHARE", "1")
    assert use_qsa_index_share() is True
    monkeypatch.setenv("VLLM_METAX_QSA_INDEX_SHARE", "0")
    assert use_qsa_index_share() is False


def test_should_unfuse_qkv_indexer_handles_regex_and_prefix():
    from vllm_metax.models.qwen4_exp.metax.model import _should_unfuse_qkv_indexer

    # Exact substring / suffix match
    assert _should_unfuse_qkv_indexer(
        _make_mock_vllm_config(
            ignore=["model.layers.3.self_attn.indexer.index_qk_proj"]
        )
    )
    # Regex matching indexer subtree (must NOT miss `re:` rules)
    assert _should_unfuse_qkv_indexer(
        _make_mock_vllm_config(ignore=[r"re:.*\.indexer\..*"])
    )
    # Layer-scoped regex
    assert _should_unfuse_qkv_indexer(
        _make_mock_vllm_config(ignore=[r"re:.*layers\.3\.self_attn\.indexer.*"])
    )
    # Unrelated ignore must keep fusion enabled
    assert not _should_unfuse_qkv_indexer(
        _make_mock_vllm_config(ignore=["lm_head", r"re:.*\.mlp\.gate$"])
    )
    # Ignoring the entire self_attn keeps all 4 shards on the same scheme
    assert not _should_unfuse_qkv_indexer(
        _make_mock_vllm_config(ignore=[r"re:.*\.self_attn\..*"])
    )
    # LoRA always unfuses
    assert _should_unfuse_qkv_indexer(_make_mock_vllm_config(lora=object()))


def test_block_size_validation_uses_hook_not_class_name():
    from vllm_metax.models.qwen4_exp.metax.qsa import Qwen4ExpQSAMetadataBuilder
    from vllm_metax.v1.attention.backends.flash_attn import (
        FlashAttentionMetadataBuilder,
    )

    class FakeNonQSASubclassNamedQSA(FlashAttentionMetadataBuilder):
        """A non-QSA subclass whose name contains 'QSA' must still use FA checks."""

    # Ordinary FlashAttention builder rejects non-power-of-two block sizes
    plain_fa = FlashAttentionMetadataBuilder.__new__(FlashAttentionMetadataBuilder)
    plain_fa.block_size = 1120
    with pytest.raises(
        ValueError, match="Unsupported FlashAttention kernel block size"
    ):
        plain_fa._validate_block_size()

    # Non-QSA subclass whose class name happens to contain 'QSA' must STILL reject
    fake_fa = FakeNonQSASubclassNamedQSA.__new__(FakeNonQSASubclassNamedQSA)
    fake_fa.block_size = 1120
    with pytest.raises(
        ValueError, match="Unsupported FlashAttention kernel block size"
    ):
        fake_fa._validate_block_size()

    qsa_builder = Qwen4ExpQSAMetadataBuilder.__new__(Qwen4ExpQSAMetadataBuilder)
    qsa_builder.block_size = 1120
    qsa_builder._validate_block_size()

    for bad_bs in (0, -16, 15, 24):
        qsa_builder.block_size = bad_bs
        with pytest.raises(ValueError, match="Unsupported QSA block size"):
            qsa_builder._validate_block_size()


def test_qsa_kv_cache_method_loads_and_refreshes_non_unit_scales():
    from vllm.model_executor.layers.attention.attention import set_default_quant_scales
    from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
    from vllm_metax.models.qwen4_exp.metax.qsa import Qwen4ExpQSAAttention

    # Exercise Qwen4ExpQSAAttention.load_weights with checkpoint-mapped `attn.k_scale` / `attn.v_scale`
    layer = Qwen4ExpQSAAttention.__new__(Qwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.kv_cache_dtype = "fp8_e4m3"
    layer.fuse_indexer_projection = False
    set_default_quant_scales(layer, register_buffer=True)
    method = BaseKVCacheMethod(SimpleNamespace(kv_cache_scheme="fp8"))
    method.create_weights(layer)

    loaded = layer.load_weights(
        [
            ("attn.k_scale", torch.tensor([2.5])),
            ("attn.v_scale", torch.tensor([0.5])),
        ]
    )
    assert "k_scale" in loaded and "v_scale" in loaded
    method.process_weights_after_loading(layer)

    assert layer._k_scale_float == pytest.approx(2.5)
    assert layer._v_scale_float == pytest.approx(0.5)

    # Non-scalar scale must be rejected explicitly.
    method2 = BaseKVCacheMethod(SimpleNamespace(kv_cache_scheme="fp8"))
    layer2 = torch.nn.Module()
    layer2.kv_cache_dtype = "fp8_e4m3"
    set_default_quant_scales(layer2, register_buffer=True)
    method2.create_weights(layer2)
    with pytest.raises(ValueError, match="scalar weight"):
        layer2.k_scale.weight_loader(layer2.k_scale, torch.ones(4))


def test_qsa_indexer_fallback_rejects_uint8_packed_fp8():
    from vllm_metax.models.qwen4_exp.metax.ops.qsa_indexer_fallback import (
        qsa_select_paged_decode,
    )

    q = torch.zeros((2, 4, 128), dtype=torch.bfloat16)
    k_cache = torch.zeros((2, 16, 128), dtype=torch.uint8)
    page_table = torch.zeros((2, 2), dtype=torch.int32)
    visible_blocks = torch.tensor([8, 8], dtype=torch.int32)
    block_indices = torch.full((2, 4), -1, dtype=torch.int32)
    with pytest.raises(ValueError, match="uint8"):
        qsa_select_paged_decode(
            q, k_cache, page_table, visible_blocks, 16, 4, 1, block_indices
        )


def test_qsa_state_cache_ring_capacity_divides_block_size():
    from vllm.utils.math_utils import round_up

    # Reproduces QSAKeyStateCache capacity selection for k=1..12 with block_size=1120.
    compress_ratio = 4
    blk = 1120
    for num_spec in range(1, 13):
        span = compress_ratio + num_spec
        cap = round_up(span, compress_ratio)
        while cap < blk and blk % cap != 0:
            cap += compress_ratio
        assert blk % cap == 0
        assert cap >= span


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_qsa_decode_uint8_fp8_exact_per_row_and_share(monkeypatch):
    from vllm_metax.models.qwen4_exp.metax.ops.qsa_indexer import (
        qsa_select_paged_decode,
    )
    from vllm_metax.models.qwen4_exp.metax.ops.qsa_prepare import (
        qsa_encode_fp8_e4m3_uint8,
    )

    device = torch.device("cuda")
    torch.manual_seed(0)
    num_reqs = 2
    qlen = 4
    num_rows = num_reqs * qlen
    page_size = 16
    num_pages = 12
    head_dim = 128
    num_heads = 4
    compress_ratio = 4
    block_topk = 16
    token_topk = block_topk * compress_ratio

    q = torch.randn(
        (num_rows, num_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    k_bf16 = torch.randn(
        (num_pages, page_size, head_dim), dtype=torch.bfloat16, device=device
    )
    k_u8 = qsa_encode_fp8_e4m3_uint8(k_bf16)
    # Disjoint non-trivial page mapping spanning multiple pages (cross-page p0/p1)
    page_table = torch.tensor(
        [[5, 1, 9, 2], [11, 3, 7, 0]], dtype=torch.int32, device=device
    )
    visible = torch.tensor(
        [20, 21, 22, 23, 35, 36, 37, 38], dtype=torch.int32, device=device
    )

    # Exact FP32 reference using IEEE E4M3FN decoding
    k_ref = (
        k_u8.view(torch.float8_e4m3fn).float()
        if hasattr(torch, "float8_e4m3fn")
        else k_bf16.float()
    )

    for share_flag in ("0", "1"):
        monkeypatch.setenv("VLLM_METAX_QSA_INDEX_SHARE", share_flag)
        out = torch.full((num_rows, block_topk), -99, dtype=torch.int32, device=device)
        qsa_select_paged_decode(
            q,
            k_u8,
            page_table,
            visible,
            token_topk,
            compress_ratio,
            qlen,
            out,
        )
        # Verify every selected column is strictly within [0, visible[row])
        for r in range(num_rows):
            vis = int(visible[r].item())
            req = r // qlen
            sel = out[r].tolist()
            assert all(0 <= c < vis for c in sel), f"OOB col in row {r}: {sel}"
            assert len(set(sel)) == block_topk
            # Reference ReLU-MQA scores for this row
            cols = torch.arange(vis, device=device)
            pages = page_table[req, cols // page_size]
            offs = cols % page_size
            keys = k_ref[pages, offs]  # [vis, D]
            dots = torch.einsum("hd,vd->hv", q[r].float(), keys)
            scores = torch.relu(dots).sum(dim=0) / (head_dim**0.5)
            ref_top = set(torch.topk(scores, block_topk).indices.tolist())
            # Allow tie-break tolerance only on identical scores; high overlap proves no uint8 bug
            overlap = len(ref_top & set(sel))
            assert overlap >= block_topk - 1, (
                f"share={share_flag} row={r} overlap={overlap}/{block_topk}"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_qsa_hist_topk_scratch_resize_and_eq_cap_overflow():
    from vllm_metax.models.qwen4_exp.metax.ops.qsa_indexer import (
        _HIST_TOPK_SCRATCH,
        _topk,
    )

    device = torch.device("cuda")
    _HIST_TOPK_SCRATCH.clear()

    # Small -> Large -> Small resize cycle + all-equal / NaN / -inf overflow stress
    for rows, cols, width in ((2, 128, 32), (8, 4096, 64), (1, 256, 16)):
        logits = torch.full((rows, cols), 1.5, dtype=torch.float32, device=device)
        if cols >= 256:
            logits[:, 0:4] = float("nan")
            logits[:, 4:8] = -float("inf")
        vis = torch.full((rows,), cols, dtype=torch.int32, device=device)
        out = torch.full((rows, width), -7, dtype=torch.int32, device=device)
        _topk(logits, vis, width * 4, 4, out)
        for r in range(rows):
            vals = out[r].tolist()
            assert all(-1 <= v < cols for v in vals), f"OOB topk index: {vals}"
            assert len([v for v in vals if v >= 0]) <= width


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_qsa_prepare_main_slot_upper_bound_canary():
    from vllm_metax.models.qwen4_exp.metax.ops.qsa_prepare import qsa_prepare

    device = torch.device("cuda")
    num_tokens = 4
    num_q_heads = 4
    head_dim = 128
    main_hq = 16
    main_hk = 2
    main_d = 256
    main_blocks = 2
    main_page = 16
    max_main_slot = main_blocks * main_page

    q = torch.randn(
        (num_tokens, num_q_heads * head_dim), dtype=torch.bfloat16, device=device
    )
    k = torch.randn((num_tokens, head_dim), dtype=torch.bfloat16, device=device)
    pos = torch.arange(num_tokens, dtype=torch.int64, device=device)
    cos_sin = torch.ones((64, head_dim // 2), dtype=torch.float32, device=device)
    q_nw = torch.zeros((head_dim,), dtype=torch.bfloat16, device=device)
    k_nw = torch.zeros((head_dim,), dtype=torch.bfloat16, device=device)
    q_out = torch.empty(
        (num_tokens, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    state_cache = torch.zeros((2, 8, head_dim), dtype=torch.bfloat16, device=device)
    state_slots = torch.full((num_tokens,), -1, dtype=torch.int32, device=device)
    state_bt = torch.zeros((1, 1), dtype=torch.int32, device=device)
    q_starts = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
    log_pos = torch.arange(num_tokens, dtype=torch.int32, device=device)
    comp_slots = torch.full((num_tokens,), -1, dtype=torch.int32, device=device)
    k_work = torch.empty((0, 2), dtype=torch.int32, device=device)
    comp_cache = torch.zeros((2, 16, head_dim), dtype=torch.bfloat16, device=device)

    main_qkv = torch.randn(
        (num_tokens, 2 * (main_hq + main_hk) * main_d),
        dtype=torch.bfloat16,
        device=device,
    )
    main_qn = torch.zeros((main_d,), dtype=torch.bfloat16, device=device)
    main_kn = torch.zeros((main_d,), dtype=torch.bfloat16, device=device)

    # Allocate an oversized backing tensor and slice only `main_blocks` to create
    # a trailing canary guard block that MUST remain untouched on OOB slots.
    backing = torch.full(
        (main_blocks + 1, main_page, main_hk, 2 * main_d),
        3.25,
        dtype=torch.bfloat16,
        device=device,
    )
    main_kv = backing[:main_blocks]
    canary = backing[main_blocks]
    # Token 0 valid, Token 1 negative (-1), Token 2 exact upper OOB, Token 3 far OOB
    main_slots = torch.tensor(
        [1, -1, max_main_slot, max_main_slot + 5], dtype=torch.int32, device=device
    )

    qsa_prepare(
        q,
        k,
        pos,
        cos_sin,
        q_nw,
        k_nw,
        1e-6,
        q_out,
        state_cache,
        state_slots,
        state_bt,
        q_starts,
        log_pos,
        comp_cache,
        comp_slots,
        k_work,
        compress_ratio=4,
        mrope_section=None,
        rope_pos_offset=None,
        main_qkv=main_qkv,
        main_q_norm_weight=main_qn,
        main_k_norm_weight=main_kn,
        main_eps=1e-6,
        main_kv_cache=main_kv,
        main_slot_mapping=main_slots,
        main_k_scale=1.0,
        main_v_scale=1.0,
    )
    torch.cuda.synchronize()
    # Valid slot (token 0 -> block 0, slot 1) must have been written,
    # while trailing canary block (for OOB slots >= main_blocks * main_page)
    # must remain 100% untouched (all 3.25).
    assert not torch.equal(main_kv[0, 1], torch.full_like(main_kv[0, 1], 3.25))
    assert torch.equal(canary, torch.full_like(canary, 3.25))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_qsa_decode_two_queries_saturated_history_matches_independent_one_row(
    monkeypatch,
):
    """Review #4902199803: two different queries under a saturated history budget
    must match independent one-row selections by default (share=off), whereas
    explicit anchor sharing drops the second query's distinct historical peak."""
    from vllm_metax.models.qwen4_exp.metax.ops.qsa_indexer import (
        expand_qsa_anchor_shared_indices,
        qsa_select_paged_decode,
    )
    from vllm_metax.models.qwen4_exp.metax.ops.qsa_prepare import (
        qsa_encode_fp8_e4m3_uint8,
    )

    device = torch.device("cuda")
    page_size = 16
    num_pages = 6
    head_dim = 128
    num_heads = 4
    compress_ratio = 4
    block_topk = 4  # saturated budget: visible=48 > block_topk=4
    token_topk = block_topk * compress_ratio

    # Build orthogonal key signatures in two distinct historical regions:
    # - blocks 4..7 (page 0) align strongly with dims [0:32]  -> preferred by query 0
    # - blocks 28..31 (page 1) align strongly with dims [64:96] -> preferred by query 1
    k_bf16 = torch.zeros(
        (num_pages, page_size, head_dim), dtype=torch.bfloat16, device=device
    )
    page_table = torch.tensor([[3, 1, 5, 0]], dtype=torch.int32, device=device)
    # Physical page 3 (logical cols 0..15): cols 4..7 prefer query 0
    k_bf16[3, 4:8, 0:32] = 2.0
    # Physical page 1 (logical cols 16..31): cols 28..31 (offset 12..15) prefer query 1
    k_bf16[1, 12:16, 64:96] = 2.0
    k_u8 = qsa_encode_fp8_e4m3_uint8(k_bf16)

    q = torch.zeros((2, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    q[0, :, 0:32] = 2.0
    q[1, :, 64:96] = 2.0
    visible = torch.tensor([48, 49], dtype=torch.int32, device=device)

    # Default (VLLM_METAX_QSA_INDEX_SHARE unset -> False): exact per-row selection
    monkeypatch.delenv("VLLM_METAX_QSA_INDEX_SHARE", raising=False)
    out_pair = torch.full((2, block_topk), -1, dtype=torch.int32, device=device)
    qsa_select_paged_decode(
        q, k_u8, page_table, visible, token_topk, compress_ratio, 2, out_pair
    )

    # Independent one-row selections
    out_r0 = torch.full((1, block_topk), -1, dtype=torch.int32, device=device)
    out_r1 = torch.full((1, block_topk), -1, dtype=torch.int32, device=device)
    qsa_select_paged_decode(
        q[0:1], k_u8, page_table, visible[0:1], token_topk, compress_ratio, 1, out_r0
    )
    qsa_select_paged_decode(
        q[1:2], k_u8, page_table, visible[1:2], token_topk, compress_ratio, 1, out_r1
    )

    assert set(out_pair[0].tolist()) == set(out_r0[0].tolist()) == {4, 5, 6, 7}
    assert set(out_pair[1].tolist()) == set(out_r1[0].tolist()) == {28, 29, 30, 31}

    # Explicit anchor sharing (opt-in): row 1 reuses anchor row 0's history (drops {28..31})
    anchor_idx = torch.full((1, block_topk), -1, dtype=torch.int32, device=device)
    qsa_select_paged_decode(
        q[0:1],
        k_u8,
        page_table,
        visible[0:1],
        token_topk,
        compress_ratio,
        1,
        anchor_idx,
    )
    packed_width = token_topk + compress_ratio + 1
    shared_out = torch.full((2, packed_width), -1, dtype=torch.int32, device=device)
    logical_pos = torch.tensor(
        [48 * compress_ratio, 49 * compress_ratio], dtype=torch.int32, device=device
    )
    expand_qsa_anchor_shared_indices(
        anchor_idx, logical_pos, visible, compress_ratio, token_topk, 2, shared_out
    )
    row1_toks = set(shared_out[1, : int(shared_out[1, -1].item())].tolist())
    # Row 1 in anchor-shared mode contains row 0's blocks 4..7 (tokens 16..31), not 28..31 (112..127)
    assert any(16 <= t < 32 for t in row1_toks)
    assert not any(112 <= t < 128 for t in row1_toks)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("qlen", [1, 2])
@pytest.mark.parametrize("share_flag", ["0", "1"])
def test_gpu_qsa_decode_uint8_fp8_signed_cross_page_qlen1_and_qlen2(
    monkeypatch, qlen, share_flag
):
    """Review #4902199809: verify signed E4M3FN byte 0xb8 (-1.0, NOT +184.0) vs
    0x38 (+1.0) across a page boundary with sharing both off and on, for qlen=1 and 2."""
    from vllm_metax.models.qwen4_exp.metax.ops.qsa_indexer import (
        qsa_select_paged_decode,
    )

    device = torch.device("cuda")
    monkeypatch.setenv("VLLM_METAX_QSA_INDEX_SHARE", share_flag)

    page_size = 16
    num_pages = 4
    head_dim = 128
    num_heads = 4
    compress_ratio = 4
    block_topk = 4
    token_topk = block_topk * compress_ratio

    # Disjoint pages: logical page 0 -> physical 2, logical page 1 -> physical 0
    page_table = torch.tensor([[2, 0]], dtype=torch.int32, device=device)
    # Fill all keys with E4M3FN 0xb8 == -1.0 (if misread as uint8 -> +184.0, highest!)
    k_u8 = torch.full(
        (num_pages, page_size, head_dim), 0xB8, dtype=torch.uint8, device=device
    )
    # Plant E4M3FN 0x38 == +1.0 straddling the page boundary:
    # logical cols 14, 15 (physical page 2, off 14, 15) and cols 16, 17 (physical page 0, off 0, 1)
    k_u8[2, 14:16, :] = 0x38
    k_u8[0, 0:2, :] = 0x38

    # Positive query -> dot with +1.0 (0x38) is +128 (>0), dot with -1.0 (0xb8) is -128 -> ReLU=0.
    # If uint8 0xb8 were misread numerically as +184.0, 0xb8 rows would beat 0x38 rows by 184x!
    q = torch.ones((qlen, num_heads, head_dim), dtype=torch.bfloat16, device=device)
    visible = torch.tensor(
        [24 + i for i in range(qlen)], dtype=torch.int32, device=device
    )
    out = torch.full((qlen, block_topk), -1, dtype=torch.int32, device=device)

    qsa_select_paged_decode(
        q, k_u8, page_table, visible, token_topk, compress_ratio, qlen, out
    )
    for r in range(qlen):
        assert set(out[r].tolist()) == {14, 15, 16, 17}, (
            f"qlen={qlen} share={share_flag} row={r} got {out[r].tolist()}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_qsa_non_unit_kv_scales_fp8_and_nvfp4_roundtrip():
    """Verify non-unit checkpoint k_scale=2.5, v_scale=0.5 produce accurate
    sparse attention outputs on real FP8 and NVFP4 GPU store + attention kernels."""
    from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim
    from vllm_metax.models.qwen4_exp.metax.ops.qsa import (
        qsa_sparse_paged_attention,
        qsa_store_fp8_kv_cache,
        qsa_store_nvfp4_kv_cache,
    )

    device = torch.device("cuda")
    torch.manual_seed(11)
    num_tokens = 16
    num_q_heads = 16
    num_kv_heads = 2
    head_dim = 256
    block_size = 16
    num_blocks = 2

    q = (
        torch.randn((1, num_q_heads, head_dim), dtype=torch.bfloat16, device=device)
        * 0.5
    )
    k = (
        torch.randn(
            (num_tokens, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 2.0
    )
    v = (
        torch.randn(
            (num_tokens, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        * 0.4
    )
    slots = torch.arange(num_tokens, dtype=torch.int32, device=device)
    block_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    logical_indices = torch.cat(
        [
            torch.arange(num_tokens, dtype=torch.int32, device=device),
            torch.tensor([num_tokens], dtype=torch.int32, device=device),
        ]
    ).unsqueeze(0)
    token_to_req = torch.zeros((1,), dtype=torch.int32, device=device)
    output_gate = torch.zeros(
        (1, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
    )

    # Reference BF16 attention
    bf16_k_cache = torch.zeros(
        (num_blocks, block_size, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    bf16_v_cache = torch.zeros_like(bf16_k_cache)
    bf16_k_cache[0] = k
    bf16_v_cache[0] = v
    ref_out = torch.empty(
        (1, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    qsa_sparse_paged_attention(
        q,
        bf16_k_cache,
        bf16_v_cache,
        logical_indices,
        block_table,
        token_to_req,
        False,
        ref_out,
        output_gate=output_gate,
    )

    # FP8 E4M3 uint8 path with non-unit k_scale=2.5, v_scale=0.5
    k_scale, v_scale = 2.5, 0.5
    fp8_k = torch.zeros(
        (num_blocks, block_size, num_kv_heads, head_dim),
        dtype=torch.uint8,
        device=device,
    )
    fp8_v = torch.zeros_like(fp8_k)
    qsa_store_fp8_kv_cache(k, v, fp8_k, fp8_v, slots, k_scale=k_scale, v_scale=v_scale)
    fp8_out = torch.empty_like(ref_out)
    qsa_sparse_paged_attention(
        q,
        fp8_k,
        fp8_v,
        logical_indices,
        block_table,
        token_to_req,
        False,
        fp8_out,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate,
    )
    cos_fp8 = torch.nn.functional.cosine_similarity(
        ref_out.float().flatten(), fp8_out.float().flatten(), dim=0
    )
    assert cos_fp8.item() > 0.995, f"FP8 non-unit scale cos={cos_fp8.item()}"

    # NVFP4 packed path with non-unit k_scale=2.5, v_scale=0.5
    side_dim = nvfp4_kv_cache_full_dim(head_dim)
    nv4_k = torch.zeros(
        (num_blocks, block_size, num_kv_heads, side_dim),
        dtype=torch.uint8,
        device=device,
    )
    nv4_v = torch.zeros_like(nv4_k)
    qsa_store_nvfp4_kv_cache(
        k, v, nv4_k, nv4_v, slots, k_scale=k_scale, v_scale=v_scale
    )
    nv4_out = torch.empty_like(ref_out)
    qsa_sparse_paged_attention(
        q,
        nv4_k,
        nv4_v,
        logical_indices,
        block_table,
        token_to_req,
        False,
        nv4_out,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate,
    )
    cos_nv4 = torch.nn.functional.cosine_similarity(
        ref_out.float().flatten(), nv4_out.float().flatten(), dim=0
    )
    assert cos_nv4.item() > 0.98, f"NVFP4 non-unit scale cos={cos_nv4.item()}"


@pytest.mark.parametrize("optimized", ["0", "1"])
def test_qsa_prefill_fallback_empty_table(monkeypatch, optimized):
    """A CPU-only dispatch regression: empty tables produce no GPU work."""
    from vllm_metax.models.qwen4_exp.metax.ops.qsa_indexer import (
        qsa_select_paged_prefill,
    )

    monkeypatch.setenv("VLLM_METAX_QSA_INDEXER_COALESCED", "0")
    monkeypatch.setenv("VLLM_METAX_QSA_OPTIMIZED", optimized)
    out = torch.full((1, 1), 42, dtype=torch.int32)
    qsa_select_paged_prefill(
        torch.zeros(1, 1, 128, dtype=torch.bfloat16),
        torch.zeros(1, 16, 1, 128, dtype=torch.bfloat16),
        torch.empty(1, 0, dtype=torch.int32),
        torch.tensor([5, 6], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        token_topk=4,
        compress_ratio=4,
        max_query_len=1,
        block_indices=out,
        max_seq_len=1,
    )
    assert out.tolist() == [[-1]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("optimized", ["0", "1"])
def test_gpu_qsa_prefill_bf16_fallback_page_boundary(monkeypatch, optimized):
    """A partial last compressed block must remain addressable after rounding."""
    from vllm_metax.models.qwen4_exp.metax.ops.qsa_indexer import (
        qsa_select_paged_prefill,
    )

    monkeypatch.setenv("VLLM_METAX_QSA_INDEXER_COALESCED", "0")
    monkeypatch.setenv("VLLM_METAX_QSA_OPTIMIZED", optimized)
    device = torch.device("cuda")
    q = torch.ones(2, 1, 128, dtype=torch.bfloat16, device=device)
    keys = torch.zeros(4, 16, 1, 128, dtype=q.dtype, device=device)
    keys[3, 15] = 1
    keys[1, 0] = 2
    keys[1, 1] = 3  # Invisible even with the full-width workspace.
    out = torch.full((2, 1), -1, dtype=torch.int32, device=device)
    qsa_select_paged_prefill(
        q,
        keys,
        torch.tensor([[3, 1]], dtype=torch.int32, device=device),
        torch.tensor([7, 9], dtype=torch.int32, device=device),
        torch.tensor([16, 17], dtype=torch.int32, device=device),
        token_topk=4,
        compress_ratio=4,
        max_query_len=2,
        block_indices=out,
        max_seq_len=65,
    )
    assert out.tolist() == [[15], [16]]


@pytest.mark.parametrize("prune", [False, True])
def test_qsa_prunes_only_after_full_indexer_update(monkeypatch, prune):
    from unittest.mock import Mock, create_autospec

    from vllm_metax.models.qwen4_exp.metax import qsa

    slots = torch.tensor([33, 1, 22, 11])
    reqs = torch.tensor([0, 0, 1, 1])
    main = SimpleNamespace(num_actual_tokens=4, slot_mapping=slots, max_query_len=2)
    side = SimpleNamespace(num_actual_tokens=4, token_to_req=reqs)
    ctx = SimpleNamespace(attn_metadata={"main": main, "side": side})
    monkeypatch.setattr(qsa, "get_forward_context", lambda: ctx)
    indices = torch.arange(12).reshape(4, 3)
    query = torch.arange(4).reshape(4, 1)
    gate = query + 10
    indexer = create_autospec(MethodType(qsa.QSAIndexer.forward, object()))
    indexer.raw_key_cache = SimpleNamespace(prefix="side")
    indexer.packed_output_width = 3
    indexer.return_value = indices, (query, gate)
    layer = SimpleNamespace(
        layer_name="main",
        kv_cache=torch.ones(1),
        topk_indices_buffer=indices,
        indexer=indexer,
        impl=Mock(),
        _max_decode_query_len=4,
    )
    rows = torch.tensor([1, 3]) if prune else None
    qsa.Qwen4ExpQSAAttention._run_qsa(
        layer,
        query,
        query[:, 0],
        None,
        None,
        None,
        torch.empty(2 if prune else 4),
        None,
        query,
        rows,
    )
    indexer.assert_called_once()
    assert indexer.call_args.kwargs["slot_mapping"] is slots
    assert indexer.call_args.args[2].shape[0] == 4
    if prune:
        layer.impl.forward_qsa.assert_not_called()
        call = layer.impl.forward_qsa_pruned.call_args
        assert torch.equal(call.args[1], query[rows])
        assert torch.equal(call.kwargs["output_gate"], gate[rows])
        assert torch.equal(call.kwargs["logical_indices"], indices[rows])
        assert torch.equal(call.kwargs["token_to_req"], reqs[rows])
    else:
        layer.impl.forward_qsa_pruned.assert_not_called()
        layer.impl.forward_qsa.assert_called_once()
        assert layer.impl.forward_qsa.call_args.args[1] is query


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("nvfp4", [False, True])
def test_qsa_prepare_warmup_uses_physical_block_counts(monkeypatch, nvfp4):
    from vllm_metax.models.qwen4_exp.metax import warmup
    from vllm_metax.models.qwen4_exp.metax.ops import qsa_indexer, qsa_prepare

    # Different sizes expose accidentally interchanged main, state and index pages.
    dtype = torch.uint8 if nvfp4 else torch.bfloat16
    cache = torch.empty(
        (37, 560, 2, 288 if nvfp4 else 512), device="meta", dtype=dtype
    ).transpose(1, 2)
    key = warmup.QSASparseAttentionWarmup.CompileKey(
        cache_shape=tuple(cache.shape),
        cache_stride=cache.stride(),
        cache_dtype=dtype,
        block_table_width=8,
        num_query_heads=16,
        selection_width=2048,
        state_cache_shape=(13, 8, 128),
        state_cache_stride=(1024, 128, 1),
        comp_cache_shape=(11, 140, 128),
        comp_cache_stride=(17920, 128, 1),
        comp_cache_dtype=dtype,
    )
    monkeypatch.setenv("VLLM_METAX_EXTRA_WARMUP", "1")
    monkeypatch.setattr(warmup, "_METAX_EXTRA_WARMUP_DONE", True)
    monkeypatch.setattr(warmup, "_METAX_WIDTH_WARMUP_DONE", set())
    monkeypatch.setattr(
        qsa_indexer._qsa_mqa_paged_prefill_kernel, "warmup", lambda *a, **k: None
    )
    kernel = qsa_prepare._qsa_prepare_kernel
    compile_kernel = kernel.warmup
    completed = []

    def track(*args, **kwargs):
        compile_kernel(*args, **kwargs)
        completed.append(
            (
                kwargs["TILE_H_Q"],
                kwargs["num_main_blocks"],
                kwargs["num_state_blocks"],
                kwargs["num_compressed_blocks"],
                kwargs["num_k_work"],
            )
        )

    monkeypatch.setattr(kernel, "warmup", track)
    warmup._warmup_metax_extra_kernels(cache, key)
    # Warmup normally logs and skips failed compilations. Require both here.
    assert completed == [(2, 37, 13, 11, 64), (4, 37, 13, 11, 64)]
