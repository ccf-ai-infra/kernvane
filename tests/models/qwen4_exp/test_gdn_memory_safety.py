# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Memory-safety, patch-scoping, and fallback tests for PR #17 (GDN/HC/MoE/INT8 lm_head)."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from vllm_metax import envs as metax_envs


def _make_vllm_config(*, mamba_cache_mode="align", max_num_seqs=32, num_spec_tokens=3):
    return SimpleNamespace(
        cache_config=SimpleNamespace(mamba_cache_mode=mamba_cache_mode),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        speculative_config=SimpleNamespace(num_speculative_tokens=num_spec_tokens),
    )


def test_gdn_spec_blks0_restricted_to_supported_layers_and_wy_limits(monkeypatch):
    """Review #4902200103: invoke installed MambaBase.get_kv_cache_spec on both a
    supported GDN layer and a second non-GDN Mamba layer in the same process,
    verifying multi-slot preservation by default AND whenever scheduler limits
    exceed WY capacity (33 requests or 129 rows)."""
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm_metax.patch.enhancement.performance import gdn_fp16_sr_patch

    class OrdinaryNonGDNMambaLayer(MambaBase):
        @property
        def mamba_type(self) -> str:
            return "mamba1"

        def get_state_dtype(self):
            return (torch.float16,)

        def get_state_shape(self):
            return ((4, 16),)

    class SupportedGDNLayer(MambaBase):
        _supports_deferred_gdn_commit = True

        @property
        def mamba_type(self) -> str:
            return "gdn"

        def get_state_dtype(self):
            return (torch.float16,)

        def get_state_shape(self):
            return ((4, 16),)

    fake_spec = MambaSpec(
        shapes=((4, 16),),
        dtypes=(torch.float16,),
        block_size=16,
        num_speculative_blocks=3,
    )
    monkeypatch.setattr(
        gdn_fp16_sr_patch,
        "_ORIG_MAMBA_BASE_GET_KV_CACHE_SPEC",
        lambda self, cfg: fake_spec,
    )

    non_gdn = OrdinaryNonGDNMambaLayer.__new__(OrdinaryNonGDNMambaLayer)
    gdn = SupportedGDNLayer.__new__(SupportedGDNLayer)

    from vllm_metax.patch.enhancement.performance.gdn_mtp_triton import (
        _DeferredGDNState,
    )

    max_reqs = _DeferredGDNState.MAX_REQS
    max_toks = _DeferredGDNState.MAX_TOKS
    in_qlen = max(2, max_toks // max_reqs)
    cfg_32_128 = _make_vllm_config(
        max_num_seqs=max_reqs, num_spec_tokens=in_qlen - 1
    )  # exact boundary (32*4=128 on PR2; 32*9=288 on PR3+)
    cfg_33_reqs = _make_vllm_config(
        max_num_seqs=max_reqs + 1, num_spec_tokens=2
    )  # 33 > MAX_REQS
    cfg_129_rows = _make_vllm_config(
        max_num_seqs=max_reqs, num_spec_tokens=in_qlen
    )  # max_reqs * (in_qlen + 1) > MAX_TOKS

    # Default OFF: multi-slot preserved for both models on every config.
    monkeypatch.delenv("VLLM_METAX_GDN_WY_SPEC_BLKS0", raising=False)
    assert metax_envs.VLLM_METAX_GDN_WY_SPEC_BLKS0 is False
    assert non_gdn.get_kv_cache_spec(cfg_32_128).num_speculative_blocks == 3
    assert gdn.get_kv_cache_spec(cfg_32_128).num_speculative_blocks == 3

    # Opt-in ON within WY bounds (32 reqs, 128 rows): only supported GDN collapses to 0;
    # second non-GDN model in the same process stays untouched at 3!
    monkeypatch.setenv("VLLM_METAX_GDN_WY_SPEC_BLKS0", "1")
    assert non_gdn.get_kv_cache_spec(cfg_32_128).num_speculative_blocks == 3
    assert gdn.get_kv_cache_spec(cfg_32_128).num_speculative_blocks == 0

    # Above thresholds (33 reqs or >128 rows): MUST keep multi-slot for BOTH so fallback is safe!
    assert gdn.get_kv_cache_spec(cfg_33_reqs).num_speculative_blocks == 3
    assert non_gdn.get_kv_cache_spec(cfg_33_reqs).num_speculative_blocks == 3
    assert gdn.get_kv_cache_spec(cfg_129_rows).num_speculative_blocks == 3
    assert non_gdn.get_kv_cache_spec(cfg_129_rows).num_speculative_blocks == 3


def test_wy_uses_allocated_slots_and_keeps_spec_conv_history(monkeypatch):
    from vllm_metax.patch.enhancement.performance import gdn_fp16_sr_patch as patch

    monkeypatch.setenv("VLLM_METAX_WY_GDN", "1")
    monkeypatch.setenv("VLLM_METAX_GDN_WY_SPEC_BLKS0", "1")
    monkeypatch.setenv("VLLM_METAX_GDN_DEFERRED_CONV", "1")
    ctx = SimpleNamespace(aligned_state_indices=None)
    assert not patch._use_single_slot_align(ctx)
    ctx.aligned_state_indices = torch.empty((2, 33, 4), dtype=torch.int32)
    assert not patch._use_single_slot_align(ctx)
    ctx.aligned_state_indices = torch.empty((2, 32, 1), dtype=torch.int32)
    assert patch._use_single_slot_align(ctx)
    # Temporal state and conv state use different addressing. Until the
    # deferred conv writer is connected the normal update needs all k slots.
    layer = SimpleNamespace(
        tp_size=1,
        num_k_heads=2,
        num_v_heads=4,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        num_spec=3,
    )
    conv, _ = patch._qwen_gdn_mod.QwenGatedDeltaNetAttention.get_state_shape(layer)
    assert sorted(conv) == [6, 1024]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("requests,qlen", [(1, 3), (32, 4), (33, 3), (26, 5)])
def test_gpu_gdn_multislot_accepted_column(monkeypatch, requests, qlen):
    """Numerical oracle for WY and direct: q=e0, k=v=0, decay=1/2."""
    from vllm_metax.patch.enhancement.performance import gdn_mtp_triton as gdn

    monkeypatch.setenv("VLLM_METAX_WY_GDN", "1")
    monkeypatch.setenv("VLLM_METAX_GDN_WY_SPEC_BLKS0", "1")
    # Simulate an allocation kept multi-slot due to the configured maximum.
    # A later, smaller batch can enter WY even if a larger one cannot.
    deferred = gdn._DeferredGDNState()
    deferred.hook_registered = True
    monkeypatch.setattr(gdn, "_DEFERRED_GDN", deferred)
    device = torch.device("cuda")
    n = requests * qlen
    h, hv, d = 2, 4, 128
    qkv = torch.zeros(n, (2 * h + hv) * d, device=device, dtype=torch.bfloat16)
    qkv[:, : h * d : d] = 1
    ab = torch.zeros(n, hv, dtype=qkv.dtype, device=device)
    zeros = torch.zeros(hv, device=device)
    slots = torch.arange(1, n + 1, device=device, dtype=torch.int32).view(
        requests, qlen
    )
    accepted = 2 + torch.arange(requests, device=device, dtype=torch.int32) % (qlen - 1)
    state = torch.full((n + 2, hv, d, d), -7.0, dtype=torch.float16, device=device)
    # Each physical slot is distinct; col 0 must never win when accepted > 1.
    state[1:-1, :, :, 0] = slots.flatten().view(n, 1, 1).to(state.dtype)
    out = gdn.fused_gdn_decode_post_conv_mtp_metax(
        mixed_qkv=qkv,
        a=ab,
        b=ab,
        A_log=zeros,
        dt_bias=zeros,
        state_indices=slots,
        cu_seqlens=torch.arange(0, n + 1, qlen, device=device, dtype=torch.int32),
        num_accepted_tokens=accepted,
        state=state,
        scale=1.0,
        layer_id=0,
        max_query_len=qlen,
        apply_epilogue=False,
    )
    expected = slots.gather(1, (accepted.long() - 1)[:, None]).float() * 0.5
    first = out[::qlen].float()
    torch.testing.assert_close(
        first, expected[:, :, None].expand_as(first), rtol=0.005, atol=0
    )
    assert deferred.initialized == (
        requests <= deferred.MAX_REQS and n <= deferred.MAX_TOKS
    )
    assert (state[[0, -1]] == -7).all()


def test_patch_decorator_import_orders_and_unrelated_bindings(monkeypatch):
    """Review #4902200106: verify @patch updates pre-imported same-name aliases,
    serves post-patch imports, and preserves unrelated bindings."""
    from vllm_metax.patch.utils import patch as mx_patch

    def orig_fn():
        return "orig"

    def unrelated_fn():
        return "unrelated"

    # Synthetic vllm.* modules simulating both import orders + an unrelated binding
    def_mod = types.ModuleType("vllm._test_patch_def_mod")
    def_mod.load_eagle_model = orig_fn

    before_mod = types.ModuleType("vllm._test_patch_before_mod")
    before_mod.load_eagle_model = orig_fn  # imported BEFORE @patch

    unrelated_mod = types.ModuleType("vllm._test_patch_unrelated_mod")
    unrelated_mod.load_eagle_model = unrelated_fn  # unrelated same-name object

    monkeypatch.setitem(sys.modules, def_mod.__name__, def_mod)
    monkeypatch.setitem(sys.modules, before_mod.__name__, before_mod)
    monkeypatch.setitem(sys.modules, unrelated_mod.__name__, unrelated_mod)

    @mx_patch(def_mod.__name__, "load_eagle_model")
    def patched_fn():
        return "patched"

    # 1. Defining module updated
    assert def_mod.load_eagle_model is patched_fn
    # 2. Alias imported BEFORE patch automatically updated by identity
    assert before_mod.load_eagle_model is patched_fn
    # 3. Import AFTER patch resolves replacement
    from vllm._test_patch_def_mod import load_eagle_model as after_alias

    assert after_alias is patched_fn
    # 4. Unrelated binding with the same name is preserved untouched
    assert unrelated_mod.load_eagle_model is unrelated_fn


def test_int8_lm_head_optin_target_sharing_and_real_weight_refresh(monkeypatch):
    """Review #4902200106: verify load_eagle_model uses @patch, leaves target
    untouched by default, leaves a second model untouched, and supports full
    online_lm_head share -> mutate -> restore/refresh weight reload."""
    import vllm.model_executor.layers.quantization.online.fp8 as online_fp8
    import vllm.model_executor.layers.quantization.online.lm_head as online_lm_head
    import vllm.v1.worker.gpu.spec_decode.eagle.utils as eagle_utils
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )
    from vllm_metax.patch.enhancement.performance import int8_lm_head_patch

    assert eagle_utils.load_eagle_model is int8_lm_head_patch._load_eagle_model_metax
    assert "int8" in online_lm_head._LM_HEAD_METHODS

    # Build a lightweight real ParallelLMHead-like unquantized source head
    def _make_source_head(seed: int) -> torch.nn.Module:
        torch.manual_seed(seed)
        m = ParallelLMHead.__new__(ParallelLMHead)
        torch.nn.Module.__init__(m)
        m.quant_method = UnquantizedEmbeddingMethod()
        m.num_embeddings = 64
        m.embedding_dim = 32
        m.org_vocab_size = 64
        m.padding_size = 1
        m.prefix = "lm_head"
        m.disable_tp = True
        m.output_size_per_partition = 64
        m.input_size_per_partition = 32
        m.bias = None
        m.weight = torch.nn.Parameter(
            torch.randn(64, 32, dtype=torch.bfloat16) * 0.1, requires_grad=False
        )
        return m

    orig_head1 = _make_source_head(1)
    orig_head2 = _make_source_head(2)

    # Create a real quantized copy via installed _LMHeadInt8Method without TP init
    monkeypatch.setattr(
        online_fp8,
        "get_current_vllm_config",
        lambda: SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16)),
    )

    def _make_int8_copy(src_head):
        copy = _make_source_head(99)
        copy.quant_method = online_lm_head._LM_HEAD_METHODS["int8"]()
        copy.weight = torch.nn.Parameter(src_head.weight.data, requires_grad=False)
        copy.quant_method.process_weights_after_loading(copy)
        return copy

    monkeypatch.setattr(
        online_lm_head, "_quantize_copy", lambda h, q: _make_int8_copy(h)
    )
    draft_head1 = _make_int8_copy(orig_head1)
    online_lm_head._SOURCES[draft_head1] = (orig_head1, "int8")

    class _Model(torch.nn.Module):
        def __init__(self, head):
            super().__init__()
            self.lm_head = head

    target1 = _Model(orig_head1)
    target2 = _Model(orig_head2)
    draft1 = _Model(draft_head1)

    monkeypatch.setattr(
        int8_lm_head_patch, "_ORIG_LOAD_EAGLE_MODEL", lambda tm, cfg: draft1
    )
    monkeypatch.setattr(eagle_utils, "get_target_lm_head", lambda tm, tlm: tm.lm_head)
    cfg_int8 = SimpleNamespace(
        speculative_config=SimpleNamespace(draft_lm_head_quantization="int8")
    )

    # Default OFF: opting into draft INT8 does NOT replace target head
    monkeypatch.delenv("VLLM_METAX_TARGET_LM_HEAD_INT8", raising=False)
    eagle_utils.load_eagle_model(target1, cfg_int8)
    assert target1.lm_head is orig_head1
    assert target2.lm_head is orig_head2

    # Opt-in ON: replaces target1 head, keeps target2 untouched, preserves _SOURCES
    monkeypatch.setenv("VLLM_METAX_TARGET_LM_HEAD_INT8", "1")
    eagle_utils.load_eagle_model(target1, cfg_int8)
    assert target1.lm_head is draft_head1
    assert target2.lm_head is orig_head2
    assert online_lm_head._SOURCES.get(draft_head1) == (orig_head1, "int8")

    # Real weight refresh lifecycle: share -> mutate source weights -> restore + refresh
    before_w = draft_head1.weight.clone()
    before_s = draft_head1.weight_scale.clone()
    online_lm_head.share_source_lm_heads(target1)
    assert target1.lm_head is orig_head1
    with torch.no_grad():
        orig_head1.weight.mul_(2.0).add_(0.25)
    online_lm_head.restore_quantized_lm_heads(target1, refresh=True)
    assert target1.lm_head is draft_head1
    assert not torch.equal(draft_head1.weight, before_w)
    assert not torch.equal(draft_head1.weight_scale, before_s)

    # Verify refreshed INT8 weights accurately match the updated BF16 source weights
    recon = draft_head1.weight.t().float() * draft_head1.weight_scale
    cos = torch.nn.functional.cosine_similarity(
        orig_head1.weight.float().flatten(), recon.flatten(), dim=0
    )
    assert cos.item() > 0.999
    online_lm_head._SOURCES.pop(draft_head1, None)


def test_merged_moe_gate_respects_lora_and_rebuilds_on_weight_refresh(monkeypatch):
    """Verify cached merged MoE gate is disabled under LoRA, rebuilds inside
    forward() on weight refresh, and restores unmerged gates if LoRA activates."""
    from vllm_metax.models.qwen4_exp.metax.model import Qwen4ExpSparseMoeBlock

    block = Qwen4ExpSparseMoeBlock.__new__(Qwen4ExpSparseMoeBlock)
    torch.nn.Module.__init__(block)
    block.n_routed_experts = 4
    block.tp_size = 1
    block.ep_size = 1
    block.is_fused_shared_expert_enabled = False
    block.replicate_shared_expert = False
    block.is_sequence_parallel = False
    block._has_lora = False
    block._use_merged_gate = False
    block._merged_gate_sig = None
    block._orig_experts_gate = None
    block._orig_shared_experts = None
    block._orig_shared_expert_gate = None
    block._gate_out_dtype = None
    block._fused_shared_w8a8_checked = True
    block._can_fuse_shared_w8a8 = False
    block._shared_down_kernel = None

    block.gate = torch.nn.Linear(16, 4, bias=False)
    block.shared_expert_gate = torch.nn.Linear(16, 1, bias=False)
    captured_logits = []

    def _fake_experts(x, router_logits):
        captured_logits.append(router_logits.clone())
        return torch.zeros_like(x)

    block.experts = SimpleNamespace(
        gate=block.gate,
        _shared_experts=object(),
        _select_forward=lambda: None,
        moe_config=SimpleNamespace(dp_size=1, pcp_size=1),
        routed_input_transform=None,
        routed_output_transform=None,
        routed_scaling_factor=1.0,
    )

    # Attach callable experts + shared_expert stubs
    class _CallableExperts:
        def __init__(self, gate):
            self.gate = gate
            self._shared_experts = object()
            self.moe_config = SimpleNamespace(dp_size=1, pcp_size=1)
            self.routed_input_transform = None
            self.routed_output_transform = None
            self.routed_scaling_factor = 1.0

        def _select_forward(self):
            return None

        def __call__(self, hidden_states, router_logits):
            return _fake_experts(hidden_states, router_logits)

    class _CallableShared:
        def __init__(self, expert_gate):
            self.expert_gate = expert_gate

        def __call__(self, x):
            return torch.ones_like(x)

    block.experts = _CallableExperts(block.gate)
    block.shared_expert = _CallableShared(block.shared_expert_gate)

    # Default OFF: must not merge
    monkeypatch.delenv("VLLM_METAX_MERGE_MOE_GATE", raising=False)
    block.maybe_merge_gates_after_loading()
    assert block._use_merged_gate is False

    # LoRA active: must not merge even when env=1
    monkeypatch.setenv("VLLM_METAX_MERGE_MOE_GATE", "1")
    block._has_lora = True
    block.maybe_merge_gates_after_loading()
    assert block._use_merged_gate is False

    # Non-LoRA opt-in: merges and runs forward
    block._has_lora = False
    block.maybe_merge_gates_after_loading()
    assert block._use_merged_gate is True
    assert block.experts.gate is None
    assert block.shared_expert.expert_gate is None

    x = torch.randn(3, 16)
    out1 = block.forward(x)
    assert torch.allclose(
        captured_logits[-1], torch.nn.functional.linear(x, block.gate.weight), atol=1e-5
    )

    # In-place weight refresh -> forward() MUST detect Parameter._version change and rebuild!
    with torch.no_grad():
        block.gate.weight.add_(1.5)
        block.shared_expert_gate.weight.add_(0.75)
    out2 = block.forward(x)
    assert torch.allclose(block._merged_gate_w[:4], block.gate.weight.data)
    assert torch.allclose(
        block._merged_gate_w[4:5], block.shared_expert_gate.weight.data
    )
    assert torch.allclose(
        captured_logits[-1], torch.nn.functional.linear(x, block.gate.weight), atol=1e-5
    )
    assert not torch.allclose(out1, out2)

    # Dynamic LoRA activation -> _restore_unmerged_gates cleanly restores original hooks
    block._has_lora = True
    block._restore_unmerged_gates()
    assert block._use_merged_gate is False
    assert block.experts.gate is block.gate
    assert block.shared_expert.expert_gate is block.shared_expert_gate


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("stride", [1, 2, 4, 8])
def test_gpu_chunk_delta_h_strided_indices_whole_pool_canary(stride):
    """Review #4902200099: verify chunk_delta_h honors stride(0) and nonzero
    storage offsets for h0_indices/ht_indices/has_init/seq_lens, matches the
    contiguous reference numerically, and never corrupts non-target slots."""
    from vllm_metax.patch.bugfix.triton_support.chunk_delta_h import (
        chunk_gated_delta_rule_fwd_h,
        set_prefill_direct_state_ctx,
    )

    device = torch.device("cuda")
    torch.manual_seed(7 + stride)
    N = 3
    H = 4
    Hg = 2
    K = 64
    V = 64
    T_each = 32
    T = N * T_each
    num_slots = 32

    k = torch.randn((1, T, Hg, K), dtype=torch.bfloat16, device=device) * 0.1
    w = torch.randn((1, T, H, K), dtype=torch.bfloat16, device=device) * 0.1
    u = torch.randn((1, T, H, V), dtype=torch.bfloat16, device=device) * 0.1
    g = -torch.rand((1, T, H), dtype=torch.float32, device=device) * 0.1
    cu_seqlens = torch.tensor(
        [0, T_each, 2 * T_each, 3 * T_each], dtype=torch.int32, device=device
    )

    # Disjoint physical slots + nonzero storage offset (lead row skipped) for ALL strides
    target_slots = [11, 21, 5]
    has_init_vals = [True, False, True]
    seq_lens_vals = [32, 64, 96]

    col = stride - 1
    table = torch.full((N + 2, stride), 1, dtype=torch.int32, device=device)
    hi_table = torch.zeros((N + 2, stride), dtype=torch.bool, device=device)
    sl_table = torch.full((N + 2, stride), 999, dtype=torch.int32, device=device)
    for r, (s, hi, sl) in enumerate(
        zip(target_slots, has_init_vals, seq_lens_vals, strict=True)
    ):
        table[r + 1, col] = s
        hi_table[r + 1, col] = hi
        sl_table[r + 1, col] = sl

    state_indices = table[1 : 1 + N, col]
    has_init = hi_table[1 : 1 + N, col]
    seq_lens = sl_table[1 : 1 + N, col]
    assert state_indices.stride(0) == stride
    assert state_indices.storage_offset() > 0

    # Reference run with contiguous offset-0 tensors
    canary_val = 6.25
    ref_pool = torch.full(
        (num_slots, H, V, K), canary_val, dtype=torch.float16, device=device
    )
    ssm_pool = torch.full(
        (num_slots, H, V, K), canary_val, dtype=torch.float16, device=device
    )
    for idx_i, s in enumerate(target_slots):
        val = 0.25 * (idx_i + 1)
        ref_pool[s].fill_(val)
        ssm_pool[s].fill_(val)

    set_prefill_direct_state_ctx(
        ssm_state=ref_pool,
        state_indices=torch.tensor(target_slots, dtype=torch.int32, device=device),
        has_initial_state=torch.tensor(has_init_vals, dtype=torch.bool, device=device),
        seq_lens=torch.tensor(seq_lens_vals, dtype=torch.int32, device=device),
        layer_id=3,
    )
    chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=g, output_final_state=True, cu_seqlens=cu_seqlens
    )

    set_prefill_direct_state_ctx(
        ssm_state=ssm_pool,
        state_indices=state_indices,
        has_initial_state=has_init,
        seq_lens=seq_lens,
        layer_id=3,
    )
    _, _, final_sentinel = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=g, output_final_state=True, cu_seqlens=cu_seqlens
    )
    torch.cuda.synchronize()
    assert final_sentinel is None

    # Exact bitwise match against contiguous reference AND whole-pool canary intact
    for s in range(num_slots):
        if s in target_slots:
            assert torch.equal(ssm_pool[s], ref_pool[s]), (
                f"Target slot {s} diverged from contiguous ref for stride={stride}"
            )
            assert not torch.equal(
                ssm_pool[s], torch.full_like(ssm_pool[s], canary_val)
            )
        else:
            assert torch.equal(ssm_pool[s], torch.full_like(ssm_pool[s], canary_val)), (
                f"Canary slot {s} corrupted for stride={stride}!"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_wy_thresholds_32_33_reqs_128_129_rows_and_mixed_prefill(monkeypatch):
    """Review #4902200103: test BOTH sides of WY thresholds (32 vs 33 requests,
    128 vs 129 rows), verify multi-slot fallback restores accepted-1 for accepted>1,
    verify 1-column fallback fails loudly instead of silently outputting zeros,
    and verify mixed prefill + spec-decode state isolation."""
    from vllm_metax.patch.bugfix.triton_support.chunk_delta_h import (
        chunk_gated_delta_rule_fwd_h,
        set_prefill_direct_state_ctx,
    )
    from vllm_metax.patch.enhancement.performance import gdn_mtp_triton

    device = torch.device("cuda")
    torch.manual_seed(19)
    H, HV, K, V = 2, 4, 128, 128
    qkv_dim = 2 * H * K + HV * V

    # Ensure WY hook state is clean & enabled
    monkeypatch.setattr(gdn_mtp_triton._DEFERRED_GDN, "hook_registered", True)
    gdn_mtp_triton._DEFERRED_GDN.reset_for_testing()
    monkeypatch.setenv("VLLM_METAX_WY_GDN", "1")
    monkeypatch.delenv("VLLM_METAX_GDN_WY_SPEC_BLKS0", raising=False)

    A_log = torch.zeros((HV,), dtype=torch.float32, device=device)
    dt_bias = torch.zeros((HV,), dtype=torch.float32, device=device)
    norm_w = torch.ones((V,), dtype=torch.bfloat16, device=device)

    def _run_batch(num_reqs: int, qlen: int, num_cols: int, accepted_val: int):
        num_toks = num_reqs * qlen
        num_slots = num_reqs * num_cols + 4
        state = torch.full(
            (num_slots, HV, V, K), 0.125, dtype=torch.float16, device=device
        )
        # Give each column a distinct value so reading col (accepted-1) vs col 0 differs
        state_indices = torch.arange(
            1, 1 + num_reqs * num_cols, dtype=torch.int32, device=device
        ).view(num_reqs, num_cols)
        for c in range(num_cols):
            state[state_indices[:, c].long()] = 0.1 * (c + 1)
        mixed_qkv = (
            torch.randn((num_toks, qkv_dim), dtype=torch.bfloat16, device=device) * 0.1
        )
        a = torch.randn((num_toks, HV), dtype=torch.bfloat16, device=device) * 0.1
        b = torch.randn((num_toks, HV), dtype=torch.bfloat16, device=device) * 0.1
        cu = torch.arange(0, num_toks + 1, qlen, dtype=torch.int32, device=device)
        acc = torch.full((num_reqs,), accepted_val, dtype=torch.int32, device=device)
        gate = torch.randn((num_toks, HV, V), dtype=torch.bfloat16, device=device) * 0.1
        out = gdn_mtp_triton.fused_gdn_decode_post_conv_mtp_metax(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            state_indices=state_indices,
            cu_seqlens=cu,
            num_accepted_tokens=acc,
            state=state,
            output_gate=gate,
            norm_weight=norm_w,
            layer_id=0,
            max_query_len=qlen,
            apply_epilogue=True,
        )
        torch.cuda.synchronize()
        return out, state, state_indices

    max_reqs = gdn_mtp_triton._DeferredGDNState.MAX_REQS
    max_toks = gdn_mtp_triton._DeferredGDNState.MAX_TOKS
    in_qlen = max(2, max_toks // max_reqs)
    over_toks_qlen = min(gdn_mtp_triton._DeferredGDNState.BT, in_qlen + 1)
    over_toks_reqs = (max_toks // over_toks_qlen) + 1
    assert over_toks_reqs <= max_reqs and over_toks_reqs * over_toks_qlen > max_toks

    # 1) Inside WY limits: exact boundary (32 reqs x 4 = 128 on PR2; 32 x 9 = 288 on PR3+)
    out_32, _, _ = _run_batch(
        num_reqs=max_reqs, qlen=in_qlen, num_cols=in_qlen, accepted_val=2
    )
    assert torch.isfinite(out_32).all() and out_32.abs().sum().item() > 0.0

    # 2) Above MAX_REQS (33 reqs x qlen=3 = 99 rows): WY declines -> multi-slot fallback works
    #    with accepted=2 (> 1) restoring column accepted-1 = 1!
    out_33, state_33, idx_33 = _run_batch(
        num_reqs=max_reqs + 1, qlen=3, num_cols=3, accepted_val=2
    )
    assert torch.isfinite(out_33).all() and out_33.abs().sum().item() > 0.0
    # Verify non-zero per-request outputs (no silent zeroing on any of the 33 requests)
    assert (out_33.view(max_reqs + 1, -1).abs().sum(dim=1) > 0).all()

    # 3) Above MAX_TOKS (reqs <= MAX_REQS, rows > MAX_TOKS): multi-slot fallback works
    out_over_toks, _, _ = _run_batch(
        num_reqs=over_toks_reqs,
        qlen=over_toks_qlen,
        num_cols=over_toks_qlen,
        accepted_val=3,
    )
    assert torch.isfinite(out_over_toks).all()
    assert (out_over_toks.view(over_toks_reqs, -1).abs().sum(dim=1) > 0).all()

    # 4) 1-column state_indices when WY declines (>MAX_REQS or >MAX_TOKS) MUST raise loudly,
    #    never silently output zeros!
    with pytest.raises(RuntimeError, match="multi-slot state_indices"):
        _run_batch(num_reqs=max_reqs + 1, qlen=3, num_cols=1, accepted_val=2)
    with pytest.raises(RuntimeError, match="multi-slot state_indices"):
        _run_batch(
            num_reqs=over_toks_reqs, qlen=over_toks_qlen, num_cols=1, accepted_val=2
        )

    # 5) Mixed prefill + spec-decode sharing one physical state pool with disjoint slots
    pool = torch.full((24, HV, V, K), 4.5, dtype=torch.float16, device=device)
    # Spec req occupies slots [2, 3, 4]; prefill req occupies slot [15]; all others are canaries
    spec_slots = torch.tensor([[2, 3, 4]], dtype=torch.int32, device=device)
    pool[2].fill_(0.2)
    pool[3].fill_(0.3)
    pool[4].fill_(0.4)
    pool[15].fill_(0.5)

    # Run spec slice (qlen=3, accepted=2)
    spec_qkv = torch.randn((3, qkv_dim), dtype=torch.bfloat16, device=device) * 0.1
    spec_a = torch.randn((3, HV), dtype=torch.bfloat16, device=device) * 0.1
    spec_b = torch.randn((3, HV), dtype=torch.bfloat16, device=device) * 0.1
    spec_out = gdn_mtp_triton.fused_gdn_decode_post_conv_mtp_metax(
        mixed_qkv=spec_qkv,
        a=spec_a,
        b=spec_b,
        A_log=A_log,
        dt_bias=dt_bias,
        state_indices=spec_slots,
        cu_seqlens=torch.tensor([0, 3], dtype=torch.int32, device=device),
        num_accepted_tokens=torch.tensor([2], dtype=torch.int32, device=device),
        state=pool,
        layer_id=0,
        max_query_len=3,
        apply_epilogue=False,
    )
    # Run prefill slice into disjoint slot 15
    prefill_T = 32
    pk = torch.randn((1, prefill_T, H, K), dtype=torch.bfloat16, device=device) * 0.1
    pw = torch.randn((1, prefill_T, HV, K), dtype=torch.bfloat16, device=device) * 0.1
    pu = torch.randn((1, prefill_T, HV, V), dtype=torch.bfloat16, device=device) * 0.1
    pg = -torch.rand((1, prefill_T, HV), dtype=torch.float32, device=device) * 0.1
    set_prefill_direct_state_ctx(
        ssm_state=pool,
        state_indices=torch.tensor([15], dtype=torch.int32, device=device),
        has_initial_state=torch.tensor([True], dtype=torch.bool, device=device),
        seq_lens=torch.tensor([prefill_T], dtype=torch.int32, device=device),
        layer_id=0,
    )
    chunk_gated_delta_rule_fwd_h(
        k=pk,
        w=pw,
        u=pu,
        g=pg,
        output_final_state=True,
        cu_seqlens=torch.tensor([0, prefill_T], dtype=torch.int32, device=device),
    )
    torch.cuda.synchronize()

    assert torch.isfinite(spec_out).all() and spec_out.abs().sum().item() > 0.0
    assert not torch.equal(pool[15], torch.full_like(pool[15], 0.5))
    # Every canary slot untouched
    for s in range(24):
        if s not in (2, 3, 4, 15):
            assert torch.equal(pool[s], torch.full_like(pool[s], 4.5)), (
                f"Mixed prefill+spec corrupted canary slot {s}"
            )
    gdn_mtp_triton._DEFERRED_GDN.reset_for_testing()
