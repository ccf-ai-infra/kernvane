# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""MetaX C550 GDN FP16 + Deterministic Stochastic Rounding & WY-GDN Integration Patch.

Cleanly wires all vLLM core hooks from inside `vllm_metax` (zero edits to site-packages):
1. `MambaConfig.__post_init__`: allow `--enable-mamba-cache-stochastic-rounding` on
   MetaX C550 (`sm_80`) using our software Triton SR (no Blackwell `cvt.rs` required).
2. `MambaBase.get_kv_cache_spec`: set `num_speculative_blocks = 0` when
   `VLLM_METAX_GDN_WY_SPEC_BLKS0=1` (matching `use_replayssm`, saving 9-12 fixed
   blocks/req in hybrid KV pool).
3. `QwenGatedDeltaNetAttention`:
   - Add `torch.float16` to `FUSED_GDN_STATE_DTYPES` and bump `MAX_FUSED_GDN_MTP_TOKENS=16`.
   - Patch `supports_fused_mtp_decode` + `fused_mtp_decode_impl` -> MetaX WY-GDN `BK=64`.
   - Patch `forward_cuda` (Patch 14: `torch.empty(core_attn_out)` when WY-GDN active).
   - Patch `_forward_core`, `_forward_core_decode_spec_fused_norm`,
     `_forward_core_decode_spec_post_conv_fused_norm`, `_forward_core_decode_non_spec`:
     * Direct-scatter prefill (`chunk_delta_h`) with fused deterministic SR (eliminates
       extra FP32 `final_state` buffer + 30 gather/scatter launches per prefill chunk).
     * Route mixed-batch spec-decode slice through WY-GDN verify (safe under `spec_blks=0`).
     * Fix `max_query_len` for `causal_conv1d_update` under `spec_blks=0`.
     * Pass per-request `seq_lens` + true `layer_id` for 100% batch-invariant SR seeds.
4. `GDNAttentionMetadataBuilder.build`: attach per-request `prefill_seq_lens`,
   `decode_seq_lens`, `spec_seq_lens`, `spec_batch_indices` with zero host syncs.
5. `fused_recurrent` & `fused_sigmoid_gating`: fuse deterministic SR on non-spec `T=1`
   decode FP16/BF16 `ssm_state` writeback.
6. `MambaHybridModelState` + `worker/mamba_utils`:
   - Attach `_mamba_ctx` & pre-register all 30 GDN layers in `initialize_kv_cache`.
   - Run 1-launch 30L `commit_deferred_gdn_states` in `postprocess_state` right BEFORE
     `run_fused_postprocess_align`.
   - Update `precopy_mamba_align_fused_kernel` (`TEMPORAL_ZERO_BIAS`) and
     `postprocess_mamba_fused_kernel` (`wy_committed_req_mask` skip) for `spec_blks=0`.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import torch

from vllm.config.mamba import MambaConfig
from vllm.model_executor.layers.mamba import abstract as _mamba_abstract_mod
from vllm.model_executor.layers.mamba.gdn import (
    qwen_gdn_linear_attn as _qwen_gdn_mod,
)
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.third_party.flash_linear_attention.ops import (
    chunk as _fla_chunk_mod,
    fused_post_conv_prep,
    fused_recurrent as _fla_fused_recurrent_mod,
    fused_sigmoid_gating as _fla_fused_sigmoid_mod,
)
from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import _encode_layer_name, async_tensor_h2d
from vllm.v1.attention.backends import gdn_attn as _gdn_attn_mod
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec
from vllm.v1.worker import mamba_utils as _worker_mamba_utils_mod
from vllm.v1.worker.gpu.model_states import mamba_hybrid as _mamba_hybrid_mod
from vllm_metax import envs as metax_envs
from vllm_metax.patch.bugfix.triton_support.chunk_delta_h import (
    _sr_mix_seed,
    _store_state_tile_sr,
    set_prefill_direct_state_ctx,
)
from vllm_metax.patch.enhancement.performance.gdn_deferred_conv import (
    attach_mamba_ctx_to_deferred_conv,
    clear_conv_committed_req_mask,
    commit_deferred_gdn_conv_states,
    debug_on_non_spec_conv1d,
    debug_on_precopy,
    gdn_deferred_conv_debug_enabled,
    gdn_deferred_conv_enabled,
    get_gdn_deferred_conv_mask,
    run_deferred_spec_conv1d,
)
from vllm_metax.patch.enhancement.performance.gdn_mtp_triton import (
    attach_mamba_ctx_to_deferred_gdn,
    clear_wy_committed_req_mask,
    commit_deferred_gdn_states,
    fused_gdn_decode_post_conv_mtp_metax,
    gdn_fp16_sr_enabled,
    get_wy_committed_req_mask,
    mark_deferred_gdn_hook_ready,
    parse_layer_id,
    wy_gdn_enabled,
    wy_spec_blks0_enabled,
)
from vllm_metax.patch.utils import patch

_GDN_C550_RESOLVED = False
_GDN_RMSNORM_STRIDED_FN = None
_GDN_SC16_FN = None
_GDN_F2_FN = None
_GDN_SINGLE_GPU: bool | None = None


def _gdn_is_single_gpu() -> bool:
    global _GDN_SINGLE_GPU
    sg = _GDN_SINGLE_GPU
    if sg is None:
        sg = torch.cuda.is_available() and torch.cuda.device_count() == 1
        _GDN_SINGLE_GPU = sg
    return sg


def _get_gdn_prefill_c550_fns():
    global _GDN_C550_RESOLVED, _GDN_RMSNORM_STRIDED_FN, _GDN_SC16_FN
    if not _GDN_C550_RESOLVED:
        from vllm_metax.ops.c550_qwen4_ops import (
            get_gdn_prefill_c550_ops,
        )

        ext = get_gdn_prefill_c550_ops()
        if ext is not None:
            _GDN_RMSNORM_STRIDED_FN = getattr(ext, "rms_norm_gated_strided_c550", None)
            _GDN_SC16_FN = getattr(ext, "gdn_single_chunk_16_c550", None)
        _GDN_C550_RESOLVED = True
    return _GDN_RMSNORM_STRIDED_FN, _GDN_SC16_FN


def _get_gdn_f2_fn():
    global _GDN_F2_FN
    fn = _GDN_F2_FN
    if fn is None:
        from vllm_metax.models.qwen4_exp.metax.ops.gdn_prefill_fused import (
            fused_conv1d_post_conv_f2,
        )

        fn = fused_conv1d_post_conv_f2
        _GDN_F2_FN = fn
    return fn


# -----------------------------------------------------------------------------
# 1. Enable FP16 state dtype + BT=16 in qwen_gdn_linear_attn module constants
# -----------------------------------------------------------------------------

_qwen_gdn_mod.FUSED_GDN_STATE_DTYPES = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
)
_qwen_gdn_mod.MAX_FUSED_GDN_MTP_TOKENS = 16

_ORIG_SUPPORTS_FUSED_MTP_DECODE = _qwen_gdn_mod.supports_fused_mtp_decode
_ORIG_FUSED_MTP_DECODE_IMPL = _qwen_gdn_mod.fused_mtp_decode_impl


@patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "supports_fused_mtp_decode",
)
def _supports_fused_mtp_decode_metax() -> bool:
    if metax_envs.VLLM_METAX_GDN_MTP_TRITON and wy_gdn_enabled():
        return True
    return _ORIG_SUPPORTS_FUSED_MTP_DECODE()


@patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "fused_mtp_decode_impl",
)
def _fused_mtp_decode_impl_metax() -> Callable[..., torch.Tensor]:
    if metax_envs.VLLM_METAX_GDN_MTP_TRITON:
        return fused_gdn_decode_post_conv_mtp_metax
    return _ORIG_FUSED_MTP_DECODE_IMPL()


# -----------------------------------------------------------------------------
# 2. Allow --enable-mamba-cache-stochastic-rounding on MetaX C550
# -----------------------------------------------------------------------------

_ORIG_MAMBA_CONFIG_POST_INIT = MambaConfig.__post_init__


@patch("vllm.config.mamba", "MambaConfig.__post_init__")
def _mamba_config_post_init_metax(self: MambaConfig) -> None:
    self.validate_ssu_algorithm()
    if self.enable_stochastic_rounding:
        # MetaX C550 implements software bit-level Triton SR in GDN kernels
        # without requiring NVIDIA Blackwell `cvt.rs` PTX.
        return
    _ORIG_MAMBA_CONFIG_POST_INIT(self)


# -----------------------------------------------------------------------------
# 3. MambaBase.get_kv_cache_config: num_speculative_blocks=0 under WY_SPEC_BLKS0
# -----------------------------------------------------------------------------

_ORIG_MAMBA_BASE_GET_KV_CACHE_CONFIG = (
    _mamba_abstract_mod.MambaBase.get_kv_cache_config
)


def _is_supported_gdn_spec_blks0_layer(layer: Any) -> bool:
    """Restrict spec_blks=0 override strictly to explicitly supported GDN layers."""
    if getattr(layer, "_supports_deferred_gdn_commit", False):
        return True
    gdn_cls = getattr(_qwen_gdn_mod, "QwenGatedDeltaNetAttention", None)
    return gdn_cls is not None and isinstance(layer, gdn_cls)


def _wy_covers_scheduler_limits(vllm_config: Any) -> bool:
    """Ensure every possible decode/verify batch fits inside WY static buffers.

    When max_num_seqs > MAX_REQS (32) or max_num_seqs * (k + 1) > MAX_TOKS (128),
    WY will decline the batch and fall back to direct multi-slot execution, which
    requires multiple speculative state columns to read at ``accepted - 1``.
    """
    from vllm_metax.patch.enhancement.performance.gdn_mtp_triton import (
        _DeferredGDNState,
    )

    sched_cfg = getattr(vllm_config, "scheduler_config", None)
    max_reqs = getattr(sched_cfg, "max_num_seqs", None)
    if not isinstance(max_reqs, int) or max_reqs <= 0:
        return False
    if max_reqs > _DeferredGDNState.MAX_REQS:
        return False
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    num_spec = getattr(spec_cfg, "num_speculative_tokens", 0) or 0
    if not isinstance(num_spec, int) or num_spec < 0:
        return False
    max_qlen = num_spec + 1
    if max_qlen > _DeferredGDNState.BT:
        return False
    return (max_reqs * max_qlen) <= _DeferredGDNState.MAX_TOKS


@patch(
    "vllm.model_executor.layers.mamba.abstract",
    "MambaBase.get_kv_cache_config",
)
def _mamba_base_get_kv_cache_config_metax(self: Any, vllm_config: Any) -> Any:
    cfg = _ORIG_MAMBA_BASE_GET_KV_CACHE_CONFIG(self, vllm_config)
    if (
        cfg is not None
        and isinstance(getattr(cfg, "spec", None), MambaSpec)
        and getattr(cfg.manager_config.params, "num_speculative_blocks", 0) > 0
        and _is_supported_gdn_spec_blks0_layer(self)
        and metax_envs.VLLM_METAX_GDN_MTP_TRITON
        and wy_spec_blks0_enabled()
        and getattr(vllm_config.cache_config, "enable_prefix_caching", False)
        and not getattr(vllm_config.cache_config, "use_replayssm", False)
        and _wy_covers_scheduler_limits(vllm_config)
    ):
        from dataclasses import replace

        return replace(
            cfg,
            manager_config=cfg.manager_config.replace_params(
                num_speculative_blocks=0
            ),
        )
    return cfg


# -----------------------------------------------------------------------------
# 4. Non-Spec T=1 Decode Kernels: Deterministic Fused SR on FP16/BF16 Store
# -----------------------------------------------------------------------------

_DECODE_SR_CTX: dict[str, object] = {}


def _set_decode_sr_ctx(seq_lens: torch.Tensor | None, layer_id: int) -> None:
    _DECODE_SR_CTX["seq_lens"] = seq_lens
    _DECODE_SR_CTX["layer_id"] = int(layer_id)


def _pop_decode_sr_ctx() -> tuple[torch.Tensor | None, int]:
    seq_lens = _DECODE_SR_CTX.pop("seq_lens", None)
    raw_layer_id = _DECODE_SR_CTX.pop("layer_id", 0)
    layer_id = int(raw_layer_id) if isinstance(raw_layer_id, (int, str)) else 0
    return seq_lens, layer_id  # type: ignore[return-value]


@triton.jit
def _fused_recurrent_packed_decode_sr_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    ssm_state_indices,
    seq_lens_ptr,
    scale,
    layer_id: tl.int32,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    SPLIT_BATCH_HEAD_GRID: tl.constexpr,
    HAS_SEQ_LENS: tl.constexpr,
    USE_SR: tl.constexpr,
):
    if SPLIT_BATCH_HEAD_GRID:
        i_v, i_hv, i_n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    else:
        i_v, i_nh = tl.program_id(0), tl.program_id(1)
        i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
    p_o = o + (i_n * HV + i_hv) * V + o_v

    if state_idx <= 0:
        zero = tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty)
        tl.store(p_o, zero, mask=mask_v)
        return

    p_h0 = h0 + state_idx * stride_init_state_token
    p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    p_mixed = mixed_qkv + i_n * stride_mixed_qkv_tok
    q_off = i_h * K + o_k
    k_off = (H * K) + i_h * K + o_k
    v_off = (2 * H * K) + i_hv * V + o_v
    b_q = tl.load(p_mixed + q_off, mask=mask_k, other=0).to(tl.float32)
    b_k = tl.load(p_mixed + k_off, mask=mask_k, other=0).to(tl.float32)
    b_v = tl.load(p_mixed + v_off, mask=mask_v, other=0).to(tl.float32)

    if USE_QK_L2NORM_IN_KERNEL:
        b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6)
        b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
    b_q = b_q * scale

    a_val = tl.load(a + i_n * stride_a_tok + i_hv).to(tl.float32)
    b_val = tl.load(b + i_n * stride_b_tok + i_hv).to(tl.float32)
    A_log_val = tl.load(A_log + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
    x = a_val + dt_bias_val
    softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
    g_val = -tl.exp(A_log_val) * softplus_x
    beta_val = tl.sigmoid(b_val)

    b_h *= exp(g_val)
    b_v -= tl.sum(b_h * b_k[None, :], 1)
    b_v *= beta_val
    b_h += b_v[:, None] * b_k[None, :]
    b_o = tl.sum(b_h * b_q[None, :], 1)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

    p_ht = ht + state_idx * stride_final_state_token
    p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    if USE_SR:
        tok_pos = (
            tl.load(seq_lens_ptr + i_n) if HAS_SEQ_LENS else tl.full((), 1, tl.int32)
        )
        seed_u32 = _sr_mix_seed(tok_pos, layer_id)
        elem_idx_u32 = (i_hv * V * K + o_v[:, None] * K + o_k[None, :]).to(tl.uint32)
    else:
        seed_u32 = tl.full((), 0, tl.uint32)
        elem_idx_u32 = tl.zeros((BV, BK), dtype=tl.uint32)
    _store_state_tile_sr(p_ht, b_h, mask_h, seed_u32, elem_idx_u32, USE_SR=USE_SR)


_ORIG_FUSED_RECURRENT_PACKED_DECODE = (
    _fla_fused_recurrent_mod.fused_recurrent_gated_delta_rule_packed_decode
)


@patch(
    "vllm.third_party.flash_linear_attention.ops.fused_recurrent",
    "fused_recurrent_gated_delta_rule_packed_decode",
)
def _fused_recurrent_packed_decode_metax(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    seq_lens_t, layer_id = _pop_decode_sr_ctx()
    use_sr = gdn_fp16_sr_enabled() and initial_state.dtype in (
        torch.float16,
        torch.bfloat16,
    )
    if not use_sr:
        return _ORIG_FUSED_RECURRENT_PACKED_DECODE(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=initial_state,
            out=out,
            ssm_state_indices=ssm_state_indices,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

    B = mixed_qkv.shape[0]
    HV, V, K = initial_state.shape[-3:]
    H = (mixed_qkv.shape[1] - HV * V) // (2 * K)
    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), 32)
    NV = triton.cdiv(V, BV)
    split_batch_head_grid = B * HV > 65535
    grid = (NV, HV, B) if split_batch_head_grid else (NV, B * HV)
    _fused_recurrent_packed_decode_sr_kernel[grid](
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        o=out,
        h0=initial_state,
        ht=initial_state,
        ssm_state_indices=ssm_state_indices,
        seq_lens_ptr=seq_lens_t,
        scale=scale,
        layer_id=layer_id,
        stride_mixed_qkv_tok=mixed_qkv.stride(0),
        stride_a_tok=a.stride(0),
        stride_b_tok=b.stride(0),
        stride_init_state_token=initial_state.stride(0),
        stride_final_state_token=initial_state.stride(0),
        stride_indices_seq=ssm_state_indices.stride(0),
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        SOFTPLUS_THRESHOLD=20.0,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        SPLIT_BATCH_HEAD_GRID=split_batch_head_grid,
        HAS_SEQ_LENS=(seq_lens_t is not None and seq_lens_t.numel() >= B),
        USE_SR=True,
        num_warps=1,
        num_stages=1,
    )
    return out, initial_state


@triton.jit
def _fused_sigmoid_gating_delta_rule_sr_kernel(
    A_log,
    a,
    b,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    q,
    k,
    v,
    o,
    h0_source,
    h0_indices,
    cu_seqlens,
    seq_lens_ptr,
    scale,
    T,
    layer_id: tl.int32,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    INPLACE_FINAL_STATE: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_KDA: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    HAS_NUM_ACCEPTED_TOKENS: tl.constexpr,
    num_accepted_tokens,
    ht,
    HAS_SEQ_LENS: tl.constexpr,
    USE_SR: tl.constexpr,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T

    if T <= 0:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    p_o = o + ((i_k * B + bos) * HV + i_hv) * V + o_v
    p_a = a + bos * HV + i_hv
    p_b = b + bos * HV + i_hv
    p_A_log = A_log + i_hv
    p_dt_bias = dt_bias + i_hv

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if HAS_NUM_ACCEPTED_TOKENS:
            init_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
        else:
            init_t = tl.full((), 0, tl.int64)
        state_idx = tl.load(
            h0_indices + i_n * stride_indices_seq + init_t * stride_indices_tok
        ).to(tl.int64)
        if state_idx <= 0:
            zero = tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty)
            for _ in range(0, T):
                tl.store(p_o, zero, mask=mask_v)
                p_o += HV * V
            return
        p_h0 = h0_source + state_idx * stride_init_state_token
        p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    b_A_log = tl.load(p_A_log).to(tl.float32)
    b_dt_bias = tl.load(p_dt_bias).to(tl.float32)
    base_pos = (
        tl.load(seq_lens_ptr + i_n).to(tl.int32) - T.to(tl.int32)
        if HAS_SEQ_LENS
        else tl.full((), 0, tl.int32)
    )
    elem_idx_u32 = (i_hv * V * K + o_v[:, None] * K + o_k[None, :]).to(tl.uint32)

    for i_t in range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_a = tl.load(p_a).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)

        x = b_a + b_dt_bias
        beta_x = softplus_beta * x
        softplus_x = tl.where(
            beta_x <= softplus_threshold,
            (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(beta_x)),
            x,
        )
        b_g = -tl.exp(b_A_log) * softplus_x
        b_beta = tl.sigmoid(b_b)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale

        b_h *= tl.exp(b_g)
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        if INPLACE_FINAL_STATE:
            final_state_idx = tl.load(
                h0_indices + i_n * stride_indices_seq + i_t * stride_indices_tok
            ).to(tl.int64)
            if final_state_idx > 0:
                p_ht = ht + final_state_idx * stride_final_state_token
                p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                seed_t = (
                    _sr_mix_seed(base_pos + i_t.to(tl.int32) + 1, layer_id)  # type: ignore[attr-defined]
                    if USE_SR
                    else tl.full((), 0, tl.uint32)
                )
                _store_state_tile_sr(
                    p_ht, b_h, mask_h, seed_t, elem_idx_u32, USE_SR=USE_SR
                )
        else:
            p_ht = ht + (bos + i_t) * stride_final_state_token
            p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            seed_t = (
                _sr_mix_seed(base_pos + i_t.to(tl.int32) + 1, layer_id)  # type: ignore[attr-defined]
                if USE_SR
                else tl.full((), 0, tl.uint32)
            )
            _store_state_tile_sr(p_ht, b_h, mask_h, seed_t, elem_idx_u32, USE_SR=USE_SR)

        p_q += H * K
        p_k += H * K
        p_o += HV * V
        p_v += HV * V
        p_b += HV
        p_a += HV


_ORIG_FUSED_SIGMOID_GATING = (
    _fla_fused_sigmoid_mod.fused_sigmoid_gating_delta_rule_update
)


@patch(
    "vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating",
    "fused_sigmoid_gating_delta_rule_update",
)
def _fused_sigmoid_gating_metax(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    is_kda: bool = False,
):
    seq_lens_t, layer_id = _pop_decode_sr_ctx()
    use_sr = (
        gdn_fp16_sr_enabled()
        and not is_kda
        and initial_state is not None
        and initial_state.dtype in (torch.float16, torch.bfloat16)
    )
    if not use_sr:
        return _ORIG_FUSED_SIGMOID_GATING(
            A_log=A_log,
            a=a,
            b=b,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            beta=beta,
            threshold=threshold,
            scale=scale,
            initial_state=initial_state,
            inplace_final_state=inplace_final_state,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            is_kda=is_kda,
        )

    B, T, H, K = k.shape
    V = v.shape[-1]
    assert initial_state is not None
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    BK, BV = triton.next_power_of_2(K), min(triton.next_power_of_2(V), 32)
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1
    if scale is None:
        scale = k.shape[-1] ** -0.5

    o = q.new_empty(NK, *v.shape)
    final_state = (
        initial_state
        if inplace_final_state
        else q.new_empty(T, HV, V, K, dtype=initial_state.dtype)
    )
    if ssm_state_indices is None:
        stride_indices_seq, stride_indices_tok = 1, 1
    elif ssm_state_indices.ndim == 1:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride(0), 1
    else:
        stride_indices_seq, stride_indices_tok = ssm_state_indices.stride()

    grid = (NK, NV, N * HV)
    _fused_sigmoid_gating_delta_rule_sr_kernel[grid](
        A_log=A_log,
        a=a.contiguous(),
        b=b.contiguous(),
        dt_bias=dt_bias,
        softplus_beta=beta,
        softplus_threshold=threshold,
        q=q.contiguous(),
        k=k.contiguous(),
        v=v.contiguous(),
        o=o,
        h0_source=initial_state,
        h0_indices=ssm_state_indices,
        cu_seqlens=cu_seqlens,
        seq_lens_ptr=seq_lens_t,
        scale=scale,
        T=T,
        layer_id=layer_id,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        USE_INITIAL_STATE=(initial_state is not None),
        INPLACE_FINAL_STATE=inplace_final_state,
        IS_BETA_HEADWISE=False,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        IS_VARLEN=(cu_seqlens is not None),
        IS_KDA=False,
        stride_init_state_token=initial_state.stride(0),
        stride_final_state_token=final_state.stride(0),
        stride_indices_seq=stride_indices_seq,
        stride_indices_tok=stride_indices_tok,
        HAS_NUM_ACCEPTED_TOKENS=(num_accepted_tokens is not None),
        num_accepted_tokens=num_accepted_tokens,
        ht=final_state,
        HAS_SEQ_LENS=(seq_lens_t is not None and seq_lens_t.numel() >= N),
        USE_SR=True,
        num_warps=4,
        num_stages=1,
    )
    return o.squeeze(0), final_state


# -----------------------------------------------------------------------------
# 5. GDNAttentionMetadataBuilder.build: Attach per-request seq_lens & batch_idx
# -----------------------------------------------------------------------------

_ORIG_GDN_BUILD = _gdn_attn_mod.GDNAttentionMetadataBuilder.build


@patch(
    "vllm.v1.attention.backends.gdn_attn",
    "GDNAttentionMetadataBuilder.build",
)
def _gdn_metadata_build_metax(
    self: Any,
    common_prefix_len: int,
    common_attn_metadata: Any,
    num_accepted_tokens: torch.Tensor | None = None,
    num_decode_draft_tokens_cpu: torch.Tensor | None = None,
    fast_build: bool = False,
) -> Any:
    meta = _ORIG_GDN_BUILD(
        self,
        common_prefix_len,
        common_attn_metadata,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
        fast_build=fast_build,
    )
    # Attach per-request logical token positions (`seq_lens`) and spec batch indices
    # for 100% batch-invariant deterministic SR seeds (zero CPU-GPU syncs).
    seq_lens = common_attn_metadata.seq_lens
    spec_mask_cpu = meta.spec_sequence_masks_cpu
    meta._spec_is_prefix = False
    meta._num_spec_tokens = 0
    if spec_mask_cpu is not None and meta.num_spec_decodes > 0:
        if meta.num_prefills == 0 and meta.num_decodes == 0:
            meta.spec_seq_lens = seq_lens[: meta.num_spec_decodes]
            meta.spec_batch_indices = None  # identity 0..num_spec_decodes-1
        else:
            n_spec_reqs = int(meta.num_spec_decodes)
            spec_is_prefix = bool(
                spec_mask_cpu.numel() >= n_spec_reqs
                and spec_mask_cpu[:n_spec_reqs].all().item()
                and not spec_mask_cpu[n_spec_reqs:].any().item()
            )
            if spec_is_prefix:
                meta._spec_is_prefix = True
                meta._num_spec_tokens = int(
                    common_attn_metadata.query_start_loc_cpu[n_spec_reqs].item()
                )
                meta.spec_batch_indices = None  # identity 0..n_spec_reqs-1
                meta.spec_seq_lens = seq_lens[:n_spec_reqs]
                if meta.num_prefills > 0:
                    meta.prefill_seq_lens = seq_lens[
                        n_spec_reqs : spec_mask_cpu.numel()
                    ]
            else:
                spec_idx_cpu = (
                    spec_mask_cpu.nonzero(as_tuple=False).flatten().to(torch.int32)
                )
                non_spec_idx_cpu = (
                    (~spec_mask_cpu).nonzero(as_tuple=False).flatten().to(torch.int32)
                )
                spec_idx_gpu = async_tensor_h2d(spec_idx_cpu, device=seq_lens.device)
                meta.spec_batch_indices = spec_idx_gpu
                meta.spec_seq_lens = seq_lens.index_select(0, spec_idx_gpu)
                if meta.num_prefills > 0:
                    non_spec_idx_gpu = async_tensor_h2d(
                        non_spec_idx_cpu, device=seq_lens.device
                    )
                    meta.prefill_seq_lens = seq_lens.index_select(0, non_spec_idx_gpu)
    else:
        meta.spec_seq_lens = None
        meta.spec_batch_indices = None
        if meta.num_prefills > 0:
            if meta.num_decodes > 0:
                meta.decode_seq_lens = seq_lens[: meta.num_decodes]
                meta.prefill_seq_lens = seq_lens[
                    meta.num_decodes : meta.num_decodes + meta.num_prefills
                ]
            else:
                meta.prefill_seq_lens = seq_lens[: meta.num_prefills]
        elif meta.num_decodes > 0:
            meta.decode_seq_lens = seq_lens[: meta.num_decodes]

    meta._gdn_f2_plan = None
    if meta.num_prefills > 0 and meta.num_decodes == 0:
        from vllm_metax.models.qwen4_exp.metax.ops.gdn_prefill_fused import (
            build_gdn_f2_plan,
        )

        qs_cpu = common_attn_metadata.query_start_loc_cpu
        if spec_mask_cpu is not None and meta.num_spec_decodes > 0:
            total_reqs = int(spec_mask_cpu.numel())
            if meta._spec_is_prefix:
                n_sp = int(meta.num_spec_decodes)
                ql_cpu = (
                    qs_cpu[n_sp + 1 : total_reqs + 1] - qs_cpu[n_sp:total_reqs]
                ).tolist()
            else:
                ql_cpu = (qs_cpu[1 : total_reqs + 1] - qs_cpu[:total_reqs])[
                    ~spec_mask_cpu
                ].tolist()
        else:
            n_pr = int(meta.num_prefills)
            ql_cpu = (qs_cpu[1 : n_pr + 1] - qs_cpu[:n_pr]).tolist()
        f2_plan = build_gdn_f2_plan(ql_cpu, seq_lens.device)
        if f2_plan is not None:
            meta._gdn_f2_plan = (
                *f2_plan,
                int(sum(int(x) for x in ql_cpu)),
                len(ql_cpu),
            )
    return meta


_ORIG_GDN_UPDATE_BLOCK_TABLE = (
    _gdn_attn_mod.GDNAttentionMetadataBuilder.update_block_table
)


@patch(
    "vllm.v1.attention.backends.gdn_attn",
    "GDNAttentionMetadataBuilder.update_block_table",
)
def _gdn_metadata_update_block_table_metax(
    self: Any,
    metadata: Any,
    blk_table: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> Any:
    new_meta = _ORIG_GDN_UPDATE_BLOCK_TABLE(self, metadata, blk_table, slot_mapping)
    # dataclasses.replace() in update_block_table strips dynamic attributes;
    # preserve them so ALL Mamba KV cache groups keep exact batch_indices & SR seq_lens.
    for attr in (
        "spec_seq_lens",
        "spec_batch_indices",
        "prefill_seq_lens",
        "decode_seq_lens",
        "_spec_is_prefix",
        "_num_spec_tokens",
        "_gdn_f2_plan",
    ):
        val = getattr(metadata, attr, None)
        if val is not None:
            setattr(new_meta, attr, val)
    return new_meta


# -----------------------------------------------------------------------------
# 6. QwenGatedDeltaNetAttention patches:
#    - Patch 14 torch.empty(core_attn_out)
#    - Direct-scatter prefill + fused SR
#    - Mixed-batch spec-decode -> WY-GDN verify (safe under spec_blks=0)
#    - Fix max_query_len for causal_conv1d_update under spec_blks=0
# -----------------------------------------------------------------------------

_ORIG_GDN_FORWARD_CUDA = _qwen_gdn_mod.QwenGatedDeltaNetAttention.forward_cuda
_ORIG_GDN_FORWARD_CORE_FUSED_PACKED = (
    _qwen_gdn_mod.QwenGatedDeltaNetAttention._forward_core_fused_norm_packed
)
_ORIG_GDN_FORWARD_CORE_DECODE_NON_SPEC = (
    _qwen_gdn_mod.QwenGatedDeltaNetAttention._forward_core_decode_non_spec
)


def _get_layer_id(layer: Any) -> int:
    lid = getattr(layer, "_metax_layer_id", None)
    if lid is None:
        lid = parse_layer_id(getattr(layer, "prefix", ""))
        layer._metax_layer_id = lid
    return lid


def _effective_spec_max_qlen(layer: Any, state_indices: torch.Tensor) -> int:
    spec_cfg = getattr(layer, "speculative_config", None)
    num_spec = (
        int(getattr(spec_cfg, "num_speculative_tokens", 0))
        if spec_cfg is not None
        else 0
    )
    return max(int(state_indices.size(-1)), num_spec + 1)


def _ensure_fused_gdn_qkvz_ba(layer: Any) -> bool:
    """Lazily pack W8A8 in_proj_qkvz + online-INT8 in_proj_ba into one zero-copy buffer.

    Keeps in_proj_qkvz.weight as a contiguous zero-copy slice w_full[:12288].t()
    so prefill/PIECEWISE (tf_ctx512/tf_ctx4096) remain 0-bit-diff exact, while
    FULL CUDAGraph decode runs a single cutlass_scaled_mm([M, 2048] @ [2048, 12352]).
    """
    state = getattr(layer, "_w9_qkvz_ba_state", 0)
    if state != 0:
        return state > 0
    if not metax_envs.VLLM_METAX_GDN_FUSE_QKVZ_BA:
        layer._w9_qkvz_ba_state = -1
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    qkvz = getattr(layer, "in_proj_qkvz", None)
    ba = getattr(layer, "in_proj_ba", None)
    if (
        getattr(layer, "tp_size", 1) != 1
        or qkvz is None
        or ba is None
        or getattr(qkvz, "bias", None) is not None
        or getattr(ba, "bias", None) is not None
    ):
        layer._w9_qkvz_ba_state = -1
        return False
    wq = getattr(qkvz, "weight", None)
    ws = getattr(qkvz, "weight_scale", None)
    wba = getattr(ba, "weight", None)
    kernel = getattr(getattr(qkvz, "scheme", None), "kernel", None)
    if (
        wq is None
        or ws is None
        or wba is None
        or wq.dtype != torch.int8
        or wba.dtype != torch.bfloat16
        or wq.ndim != 2
        or wba.ndim != 2
        or wba.shape[1] != wq.shape[0]
        or not wq.t().is_contiguous()
        or kernel is None
        or not hasattr(kernel, "can_use_prequantized_symmetric_dynamic")
        or not kernel.can_use_prequantized_symmetric_dynamic(qkvz)
    ):
        layer._w9_qkvz_ba_state = -1
        return False
    k_dim, n_qkvz = wq.shape
    n_ba = wba.shape[0]
    if n_qkvz % 64 != 0 or n_ba % 16 != 0 or (n_qkvz + n_ba) % 16 != 0:
        layer._w9_qkvz_ba_state = -1
        return False

    from vllm.model_executor.utils import replace_parameter

    with torch.inference_mode(False), torch.no_grad():
        wf = wba.data.float()
        ba_s = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_(min=1e-12)
        ba_q = (wf / ba_s).round().clamp_(-127.0, 127.0).to(torch.int8)
        orig_s_shape = ws.data.shape
        w_full_nk = torch.cat([wq.t().data, ba_q], dim=0).contiguous()
        s_full = torch.cat([ws.data.reshape(n_qkvz, 1), ba_s], dim=0).contiguous()
        replace_parameter(
            qkvz,
            "weight",
            torch.nn.Parameter(w_full_nk[:n_qkvz].t(), requires_grad=False),
        )
        replace_parameter(
            qkvz,
            "weight_scale",
            torch.nn.Parameter(s_full[:n_qkvz].view(orig_s_shape), requires_grad=False),
        )
        layer._w9_qkvz_ba_w_kn = w_full_nk.t()
        layer._w9_qkvz_ba_w_s = s_full
        layer._w9_n_qkvz = n_qkvz
    layer._w9_qkvz_ba_state = 1
    return True


def _get_w14_ep_i8_out_proj_kernel(layer: Any) -> Any | None:
    """Return W8A8 INT8 linear kernel for layer.out_proj if prequantized fast path applies."""
    state = getattr(layer, "_w14_ep_i8_state", 0)
    if state != 0:
        return getattr(layer, "_w14_ep_i8_kernel", None) if state > 0 else None
    out_proj = getattr(layer, "out_proj", None)
    kernel = getattr(getattr(out_proj, "scheme", None), "kernel", None)
    if (
        getattr(layer, "tp_size", 1) == 1
        and out_proj is not None
        and getattr(out_proj, "tp_size", 1) == 1
        and getattr(out_proj, "bias", None) is None
        and (layer.num_v_heads // layer.tp_size) == 32
        and layer.head_v_dim == 128
        and kernel is not None
        and hasattr(kernel, "can_use_prequantized_symmetric_dynamic")
        and hasattr(kernel, "apply_prequantized_weights")
        and kernel.can_use_prequantized_symmetric_dynamic(out_proj)
    ):
        layer._w14_ep_i8_kernel = kernel
        layer._w14_ep_i8_state = 1
        return kernel
    layer._w14_ep_i8_kernel = None
    layer._w14_ep_i8_state = -1
    return None


@patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "QwenGatedDeltaNetAttention.forward_cuda",
)
def _gdn_forward_cuda_metax(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
    use_fused = (
        self.enable_fused_gdn_spec_decode
        and hidden_states.dtype == torch.bfloat16
        and self.norm.weight.dtype in (torch.bfloat16, torch.float32)
    )
    if use_fused and os.environ.get("VLLM_METAX_GDN_NO_ZEROS", "1") != "0":
        num_tokens = hidden_states.size(0)
        if getattr(self, "_w9_qkvz_ba_state", 0) == 0:
            _ensure_fused_gdn_qkvz_ba(self)
        used_fused_qkvz_ba = False
        if (
            hidden_states.ndim == 2
            and 0 < num_tokens <= 128
            and getattr(self, "_w9_qkvz_ba_state", 0) > 0
        ):
            from vllm_metax.ops.c550_qwen4_ops import (
                is_w9_full_decode_ctx,
            )

            if is_w9_full_decode_ctx():
                from vllm import _custom_ops as _vops
                from vllm_metax.model_executor.layers.quantization import (
                    _python_api_ops as _mctlass_ops,
                )

                x_q, x_s, _ = _vops.scaled_int8_quant(
                    hidden_states.contiguous(), None, None, symmetric=True
                )
                fused_out = _mctlass_ops.cutlass_scaled_mm(
                    x_q,
                    self._w9_qkvz_ba_w_kn,
                    scale_a=x_s,
                    scale_b=self._w9_qkvz_ba_w_s,
                    out_dtype=hidden_states.dtype,
                    bias=None,
                )
                n_qkvz = self._w9_n_qkvz
                mixed_qkvz = fused_out[:, :n_qkvz]
                ba = fused_out[:, n_qkvz:]
                used_fused_qkvz_ba = True
        if not used_fused_qkvz_ba:
            mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
            ba, _ = self.in_proj_ba(hidden_states)
        core_attn_out = torch.empty(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        ep_i8_target = None
        ep_out_kernel = None
        if (
            hidden_states.ndim == 2
            and 48 <= num_tokens <= 128
            and os.environ.get("VLLM_METAX_GDN_EPILOGUE_INT8_QUANT", "1") != "0"
        ):
            from vllm_metax.ops.c550_qwen4_ops import (
                is_w9_full_decode_ctx,
            )

            if is_w9_full_decode_ctx():
                ep_out_kernel = _get_w14_ep_i8_out_proj_kernel(self)
                if ep_out_kernel is not None:
                    ep_q = torch.empty(
                        (num_tokens, 4096),
                        dtype=torch.int8,
                        device=hidden_states.device,
                    )
                    ep_s = torch.empty(
                        (num_tokens, 1),
                        dtype=torch.float32,
                        device=hidden_states.device,
                    )
                    ep_i8_target = (ep_q, ep_s, [False])
        if ep_i8_target is not None:
            self._w14_ep_i8_target = ep_i8_target
            try:
                torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(
                    mixed_qkvz,
                    ba,
                    core_attn_out,
                    layer_name=_encode_layer_name(self.prefix),
                )
            finally:
                self._w14_ep_i8_target = None
            if ep_i8_target[2][0]:
                assert ep_out_kernel is not None
                return ep_out_kernel.apply_prequantized_weights(
                    self.out_proj,
                    ep_i8_target[0],
                    ep_i8_target[1],
                    hidden_states.dtype,
                    bias=None,
                )
        else:
            torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(
                mixed_qkvz,
                ba,
                core_attn_out,
                layer_name=_encode_layer_name(self.prefix),
            )
        output, _ = self.out_proj(core_attn_out.flatten(-2))
        return output
    return _ORIG_GDN_FORWARD_CUDA(self, hidden_states)


@patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "QwenGatedDeltaNetAttention._forward_core_fused_norm_packed",
)
def _gdn_forward_core_fused_norm_packed_metax(
    self: Any,
    mixed_qkvz: torch.Tensor,
    ba: torch.Tensor,
    core_attn_out: torch.Tensor,
) -> None:
    from vllm.forward_context import get_forward_context

    attn_metadata_raw = get_forward_context().attn_metadata
    attn_metadata = (
        attn_metadata_raw.get(self.prefix)
        if isinstance(attn_metadata_raw, dict)
        else None
    )
    if attn_metadata is None:
        # Warmup path: zero uninitialized core_attn_out from Patch 14 torch.empty
        core_attn_out.zero_()
    return _ORIG_GDN_FORWARD_CORE_FUSED_PACKED(self, mixed_qkvz, ba, core_attn_out)


@patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "QwenGatedDeltaNetAttention._forward_core_fused_norm",
)
def _gdn_forward_core_fused_norm_metax(
    self: Any,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    output_gate: torch.Tensor,
    core_attn_out: torch.Tensor,
    attn_metadata: Any = None,
) -> None:
    if attn_metadata is None:
        from vllm.forward_context import get_forward_context

        attn_metadata_raw = get_forward_context().attn_metadata
        if isinstance(attn_metadata_raw, dict):
            attn_metadata = attn_metadata_raw.get(self.prefix)
        if attn_metadata is None:
            self._warmup_prefill_kernels(mixed_qkv, 0)
            return

    assert isinstance(attn_metadata, _gdn_attn_mod.GDNAttentionMetadata)
    if (
        self._can_use_fused_gdn_mtp_decode(attn_metadata)
        and attn_metadata.num_prefills == 0
    ):
        self._forward_core_decode_spec_fused_norm(
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            output_gate=output_gate,
            core_attn_out=core_attn_out,
            attn_metadata=attn_metadata,
        )
        return

    # Skip 60x/step redundant a.contiguous() / b.contiguous() copies when inner dim is contiguous
    # (F2 conv1d+post_conv, fused_post_conv_prep, and WY-GDN all accept arbitrary stride(0)!).
    no_ab_contig = os.environ.get("VLLM_METAX_GDN_NO_AB_CONTIG", "1") != "0"
    b_arg = b if (no_ab_contig and b.ndim == 2 and b.stride(1) == 1) else b.contiguous()
    a_arg = a if (no_ab_contig and a.ndim == 2 and a.stride(1) == 1) else a.contiguous()

    self._forward_core(
        mixed_qkv=mixed_qkv,
        b=b_arg,
        a=a_arg,
        core_attn_out=core_attn_out,
    )
    num_actual_tokens = attn_metadata.num_actual_tokens
    if num_actual_tokens <= 0:
        return
    x_act = core_attn_out[:num_actual_tokens]
    z_act = output_gate[:num_actual_tokens]
    rmsnorm_fn = (
        _get_gdn_prefill_c550_fns()[0]
        if os.environ.get("VLLM_METAX_GDN_STRIDED_RMSNORM_C550", "1") != "0"
        else None
    )
    if rmsnorm_fn is not None and not torch.compiler.is_compiling():
        norm = self.norm
        norm_w = norm.weight
        norm_act = norm.activation
        if (
            x_act.ndim == 3
            and x_act.shape[1] == 32
            and x_act.shape[2] == 128
            and x_act.dtype == torch.bfloat16
            and z_act.dtype == torch.bfloat16
            and z_act.shape == x_act.shape
            and x_act.is_contiguous()
            and norm.bias is None
            and norm.norm_before_gate
            and (norm_act == "silu" or norm_act == "swish" or norm_act == "sigmoid")
            and (norm_w.dtype == torch.bfloat16 or norm_w.dtype == torch.float32)
            and norm_w.numel() == 128
            and norm_w.is_contiguous()
            and (norm.group_size is None or norm.group_size == 128)
        ):
            zs0, zs1, zs2 = z_act.stride()
            if (
                zs2 == 1
                and zs1 == 128
                and (zs0 & 7) == 0
                and ((z_act.data_ptr() | x_act.data_ptr() | norm_w.data_ptr()) & 15)
                == 0
            ):
                rmsnorm_fn(
                    x_act,
                    z_act,
                    norm_w,
                    x_act,
                    float(norm.eps),
                    norm_act == "sigmoid",
                )
                return

    self._rms_norm_gated_cuda(x_act, z_act, x_act)


@patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "QwenGatedDeltaNetAttention._forward_core_decode_spec_fused_norm",
)
def _gdn_forward_core_decode_spec_fused_norm_metax(
    self: Any,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    output_gate: torch.Tensor,
    core_attn_out: torch.Tensor,
    attn_metadata: Any,
) -> None:
    state_indices = attn_metadata.spec_state_indices_tensor
    cu_seqlens = attn_metadata.spec_query_start_loc
    num_accepted_tokens = attn_metadata.num_accepted_tokens
    assert state_indices is not None
    assert cu_seqlens is not None
    assert num_accepted_tokens is not None

    num_requests = attn_metadata.num_spec_decodes
    num_actual_tokens = attn_metadata.num_actual_tokens
    conv_state = (
        self.kv_cache[0]
        if is_conv_state_dim_first()
        else self.kv_cache[0].transpose(-1, -2)
    )
    conv_weights = self.conv1d.weight.view(
        self.conv1d.weight.size(0), self.conv1d.weight.size(2)
    )
    if gdn_deferred_conv_enabled() and conv_state.shape[2] == 3:
        mixed_qkv = run_deferred_spec_conv1d(
            mixed_qkv[:num_actual_tokens],
            conv_state,
            conv_weights,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=state_indices[:num_requests, 0],
            query_start_loc=cu_seqlens[: num_requests + 1],
            batch_indices=getattr(attn_metadata, "spec_batch_indices", None),
        )
    else:
        max_qlen = _effective_spec_max_qlen(self, state_indices)
        mixed_qkv = causal_conv1d_update(
            mixed_qkv[:num_actual_tokens],
            conv_state,
            conv_weights,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=state_indices[:num_requests, 0],
            num_accepted_tokens=num_accepted_tokens[:num_requests],
            query_start_loc=cu_seqlens[: num_requests + 1],
            max_query_len=max_qlen,
            validate_data=False,
        )
    self._forward_core_decode_spec_post_conv_fused_norm(
        mixed_qkv=mixed_qkv,
        b=b[:num_actual_tokens],
        a=a[:num_actual_tokens],
        output_gate=output_gate[:num_actual_tokens],
        core_attn_out=core_attn_out[:num_actual_tokens],
        attn_metadata=attn_metadata,
    )
    if num_actual_tokens < core_attn_out.shape[0]:
        core_attn_out[num_actual_tokens:].zero_()


@patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "QwenGatedDeltaNetAttention._forward_core_decode_spec_post_conv_fused_norm",
)
def _gdn_forward_core_decode_spec_post_conv_fused_norm_metax(
    self: Any,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    output_gate: torch.Tensor,
    core_attn_out: torch.Tensor,
    attn_metadata: Any,
) -> None:
    state_indices = attn_metadata.spec_state_indices_tensor
    cu_seqlens = attn_metadata.spec_query_start_loc
    num_accepted_tokens = attn_metadata.num_accepted_tokens
    assert state_indices is not None
    assert cu_seqlens is not None
    assert num_accepted_tokens is not None

    num_requests = attn_metadata.num_spec_decodes
    impl = _qwen_gdn_mod.fused_mtp_decode_impl()
    if impl is fused_gdn_decode_post_conv_mtp_metax:
        _ep_tgt = getattr(self, "_w14_ep_i8_target", None)
        if _ep_tgt is not None and core_attn_out.shape[0] != _ep_tgt[0].shape[0]:
            _ep_tgt = None
        fused_gdn_decode_post_conv_mtp_metax(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            state_indices=state_indices[:num_requests],
            cu_seqlens=cu_seqlens[: num_requests + 1],
            num_accepted_tokens=num_accepted_tokens[:num_requests],
            state=self.kv_cache[1],
            output_gate=output_gate,
            norm_weight=self.norm.weight,
            out=core_attn_out,
            scale=self.head_k_dim**-0.5,
            norm_eps=self.layer_norm_epsilon,
            output_gate_activation=self.norm.activation,
            layer_id=_get_layer_id(self),
            batch_indices=getattr(attn_metadata, "spec_batch_indices", None),
            seq_lens=getattr(attn_metadata, "spec_seq_lens", None),
            max_query_len=_effective_spec_max_qlen(self, state_indices),
            apply_epilogue=True,
            epilogue_int8_out=_ep_tgt,
        )
    else:
        impl(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            state_indices=state_indices[:num_requests],
            cu_seqlens=cu_seqlens[: num_requests + 1],
            num_accepted_tokens=num_accepted_tokens[:num_requests],
            state=self.kv_cache[1],
            output_gate=output_gate,
            norm_weight=self.norm.weight,
            out=core_attn_out,
            scale=self.head_k_dim**-0.5,
            norm_eps=self.layer_norm_epsilon,
            output_gate_activation=self.norm.activation,
        )


@patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "QwenGatedDeltaNetAttention._forward_core_decode_non_spec",
)
def _gdn_forward_core_decode_non_spec_metax(
    self: Any,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor,
    attn_metadata: Any,
) -> None:
    _set_decode_sr_ctx(
        getattr(attn_metadata, "decode_seq_lens", None), _get_layer_id(self)
    )
    try:
        _ORIG_GDN_FORWARD_CORE_DECODE_NON_SPEC(
            self, mixed_qkv, b, a, core_attn_out, attn_metadata
        )
    finally:
        _pop_decode_sr_ctx()
    if gdn_deferred_conv_debug_enabled():
        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        debug_on_non_spec_conv1d(
            conv_state,
            self.conv1d.weight.view(
                self.conv1d.weight.size(0), self.conv1d.weight.size(2)
            ),
            attn_metadata.non_spec_state_indices_tensor[
                : attn_metadata.num_actual_tokens
            ],
            "packed_decode1",
        )
    num_actual = attn_metadata.num_actual_tokens
    if num_actual < core_attn_out.shape[0]:
        core_attn_out[num_actual:].zero_()


@patch(
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
    "QwenGatedDeltaNetAttention._forward_core",
)
def _gdn_forward_core_metax(
    self: Any,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor,
) -> None:
    from vllm.forward_context import get_forward_context

    forward_context = get_forward_context()
    attn_metadata_raw = forward_context.attn_metadata
    attn_metadata = (
        attn_metadata_raw.get(self.prefix)
        if isinstance(attn_metadata_raw, dict)
        else None
    )
    if attn_metadata is None:
        core_attn_out.zero_()
        self._warmup_prefill_kernels(mixed_qkv, 0)
        return

    assert isinstance(attn_metadata, _gdn_attn_mod.GDNAttentionMetadata)

    if (
        self.enable_packed_recurrent_decode
        and attn_metadata.spec_sequence_masks is None
        and attn_metadata.num_prefills == 0
        and attn_metadata.num_decodes > 0
        and attn_metadata.non_spec_state_indices_tensor is not None
    ):
        self._forward_core_decode_non_spec(
            mixed_qkv=mixed_qkv,
            b=b,
            a=a,
            core_attn_out=core_attn_out,
            attn_metadata=attn_metadata,
        )
        return

    num_actual_tokens = attn_metadata.num_actual_tokens
    has_initial_state = attn_metadata.has_initial_state
    spec_query_start_loc = attn_metadata.spec_query_start_loc
    non_spec_query_start_loc = attn_metadata.non_spec_query_start_loc
    spec_sequence_masks = attn_metadata.spec_sequence_masks
    spec_token_indx = attn_metadata.spec_token_indx
    non_spec_token_indx = attn_metadata.non_spec_token_indx
    spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor
    non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor
    num_accepted_tokens = attn_metadata.num_accepted_tokens

    self_kv_cache = self.kv_cache
    conv_state = (
        self_kv_cache[0]
        if is_conv_state_dim_first()
        else self_kv_cache[0].transpose(-1, -2)
    )
    ssm_state = self_kv_cache[1]
    conv_weights = self.conv1d.weight.view(
        self.conv1d.weight.size(0), self.conv1d.weight.size(2)
    )

    mixed_qkv = mixed_qkv[:num_actual_tokens]
    b = b[:num_actual_tokens]
    a = a[:num_actual_tokens]

    spec_is_prefix = bool(
        spec_sequence_masks is not None
        and getattr(attn_metadata, "_spec_is_prefix", False)
    )
    num_spec_toks = (
        int(getattr(attn_metadata, "_num_spec_tokens", 0)) if spec_is_prefix else 0
    )
    if spec_sequence_masks is not None:
        if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
            mixed_qkv_spec = mixed_qkv
            a_spec = a
            b_spec = b
            mixed_qkv_non_spec = None
        elif spec_is_prefix:
            mixed_qkv_spec = mixed_qkv[:num_spec_toks]
            a_spec = a[:num_spec_toks]
            b_spec = b[:num_spec_toks]
            mixed_qkv_non_spec = mixed_qkv[num_spec_toks:]
        else:
            mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
            a_spec = a.index_select(0, spec_token_indx)
            b_spec = b.index_select(0, spec_token_indx)
            mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
    else:
        mixed_qkv_spec = None
        mixed_qkv_non_spec = mixed_qkv

    # 1.1 Spec-decode conv1d_update (uses _effective_spec_max_qlen for spec_blks=0 safety)
    if spec_sequence_masks is not None:
        assert spec_state_indices_tensor is not None
        if gdn_deferred_conv_enabled() and conv_state.shape[2] == 3:
            mixed_qkv_spec = run_deferred_spec_conv1d(
                mixed_qkv_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=spec_state_indices_tensor[
                    : attn_metadata.num_spec_decodes, 0
                ],
                query_start_loc=spec_query_start_loc[
                    : attn_metadata.num_spec_decodes + 1
                ],
                batch_indices=getattr(attn_metadata, "spec_batch_indices", None),
            )
        else:
            mixed_qkv_spec = causal_conv1d_update(
                mixed_qkv_spec,
                conv_state,
                conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=spec_state_indices_tensor[:, 0][
                    : attn_metadata.num_spec_decodes
                ],
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=spec_query_start_loc,
                max_query_len=_effective_spec_max_qlen(self, spec_state_indices_tensor),
                validate_data=False,
            )

    split_non_spec = (
        spec_sequence_masks is None
        and attn_metadata.num_prefills > 0
        and attn_metadata.num_decodes > 0
    )

    # 1.2 Non-spec conv1d (or fused 0-bit-diff conv1d + post_conv_prep F2!)
    _fused_f2_result = None
    _f2_plan_full = getattr(attn_metadata, "_gdn_f2_plan", None)
    if (
        attn_metadata.num_prefills > 0
        and not split_non_spec
        and _f2_plan_full is not None
        and mixed_qkv_non_spec is not None
        and mixed_qkv_non_spec.shape[0]
        >= int(os.environ.get("VLLM_METAX_GDN_F2_MIN_LEN", "1"))
        and mixed_qkv_non_spec.shape[0] == _f2_plan_full[4]
        and non_spec_query_start_loc is not None
        and non_spec_query_start_loc.numel() == _f2_plan_full[5] + 1
        and mixed_qkv_non_spec.shape[1] == 8192
        and mixed_qkv_non_spec.stride(1) == 1
        and mixed_qkv_non_spec.dtype == conv_state.dtype
        and self.conv1d.bias is None
        and conv_weights.shape == (8192, 4)
        and self.activation in ("silu", "swish")
        and (self.num_k_heads // self.tp_size) == 16
        and (self.num_v_heads // self.tp_size) == 32
        and self.head_k_dim == 128
        and self.head_v_dim == 128
        and self.A_log.is_contiguous()
        and self.dt_bias.is_contiguous()
        and has_initial_state is not None
        and non_spec_state_indices_tensor is not None
        and non_spec_query_start_loc is not None
    ):
        fused_conv1d_post_conv_f2 = _get_gdn_f2_fn()

        if spec_sequence_masks is not None:
            if spec_is_prefix:
                _a_f2 = a[num_spec_toks:]
                _b_f2 = b[num_spec_toks:]
            else:
                _a_f2 = a.index_select(0, non_spec_token_indx)
                _b_f2 = b.index_select(0, non_spec_token_indx)
        else:
            _a_f2 = a
            _b_f2 = b
        if _a_f2.stride(1) == 1 and _b_f2.stride(1) == 1:
            _fused_f2_result = fused_conv1d_post_conv_f2(
                mixed_qkv=mixed_qkv_non_spec,
                weight=conv_weights,
                conv_states=conv_state,
                cache_indices=non_spec_state_indices_tensor,
                has_initial_state=has_initial_state,
                query_start_loc=non_spec_query_start_loc,
                a=_a_f2,
                b=_b_f2,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                f2_plan=_f2_plan_full[:4],
                apply_l2norm=True,
            )

    if attn_metadata.num_prefills > 0:
        if _fused_f2_result is None:
            assert mixed_qkv_non_spec is not None
            mixed_qkv_non_spec_T = mixed_qkv_non_spec.transpose(0, 1)
            mixed_qkv_non_spec = causal_conv1d_fn(
                mixed_qkv_non_spec_T,
                conv_weights,
                self.conv1d.bias,
                activation=self.activation,
                conv_states=conv_state,
                has_initial_state=has_initial_state,
                cache_indices=non_spec_state_indices_tensor,
                query_start_loc=non_spec_query_start_loc,
                metadata=attn_metadata,
            ).transpose(0, 1)
        if gdn_deferred_conv_debug_enabled():
            debug_on_non_spec_conv1d(
                conv_state, conv_weights, non_spec_state_indices_tensor, "prefill"
            )
    elif attn_metadata.num_decodes > 0:
        assert mixed_qkv_non_spec is not None
        mixed_qkv_non_spec = causal_conv1d_update(
            mixed_qkv_non_spec,
            conv_state,
            conv_weights,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=non_spec_state_indices_tensor[:num_actual_tokens],
            validate_data=True,
        )
        if gdn_deferred_conv_debug_enabled():
            debug_on_non_spec_conv1d(
                conv_state,
                conv_weights,
                non_spec_state_indices_tensor[:num_actual_tokens],
                "decode1",
            )
    else:
        mixed_qkv_non_spec = None

    num_decode_tokens = attn_metadata.num_decode_tokens
    layer_id = _get_layer_id(self)

    # 2.1 Spec-decode recurrent attention: route through WY-GDN verify so mixed
    # prefill+spec batches ALSO use deferred commit & remain 100% safe under spec_blks=0!
    spec_wrote_inplace = False
    if spec_sequence_masks is not None:
        assert spec_state_indices_tensor is not None
        assert spec_query_start_loc is not None
        assert num_accepted_tokens is not None
        assert mixed_qkv_spec is not None
        num_spec_reqs = attn_metadata.num_spec_decodes
        if wy_gdn_enabled():
            _spec_inplace_ok = (
                (attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0)
                or spec_is_prefix
            ) and core_attn_out[: mixed_qkv_spec.shape[0]].is_contiguous()
            _spec_out_buf = (
                core_attn_out[: mixed_qkv_spec.shape[0]]
                if _spec_inplace_ok
                else torch.empty(
                    (
                        mixed_qkv_spec.shape[0],
                        self.num_v_heads // self.tp_size,
                        self.head_v_dim,
                    ),
                    dtype=core_attn_out.dtype,
                    device=core_attn_out.device,
                )
            )
            core_attn_out_spec = fused_gdn_decode_post_conv_mtp_metax(
                mixed_qkv=mixed_qkv_spec,
                a=a_spec,
                b=b_spec,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                state_indices=spec_state_indices_tensor[:num_spec_reqs],
                cu_seqlens=spec_query_start_loc[: num_spec_reqs + 1],
                num_accepted_tokens=num_accepted_tokens[:num_spec_reqs],
                state=ssm_state,
                out=_spec_out_buf,
                scale=self.head_k_dim**-0.5,
                layer_id=layer_id,
                batch_indices=getattr(attn_metadata, "spec_batch_indices", None),
                seq_lens=getattr(attn_metadata, "spec_seq_lens", None),
                max_query_len=_effective_spec_max_qlen(self, spec_state_indices_tensor),
                apply_epilogue=False,
            ).unsqueeze(0)
            spec_wrote_inplace = _spec_inplace_ok and (
                core_attn_out_spec.data_ptr() == _spec_out_buf.data_ptr()
            )
        else:
            query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(mixed_qkv_spec)
            _set_decode_sr_ctx(getattr(attn_metadata, "spec_seq_lens", None), layer_id)
            try:
                core_attn_out_spec, _ = (
                    _fla_fused_sigmoid_mod.fused_sigmoid_gating_delta_rule_update(
                        A_log=self.A_log,
                        a=a_spec,
                        b=b_spec,
                        dt_bias=self.dt_bias,
                        q=query_spec,
                        k=key_spec,
                        v=value_spec,
                        initial_state=ssm_state,
                        inplace_final_state=True,
                        cu_seqlens=spec_query_start_loc[: num_spec_reqs + 1],
                        ssm_state_indices=spec_state_indices_tensor,
                        num_accepted_tokens=num_accepted_tokens,
                        use_qk_l2norm_in_kernel=True,
                    )
                )
            finally:
                _pop_decode_sr_ctx()
    else:
        core_attn_out_spec = None

    # 2.2 Non-spec decode peeled off from mixed non-spec batch
    if split_non_spec:
        assert mixed_qkv_non_spec is not None
        query_decode, key_decode, value_decode = self.rearrange_mixed_qkv(
            mixed_qkv_non_spec[:num_decode_tokens]
        )
        _set_decode_sr_ctx(getattr(attn_metadata, "decode_seq_lens", None), layer_id)
        try:
            core_attn_out_decode, _ = (
                _fla_fused_sigmoid_mod.fused_sigmoid_gating_delta_rule_update(
                    A_log=self.A_log,
                    a=a[:num_decode_tokens],
                    b=b[:num_decode_tokens],
                    dt_bias=self.dt_bias,
                    q=query_decode,
                    k=key_decode,
                    v=value_decode,
                    initial_state=ssm_state,
                    inplace_final_state=True,
                    cu_seqlens=non_spec_query_start_loc[
                        : attn_metadata.num_decodes + 1
                    ],
                    ssm_state_indices=non_spec_state_indices_tensor,
                    use_qk_l2norm_in_kernel=True,
                )
            )
        finally:
            _pop_decode_sr_ctx()
    else:
        core_attn_out_decode = None

    # 2.3 Prefill chunk (fused direct-gather + direct-scatter + deterministic SR) or non-spec decode
    prefill_wrote_inplace = False
    if attn_metadata.num_prefills > 0:
        if _fused_f2_result is not None:
            (
                query_non_spec,
                key_non_spec,
                value_non_spec,
                g_non_spec,
                beta_non_spec,
            ) = _fused_f2_result
        else:
            assert mixed_qkv_non_spec is not None
            if spec_sequence_masks is not None:
                if spec_is_prefix:
                    a_non_spec = a[num_spec_toks:]
                    b_non_spec = b[num_spec_toks:]
                else:
                    a_non_spec = a.index_select(0, non_spec_token_indx)
                    b_non_spec = b.index_select(0, non_spec_token_indx)
            else:
                a_non_spec = a
                b_non_spec = b

            if split_non_spec:
                conv_output_prefill = mixed_qkv_non_spec[num_decode_tokens:]
                a_prefill = a_non_spec[num_decode_tokens:]
                b_prefill = b_non_spec[num_decode_tokens:]
            else:
                conv_output_prefill = mixed_qkv_non_spec
                a_prefill = a_non_spec
                b_prefill = b_non_spec

            (
                query_non_spec,
                key_non_spec,
                value_non_spec,
                g_non_spec,
                beta_non_spec,
            ) = fused_post_conv_prep(
                conv_output=conv_output_prefill,
                a=a_prefill,
                b=b_prefill,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                num_k_heads=self.num_k_heads // self.tp_size,
                head_k_dim=self.head_k_dim,
                head_v_dim=self.head_v_dim,
                apply_l2norm=True,
                output_g_exp=False,
            )
        query_non_spec = query_non_spec.unsqueeze(0)
        key_non_spec = key_non_spec.unsqueeze(0)
        value_non_spec = value_non_spec.unsqueeze(0)
        g_non_spec = g_non_spec.unsqueeze(0)
        beta_non_spec = beta_non_spec.unsqueeze(0)

        prefill_state_indices = attn_metadata.prefill_state_indices
        prefill_has_initial_state = attn_metadata.prefill_has_initial_state
        assert prefill_state_indices is not None
        assert prefill_has_initial_state is not None

        use_direct_scatter = (
            attn_metadata.flashinfer_checkpoint_plan is None
            and os.getenv("MACA_VLLM_USE_EXTERNAL_FLA", "0") != "1"
            and self.gdn_prefill_backend == "triton"
        )
        _prefill_out_buf = None
        if not split_non_spec:
            if spec_sequence_masks is None:
                _cand = core_attn_out[:num_actual_tokens]
            elif spec_is_prefix:
                _cand = core_attn_out[num_spec_toks:num_actual_tokens]
            else:
                _cand = None
            if (
                _cand is not None
                and _cand.is_contiguous()
                and _cand.dtype == query_non_spec.dtype
                and _cand.numel() == value_non_spec.numel()
            ):
                _prefill_out_buf = _cand.view(-1)

        _used_chunk16_c550 = False
        _pf_qsl = attn_metadata.prefill_query_start_loc
        if use_direct_scatter:
            _sc16_mode = os.environ.get("VLLM_METAX_GDN_SINGLE_CHUNK16_C550", "1")
            _is_mixed_batch = (
                spec_sequence_masks is not None or attn_metadata.num_decodes > 0
            )
            _pf_toks = query_non_spec.shape[1]
            if (
                _sc16_mode != "0"
                and (_sc16_mode == "2" or _is_mixed_batch)
                and 1 <= _pf_toks <= 16
                and not torch.compiler.is_compiling()
            ):
                _sc16_fn = _get_gdn_prefill_c550_fns()[1]
                if (
                    _sc16_fn is not None
                    and query_non_spec.dtype == torch.bfloat16
                    and key_non_spec.dtype == torch.bfloat16
                    and value_non_spec.dtype == torch.bfloat16
                    and g_non_spec.dtype == torch.float32
                    and beta_non_spec.dtype == torch.float32
                    and ssm_state.dtype == torch.float16
                    and query_non_spec.shape[2] == 16
                    and query_non_spec.shape[3] == 128
                    and value_non_spec.shape[2] == 32
                    and value_non_spec.shape[3] == 128
                    and ssm_state.ndim == 4
                    and ssm_state.shape[1] == 32
                    and ssm_state.shape[2] == 128
                    and ssm_state.shape[3] == 128
                    and _pf_qsl is not None
                    and _pf_qsl.dtype == torch.int32
                    and prefill_state_indices.ndim == 1
                    and prefill_state_indices.dtype == torch.int32
                    and prefill_has_initial_state.ndim == 1
                    and prefill_has_initial_state.dtype == torch.bool
                    and query_non_spec.is_contiguous()
                    and key_non_spec.is_contiguous()
                    and value_non_spec.is_contiguous()
                    and g_non_spec.is_contiguous()
                    and beta_non_spec.is_contiguous()
                    and _pf_qsl.is_contiguous()
                ):
                    ss0, ss1, ss2, ss3 = ssm_state.stride()
                    if (
                        ss3 == 1
                        and ss2 == 128
                        and ss1 == 16384
                        and ((ss0 & 7) | (ssm_state.data_ptr() & 15)) == 0
                    ):
                        _out_16 = (
                            _prefill_out_buf.view_as(value_non_spec)
                            if _prefill_out_buf is not None
                            else torch.empty_like(value_non_spec)
                        )
                        _use_sr = os.environ.get("VLLM_METAX_GDN_FP16_SR", "1") != "0"
                        _pf_seq_lens = getattr(attn_metadata, "prefill_seq_lens", None)
                        if (
                            _pf_seq_lens is not None
                            and _pf_seq_lens.dtype != torch.int32
                        ):
                            _pf_seq_lens = _pf_seq_lens.to(torch.int32)
                        _sc16_fn(
                            query_non_spec,
                            key_non_spec,
                            value_non_spec,
                            g_non_spec,
                            beta_non_spec,
                            ssm_state,
                            prefill_state_indices,
                            prefill_has_initial_state,
                            _pf_qsl,
                            _pf_seq_lens,
                            _out_16,
                            float(self.head_k_dim**-0.5),
                            int(layer_id),
                            _use_sr,
                        )
                        core_attn_out_non_spec = _out_16
                        last_recurrent_state = None
                        _used_chunk16_c550 = True

        if use_direct_scatter and not _used_chunk16_c550:
            # Zero extra gather/scatter buffers: chunk_delta_h reads & writes
            # ssm_state[prefill_state_indices] directly with deterministic SR!
            set_prefill_direct_state_ctx(
                ssm_state=ssm_state,
                state_indices=prefill_state_indices,
                has_initial_state=prefill_has_initial_state,
                seq_lens=getattr(attn_metadata, "prefill_seq_lens", None),
                layer_id=layer_id,
            )
            try:
                _q_dev = query_non_spec.device
                if (
                    os.environ.get("VLLM_METAX_GDN_DIRECT_FLA_FWD", "1") != "0"
                    and attn_metadata.aiter_prefill_metadata is None
                    and not torch.is_grad_enabled()
                    and not torch.compiler.is_compiling()
                    and query_non_spec.shape[0] == 1
                    and query_non_spec.dtype
                    == key_non_spec.dtype
                    == value_non_spec.dtype
                    and query_non_spec.dtype != torch.float32
                    and _q_dev.type == "cuda"
                    and (
                        _gdn_is_single_gpu()
                        or (
                            _q_dev.index is not None
                            and _q_dev.index == torch.cuda.current_device()
                        )
                    )
                    and query_non_spec.is_contiguous()
                    and key_non_spec.is_contiguous()
                    and value_non_spec.is_contiguous()
                    and g_non_spec.is_contiguous()
                    and beta_non_spec.is_contiguous()
                ):
                    _, _o_fwd, _, last_recurrent_state, _, _, _ = (
                        _fla_chunk_mod.chunk_gated_delta_rule_fwd(
                            q=query_non_spec,
                            k=key_non_spec,
                            v=value_non_spec,
                            g=g_non_spec,
                            beta=beta_non_spec,
                            scale=float(key_non_spec.shape[-1] ** -0.5),
                            initial_state=None,
                            output_final_state=True,
                            cu_seqlens=_pf_qsl,
                            chunk_indices=attn_metadata.chunk_indices,
                            chunk_offsets=attn_metadata.chunk_offsets,
                            core_attn_out=_prefill_out_buf,
                        )
                    )
                    core_attn_out_non_spec = (
                        _o_fwd
                        if _o_fwd.dtype == query_non_spec.dtype
                        else _o_fwd.to(query_non_spec.dtype)
                    )
                else:
                    core_attn_out_non_spec, last_recurrent_state = (
                        self.chunk_gated_delta_rule(
                            q=query_non_spec,
                            k=key_non_spec,
                            v=value_non_spec,
                            g=g_non_spec,
                            beta=beta_non_spec,
                            initial_state=None,
                            output_final_state=True,
                            cu_seqlens=_pf_qsl,
                            chunk_indices=attn_metadata.chunk_indices,
                            chunk_offsets=attn_metadata.chunk_offsets,
                            use_qk_l2norm_in_kernel=False,
                            core_attn_out=_prefill_out_buf,
                            aiter_prefill_metadata=attn_metadata.aiter_prefill_metadata,
                        )
                    )
            finally:
                set_prefill_direct_state_ctx(None, None, None, None, 0)
            if last_recurrent_state is not None:
                ssm_state[prefill_state_indices] = last_recurrent_state.to(
                    ssm_state.dtype
                )
        elif not _used_chunk16_c550:
            initial_state = ssm_state[prefill_state_indices]
            initial_state[~prefill_has_initial_state, ...] = 0
            if initial_state.dtype == torch.float16:
                initial_state = initial_state.to(torch.float32)
            core_attn_out_non_spec, last_recurrent_state = self.chunk_gated_delta_rule(
                q=query_non_spec,
                k=key_non_spec,
                v=value_non_spec,
                g=g_non_spec,
                beta=beta_non_spec,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=attn_metadata.prefill_query_start_loc,
                chunk_indices=attn_metadata.chunk_indices,
                chunk_offsets=attn_metadata.chunk_offsets,
                use_qk_l2norm_in_kernel=False,
                core_attn_out=_prefill_out_buf,
                aiter_prefill_metadata=attn_metadata.aiter_prefill_metadata,
            )
            ssm_state[prefill_state_indices] = last_recurrent_state.to(ssm_state.dtype)

        if (
            _prefill_out_buf is not None
            and core_attn_out_non_spec.data_ptr() == _prefill_out_buf.data_ptr()
        ):
            prefill_wrote_inplace = True

        if split_non_spec:
            core_attn_out_non_spec = torch.cat(
                [core_attn_out_decode, core_attn_out_non_spec], dim=1
            )
    elif attn_metadata.num_decodes > 0:
        query_non_spec, key_non_spec, value_non_spec = self.rearrange_mixed_qkv(
            mixed_qkv_non_spec
        )
        _set_decode_sr_ctx(getattr(attn_metadata, "decode_seq_lens", None), layer_id)
        try:
            core_attn_out_non_spec, _ = (
                _fla_fused_sigmoid_mod.fused_sigmoid_gating_delta_rule_update(
                    A_log=self.A_log,
                    a=a,
                    b=b,
                    dt_bias=self.dt_bias,
                    q=query_non_spec,
                    k=key_non_spec,
                    v=value_non_spec,
                    initial_state=ssm_state,
                    inplace_final_state=True,
                    cu_seqlens=non_spec_query_start_loc[
                        : attn_metadata.num_decodes + 1
                    ],
                    ssm_state_indices=non_spec_state_indices_tensor,
                    use_qk_l2norm_in_kernel=True,
                )
            )
        finally:
            _pop_decode_sr_ctx()
    else:
        core_attn_out_non_spec = None

    # 3. Merge outputs & cleanly zero padded tail rows (Patch 14 torch.empty safety)
    if spec_sequence_masks is not None and core_attn_out_non_spec is not None:
        if not spec_wrote_inplace:
            if spec_is_prefix:
                core_attn_out[:num_spec_toks] = core_attn_out_spec.squeeze(0)
            else:
                core_attn_out.index_copy_(
                    0, spec_token_indx, core_attn_out_spec.squeeze(0)
                )
        if not prefill_wrote_inplace:
            if spec_is_prefix:
                core_attn_out[num_spec_toks:num_actual_tokens] = (
                    core_attn_out_non_spec.squeeze(0)
                )
            else:
                core_attn_out.index_copy_(
                    0, non_spec_token_indx, core_attn_out_non_spec.squeeze(0)
                )
    elif spec_sequence_masks is not None:
        if not spec_wrote_inplace:
            core_attn_out[:num_actual_tokens] = core_attn_out_spec.squeeze(0)
    elif core_attn_out_non_spec is not None:
        if not prefill_wrote_inplace:
            core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)

    if num_actual_tokens < core_attn_out.shape[0]:
        core_attn_out[num_actual_tokens:].zero_()


# -----------------------------------------------------------------------------
# 7. MambaHybridModelState + worker/mamba_utils:
#    - Pre-register all 30 GDN layers + block tables in initialize_kv_cache
#    - Run 1-launch 30L WY deferred SR commit in postprocess_state BEFORE align copy
#    - Handle TEMPORAL_ZERO_BIAS & wy_committed_req_mask in align kernels
# -----------------------------------------------------------------------------

_ORIG_MAMBA_HYBRID_INIT = _mamba_hybrid_mod.MambaHybridModelState.__init__
_ORIG_MAMBA_HYBRID_INIT_KV = _mamba_hybrid_mod.MambaHybridModelState.initialize_kv_cache
_ORIG_MAMBA_HYBRID_POSTPROCESS = (
    _mamba_hybrid_mod.MambaHybridModelState.postprocess_state
)


@patch(
    "vllm.v1.worker.gpu.model_states.mamba_hybrid",
    "MambaHybridModelState.__init__",
)
def _mamba_hybrid_init_metax(self: Any, *args: Any, **kwargs: Any) -> None:
    _ORIG_MAMBA_HYBRID_INIT(self, *args, **kwargs)
    mark_deferred_gdn_hook_ready()


@patch(
    "vllm.v1.worker.gpu.model_states.mamba_hybrid",
    "MambaHybridModelState.initialize_kv_cache",
)
def _mamba_hybrid_init_kv_metax(
    self: Any, kv_cache_config: Any, block_tables: Any
) -> None:
    _ORIG_MAMBA_HYBRID_INIT_KV(self, kv_cache_config, block_tables)
    attach_mamba_ctx_to_deferred_gdn(
        getattr(self, "_mamba_ctx", None),
        static_forward_context=self.vllm_config.compilation_config.static_forward_context,
        max_num_reqs=self.max_num_reqs,
        kv_cache_config=kv_cache_config,
        block_tables=block_tables,
    )
    attach_mamba_ctx_to_deferred_conv(
        getattr(self, "_mamba_ctx", None),
        static_forward_context=self.vllm_config.compilation_config.static_forward_context,
        max_num_reqs=self.max_num_reqs,
        num_spec_tokens=self.vllm_config.num_speculative_tokens,
        kv_cache_config=kv_cache_config,
        block_tables=block_tables,
    )


@patch(
    "vllm.v1.worker.gpu.model_states.mamba_hybrid",
    "MambaHybridModelState.postprocess_state",
)
def _mamba_hybrid_postprocess_metax(
    self: Any,
    idx_mapping: torch.Tensor,
    num_sampled: torch.Tensor | int,
    num_computed_tokens: torch.Tensor | None = None,
) -> None:
    num_reqs = idx_mapping.shape[0]
    if num_reqs:
        if not isinstance(num_sampled, int):
            _mamba_hybrid_mod._scatter_num_accepted_kernel[(num_reqs,)](
                idx_mapping,
                num_sampled,
                self.num_accepted_tokens_gpu,
            )
        else:
            _mamba_hybrid_mod._fill_num_accepted_kernel[(num_reqs,)](
                idx_mapping,
                self.num_accepted_tokens_gpu,
                max(num_sampled, 1),
            )

    prefix_caching = getattr(self, "prefix_caching", getattr(self, "_align_mode", False))
    if self.recoverssm is not None:
        self.recoverssm.commit_step(
            num_sampled,
            idx_mapping,
            state_indices=(self._mamba_state_idx_gpu if prefix_caching else None),
            num_accepted_tokens=self.num_accepted_tokens_gpu,
        )

    if not num_reqs:
        return

    # Commit deferred WY-GDN accepted states (+ exact k_align boundary checkpoints)
    # BEFORE align boundary copy!
    commit_deferred_gdn_states(
        num_reqs,
        self.num_accepted_tokens_gpu,
        idx_mapping,
        num_computed_tokens_gpu=num_computed_tokens,
    )
    commit_deferred_gdn_conv_states(
        num_reqs,
        self.num_accepted_tokens_gpu,
        idx_mapping,
        num_computed_tokens_gpu=num_computed_tokens,
    )

    if (
        prefix_caching
        and num_computed_tokens is not None
        and self._mamba_ctx is not None
    ):
        self._mamba_ctx.run_fused_postprocess_align(
            num_reqs,
            self.num_accepted_tokens_gpu,
            self._mamba_state_idx_gpu,
            num_computed_tokens,
            idx_mapping,
        )
    clear_wy_committed_req_mask()
    clear_conv_committed_req_mask()


# Patch precopy & postprocess align kernels for WY_SPEC_BLKS0 (num_speculative_blocks=0)
@triton.jit
def _copy_mamba_state_block_metax(
    state_idx,
    req_idx,
    src_col,
    dst_col,
    token_bias,
    block_table_ptrs_ptr,
    block_table_stride_req: tl.int64,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    tile_idx,
    COPY_BLOCK_SIZE: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr,
    TEMPORAL_ZERO_BIAS: tl.constexpr,
):
    group_idx = tl.load(state_group_indices_ptr + state_idx)
    block_table_addr = tl.load(block_table_ptrs_ptr + group_idx)
    block_table_ptr = block_table_addr.to(tl.pointer_type(tl.int32))
    block_table_base = block_table_ptr + req_idx.to(tl.int64) * block_table_stride_req

    dest_block_id = tl.load(block_table_base + dst_col).to(tl.int64)
    state_base_addr = tl.load(state_base_addrs_ptr + state_idx)
    state_block_stride = tl.load(state_block_strides_ptr + state_idx)
    state_elem_size = tl.load(state_elem_sizes_ptr + state_idx)
    state_inner_size = tl.load(state_inner_sizes_ptr + state_idx)
    conv_width = tl.load(state_conv_widths_ptr + state_idx)

    is_conv_state = conv_width > 0
    dst_addr = state_base_addr + dest_block_id * state_block_stride

    if is_conv_state:
        if tile_idx > 0:
            return
        src_block_id = tl.load(block_table_base + src_col).to(tl.int64)
        src_block_addr = state_base_addr + src_block_id * state_block_stride
        if CONV_STATE_DIM_FIRST:
            row_count = tl.load(state_dim_row_count_ptr + state_idx)
            row_stride = tl.load(state_dim_row_stride_ptr + state_idx)
            row_copy_bytes = (conv_width - token_bias).to(tl.int64) * state_elem_size
            src_row_off = token_bias.to(tl.int64) * state_elem_size
            for r in range(0, row_count):
                r_off = r.to(tl.int64) * row_stride  # type: ignore[attr-defined]
                _worker_mamba_utils_mod._memcpy_u64_tiled(
                    src_block_addr + r_off + src_row_off,
                    dst_addr + r_off,
                    row_copy_bytes,
                    tile_idx,
                    COPY_BLOCK_SIZE=COPY_BLOCK_SIZE,
                    NUM_TILES=1,
                )
            return

        token_bytes = state_inner_size * state_elem_size
        num_dst_tokens = conv_width - token_bias
        if src_block_id != dest_block_id or token_bias == 0:
            src_addr = src_block_addr + token_bias.to(tl.int64) * token_bytes
            copy_size = num_dst_tokens.to(tl.int64) * token_bytes
            _worker_mamba_utils_mod._memcpy_u64_tiled(
                src_addr,
                dst_addr,
                copy_size,
                tile_idx,
                COPY_BLOCK_SIZE=COPY_BLOCK_SIZE,
                NUM_TILES=1,
            )
            return
        for token_idx in range(0, num_dst_tokens):
            src_token = src_block_addr + (token_idx + token_bias) * token_bytes
            dst_token = dst_addr + token_idx * token_bytes
            _worker_mamba_utils_mod._memcpy_u64_tiled(
                src_token,
                dst_token,
                token_bytes,
                tile_idx,
                COPY_BLOCK_SIZE=COPY_BLOCK_SIZE,
                NUM_TILES=1,
            )
        return

    # Temporal state: under WY_SPEC_BLKS0, accepted ssm_state always lives at bt[src_col]
    # (never bt[src_col + token_bias]).
    actual_src_col = src_col if TEMPORAL_ZERO_BIAS else (src_col + token_bias)
    actual_src_block_id = tl.load(block_table_base + actual_src_col).to(tl.int64)
    src_addr = state_base_addr + actual_src_block_id * state_block_stride
    copy_size = state_inner_size * state_elem_size
    _worker_mamba_utils_mod._memcpy_u64_tiled(
        src_addr,
        dst_addr,
        copy_size,
        tile_idx,
        COPY_BLOCK_SIZE=COPY_BLOCK_SIZE,
        NUM_TILES=TEMPORAL_TILES,
    )


@triton.jit(do_not_specialize=["num_reqs"])
def _precopy_mamba_align_metax_kernel(
    mamba_state_idx_ptr,
    src_col_ptr,
    token_bias_ptr,
    block_table_ptrs_ptr,
    block_table_stride_req: tl.int64,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    idx_mapping_ptr,
    gdn_conv_mask_ptr,
    num_reqs,
    COPY_BLOCK_SIZE: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
    HAS_IDX_MAPPING: tl.constexpr = True,
    TEMPORAL_TILES: tl.constexpr = 1,
    TEMPORAL_ZERO_BIAS: tl.constexpr = True,
    HAS_GDN_CONV_MASK: tl.constexpr = False,
):
    batch_idx = tl.program_id(0)
    state_idx = tl.program_id(1)
    tile_idx = tl.program_id(2)
    if batch_idx >= num_reqs:
        return
    if HAS_IDX_MAPPING:
        req_idx = tl.load(idx_mapping_ptr + batch_idx)
        if req_idx < 0:
            return
    else:
        req_idx = batch_idx

    src_col = tl.load(src_col_ptr + req_idx)
    dst_col = tl.load(mamba_state_idx_ptr + req_idx)
    if src_col < 0 or src_col == dst_col:
        return

    token_bias = tl.load(token_bias_ptr + req_idx)
    if HAS_GDN_CONV_MASK:
        token_bias = tl.where(
            tl.load(gdn_conv_mask_ptr + state_idx) != 0, 0, token_bias
        )
    _copy_mamba_state_block_metax(
        state_idx,
        req_idx,
        src_col,
        dst_col,
        token_bias,
        block_table_ptrs_ptr,
        block_table_stride_req,
        state_base_addrs_ptr,
        state_block_strides_ptr,
        state_elem_sizes_ptr,
        state_inner_sizes_ptr,
        state_conv_widths_ptr,
        state_group_indices_ptr,
        state_dim_row_count_ptr,
        state_dim_row_stride_ptr,
        tile_idx,
        COPY_BLOCK_SIZE=COPY_BLOCK_SIZE,
        CONV_STATE_DIM_FIRST=CONV_STATE_DIM_FIRST,
        TEMPORAL_TILES=TEMPORAL_TILES,
        TEMPORAL_ZERO_BIAS=TEMPORAL_ZERO_BIAS,
    )


@triton.jit(do_not_specialize=["num_reqs"])
def _postprocess_mamba_align_metax_kernel(
    num_accepted_tokens_ptr,
    mamba_state_idx_ptr,
    num_computed_tokens_ptr,
    block_table_ptrs_ptr,
    block_table_stride_req: tl.int64,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    num_accepted_tokens_out_ptr,
    idx_mapping_ptr,
    wy_committed_req_mask_ptr,
    gdn_conv_mask_ptr,
    num_reqs,
    block_size: tl.constexpr,
    COPY_BLOCK_SIZE: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr,
    TEMPORAL_ZERO_BIAS: tl.constexpr,
    HAS_WY_MASK: tl.constexpr,
    HAS_GDN_CONV_MASK: tl.constexpr = False,
):
    batch_idx = tl.program_id(0)
    state_idx = tl.program_id(1)
    tile_idx = tl.program_id(2)
    if batch_idx >= num_reqs:
        return
    req_idx = tl.load(idx_mapping_ptr + batch_idx)
    if req_idx < 0:
        return

    num_accepted = tl.load(num_accepted_tokens_ptr + req_idx)
    src_block_idx = tl.load(mamba_state_idx_ptr + req_idx)
    new_num_computed = tl.load(num_computed_tokens_ptr + req_idx)
    num_tokens_running_state = new_num_computed - num_accepted + 1
    aligned_new_computed = (new_num_computed // block_size) * block_size
    if aligned_new_computed < num_tokens_running_state:
        return

    accept_token_bias = aligned_new_computed - num_tokens_running_state
    dest_block_idx = aligned_new_computed // block_size - 1

    if src_block_idx == dest_block_idx and state_idx == 0 and tile_idx == 0:
        tl.store(num_accepted_tokens_out_ptr + req_idx, 1)

    if src_block_idx == dest_block_idx and accept_token_bias == 0:
        return

    # If WY-GDN already committed the exact k_align temporal ssm_state directly to
    # bt[dest_block_idx] under WY_SPEC_BLKS0, skip temporal copy for this request!
    if HAS_WY_MASK:
        conv_width = tl.load(state_conv_widths_ptr + state_idx)
        skip_wy = conv_width == 0
        if HAS_GDN_CONV_MASK:
            skip_wy = skip_wy | (tl.load(gdn_conv_mask_ptr + state_idx) != 0)
        if skip_wy:  # noqa: SIM102
            if tl.load(wy_committed_req_mask_ptr + req_idx) != 0:
                return

    _copy_mamba_state_block_metax(
        state_idx,
        req_idx,
        src_block_idx,
        dest_block_idx,
        accept_token_bias,
        block_table_ptrs_ptr,
        block_table_stride_req,
        state_base_addrs_ptr,
        state_block_strides_ptr,
        state_elem_sizes_ptr,
        state_inner_sizes_ptr,
        state_conv_widths_ptr,
        state_group_indices_ptr,
        state_dim_row_count_ptr,
        state_dim_row_stride_ptr,
        tile_idx,
        COPY_BLOCK_SIZE=COPY_BLOCK_SIZE,
        CONV_STATE_DIM_FIRST=CONV_STATE_DIM_FIRST,
        TEMPORAL_TILES=TEMPORAL_TILES,
        TEMPORAL_ZERO_BIAS=TEMPORAL_ZERO_BIAS,
    )


def _use_single_slot_align(ctx: Any) -> bool:
    # The worker allocates [groups, requests, 1 + num_speculative_blocks].
    # Only specialize its copy kernels when the single-slot request was granted.
    indices = ctx.aligned_state_indices
    return wy_spec_blks0_enabled() and indices is not None and indices.shape[-1] == 1


_ORIG_RUN_FUSED_PRECOPY = (
    _worker_mamba_utils_mod.MambaSpecDecodeGPUContext.run_fused_precopy
)
_ORIG_RUN_FUSED_POSTPROCESS_ALIGN = (
    _worker_mamba_utils_mod.MambaSpecDecodeGPUContext.run_fused_postprocess_align
)


@patch(
    "vllm.v1.worker.mamba_utils",
    "MambaSpecDecodeGPUContext.run_fused_precopy",
)
def _run_fused_precopy_metax(
    self: Any,
    num_reqs: int,
    state_idx_gpu: torch.Tensor,
    src_col_gpu: torch.Tensor,
    token_bias_gpu: torch.Tensor,
    idx_mapping: torch.Tensor | None,
) -> None:
    if not _use_single_slot_align(self):
        return _ORIG_RUN_FUSED_PRECOPY(
            self, num_reqs, state_idx_gpu, src_col_gpu, token_bias_gpu, idx_mapping
        )
    if num_reqs == 0 or not self.is_initialized:
        return
    temporal_tiles = getattr(_worker_mamba_utils_mod, "_TEMPORAL_TILES", 1)
    gdn_conv_mask = get_gdn_deferred_conv_mask(self)
    grid = (num_reqs, self.num_states, temporal_tiles)
    _precopy_mamba_align_metax_kernel[grid](
        state_idx_gpu,
        src_col_gpu,
        token_bias_gpu,
        self.block_table_ptrs,
        self.block_table_stride_req,
        self.state_base_addrs,
        self.state_block_strides,
        self.state_elem_sizes,
        self.state_inner_sizes,
        self.state_conv_widths,
        self.state_group_indices,
        self.state_dim_row_count,
        self.state_dim_row_stride,
        idx_mapping,
        gdn_conv_mask,
        num_reqs,
        COPY_BLOCK_SIZE=1024,
        CONV_STATE_DIM_FIRST=is_conv_state_dim_first(),
        HAS_IDX_MAPPING=(idx_mapping is not None),
        TEMPORAL_TILES=temporal_tiles,
        TEMPORAL_ZERO_BIAS=True,
        HAS_GDN_CONV_MASK=(gdn_conv_mask is not None),
    )
    if gdn_deferred_conv_debug_enabled():
        debug_on_precopy(
            self, num_reqs, state_idx_gpu, src_col_gpu, token_bias_gpu, idx_mapping
        )


@patch(
    "vllm.v1.worker.mamba_utils",
    "MambaSpecDecodeGPUContext.run_fused_postprocess_align",
)
def _run_fused_postprocess_align_metax(
    self: Any,
    num_reqs: int,
    num_accepted_tokens_gpu: torch.Tensor,
    state_idx_gpu: torch.Tensor,
    new_num_computed_tokens_gpu: torch.Tensor,
    idx_mapping: torch.Tensor,
) -> None:
    if not _use_single_slot_align(self):
        return _ORIG_RUN_FUSED_POSTPROCESS_ALIGN(
            self,
            num_reqs,
            num_accepted_tokens_gpu,
            state_idx_gpu,
            new_num_computed_tokens_gpu,
            idx_mapping,
        )
    if num_reqs == 0 or not self.is_initialized:
        return
    num_accepted_tokens_snapshot = self.num_accepted_tokens_out
    num_accepted_tokens_snapshot.copy_(num_accepted_tokens_gpu)
    temporal_tiles = getattr(_worker_mamba_utils_mod, "_TEMPORAL_TILES", 1)
    wy_mask = get_wy_committed_req_mask()
    gdn_conv_mask = get_gdn_deferred_conv_mask(self)
    grid = (num_reqs, self.num_states, temporal_tiles)
    _postprocess_mamba_align_metax_kernel[grid](
        num_accepted_tokens_snapshot,
        state_idx_gpu,
        new_num_computed_tokens_gpu,
        self.block_table_ptrs,
        self.block_table_stride_req,
        self.state_base_addrs,
        self.state_block_strides,
        self.state_elem_sizes,
        self.state_inner_sizes,
        self.state_conv_widths,
        self.state_group_indices,
        self.state_dim_row_count,
        self.state_dim_row_stride,
        num_accepted_tokens_gpu,
        idx_mapping,
        wy_mask,
        gdn_conv_mask,
        num_reqs,
        block_size=self.block_size,
        COPY_BLOCK_SIZE=1024,
        CONV_STATE_DIM_FIRST=is_conv_state_dim_first(),
        TEMPORAL_TILES=temporal_tiles,
        TEMPORAL_ZERO_BIAS=True,
        HAS_WY_MASK=(wy_mask is not None),
        HAS_GDN_CONV_MASK=(gdn_conv_mask is not None),
    )
