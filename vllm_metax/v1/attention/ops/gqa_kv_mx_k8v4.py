# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Opt-in MetaX C550 MX-GQA-K8V4 Paged KV-cache ops for MacaFlashAttentionBackend.

Packs each (token, kv_head) into a 16-byte-aligned single slot:
  - D=128 -> 208 B (128 B INT8 Key + 64 B INT4 Value + 16 B per-32 BF16 scales)
  - D=256 -> 416 B (256 B INT8 Key + 128 B INT4 Value + 32 B per-32 BF16 scales)
yielding 2.46x HBM KV capacity vs BF16 (59.4% HBM reduction) with hardware-native
Wave64 Hybrid INT8-MMA (Q@K^T) + BF16-MMA (P@V) decode.

Enable with ``KERNVANE_MX_GQA_K8V4=1`` (zero upstream vLLM edits).
"""

from __future__ import annotations

import os
from typing import Any

import torch

_ENV_KEY = "KERNVANE_MX_GQA_K8V4"
_CONTINUATION_DECODE_MAX_Q = 64

# Reusable CUDAGraph-safe Split-K scratch buffers keyed by (device, num_heads, head_dim).
_SCRATCH_POOL: dict[tuple[torch.device, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def is_mx_gqa_k8v4_enabled() -> bool:
    """Return True when opt-in MetaX MX-GQA-K8V4 KV cache is enabled."""
    return os.environ.get(_ENV_KEY, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
        "208",
    )


def mx_gqa_k8v4_slot_bytes(head_dim: int) -> int:
    if head_dim == 128:
        return 208
    if head_dim == 256:
        return 416
    raise ValueError(f"MX-GQA-K8V4 supports head_dim 128 or 256, got {head_dim}")


def _get_splitk_scratch(
    device: torch.device,
    num_q: int,
    num_heads: int,
    num_splits: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (partial_o, partial_lse) views from a pre-allocated CUDAGraph-safe pool."""
    key = (device, num_heads, head_dim)
    need_qs = max(64, num_q * num_splits)
    entry = _SCRATCH_POOL.get(key)
    if entry is None or entry[0].shape[0] < need_qs:
        cap_qs = max(128, need_qs)
        po_buf = torch.empty(
            (cap_qs, num_heads, head_dim), dtype=torch.float32, device=device
        )
        plse_buf = torch.empty((cap_qs, num_heads), dtype=torch.float32, device=device)
        _SCRATCH_POOL[key] = (po_buf, plse_buf)
    else:
        po_buf, plse_buf = entry
    total = num_q * num_splits
    po = po_buf[:total].view(num_q, num_heads, num_splits, head_dim)
    plse = plse_buf[:total].view(num_q, num_heads, num_splits)
    return po, plse


def concat_and_cache_mx_gqa_k8v4(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Quantize BF16 key (K8-G32) and value (V4-G32) into packed LBNHC kv_cache."""
    from kernvane_kernels.ops.mx_gqa_k8v4 import mx_gqa_k8v4_write

    kv_u8 = kv_cache.view(torch.uint8).transpose(1, 2)
    mx_gqa_k8v4_write(key, value, kv_u8, slot_mapping)


def _decode_mx_gqa_k8v4(
    q: torch.Tensor,
    kv_u8: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    out: torch.Tensor,
    sliding_window: int = -1,
    q_req_ids: torch.Tensor | None = None,
    q_ctx_lens: torch.Tensor | None = None,
) -> None:
    from kernvane_kernels.ops.mx_gqa_k8v4 import (
        choose_gqa_num_splits,
        mx_gqa_k8v4_paged_decode,
    )

    num_q, num_heads, head_dim = q.shape
    num_kv_heads = kv_u8.shape[2]
    num_splits = choose_gqa_num_splits(num_q, num_heads, num_kv_heads, head_dim)
    po = plse = None
    if num_splits > 1:
        po, plse = _get_splitk_scratch(q.device, num_q, num_heads, num_splits, head_dim)
    mx_gqa_k8v4_paged_decode(
        q=q,
        kv_cache=kv_u8,
        block_table=block_table,
        seq_lens=seq_lens,
        softmax_scale=scale,
        out=out,
        q_req_ids=q_req_ids,
        q_ctx_lens=q_ctx_lens,
        sliding_window=sliding_window,
        num_splits=num_splits,
        partial_o=po,
        partial_lse=plse,
    )


def _build_continuation_q_meta(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    total_q: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-query-token (req_id, causal_ctx_len) for small continuation prefills."""
    cu_q_cpu = cu_seqlens_q.cpu().tolist()
    cu_k_cpu = cu_seqlens_k.cpu().tolist()
    req_ids: list[int] = []
    ctx_lens: list[int] = []
    for r in range(len(cu_q_cpu) - 1):
        ql = cu_q_cpu[r + 1] - cu_q_cpu[r]
        kl = cu_k_cpu[r + 1] - cu_k_cpu[r]
        prefix = kl - ql
        for j in range(ql):
            req_ids.append(r)
            ctx_lens.append(prefix + j + 1)
    assert len(req_ids) == total_q
    device = cu_seqlens_q.device
    return (
        torch.tensor(req_ids, dtype=torch.int32, device=device),
        torch.tensor(ctx_lens, dtype=torch.int32, device=device),
    )


def forward_mx_gqa_k8v4(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: Any,
    output: torch.Tensor,
    scale: float,
    sliding_window: tuple[int, int],
    logits_soft_cap: float,
    alibi_slopes: torch.Tensor | None,
    sinks: torch.Tensor | None,
    fa_version: int,
    flash_attn_varlen_func: Any,
) -> torch.Tensor:
    """Execute GQA attention over MX-GQA-K8V4 packed KV cache."""
    from kernvane_kernels.ops.mx_gqa_k8v4 import mx_gqa_k8v4_dequant_kv

    num_actual_tokens = attn_metadata.num_actual_tokens
    if num_actual_tokens <= 0:
        return output

    kv_u8 = kv_cache.view(torch.uint8).transpose(1, 2)
    head_dim = query.shape[-1]
    win_len = (sliding_window[0] + 1) if sliding_window[0] >= 0 else -1
    sliding_window_list = list(sliding_window) if sliding_window[0] >= 0 else [-1, -1]
    causal = attn_metadata.causal

    n_dec_reqs = attn_metadata.split_decode_num_reqs
    n_dec_toks = attn_metadata.split_decode_num_tokens
    n_pref_reqs = attn_metadata.split_prefill_num_reqs

    # 1. Decode slice (pure decode or mixed-batch decode prefix; 100% CUDAGraph safe)
    if n_dec_reqs > 0:
        if attn_metadata.split_decode_bucket_req_bounds is None and n_dec_toks == n_dec_reqs:
            _decode_mx_gqa_k8v4(
                q=query[:n_dec_toks],
                kv_u8=kv_u8,
                block_table=attn_metadata.split_decode_block_table,
                seq_lens=attn_metadata.split_decode_seq_lens,
                scale=scale,
                out=output[:n_dec_toks],
                sliding_window=win_len,
            )
        else:
            # Multi-token decode (e.g. spec decode): map each token to (req_id, ctx_len)
            cu_q = attn_metadata.query_start_loc[: n_dec_reqs + 1]
            seq_l = attn_metadata.split_decode_seq_lens
            cu_k = torch.nn.functional.pad(seq_l, (1, 0), value=0).cumsum(
                dim=0, dtype=torch.int32
            )
            q_req_ids, q_ctx_lens = _build_continuation_q_meta(cu_q, cu_k, n_dec_toks)
            _decode_mx_gqa_k8v4(
                q=query[:n_dec_toks],
                kv_u8=kv_u8,
                block_table=attn_metadata.split_decode_block_table,
                seq_lens=seq_l,
                scale=scale,
                out=output[:n_dec_toks],
                sliding_window=win_len,
                q_req_ids=q_req_ids,
                q_ctx_lens=q_ctx_lens,
            )

    # 2. Prefill slice (cold prefill -> direct BF16 FA2; small continuation -> fused K8V4;
    #    large chunked continuation -> dequant K8V4 + BF16 FA2)
    if n_pref_reqs > 0:
        q_p = query[n_dec_toks:num_actual_tokens]
        k_p = key[n_dec_toks:num_actual_tokens]
        v_p = value[n_dec_toks:num_actual_tokens]
        out_p = output[n_dec_toks:num_actual_tokens]
        cu_q = attn_metadata.split_prefill_query_start_loc
        cu_k = attn_metadata.split_prefill_cu_seqlens_k
        n_pref_toks = num_actual_tokens - n_dec_toks
        total_k = int(cu_k[-1].item())

        if total_k == n_pref_toks:
            # Pure cold prefill: zero cached tokens -> run FA2 directly on BF16 K/V
            out_p.copy_(
                flash_attn_varlen_func(
                    q=q_p,
                    k=k_p,
                    v=v_p,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_q,
                    max_seqlen_q=attn_metadata.max_query_len,
                    max_seqlen_k=attn_metadata.max_query_len,
                    softmax_scale=scale,
                    causal=causal,
                    alibi_slopes=alibi_slopes,
                    window_size=sliding_window_list,
                    softcap=logits_soft_cap,
                    s_aux=sinks,
                    fa_version=fa_version,
                )
            )
        elif (
            attn_metadata.max_query_len <= _CONTINUATION_DECODE_MAX_Q
            and causal is True
            and logits_soft_cap == 0
            and alibi_slopes is None
            and sinks is None
        ):
            # Small continuation / multi-turn follow-up on cached prefix:
            # execute fused MX-GQA-K8V4 decode directly without dequantizing prefix!
            q_req_ids, q_ctx_lens = _build_continuation_q_meta(cu_q, cu_k, n_pref_toks)
            _decode_mx_gqa_k8v4(
                q=q_p,
                kv_u8=kv_u8,
                block_table=attn_metadata.split_prefill_block_table,
                seq_lens=attn_metadata.seq_lens[n_dec_reqs:],
                scale=scale,
                out=out_p,
                sliding_window=win_len,
                q_req_ids=q_req_ids,
                q_ctx_lens=q_ctx_lens,
            )
        else:
            # Large chunked continuation prefill: gather & dequant cached K8V4 -> BF16 FA2
            k_dq, v_dq = mx_gqa_k8v4_dequant_kv(
                kv_u8,
                attn_metadata.split_prefill_block_table,
                cu_k,
                total_k,
                head_dim,
            )
            out_p.copy_(
                flash_attn_varlen_func(
                    q=q_p,
                    k=k_dq,
                    v=v_dq,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_k,
                    max_seqlen_q=attn_metadata.max_query_len,
                    max_seqlen_k=attn_metadata.split_prefill_max_seq_len,
                    softmax_scale=scale,
                    causal=causal,
                    alibi_slopes=alibi_slopes,
                    window_size=sliding_window_list,
                    softcap=logits_soft_cap,
                    s_aux=sinks,
                    fa_version=fa_version,
                )
            )

    return output
