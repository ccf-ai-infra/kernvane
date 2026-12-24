# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Opt-in MetaX C550 MX-MLA-INT4 (288B / 320B) KV-cache ops for FlashMLA Sparse.

For rope-free (NoPE, ``qk_rope_head_dim == 0``) MLA models with ``kv_lora_rank == 512``,
each token slot stores 512 symmetric INT4 values plus per-group BF16 scales:
- ``MX-MLA-288`` (``group_size=32``, default): 256 B INT4 + 32 B BF16 scales = 288 B/tok
  (56.1% smaller than 656 B INT8/FP8 -> 2.28x MLA KV capacity).
- ``MX-MLA-320`` (``group_size=16``): 256 B INT4 + 64 B BF16 scales = 320 B/tok
  (51.2% smaller than 656 B INT8/FP8 -> 2.05x MLA KV capacity).

Enable with ``KERNVANE_SAGE21_MX_MLA_INT4=1`` (or ``288``/``g32`` for 288B,
``320``/``g16`` for 320B) together with ``--kv-cache-dtype fp8_ds_mla``.
"""

from __future__ import annotations

import os

import torch

_MX_MLA_INT4_ENV = "KERNVANE_SAGE21_MX_MLA_INT4"


def _parse_mx_mla_int4_env() -> int:
    """Return group size (32 or 16) when enabled, or 0 when disabled."""
    raw = os.environ.get(_MX_MLA_INT4_ENV, "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return 0
    if raw in ("1", "true", "yes", "on", "288", "g32", "int4_g32", "int4_g32_bf16s"):
        return 32
    if raw in ("320", "g16", "int4_g16", "int4_g16_bf16s"):
        return 16
    raise ValueError(
        f"Unsupported {_MX_MLA_INT4_ENV}={raw!r}; expected 0, 1/288/g32, or 320/g16"
    )


def is_mx_mla_int4_enabled() -> bool:
    """Return True when opt-in MX-MLA-288/320 INT4 KV cache is enabled."""
    return _parse_mx_mla_int4_env() > 0


def mx_mla_int4_group_size() -> int:
    """Return active group size (32 for 288B, 16 for 320B); defaults to 32."""
    gs = _parse_mx_mla_int4_env()
    return gs if gs > 0 else 32


def mx_mla_int4_row_bytes() -> int:
    """Return active per-token slot size in bytes (288 or 320)."""
    return 288 if mx_mla_int4_group_size() == 32 else 320


def concat_and_cache_mx_mla_int4(
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Quantize BF16 ``kv_c_normed`` [T, 512] into MX-MLA-288/320 KV cache."""
    if kv_c_normed.shape[0] == 0 or kv_cache.numel() == 0:
        return
    if k_pe is not None and k_pe.numel() > 0 and k_pe.shape[-1] > 0:
        raise ValueError(
            "MX-MLA-288/320 INT4 cache currently supports rope-free (NoPE) MLA "
            f"models only, got k_pe.shape={tuple(k_pe.shape)}"
        )
    from kernvane_kernels.ops.mx_mla_int4 import mx_mla_int4_write

    mx_mla_int4_write(
        kv_c_normed,
        kv_cache,
        slot_mapping,
        group_size=mx_mla_int4_group_size(),
    )


def cp_gather_and_upconvert_mx_mla_int4_kv_cache(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    workspace_starts: torch.Tensor,
    batch_size: int,
    seq_starts: torch.Tensor | None = None,
) -> None:
    """Gather paged MX-MLA-288/320 KV cache and dequantize to BF16 ``dst``."""
    total_tokens = dst.shape[0]
    if total_tokens == 0 or batch_size == 0:
        return
    from kernvane_kernels.ops.mx_mla_int4 import mx_mla_int4_gather_upconvert

    dev = dst.device
    block_size = src_cache.shape[1]
    tok_ids = torch.arange(total_tokens, device=dev, dtype=torch.int64)
    ws = workspace_starts[:batch_size].to(torch.int64)
    # Find owning request r with ws[r] <= tok_ids (right-side bucketize - 1)
    req_idx = torch.bucketize(tok_ids, ws, right=True) - 1
    req_idx = req_idx.clamp(0, batch_size - 1)
    local_tok = tok_ids - ws[req_idx]
    if seq_starts is not None:
        local_tok = local_tok + seq_starts[:batch_size].to(torch.int64)[req_idx]

    logical_block = local_tok // block_size
    block_off = local_tok % block_size
    phys_block = block_table[req_idx, logical_block].to(torch.int64)
    slot_indices = phys_block * block_size + block_off

    mx_mla_int4_gather_upconvert(
        src_cache,
        slot_indices,
        dst_bf16=dst[:, :512],
        group_size=mx_mla_int4_group_size(),
    )
    if dst.shape[-1] > 512:
        dst[:, 512:].zero_()


def sparse_mx_mla_int4_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    *,
    shared_indices: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run native MetaX C550 MX-MLA-288/320 sparse decode/mixed-batch attention.

    Matches ``_fp8_flash_mla_kernel`` API:
      - ``q``: ``[B, S, H, 512+]`` BF16
      - ``kv_cache``: ``[..., 288|320]`` uint8/int8
      - ``topk_indices``: ``[B, S, topk]`` or broadcast ``[B, 1, topk]`` int32
    Returns:
      - ``out``: ``[B, S, H, 512]`` BF16
      - ``lse``: ``[B, H, S]`` FP32
    """
    from kernvane_kernels.ops.mx_mla_int4 import mx_mla_int4_sparse_decode

    out, lse_bsh = mx_mla_int4_sparse_decode(
        q,
        kv_cache,
        topk_indices,
        softmax_scale=softmax_scale,
        group_size=mx_mla_int4_group_size(),
        shared_indices=shared_indices,
    )
    return out, lse_bsh.transpose(1, 2).contiguous()
