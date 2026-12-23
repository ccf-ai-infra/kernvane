# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Opt-in MetaX C550 MX-GQA-K8V4 Paged KV-cache ops for MacaFlashAttentionBackend.

Packs each (token, kv_head) into a 16-byte-aligned single slot:
  - D=128 -> 208 B (128 B INT8 Key + 64 B INT4 Value + 16 B per-32 BF16 scales)
  - D=256 -> 416 B (256 B INT8 Key + 128 B INT4 Value + 32 B per-32 BF16 scales)
yielding 2.46x HBM KV capacity vs BF16 (59.4% HBM reduction) with hardware-native
Wave64 Hybrid INT8-MMA (Q@K^T) + BF16-MMA (P@V) decode.

Optional Sink+Local V-Only BF16 Shield (``KERNVANE_MX_GQA_SHIELD=1``):
  Pins each active request's Sink blocks (default 4 = 64 tok) and Local tail
  blocks (default 16 = 256 tok) into a small fixed-size BF16 Value side-pool
  (<1% HBM at 32K). ``mx_gqa_k8v4_write`` mirrors exact BF16 V into pinned
  blocks automatically on every write (including CUDAGraph decode replay), so
  no decode-time host copies are needed. Prefill updates a bounded two-zone
  ring and populates newly pinned blocks on the same device stream.

Enable with ``KERNVANE_MX_GQA_K8V4=1`` (zero upstream vLLM edits).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import torch

_ENV_KEY = "KERNVANE_MX_GQA_K8V4"
_SHIELD_ENV_KEY = "KERNVANE_MX_GQA_SHIELD"
_SHIELD_BLOCKS_ENV = "KERNVANE_MX_GQA_SHIELD_BLOCKS"
_CONT_MAX_Q_ENV = "KERNVANE_MX_GQA_K8V4_CONT_MAX_Q"
_CONTINUATION_DECODE_MAX_Q = 64  # Hard cap when using adaptive continuation router
_C550_NUM_CUS = 104.0


def validate_mx_gqa_semantics(
    softcap: float | None, alibi: object, sinks: object
) -> None:
    if softcap not in (0, None) or alibi is not None or sinks is not None:
        raise ValueError(
            "MX-GQA-K8V4 does not implement softcap, ALiBi or attention sinks; disable packed KV for this model"
        )


def _detect_uniform_qpack(
    cu_q: list[int],
    cu_k: list[int],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    has_shield: bool,
) -> tuple[int, list[int]] | None:
    """Return (uniform_q_len, prefix_lens_list) if slice qualifies for M=16 QPack."""
    if has_shield or head_dim not in (128, 256):
        return None
    if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        return None
    g_ratio = num_heads // num_kv_heads
    if g_ratio not in (1, 2, 4, 8):
        return None
    num_reqs = len(cu_q) - 1
    if num_reqs <= 0:
        return None
    q0 = cu_q[1] - cu_q[0]
    if q0 < 2:
        return None
    pref: list[int] = []
    for r in range(num_reqs):
        ql = cu_q[r + 1] - cu_q[r]
        kl = cu_k[r + 1] - cu_k[r]
        if ql != q0 or kl < ql:
            return None
        pref.append(kl - ql)
    return q0, pref


def _should_use_fused_continuation(
    cu_q: list[int],
    cu_k: list[int],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    total_k: int,
    max_query_len: int,
    win_len: int,
    device: torch.device,
    *,
    has_shield: bool = False,
) -> bool:
    """First-principles physics router choosing Fused K8V4 vs Dequant+FA2.

    Validated via Leave-One-Model-Out cross-validation across 10 diverse
    GQA/MHA/D256/Sliding-Window/V-Shield architectures from 512 to 512K:
      - Effective KV-weighted query length:
            q_eff = sum(q_i * min(k_i, W)) / sum(k_i)
        unifies uniform batches, skewed varlen batches, and sliding-window
        attention (where Fused natively skips out-of-window blocks).
      - Active concurrency B_eff = total_k / max(k_i) models straggler CU
        occupancy when vendor FA2 disables Split-K for B >= 2, q >= 16.
      - Temp-HBM OOM guard: if materializing contiguous BF16 K+V (trimmed to
        the active sliding window when win_len > 0) exceeds the
        workspace budget, stay on zero-temp Fused K8V4.
      - QPack bonus: when uniform q >= 2 packs into M=16 empty MMA rows
        (G in {1, 2, 4, 8}, no V-Shield), fused QPack beats 1.36 TB/s Deq+FA2
        up to q=16 (G<=2), q=12 (G=4), q=8 (G=8).
    """
    override = os.environ.get(_CONT_MAX_Q_ENV, "").strip()
    if override:
        try:
            return max_query_len <= int(override)
        except ValueError:
            pass

    num_reqs = len(cu_q) - 1
    if num_reqs <= 0 or total_k <= 0:
        return True

    max_k = 1
    weighted_q_num = 0.0
    total_deq_k = 0
    uniform_q = cu_q[1] - cu_q[0]
    is_uniform_q = uniform_q >= 2
    for r in range(num_reqs):
        ql = cu_q[r + 1] - cu_q[r]
        kl = cu_k[r + 1] - cu_k[r]
        if ql != uniform_q or kl < ql:
            is_uniform_q = False
        if kl > max_k:
            max_k = kl
        eff_k = min(kl, win_len) if win_len > 0 else kl
        deq_k = min(kl, win_len + ql - 1) if win_len > 0 else kl
        total_deq_k += deq_k
        weighted_q_num += float(ql) * float(eff_k)

    # Temp-HBM safety guard (accounts for sliding-window trimmed dequant size)
    need_deq_bytes = total_deq_k * num_kv_heads * head_dim * 4
    # Fixed per-layer budget: driver memory queries may synchronize.
    if need_deq_bytes > (
        int(os.getenv("KERNVANE_MX_GQA_MAX_DEQUANT_MIB", "512")) << 20
    ):
        return True

    g_ratio = max(1, num_heads // max(1, num_kv_heads))
    if (
        is_uniform_q
        and not has_shield
        and head_dim in (128, 256)
        and g_ratio in (1, 2, 4, 8)
    ):
        qpack_cap = {1: 16, 2: 16, 4: 12, 8: 8}[g_ratio]
        if head_dim == 256:
            qpack_cap = min(qpack_cap, 12)
        if uniform_q <= qpack_cap and total_deq_k >= 256:
            return True

    if max_query_len > _CONTINUATION_DECODE_MAX_Q and win_len <= 0:
        return False

    q_eff = weighted_q_num / float(max(1, total_deq_k if win_len > 0 else total_k))

    # Steady-state saturated threshold calibrated for 1.1-1.36 TB/s vectorized uint4 dequant_kv
    base = (
        6.0
        if head_dim == 256
        else (4.5 if g_ratio >= 8 else (2.0 if g_ratio == 1 else 2.5))
    )

    if num_reqs == 1:
        thresh = base * 0.80
        kv_mb = need_deq_bytes / (1024.0 * 1024.0)
        if kv_mb < 8.0:
            thresh *= max(1.0, (8.0 / max(kv_mb, 0.25)) ** 0.55)
    else:
        b_eff = float(total_k) / float(max_k)
        fa2_ctas = max(1.0, b_eff * float(num_heads))
        # Vendor FA2 disables Split-K for B>=2, q>=16 -> strong CU starvation when fa2_ctas < 104
        starve = max(1.0, (_C550_NUM_CUS / fa2_ctas) ** 1.15)
        if num_reqs == 2 and g_ratio >= 2 and (total_k / num_reqs) >= 2048:
            starve = max(starve, 3.0 if head_dim == 128 and g_ratio <= 4 else 2.0)
        thresh = base * starve
        if (total_k / num_reqs) <= 1024:
            thresh = min(thresh, base * (1.2 if fa2_ctas < 64.0 else 0.85))

    return q_eff <= thresh


# Reusable CUDAGraph-safe Split-K scratch buffers keyed by (device, num_heads, head_dim).
_SCRATCH_POOL: dict[
    tuple[torch.device, int, int], tuple[torch.Tensor, torch.Tensor]
] = {}


@dataclass
class _VShieldState:
    """Per-layer fixed-address BF16 Value side-pool for Sink+Local blocks.

    Uses a 2-zone ring pool (Sink zone + Local zone) so chunked-prefill Local
    blocks can never evict active Sink blocks. Every pinned block is guaranteed
    to be populated from offset 0 in ``vshield_pool`` before ``blk_to_vshield``
    exposes it to decode/dequant kernels.
    """

    blk_to_vshield: torch.Tensor  # [num_blocks] int32 (-1 if unshielded)
    vshield_pool: torch.Tensor  # [max_shield, block_size, H_kv, D] bf16
    kv_shape: tuple[int, int, int, int]
    max_shield: int
    sink_cap: int = 0
    sink_blocks: int = 4
    local_blocks: int = 16
    owner_blk: list[int] = field(default_factory=list)
    sink_cursor: int = 0
    local_cursor: int = 0
    _blk_to_slot_cpu: dict[int, int] = field(default_factory=dict)

    device_owners: torch.Tensor = field(init=False)
    device_cursors: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        self.device_owners = torch.full(
            (self.max_shield,), -1, dtype=torch.int32, device=self.blk_to_vshield.device
        )
        self.device_cursors = torch.zeros(
            2, dtype=torch.int32, device=self.blk_to_vshield.device
        )
        if self.sink_cap <= 0:
            self.sink_cap = max(
                1, min(self.max_shield - 1, max(16, self.max_shield // 4))
            )
        if not self.owner_blk:
            self.owner_blk = [-1] * self.max_shield

    def _alloc_zone(
        self,
        phys_blocks: list[int],
        zone_start: int,
        zone_size: int,
        cursor: int,
        updates: dict[int, int],
        newly_pinned: list[int],
    ) -> int:
        if zone_size <= 0:
            return cursor
        num_blocks = self.blk_to_vshield.shape[0]
        mapping = self._blk_to_slot_cpu
        for blk in phys_blocks:
            if blk < 0 or blk >= num_blocks:
                continue
            if blk in mapping:
                continue
            slot = zone_start + cursor
            cursor = (cursor + 1) % zone_size
            old_blk = self.owner_blk[slot]
            if old_blk >= 0:
                mapping.pop(old_blk, None)
                updates[old_blk] = -1
            self.owner_blk[slot] = blk
            mapping[blk] = slot
            updates[blk] = slot
            newly_pinned.append(blk)
        return cursor

    def pin_blocks(
        self,
        sink_blocks: list[int],
        local_blocks: list[int] | None = None,
    ) -> list[int]:
        """Pin physical block IDs into Sink/Local ring zones; return newly pinned IDs."""
        newly_pinned: list[int] = []
        updates: dict[int, int] = {}
        self.sink_cursor = self._alloc_zone(
            sink_blocks, 0, self.sink_cap, self.sink_cursor, updates, newly_pinned
        )
        if local_blocks:
            local_size = self.max_shield - self.sink_cap
            self.local_cursor = self._alloc_zone(
                local_blocks,
                self.sink_cap,
                local_size,
                self.local_cursor,
                updates,
                newly_pinned,
            )
        if updates:
            dev = self.blk_to_vshield.device
            idx_t = torch.tensor(list(updates.keys()), dtype=torch.int64, device=dev)
            val_t = torch.tensor(list(updates.values()), dtype=torch.int32, device=dev)
            self.blk_to_vshield.index_copy_(0, idx_t, val_t)
        return newly_pinned


_VSHIELD_POOL: dict[tuple[int, torch.device], _VShieldState] = {}


def is_mx_gqa_k8v4_enabled() -> bool:
    """Return True when opt-in MetaX MX-GQA-K8V4 KV cache is enabled."""
    return os.environ.get(_ENV_KEY, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
        "208",
        "416",
    )


def is_mx_gqa_shield_enabled() -> bool:
    """Return True when opt-in Sink+Local V-Only BF16 Shield is enabled."""
    return os.environ.get(_SHIELD_ENV_KEY, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def mx_gqa_k8v4_slot_bytes(head_dim: int) -> int:
    if head_dim == 128:
        return 208
    if head_dim == 256:
        return 416
    raise ValueError(f"MX-GQA-K8V4 supports head_dim 128 or 256, got {head_dim}")


def _get_vshield_state(kv_u8: torch.Tensor, head_dim: int) -> _VShieldState | None:
    if not is_mx_gqa_shield_enabled():
        return None
    blocks, rows, heads, width = kv_u8.shape
    kv_shape = (blocks, rows, heads, width)
    key = (kv_u8.data_ptr(), kv_u8.device)
    st = _VSHIELD_POOL.get(key)
    # Invalidate stale entries if PyTorch's caching allocator reused the same
    # base pointer after freeing vLLM's profiling/dummy KV cache!
    if (
        st is not None
        and st.kv_shape == kv_shape
        and st.vshield_pool.shape[-1] == head_dim
    ):
        return st
    num_blocks, block_size, num_kv_heads, _ = kv_shape
    max_shield = max(32, int(os.environ.get(_SHIELD_BLOCKS_ENV, "512")))
    max_shield = min(max_shield, num_blocks)
    blk_to_vs = torch.full((num_blocks,), -1, dtype=torch.int32, device=kv_u8.device)
    vs_pool = torch.zeros(
        (max_shield, block_size, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=kv_u8.device,
    )
    st = _VShieldState(
        blk_to_vshield=blk_to_vs,
        vshield_pool=vs_pool,
        kv_shape=kv_shape,
        max_shield=max_shield,
    )
    _VSHIELD_POOL[key] = st
    return st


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
    shield = _get_vshield_state(kv_u8, key.shape[-1])
    mx_gqa_k8v4_write(
        key,
        value,
        kv_u8,
        slot_mapping,
        blk_to_vshield=shield.blk_to_vshield if shield is not None else None,
        vshield_pool=shield.vshield_pool if shield is not None else None,
    )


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
    shield: _VShieldState | None = None,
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
        blk_to_vshield=shield.blk_to_vshield if shield is not None else None,
        vshield_pool=shield.vshield_pool if shield is not None else None,
        sliding_window=sliding_window,
        num_splits=num_splits,
        partial_o=po,
        partial_lse=plse,
    )


def _qpack_mx_gqa_k8v4(
    q: torch.Tensor,
    kv_u8: torch.Tensor,
    block_table: torch.Tensor,
    prefix_lens: torch.Tensor,
    q_len: int,
    scale: float,
    out: torch.Tensor,
    sliding_window: int = -1,
) -> None:
    from kernvane_kernels.ops.mx_gqa_k8v4 import (
        choose_gqa_qpack_num_splits,
        mx_gqa_k8v4_paged_qpack,
    )

    total_q, num_heads, head_dim = q.shape
    num_kv_heads = kv_u8.shape[2]
    num_reqs = total_q // q_len
    num_splits = choose_gqa_qpack_num_splits(num_reqs, q_len, num_heads, num_kv_heads)
    po = plse = None
    if num_splits > 1:
        po, plse = _get_splitk_scratch(
            q.device, total_q, num_heads, num_splits, head_dim
        )
    mx_gqa_k8v4_paged_qpack(
        q=q,
        kv_cache=kv_u8,
        block_table=block_table,
        prefix_lens=prefix_lens,
        q_len=q_len,
        softmax_scale=scale,
        out=out,
        sliding_window=sliding_window,
        num_splits=num_splits,
        partial_o=po,
        partial_lse=plse,
    )


def _build_sw_trimmed_dequant_meta(
    cu_q: list[int],
    cu_k: list[int],
    win_len: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
    """Compute sliding-window trimmed (cu_k_win, req_win_start, total_win_k, max_win_k).

    Returns None if trimming saves nothing (every request fits inside win_len + ql - 1).
    """
    num_reqs = len(cu_q) - 1
    win_starts: list[int] = []
    cu_win: list[int] = [0]
    max_win_k = 0
    saved_any = False
    for r in range(num_reqs):
        ql = cu_q[r + 1] - cu_q[r]
        kl = cu_k[r + 1] - cu_k[r]
        keep = min(kl, win_len + ql - 1)
        ws = kl - keep
        if ws > 0:
            saved_any = True
        win_starts.append(ws)
        cu_win.append(cu_win[-1] + keep)
        if keep > max_win_k:
            max_win_k = keep
    if not saved_any:
        return None
    return (
        torch.tensor(cu_win, dtype=torch.int32, device=dev),
        torch.tensor(win_starts, dtype=torch.int32, device=dev),
        cu_win[-1],
        max_win_k,
    )


def _build_continuation_q_meta(
    cu_q: torch.Tensor, cu_k: torch.Tensor, total_q: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shape-static device operations, including padding and zero-length rows."""
    tok = torch.arange(total_q, device=cu_q.device, dtype=torch.int32)
    req = torch.searchsorted(cu_q[1:], tok, right=True, out_int32=True)
    safe = req.clamp_max(cu_q.numel() - 2).long()
    ends = (cu_k[1:] - cu_k[:-1]) - cu_q[1:]
    ctx = ends.index_select(0, safe) + tok + 1
    return req, torch.where(req < cu_q.numel() - 1, ctx, 0).to(torch.int32)


def _pin_prefill_vshield(
    shield: _VShieldState,
    key_p: torch.Tensor,
    val_p: torch.Tensor,
    kv_u8: torch.Tensor,
    slot_mapping_p: torch.Tensor,
    block_table_p: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    cu_q: torch.Tensor | None = None,
) -> None:
    """Pin Sink + Local blocks for eager prefill requests and mirror BF16 V.

    Coherence invariant: a physical block may only be *newly* pinned if its
    offset-0 slot (``blk * block_size``) is present in ``slot_mapping_p``.
    Because sequence tokens populate blocks monotonically from offset 0, this
    guarantees every valid token of the newly pinned block is mirrored into
    ``vshield_pool`` by the immediate ``mx_gqa_k8v4_write`` call (and any later
    tokens appended to that block are mirrored automatically by
    ``concat_and_cache_mx_gqa_k8v4``). Prefix-cached or evicted blocks whose
    offset-0 token is not in this step stay unpinned and read coherently from
    their quantized K8V4 slot in ``kv_u8``.
    """
    from kernvane_kernels.ops.mx_gqa_k8v4 import mx_gqa_k8v4_write

    block_size = kv_u8.shape[1]
    if kv_u8.is_cuda:
        from kernvane_kernels.ops.mx_gqa_k8v4 import pin_vshield

        if cu_q is None:
            raise ValueError("Missing prefill offsets for V-Shield")
        slots = slot_mapping_p.to(torch.int64).contiguous()
        pin_vshield(
            shield.blk_to_vshield,
            shield.device_owners,
            shield.device_cursors,
            slots,
            block_table_p,
            cu_q,
            cu_seqlens_k,
            block_size,
            shield.sink_cap,
            shield.sink_blocks,
            shield.local_blocks,
        )
        mx_gqa_k8v4_write(
            key_p,
            val_p,
            kv_u8,
            slots,
            blk_to_vshield=shield.blk_to_vshield,
            vshield_pool=shield.vshield_pool,
        )
        return
    # CPU reference for testing the two-zone replacement invariant.
    sm_cpu = slot_mapping_p.tolist()
    writable_blks = {
        s // block_size for s in sm_cpu if s >= 0 and (s % block_size) == 0
    }
    if not writable_blks:
        return

    cu_k = cu_seqlens_k.tolist()
    bt_cpu = block_table_p.tolist()
    sink_to_pin: list[int] = []
    local_to_pin: list[int] = []
    for r in range(len(cu_k) - 1):
        kl = cu_k[r + 1] - cu_k[r]
        n_blks = (kl + block_size - 1) // block_size
        if n_blks <= 0:
            continue
        row = bt_cpu[r]
        # Sink blocks [0 .. sink_blocks)
        for bi in range(min(shield.sink_blocks, n_blks)):
            blk = row[bi]
            if blk in writable_blks:
                sink_to_pin.append(blk)
        # Local tail blocks [n_blks - local_blocks .. n_blks)
        loc_start = max(shield.sink_blocks, n_blks - shield.local_blocks)
        for bi in range(loc_start, n_blks):
            blk = row[bi]
            if blk in writable_blks:
                local_to_pin.append(blk)
    if not sink_to_pin and not local_to_pin:
        return
    newly = shield.pin_blocks(sink_to_pin, local_to_pin)
    if newly:
        # Mirror current prefill step's exact BF16 V into newly pinned shield slots
        mx_gqa_k8v4_write(
            key_p,
            val_p,
            kv_u8,
            slot_mapping_p,
            blk_to_vshield=shield.blk_to_vshield,
            vshield_pool=shield.vshield_pool,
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

    validate_mx_gqa_semantics(logits_soft_cap, alibi_slopes, sinks)
    if (
        attn_metadata.causal is not True
        or getattr(attn_metadata, "mm_prefix_query_range_tensor", None) is not None
        or getattr(attn_metadata, "rswa_prefix_lens", None) is not None
    ):
        raise ValueError("MX-GQA-K8V4 requires standard causal attention")
    num_actual_tokens = attn_metadata.num_actual_tokens
    if num_actual_tokens <= 0:
        return output

    kv_u8 = kv_cache.view(torch.uint8).transpose(1, 2)
    head_dim = query.shape[-1]
    if query.dtype != torch.bfloat16 or kv_u8.shape[-1] != mx_gqa_k8v4_slot_bytes(
        head_dim
    ):
        raise ValueError("MX-GQA-K8V4 requires BF16 queries and matching packed cache")
    shield = _get_vshield_state(kv_u8, head_dim)
    win_len = (sliding_window[0] + 1) if sliding_window[0] >= 0 else -1
    sliding_window_list = list(sliding_window) if sliding_window[0] >= 0 else [-1, -1]
    causal = attn_metadata.causal

    n_dec_reqs = attn_metadata.split_decode_num_reqs
    n_dec_toks = attn_metadata.split_decode_num_tokens
    n_pref_reqs = attn_metadata.split_prefill_num_reqs

    # 1. Decode slice (pure decode or mixed-batch decode prefix; 100% CUDAGraph safe)
    if n_dec_reqs > 0:
        if attn_metadata.mx_uniform_decode and n_dec_toks == n_dec_reqs:
            _decode_mx_gqa_k8v4(
                q=query[:n_dec_toks],
                kv_u8=kv_u8,
                block_table=attn_metadata.split_decode_block_table,
                seq_lens=attn_metadata.split_decode_seq_lens,
                scale=scale,
                out=output[:n_dec_toks],
                sliding_window=win_len,
                shield=shield,
            )
        else:
            cu_q = attn_metadata.query_start_loc[: n_dec_reqs + 1]
            seq_l = attn_metadata.split_decode_seq_lens
            num_heads = query.shape[1]
            num_kv_heads = kv_u8.shape[2]
            g_ratio = num_heads // num_kv_heads if num_kv_heads > 0 else 0
            # Uniform MTP speculative decode (q_len >= 2) -> M=16 QPack (CUDAGraph-safe!)
            if (
                attn_metadata.mx_uniform_decode
                and causal is True
                and logits_soft_cap == 0
                and alibi_slopes is None
                and sinks is None
                and shield is None
                and head_dim in (128, 256)
                and g_ratio in (1, 2, 4, 8)
                and n_dec_toks > n_dec_reqs
                and (n_dec_toks % n_dec_reqs) == 0
            ):
                q_len_dec = n_dec_toks // n_dec_reqs
                # Padded dummy slots have seq_l == 0 -> negative prefix_lens -> cleanly zeroed in QPack
                prefix_lens = seq_l - q_len_dec
                _qpack_mx_gqa_k8v4(
                    q=query[:n_dec_toks],
                    kv_u8=kv_u8,
                    block_table=attn_metadata.split_decode_block_table,
                    prefix_lens=prefix_lens,
                    q_len=q_len_dec,
                    scale=scale,
                    out=output[:n_dec_toks],
                    sliding_window=win_len,
                )
            else:
                cu_k = torch.nn.functional.pad(seq_l, (1, 0), value=0).cumsum(
                    dim=0, dtype=torch.int32
                )
                q_req_ids, q_ctx_lens = _build_continuation_q_meta(
                    cu_q, cu_k, n_dec_toks
                )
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
                    shield=shield,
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
        offsets = attn_metadata.mx_prefill_offsets
        # Missing host metadata: conservative fused variable-length decode;
        # real lengths still come from the device, not an assumed upper bound.
        q_host, k_host = offsets if offsets is not None else ([], [])
        total_k = k_host[-1] if k_host else -1

        if shield is not None:
            slot_p = attn_metadata.slot_mapping[n_dec_toks:num_actual_tokens]
            _pin_prefill_vshield(
                shield,
                k_p,
                v_p,
                kv_u8,
                slot_p,
                attn_metadata.split_prefill_block_table,
                cu_k,
                cu_q,
            )

        if total_k == n_pref_toks:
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
        elif offsets is None or (
            causal is True
            and logits_soft_cap == 0
            and alibi_slopes is None
            and sinks is None
            and _should_use_fused_continuation(
                cu_q=q_host,
                cu_k=k_host,
                num_heads=query.shape[1],
                num_kv_heads=kv_u8.shape[2],
                head_dim=head_dim,
                total_k=total_k,
                max_query_len=attn_metadata.max_query_len,
                win_len=win_len,
                device=query.device,
                has_shield=(shield is not None),
            )
        ):
            qpack_info = _detect_uniform_qpack(
                q_host,
                k_host,
                query.shape[1],
                kv_u8.shape[2],
                head_dim,
                has_shield=(shield is not None),
            )
            if qpack_info is not None:
                q_len_p, _ = qpack_info
                pref_t = cu_k[1:] - cu_k[:-1] - q_len_p
                _qpack_mx_gqa_k8v4(
                    q=q_p,
                    kv_u8=kv_u8,
                    block_table=attn_metadata.split_prefill_block_table,
                    prefix_lens=pref_t,
                    q_len=q_len_p,
                    scale=scale,
                    out=out_p,
                    sliding_window=win_len,
                )
            else:
                q_req_ids, q_ctx_lens = _build_continuation_q_meta(
                    cu_q, cu_k, n_pref_toks
                )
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
                    shield=shield,
                )
        else:
            cu_k_use = cu_k
            total_k_use = total_k
            max_k_use = attn_metadata.split_prefill_max_seq_len
            req_win_start = None
            if win_len > 0 and causal is True and alibi_slopes is None:
                sw_meta = _build_sw_trimmed_dequant_meta(
                    q_host, k_host, win_len, query.device
                )
                if sw_meta is not None:
                    cu_k_use, req_win_start, total_k_use, max_k_use = sw_meta

            k_dq, v_dq = mx_gqa_k8v4_dequant_kv(
                kv_u8,
                attn_metadata.split_prefill_block_table,
                cu_k_use,
                total_k_use,
                head_dim,
                req_win_start=req_win_start,
                blk_to_vshield=shield.blk_to_vshield if shield is not None else None,
                vshield_pool=shield.vshield_pool if shield is not None else None,
            )
            out_p.copy_(
                flash_attn_varlen_func(
                    q=q_p,
                    k=k_dq,
                    v=v_dq,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_k_use,
                    max_seqlen_q=attn_metadata.max_query_len,
                    max_seqlen_k=max_k_use,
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
