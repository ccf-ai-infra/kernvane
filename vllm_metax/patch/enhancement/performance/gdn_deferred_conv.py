# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# 2026 - MetaX C550 Deferred GDN Conv-State Commit (0-bit-diff, locks block_size=1120 under k>=4)
"""Defers GDN speculative conv_state commit to postprocess_state (mirroring WY-GDN
deferred ssm_state commit under VLLM_METAX_GDN_WY_SPEC_BLKS0=1):

- Paged GDN conv_state stores ONLY the committed `conv_kernel - 1 = 3` history slots
  (49,152 B/page instead of 98,304 B at k=3 or 114,688 B at k=4), keeping
  `mamba_page_size = 1,097,728 B <= 1,120 * 1,024 B` so `--block-size 1120` stays
  exact under k=4/k=5 MTP (preserving bit-exact `3360+624+22` tf_ctx4096 splits!).
- During spec-decode forward (pure-spec FULL CUDAGraph or mixed-batch eager),
  `_gdn_spec_conv1d_deferred_kernel` reads `[0:3]` from paged `conv_state` (offset 0,
  read-only), computes bit-exact causal_conv1d + SiLU, and writes `[h1, h2, x0..x_{T-1}]`
  into a tiny per-layer contiguous deferred buffer (~120 MiB total across 30L @ max_reqs=32).
- In `MambaHybridModelState.postprocess_state` (1 single 30-layer launch right after
  `commit_deferred_gdn_states`, before `run_fused_postprocess_align`),
  `_commit_deferred_gdn_conv_kernel` writes the exact 3 accepted slots `[acc-1 : acc+2]`
  into the working slot AND (when crossing a `mamba_block_size` align boundary) writes
  the exact 3 boundary slots `[k_align-1 : k_align+2]` into `bt[dest_col]`.
- `precopy` uses `token_bias = 0` for GDN deferred conv states (while keeping normal
  `token_bias` shift for PLE short_conv), and `postprocess_align` skips GDN deferred
  conv states for already-committed requests.

Experimental kernels only. The installed worker still uses ordinary conv updates.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from vllm.model_executor.layers.mamba.mamba_utils import (
    is_conv_state_dim_first,
)
from vllm.triton_utils import tl, triton
from vllm_metax.patch.enhancement.performance.gdn_mtp_triton import (
    wy_spec_blks0_enabled,
)


_DEBUG_ENV_CACHED: bool | None = None


def gdn_deferred_conv_enabled() -> bool:
    return (
        os.environ.get("VLLM_METAX_GDN_DEFERRED_CONV", "0") == "1"
        and wy_spec_blks0_enabled()
    )


def gdn_deferred_conv_debug_enabled() -> bool:
    global _DEBUG_ENV_CACHED
    if _DEBUG_ENV_CACHED is None:
        _DEBUG_ENV_CACHED = os.environ.get("VLLM_METAX_GDN_DEF_CONV_DEBUG", "0") == "1"
    return _DEBUG_ENV_CACHED


def _u64_to_i64(addr: int) -> int:
    return addr - (1 << 64) if addr >= (1 << 63) else addr


# Keep the normal speculative conv history until both deferred forward and
# commit are wired into the worker. A flag alone must not shrink live storage.
@triton.jit(do_not_specialize=["num_requests", "layer_idx"])
def _gdn_spec_conv1d_deferred_kernel(
    x_ptr,
    conv_state_ptr,
    w_ptr,
    bias_ptr,
    o_ptr,
    conv_state_indices_ptr,
    query_start_loc_ptr,
    batch_indices_ptr,
    deferred_buf_ptr,
    saved_slot_ptr,
    saved_batch_idx_ptr,
    saved_num_toks_ptr,
    pending_num_reqs_ptr,
    stride_x_tok: tl.int64,
    stride_o_tok: tl.int64,
    stride_cs_seq: tl.int64,
    num_requests,
    layer_idx,
    dim: tl.constexpr,
    stride_x_dim: tl.constexpr,
    stride_o_dim: tl.constexpr,
    stride_cs_dim: tl.constexpr,
    stride_cs_tok: tl.constexpr,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_cs_idx: tl.constexpr,
    MAX_REQS: tl.constexpr,
    MAX_SLOTS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_BATCH_IDX: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    i_n = tl.program_id(0)
    pid_n = tl.program_id(1)
    i_n64 = i_n.to(tl.int64)
    layer_idx64 = tl.full((), 0, dtype=tl.int64) + layer_idx
    if i_n >= num_requests:
        return

    if layer_idx == 0 and i_n == 0 and pid_n == 0:
        tl.store(pending_num_reqs_ptr, num_requests)

    slot = tl.load(conv_state_indices_ptr + i_n * stride_cs_idx).to(tl.int64)
    if pid_n == 0:
        tl.store(saved_slot_ptr + layer_idx64 * MAX_REQS + i_n64, slot.to(tl.int32))
        if layer_idx == 0:
            if HAS_BATCH_IDX:
                b_idx = tl.load(batch_indices_ptr + i_n).to(tl.int32)
            else:
                b_idx = i_n.to(tl.int32)
            tl.store(saved_batch_idx_ptr + i_n, b_idx)

    if slot == NULL_BLOCK_ID or slot < 0:
        if pid_n == 0 and layer_idx == 0:
            tl.store(saved_num_toks_ptr + i_n, 0)
        return

    bos = tl.load(query_start_loc_ptr + i_n).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + i_n + 1).to(tl.int64)
    seqlen = eos - bos
    if pid_n == 0 and layer_idx == 0:
        tl.store(saved_num_toks_ptr + i_n, seqlen.to(tl.int32))
    if seqlen <= 0:
        return

    idx_feats = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_w = idx_feats < dim

    cs_row = conv_state_ptr + slot * stride_cs_seq
    cs_feat = idx_feats if stride_cs_dim == 1 else idx_feats * stride_cs_dim
    # Read exact 3 committed history tokens at offset 0 (KERNEL_WIDTH == 4)
    col0 = tl.load(cs_row + 0 * stride_cs_tok + cs_feat, mask=mask_w, other=0.0)
    col1 = tl.load(cs_row + 1 * stride_cs_tok + cs_feat, mask=mask_w, other=0.0)
    col2 = tl.load(cs_row + 2 * stride_cs_tok + cs_feat, mask=mask_w, other=0.0)

    # Save [h1, h2] into deferred_buf[layer_idx, i_n, 0:2, :]
    buf_base = (
        deferred_buf_ptr
        + ((layer_idx64 * MAX_REQS + i_n64) * MAX_SLOTS) * dim
        + idx_feats.to(tl.int64)
    )
    tl.store(buf_base + 0 * dim, col1, mask=mask_w)
    tl.store(buf_base + 1 * dim, col2, mask=mask_w)

    if HAS_BIAS:
        acc_preload = tl.load(bias_ptr + idx_feats, mask=mask_w, other=0.0).to(
            tl.float32
        )
    else:
        acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)

    w_base = w_ptr + idx_feats * stride_w_dim
    w_col0 = tl.load(w_base + 0 * stride_w_width, mask=mask_w, other=0.0)
    w_col1 = tl.load(w_base + 1 * stride_w_width, mask=mask_w, other=0.0)
    w_col2 = tl.load(w_base + 2 * stride_w_width, mask=mask_w, other=0.0)
    w_col3 = tl.load(w_base + 3 * stride_w_width, mask=mask_w, other=0.0)

    x_feat = idx_feats if stride_x_dim == 1 else idx_feats * stride_x_dim
    o_feat = idx_feats if stride_o_dim == 1 else idx_feats * stride_o_dim
    for idx_token in tl.range(seqlen):
        x_t = tl.load(
            x_ptr + (bos + idx_token) * stride_x_tok + x_feat,
            mask=mask_w,
            other=0.0,
        )
        if idx_token + 2 < MAX_SLOTS:
            tl.store(buf_base + (idx_token + 2) * dim, x_t, mask=mask_w)

        # Bit-exact accumulation order matching causal_conv1d.py:859-952
        acc = acc_preload
        acc += col0 * w_col0
        acc += col1 * w_col1
        acc += col2 * w_col2
        acc += x_t * w_col3

        col0 = col1
        col1 = col2
        col2 = x_t

        if SILU_ACTIVATION:
            acc = acc / (1 + tl.exp(-acc))

        tl.store(
            o_ptr + (bos + idx_token) * stride_o_tok + o_feat,
            acc,
            mask=mask_w,
        )


@triton.jit(do_not_specialize=["num_reqs", "idx_mapping_len"])
def _commit_deferred_gdn_conv_kernel(
    conv_ptrs_ptr,
    conv_slot_strides_ptr,
    conv_dim_strides_ptr,
    conv_tok_strides_ptr,
    layer_bt_ptrs_ptr,
    deferred_buf_ptr,
    pending_num_reqs_ptr,
    saved_slot_ptr,
    saved_batch_idx_ptr,
    saved_num_toks_ptr,
    num_accepted_tokens_gpu_ptr,
    idx_mapping_ptr,
    num_computed_tokens_gpu_ptr,
    conv_committed_req_mask_ptr,
    bt_stride_req: tl.int64,
    idx_mapping_len: tl.int64,
    num_reqs,
    dim: tl.constexpr,
    MAX_REQS: tl.constexpr,
    MAX_SLOTS: tl.constexpr,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    CONV_DTYPE_CODE: tl.constexpr,  # 0=fp32, 1=fp16, 2=bf16
    HAS_COMPUTED_TOKENS: tl.constexpr,
    HAS_ALIGN_BT: tl.constexpr,
    HAS_COMMITTED_MASK: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    i_l = tl.program_id(0)
    i_n = tl.program_id(1)
    pid_n = tl.program_id(2)
    i_l64 = i_l.to(tl.int64)
    i_n64 = i_n.to(tl.int64)

    pending = tl.load(pending_num_reqs_ptr)
    if i_n >= pending or i_n >= num_reqs:
        return

    slot = tl.load(saved_slot_ptr + i_l64 * MAX_REQS + i_n64).to(tl.int64)
    if slot <= 0:
        return

    batch_idx = tl.load(saved_batch_idx_ptr + i_n).to(tl.int64)
    if batch_idx < 0 or batch_idx >= idx_mapping_len:
        return
    req_slot = tl.load(idx_mapping_ptr + batch_idx).to(tl.int64)
    if req_slot < 0:
        return

    max_t = tl.load(saved_num_toks_ptr + i_n).to(tl.int64)
    acc = tl.load(num_accepted_tokens_gpu_ptr + req_slot).to(tl.int64)
    acc = tl.minimum(acc, max_t)
    if acc <= 0:
        return

    if HAS_COMMITTED_MASK and i_l == 0 and pid_n == 0:
        tl.store(conv_committed_req_mask_ptr + req_slot, 1)

    if CONV_DTYPE_CODE == 0:
        conv_base = tl.load(conv_ptrs_ptr + i_l).to(tl.pointer_type(tl.float32))
    elif CONV_DTYPE_CODE == 1:
        conv_base = tl.load(conv_ptrs_ptr + i_l).to(tl.pointer_type(tl.float16))
    else:
        conv_base = tl.load(conv_ptrs_ptr + i_l).to(tl.pointer_type(tl.bfloat16))

    stride_slot = tl.load(conv_slot_strides_ptr + i_l).to(tl.int64)
    stride_dim = tl.load(conv_dim_strides_ptr + i_l).to(tl.int64)
    stride_tok = tl.load(conv_tok_strides_ptr + i_l).to(tl.int64)

    idx_feats = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_w = idx_feats < dim

    buf_base = (
        deferred_buf_ptr
        + ((i_l64 * MAX_REQS + i_n64) * MAX_SLOTS) * dim
        + idx_feats.to(tl.int64)
    )

    # Step A: If crossing a Mamba align block boundary, write exact 3-slot boundary
    # checkpoint at `k_align` directly into prefix-cache block `bt[dest_col]`.
    if HAS_ALIGN_BT and HAS_COMPUTED_TOKENS and (MAMBA_BLOCK_SIZE > 0):
        new_num_computed = tl.load(num_computed_tokens_gpu_ptr + req_slot).to(tl.int64)
        num_tokens_running = new_num_computed - acc + 1
        aligned_pos = (new_num_computed // MAMBA_BLOCK_SIZE) * MAMBA_BLOCK_SIZE
        crossed_align = (aligned_pos >= num_tokens_running) & (aligned_pos > 0)
        if crossed_align:
            k_align = aligned_pos - num_tokens_running + 1
            dest_col = aligned_pos // MAMBA_BLOCK_SIZE - 1
            bt_addr = tl.load(layer_bt_ptrs_ptr + i_l)
            if bt_addr != 0:
                bt_ptr = bt_addr.to(tl.pointer_type(tl.int32))
                align_dst = tl.load(bt_ptr + req_slot * bt_stride_req + dest_col).to(
                    tl.int64
                )
                if (
                    (align_dst > 0)
                    & (align_dst != slot)
                    & (k_align > 0)
                    & (k_align <= acc)
                ):
                    dst_al_row = conv_base + align_dst * stride_slot
                    for j in tl.static_range(3):
                        v_al = tl.load(buf_base + (k_align - 1 + j) * dim, mask=mask_w)
                        if CONV_STATE_DIM_FIRST:
                            tl.store(
                                dst_al_row + idx_feats * stride_dim + j * stride_tok,
                                v_al,
                                mask=mask_w,
                            )
                        else:
                            tl.store(
                                dst_al_row + j * stride_tok + idx_feats,
                                v_al,
                                mask=mask_w,
                            )

    # Step B: Always commit accepted 3-slot window `[acc-1 : acc+2]` into working slot.
    dst_row = conv_base + slot * stride_slot
    for j in tl.static_range(3):
        val = tl.load(buf_base + (acc - 1 + j) * dim, mask=mask_w)
        if CONV_STATE_DIM_FIRST:
            tl.store(
                dst_row + idx_feats * stride_dim + j * stride_tok, val, mask=mask_w
            )
        else:
            tl.store(dst_row + j * stride_tok + idx_feats, val, mask=mask_w)


class _DeferredGDNConvState:
    MAX_LAYERS = 64

    def __init__(self) -> None:
        self.initialized = False
        self.dim = 0
        self.max_reqs = 64
        self.max_slots = 10  # supports up to qlen=8 (k=7)
        self.dtype_code = 2  # bfloat16
        self.dtype = torch.bfloat16
        self.num_layers = 0
        self.layer_key_to_idx: dict[tuple[int, int], int] = {}
        self.state_ptr_to_bt_addr: dict[int, int] = {}
        self.bt_stride_req = 0
        self.mamba_block_size = 0
        self._dim_first = False

        self.conv_ptrs: torch.Tensor | None = None
        self.conv_slot_strides: torch.Tensor | None = None
        self.conv_dim_strides: torch.Tensor | None = None
        self.conv_tok_strides: torch.Tensor | None = None
        self.layer_bt_ptrs: torch.Tensor | None = None
        self.deferred_buf: torch.Tensor | None = None
        self.saved_slot: torch.Tensor | None = None
        self.saved_batch_idx: torch.Tensor | None = None
        self.saved_num_toks: torch.Tensor | None = None
        self.pending_num_reqs: torch.Tensor | None = None
        self.conv_committed_req_mask: torch.Tensor | None = None
        self.gdn_conv_state_mask: torch.Tensor | None = None
        # Opt-in live shadow verifier (only allocated when VLLM_METAX_GDN_DEF_CONV_DEBUG=1)
        self._dbg_conv_views: dict[int, torch.Tensor] = {}
        self._dbg_shadow_3: dict[int, torch.Tensor] = {}
        self._dbg_layer_names: list[str] = []
        self._dbg_step: int = 0
        self._dbg_mismatches: int = 0
        self._dbg_checked_reqs: int = 0

    def ensure_init(
        self,
        conv_state_view: torch.Tensor,
        max_reqs: int | None = None,
        max_slots: int | None = None,
    ) -> bool:
        dim = int(conv_state_view.shape[1])
        dt = conv_state_view.dtype
        if dt == torch.float32:
            dcode = 0
        elif dt == torch.float16:
            dcode = 1
        elif dt == torch.bfloat16:
            dcode = 2
        else:
            return False

        req_cap = max(32, int(max_reqs)) if max_reqs is not None else self.max_reqs
        slot_cap = max(8, int(max_slots)) if max_slots is not None else self.max_slots
        if (
            self.initialized
            and self.dim == dim
            and self.dtype_code == dcode
            and self.max_reqs >= req_cap
            and self.max_slots >= slot_cap
        ):
            return True
        if torch.cuda.is_current_stream_capturing():
            return False

        dev = conv_state_view.device
        self.dim = dim
        self.dtype_code = dcode
        self.dtype = dt
        self.max_reqs = req_cap
        self.max_slots = slot_cap
        self.num_layers = 0
        self.layer_key_to_idx.clear()

        with torch.inference_mode(False), torch.no_grad():
            self.conv_ptrs = torch.zeros(self.MAX_LAYERS, dtype=torch.int64, device=dev)
            self.conv_slot_strides = torch.zeros(
                self.MAX_LAYERS, dtype=torch.int64, device=dev
            )
            self.conv_dim_strides = torch.zeros(
                self.MAX_LAYERS, dtype=torch.int64, device=dev
            )
            self.conv_tok_strides = torch.zeros(
                self.MAX_LAYERS, dtype=torch.int64, device=dev
            )
            self.layer_bt_ptrs = torch.zeros(
                self.MAX_LAYERS, dtype=torch.int64, device=dev
            )
            self.deferred_buf = torch.empty(
                (self.MAX_LAYERS, self.max_reqs, self.max_slots, self.dim),
                dtype=dt,
                device=dev,
            )
            self.saved_slot = torch.zeros(
                (self.MAX_LAYERS, self.max_reqs), dtype=torch.int32, device=dev
            )
            self.saved_batch_idx = torch.full(
                (self.max_reqs,), -1, dtype=torch.int32, device=dev
            )
            self.saved_num_toks = torch.zeros(
                (self.max_reqs,), dtype=torch.int32, device=dev
            )
            self.pending_num_reqs = torch.zeros((1,), dtype=torch.int32, device=dev)
            self.conv_committed_req_mask = torch.zeros(
                (max(self.max_reqs, 64),), dtype=torch.uint8, device=dev
            )
        self.initialized = True
        return True

    def ensure_committed_mask(self, size: int, device: torch.device) -> torch.Tensor:
        if (
            self.conv_committed_req_mask is None
            or self.conv_committed_req_mask.numel() < size
            or self.conv_committed_req_mask.device != device
        ):
            with torch.inference_mode(False), torch.no_grad():
                self.conv_committed_req_mask = torch.zeros(
                    max(size, self.max_reqs, 64), dtype=torch.uint8, device=device
                )
        return self.conv_committed_req_mask

    def register_layer(
        self,
        conv_state_view: torch.Tensor,
        weight: torch.Tensor,
        bt_addr: int | None = None,
    ) -> int:
        ptr = _u64_to_i64(int(conv_state_view.data_ptr()))
        w_ptr = int(weight.data_ptr())
        key = (ptr, w_ptr)
        idx = self.layer_key_to_idx.get(key)
        if idx is not None:
            return idx
        if (
            self.num_layers >= self.MAX_LAYERS
            or torch.cuda.is_current_stream_capturing()
        ):
            return -1
        idx = self.num_layers
        self.layer_key_to_idx[key] = idx
        self.num_layers += 1
        assert (
            self.conv_ptrs is not None
            and self.conv_slot_strides is not None
            and self.conv_dim_strides is not None
            and self.conv_tok_strides is not None
            and self.layer_bt_ptrs is not None
        )
        self.conv_ptrs[idx] = ptr
        self.conv_slot_strides[idx] = int(conv_state_view.stride(0))
        dim_stride = int(conv_state_view.stride(1))
        self.conv_dim_strides[idx] = dim_stride
        if idx == 0:
            self._dim_first = dim_stride != 1
        self.conv_tok_strides[idx] = int(conv_state_view.stride(2))
        resolved_bt = (
            bt_addr if bt_addr is not None else self.state_ptr_to_bt_addr.get(ptr, 0)
        )
        self.layer_bt_ptrs[idx] = resolved_bt
        return idx

    def attach_mamba_ctx(
        self,
        mamba_ctx: Any,
        static_forward_context: dict[str, Any] | None = None,
        max_num_reqs: int = 32,
        num_spec_tokens: int = 4,
        kv_cache_config: Any = None,
        block_tables: Any = None,
    ) -> None:
        if not gdn_deferred_conv_enabled():
            self.gdn_conv_state_mask = None
            return

        # Build exact layer_name -> block_table_ptr map so overlaid Mamba KV cache
        # groups (which share backing data_ptr offsets) each bind their OWN block table!
        layer_name_to_bt_addr: dict[str, int] = {}
        if kv_cache_config is not None and block_tables is not None:
            bts = getattr(block_tables, "block_tables", None)
            groups = getattr(kv_cache_config, "kv_cache_groups", None)
            if bts is not None and groups is not None:
                for gid, grp in enumerate(groups):
                    if gid < len(bts):
                        bt_gpu = getattr(bts[gid], "gpu", None)
                        if bt_gpu is not None:
                            bt_ptr = _u64_to_i64(int(bt_gpu.data_ptr()))
                            for lname in getattr(grp, "layer_names", ()):
                                layer_name_to_bt_addr[str(lname)] = bt_ptr

        addrs_cpu: list[int] = []
        widths_cpu: list[int] = []
        mask_device: torch.device | None = None
        if mamba_ctx is not None:
            self.bt_stride_req = int(getattr(mamba_ctx, "block_table_stride_req", 0))
            self.mamba_block_size = int(getattr(mamba_ctx, "block_size", 0))
            bt_ptrs = getattr(mamba_ctx, "block_table_ptrs", None)
            state_addrs = getattr(mamba_ctx, "state_base_addrs", None)
            state_gids = getattr(mamba_ctx, "state_group_indices", None)
            state_widths = getattr(mamba_ctx, "state_conv_widths", None)
            if (
                bt_ptrs is not None
                and state_addrs is not None
                and state_gids is not None
            ):
                self.state_ptr_to_bt_addr.clear()
                bt_cpu = bt_ptrs.detach().cpu().tolist()
                addrs_cpu = [int(a) for a in state_addrs.detach().cpu().tolist()]
                widths_cpu = (
                    [int(w) for w in state_widths.detach().cpu().tolist()]
                    if state_widths is not None
                    else [3] * len(addrs_cpu)
                )
                gids_cpu = state_gids.detach().cpu().tolist()
                mask_device = state_addrs.device
                for addr, gid in zip(addrs_cpu, gids_cpu, strict=False):
                    if 0 <= gid < len(bt_cpu):
                        self.state_ptr_to_bt_addr[addr] = int(bt_cpu[gid])
                self.ensure_committed_mask(max_num_reqs, bt_ptrs.device)

        live_conv_views: list[torch.Tensor] = []
        live_conv_weights: list[torch.Tensor] = []
        live_layer_names: list[str] = []
        live_conv_ptrs: set[int] = set()
        dim_first = is_conv_state_dim_first()
        if isinstance(static_forward_context, dict):
            for _layer_name, mod in static_forward_context.items():
                kv = getattr(mod, "kv_cache", None)
                a_log = getattr(mod, "A_log", None)
                conv1d_mod = getattr(mod, "conv1d", None)
                conv_w = getattr(conv1d_mod, "weight", None)
                if (
                    a_log is None
                    or conv_w is None
                    or kv is None
                    or not isinstance(kv, (list, tuple))
                    or len(kv) < 2
                ):
                    continue
                conv_raw = kv[0]
                ssm_state = kv[1]
                if (
                    not isinstance(conv_raw, torch.Tensor)
                    or conv_raw.ndim != 3
                    or not isinstance(ssm_state, torch.Tensor)
                    or ssm_state.ndim != 4
                ):
                    continue
                conv_view = conv_raw if dim_first else conv_raw.transpose(-1, -2)
                if conv_view.shape[2] == 3:
                    live_conv_views.append(conv_view)
                    live_conv_weights.append(conv_w)
                    live_layer_names.append(str(_layer_name))
                    live_conv_ptrs.add(_u64_to_i64(int(conv_raw.data_ptr())))

        if live_conv_views:
            # Cap MAX_LAYERS to actual count if <= 64, and shrink buffer to exact max_num_reqs
            n_layers_actual = len(live_conv_views)
            self.MAX_LAYERS = max(n_layers_actual, 32)
            req_cap = max(int(max_num_reqs), 32)
            slot_cap = max(8, int(num_spec_tokens) + 3)
            self.initialized = False  # clean re-alloc with exact live layer count
            if self.ensure_init(
                live_conv_views[0], max_reqs=req_cap, max_slots=slot_cap
            ):
                for cv, cw, lname in zip(
                    live_conv_views, live_conv_weights, live_layer_names, strict=True
                ):
                    self.register_layer(
                        cv, cw, bt_addr=layer_name_to_bt_addr.get(lname)
                    )

        if addrs_cpu and mask_device is not None and live_conv_ptrs:
            with torch.inference_mode(False), torch.no_grad():
                # Match ONLY width==3 deferred GDN conv states (never PLE width>=10
                # even when PLE overlays the same backing data_ptr!).
                self.gdn_conv_state_mask = torch.tensor(
                    [
                        1 if (w == 3 and a in live_conv_ptrs) else 0
                        for a, w in zip(addrs_cpu, widths_cpu, strict=True)
                    ],
                    dtype=torch.uint8,
                    device=mask_device,
                )
            if mamba_ctx is not None:
                mamba_ctx._gdn_deferred_conv_mask = self.gdn_conv_state_mask
        else:
            self.gdn_conv_state_mask = None
            if mamba_ctx is not None:
                mamba_ctx._gdn_deferred_conv_mask = None

        if gdn_deferred_conv_debug_enabled() and live_conv_views:
            self._dbg_conv_views.clear()
            self._dbg_shadow_3.clear()
            self._dbg_layer_names = live_layer_names
            self._dbg_step = 0
            self._dbg_mismatches = 0
            self._dbg_checked_reqs = 0
            with torch.inference_mode(False), torch.no_grad():
                for li in (0, 6):
                    if li < len(live_conv_views):
                        cv = live_conv_views[li]
                        self._dbg_conv_views[li] = cv
                        # Store contiguous (num_blocks, 3, dim) shadow copy
                        self._dbg_shadow_3[li] = torch.zeros(
                            (cv.shape[0], 3, cv.shape[1]),
                            dtype=cv.dtype,
                            device=cv.device,
                        )
            bt_nonzero = (
                int((self.layer_bt_ptrs[: self.num_layers] != 0).sum().item())
                if self.layer_bt_ptrs is not None
                else 0
            )
            mask_sum = (
                int(self.gdn_conv_state_mask.sum().item())
                if self.gdn_conv_state_mask is not None
                else -1
            )
            print(
                f"[GDN_DEF_CONV_DEBUG] attach: num_layers={self.num_layers} "
                f"l0={live_layer_names[0] if live_layer_names else None} "
                f"l6={live_layer_names[6] if len(live_layer_names) > 6 else None} "
                f"shape0={tuple(live_conv_views[0].shape)} strides0={tuple(live_conv_views[0].stride())} "
                f"dim_first={self._dim_first} mamba_blk={self.mamba_block_size} "
                f"bt_stride={self.bt_stride_req} bt_nonzero={bt_nonzero}/{self.num_layers} "
                f"mask_sum={mask_sum}/{len(addrs_cpu)}",
                flush=True,
            )

    def run_spec_conv1d(
        self,
        x: torch.Tensor,
        conv_state_view: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        activation: bool | str | None,
        conv_state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        batch_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert conv_state_view.ndim == 3 and conv_state_view.shape[2] == 3
        assert weight.shape[1] == 4, f"Expected KERNEL_WIDTH=4, got {weight.shape}"
        num_requests = int(conv_state_indices.size(0))
        dim = int(x.size(1))
        if not self.ensure_init(conv_state_view, max_reqs=max(num_requests, 32)):
            raise RuntimeError("DeferredGDNConvState not initialized before capture")
        layer_idx = self.register_layer(conv_state_view, weight)
        if layer_idx < 0:
            raise RuntimeError(
                "DeferredGDNConvState layer not registered before capture"
            )

        if x.dtype != conv_state_view.dtype:
            x = x.to(conv_state_view.dtype)
        out = x  # in-place, matching causal_conv1d_update(out=None)

        if isinstance(activation, bool):
            silu_act = activation
        else:
            silu_act = activation in ("silu", "swish")

        has_bias = bias is not None
        bias_t = bias if bias is not None else weight
        has_batch_idx = batch_indices is not None
        bidx_t = batch_indices if batch_indices is not None else conv_state_indices

        dbg_x_clone = None
        if (
            gdn_deferred_conv_debug_enabled()
            and layer_idx in self._dbg_shadow_3
            and not torch.cuda.is_current_stream_capturing()
        ):
            dbg_x_clone = x.clone()

        BLOCK_N = int(os.environ.get("VLLM_METAX_GDN_DEF_CONV_BN", "256"))
        num_warps = int(os.environ.get("VLLM_METAX_GDN_DEF_CONV_WARPS", "2"))
        grid = (num_requests, triton.cdiv(dim, BLOCK_N))
        _gdn_spec_conv1d_deferred_kernel[grid](
            x,
            conv_state_view,
            weight,
            bias_t,
            out,
            conv_state_indices,
            query_start_loc,
            bidx_t,
            self.deferred_buf,
            self.saved_slot,
            self.saved_batch_idx,
            self.saved_num_toks,
            self.pending_num_reqs,
            x.stride(0),
            out.stride(0),
            conv_state_view.stride(0),
            num_requests,
            layer_idx,
            dim=dim,
            stride_x_dim=int(x.stride(1)),
            stride_o_dim=int(out.stride(1)),
            stride_cs_dim=int(conv_state_view.stride(1)),
            stride_cs_tok=int(conv_state_view.stride(2)),
            stride_w_dim=int(weight.stride(0)),
            stride_w_width=int(weight.stride(1)),
            stride_cs_idx=int(conv_state_indices.stride(0)),
            MAX_REQS=self.max_reqs,
            MAX_SLOTS=self.max_slots,
            KERNEL_WIDTH=4,
            SILU_ACTIVATION=silu_act,
            HAS_BIAS=has_bias,
            HAS_BATCH_IDX=has_batch_idx,
            BLOCK_N=BLOCK_N,
            NULL_BLOCK_ID=0,
            num_warps=num_warps,
            num_stages=1,
        )
        if dbg_x_clone is not None:
            self._debug_verify_eager_fwd(
                layer_idx,
                dbg_x_clone,
                out,
                conv_state_view,
                weight,
                bias,
                silu_act,
                conv_state_indices,
                query_start_loc,
                batch_indices,
            )
        return out

    def commit(
        self,
        num_reqs: int,
        num_accepted_tokens_gpu: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_computed_tokens_gpu: torch.Tensor | None = None,
    ) -> None:
        if not self.initialized or self.num_layers == 0 or num_reqs <= 0:
            return
        assert self.pending_num_reqs is not None
        n_launch = min(num_reqs, self.max_reqs)
        mask_t = self.ensure_committed_mask(
            max(num_accepted_tokens_gpu.numel(), num_reqs),
            num_accepted_tokens_gpu.device,
        )
        mask_t.zero_()
        has_align_bt = self.mamba_block_size > 0 and self.bt_stride_req > 0
        has_comp = num_computed_tokens_gpu is not None
        comp_t = num_computed_tokens_gpu if has_comp else num_accepted_tokens_gpu
        BLOCK_N = int(os.environ.get("VLLM_METAX_GDN_DEF_COMMIT_BN", "1024"))
        num_warps = int(os.environ.get("VLLM_METAX_GDN_DEF_COMMIT_WARPS", "2"))
        grid = (self.num_layers, n_launch, triton.cdiv(self.dim, BLOCK_N))
        _commit_deferred_gdn_conv_kernel[grid](
            self.conv_ptrs,
            self.conv_slot_strides,
            self.conv_dim_strides,
            self.conv_tok_strides,
            self.layer_bt_ptrs,
            self.deferred_buf,
            self.pending_num_reqs,
            self.saved_slot,
            self.saved_batch_idx,
            self.saved_num_toks,
            num_accepted_tokens_gpu,
            idx_mapping,
            comp_t,
            mask_t,
            self.bt_stride_req,
            int(idx_mapping.numel()),
            n_launch,
            dim=self.dim,
            MAX_REQS=self.max_reqs,
            MAX_SLOTS=self.max_slots,
            MAMBA_BLOCK_SIZE=self.mamba_block_size,
            CONV_DTYPE_CODE=self.dtype_code,
            HAS_COMPUTED_TOKENS=has_comp,
            HAS_ALIGN_BT=has_align_bt,
            HAS_COMMITTED_MASK=True,
            CONV_STATE_DIM_FIRST=self._dim_first,
            BLOCK_N=BLOCK_N,
            num_warps=num_warps,
            num_stages=1,
        )
        if gdn_deferred_conv_debug_enabled() and self._dbg_shadow_3:
            self._debug_verify_commit(
                num_reqs,
                num_accepted_tokens_gpu,
                idx_mapping,
                num_computed_tokens_gpu,
            )
        self.pending_num_reqs.zero_()

    def debug_on_non_spec_conv1d(
        self,
        conv_state_view: torch.Tensor,
        weight: torch.Tensor,
        indices: torch.Tensor | None,
        tag: str,
    ) -> None:
        if (
            not self._dbg_shadow_3
            or indices is None
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        key = (_u64_to_i64(int(conv_state_view.data_ptr())), int(weight.data_ptr()))
        li = self.layer_key_to_idx.get(key)
        if li not in self._dbg_shadow_3:
            return
        slots = indices.detach().cpu().tolist()
        sh = self._dbg_shadow_3[li]
        for s in slots:
            if s > 0 and s < sh.shape[0]:
                # conv_state_view is (B, dim, 3); store as (3, dim)
                sh[s].copy_(conv_state_view[s].transpose(0, 1))

    def debug_on_precopy(
        self,
        mamba_ctx: Any,
        num_reqs: int,
        dst_col_gpu: torch.Tensor,
        src_col_gpu: torch.Tensor,
        token_bias_gpu: torch.Tensor,
        idx_mapping: torch.Tensor,
    ) -> None:
        if (
            not self._dbg_shadow_3
            or num_reqs <= 0
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        idx_list = idx_mapping[:num_reqs].detach().cpu().tolist()
        dst_list = dst_col_gpu.detach().cpu().tolist()
        src_list = src_col_gpu.detach().cpu().tolist()
        tb_list = token_bias_gpu.detach().cpu().tolist()
        # Check if any req actually migrated across blocks
        migrated = []
        for bi, r in enumerate(idx_list):
            if r >= 0 and src_list[r] >= 0 and src_list[r] != dst_list[r]:
                migrated.append((bi, r, src_list[r], dst_list[r], tb_list[r]))
        if not migrated:
            return
        for li in self._dbg_shadow_3:
            bt_addr = (
                int(self.layer_bt_ptrs[li].item())
                if self.layer_bt_ptrs is not None
                else 0
            )
            print(
                f"[GDN_DEF_CONV_DEBUG] precopy L={li} migrated={migrated} bt_addr={bt_addr:#x}",
                flush=True,
            )
            # Also sync shadow conservatively on migrated requests via block table if available
            # (we verify exact match on next spec step via h1/h2 check)
            if mamba_ctx is not None:
                # Re-sync all nonzero blocks is expensive; instead we read live slot directly in commit
                pass

    def _debug_verify_eager_fwd(
        self,
        li: int,
        x_in: torch.Tensor,
        out_def: torch.Tensor,
        conv_state_view: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        silu_act: bool,
        conv_state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        batch_indices: torch.Tensor | None,
    ) -> None:
        sh = self._dbg_shadow_3[li]
        slots = conv_state_indices.detach().cpu().tolist()
        qsl = query_start_loc.detach().cpu().tolist()
        bidx = (
            batch_indices.detach().cpu().tolist() if batch_indices is not None else None
        )
        for i_n, s in enumerate(slots):
            if s <= 0:
                continue
            bos, eos = qsl[i_n], qsl[i_n + 1]
            if eos <= bos:
                continue
            live_cs = conv_state_view[s].transpose(0, 1)  # (3, dim)
            sh_cs = sh[s]  # (3, dim)
            cs_diff = int(
                (live_cs.view(torch.int16) != sh_cs.view(torch.int16)).sum().item()
            )
            if cs_diff > 0 and self._dbg_mismatches < 25:
                self._dbg_mismatches += 1
                mad = float((live_cs.float() - sh_cs.float()).abs().max().item())
                print(
                    f"[GDN_DEF_CONV_DEBUG] EAGER_PRE_CS_MISMATCH step={self._dbg_step} "
                    f"L={li} i_n={i_n} slot={s} bidx={bidx} qsl={qsl} cs_bitdiffs={cs_diff} mad={mad:.4e}",
                    flush=True,
                )
            # Compute reference conv1d+silu on live_cs + x_in[bos:eos]
            c0, c1, c2 = live_cs[0], live_cs[1], live_cs[2]
            w0, w1, w2, w3 = weight[:, 0], weight[:, 1], weight[:, 2], weight[:, 3]
            for t in range(bos, eos):
                xt = x_in[t]
                acc = (
                    bias.float()
                    if bias is not None
                    else torch.zeros_like(xt, dtype=torch.float32)
                )
                acc = acc + (c0 * w0).float()
                acc = acc + (c1 * w1).float()
                acc = acc + (c2 * w2).float()
                acc = acc + (xt * w3).float()
                c0, c1, c2 = c1, c2, xt
                if silu_act:
                    acc = acc / (1.0 + torch.exp(-acc))
                ref_t = acc.to(out_def.dtype)
                bd = int(
                    (out_def[t].view(torch.int16) != ref_t.view(torch.int16))
                    .sum()
                    .item()
                )
                if bd > 0 and self._dbg_mismatches < 25:
                    self._dbg_mismatches += 1
                    mad = float((out_def[t].float() - ref_t.float()).abs().max().item())
                    print(
                        f"[GDN_DEF_CONV_DEBUG] EAGER_OUT_MISMATCH step={self._dbg_step} "
                        f"L={li} i_n={i_n} t={t - bos} slot={s} bitdiffs={bd} mad={mad:.4e}",
                        flush=True,
                    )

    def _debug_verify_commit(
        self,
        num_reqs: int,
        num_accepted_tokens_gpu: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_computed_tokens_gpu: torch.Tensor | None,
    ) -> None:
        # A partial setup cannot verify a commit; fail before reading buffers.
        assert self.pending_num_reqs is not None
        assert self.saved_batch_idx is not None
        assert self.saved_num_toks is not None
        assert self.saved_slot is not None
        assert self.deferred_buf is not None
        self._dbg_step += 1
        pending = int(self.pending_num_reqs.item())
        if pending <= 0:
            return
        n_chk = min(pending, num_reqs, self.max_reqs)
        idx_map_list = idx_mapping.detach().cpu().tolist()
        acc_all = num_accepted_tokens_gpu.detach().cpu().tolist()
        comp_all = (
            num_computed_tokens_gpu.detach().cpu().tolist()
            if num_computed_tokens_gpu is not None
            else None
        )
        bidx_list = self.saved_batch_idx[:n_chk].detach().cpu().tolist()
        toks_list = self.saved_num_toks[:n_chk].detach().cpu().tolist()
        slots0 = self.saved_slot[0, :n_chk].detach().cpu().tolist()
        slots4 = (
            self.saved_slot[6, :n_chk].detach().cpu().tolist()
            if self.num_layers > 6
            else []
        )
        if self._dbg_step <= 15:
            acc_for_b = [
                acc_all[idx_map_list[b]]
                if 0 <= b < len(idx_map_list) and idx_map_list[b] >= 0
                else -1
                for b in bidx_list
            ]
            print(
                f"[GDN_DEF_CONV_DEBUG] commit step={self._dbg_step} pending={pending} "
                f"num_reqs={num_reqs} slots0={slots0} slots4={slots4} "
                f"bidx={bidx_list} toks={toks_list} acc={acc_for_b} idx_map={idx_map_list}",
                flush=True,
            )
        for li, sh in self._dbg_shadow_3.items():
            cv = self._dbg_conv_views[li]
            slots_l = self.saved_slot[li, :n_chk].detach().cpu().tolist()
            for i_n in range(n_chk):
                s = slots_l[i_n]
                b = bidx_list[i_n]
                max_t = toks_list[i_n]
                if s <= 0 or b < 0 or b >= len(idx_map_list):
                    continue
                r = idx_map_list[b]
                if r < 0:
                    continue
                acc = min(acc_all[r], max_t)
                if acc <= 0:
                    continue
                self._dbg_checked_reqs += 1
                # 1. Check h1, h2 that the forward kernel read from conv_state[s]
                buf_row = self.deferred_buf[li, i_n]  # (max_slots, dim)
                h12_diff = int(
                    (buf_row[0:2].view(torch.int16) != sh[s, 1:3].view(torch.int16))
                    .sum()
                    .item()
                )
                if h12_diff > 0 and self._dbg_mismatches < 25:
                    self._dbg_mismatches += 1
                    mad = float(
                        (buf_row[0:2].float() - sh[s, 1:3].float()).abs().max().item()
                    )
                    comp_v = comp_all[r] if comp_all is not None else -1
                    print(
                        f"[GDN_DEF_CONV_DEBUG] H12_MISMATCH step={self._dbg_step} L={li} "
                        f"i_n={i_n} slot={s} bidx={b} r={r} acc={acc}/{max_t} comp={comp_v} "
                        f"bitdiffs={h12_diff} mad={mad:.4e}",
                        flush=True,
                    )
                # 2. Expected next 3-slot state from shadow [h1, h2] + raw x[0..max_t-1]
                expected_next = buf_row[acc - 1 : acc + 2]  # (3, dim)
                live_after = cv[s].transpose(0, 1)  # (3, dim)
                cmt_diff = int(
                    (live_after.view(torch.int16) != expected_next.view(torch.int16))
                    .sum()
                    .item()
                )
                if cmt_diff > 0 and self._dbg_mismatches < 25:
                    self._dbg_mismatches += 1
                    mad = float(
                        (live_after.float() - expected_next.float()).abs().max().item()
                    )
                    print(
                        f"[GDN_DEF_CONV_DEBUG] COMMIT_MISMATCH step={self._dbg_step} L={li} "
                        f"i_n={i_n} slot={s} bidx={b} r={r} acc={acc}/{max_t} "
                        f"bitdiffs={cmt_diff} mad={mad:.4e}",
                        flush=True,
                    )
                # Advance shadow
                sh[s].copy_(live_after)
        if self._dbg_step % 50 == 0:
            print(
                f"[GDN_DEF_CONV_DEBUG] summary step={self._dbg_step} "
                f"checked={self._dbg_checked_reqs} mismatches={self._dbg_mismatches}",
                flush=True,
            )


_DEFERRED_GDN_CONV = _DeferredGDNConvState()


def attach_mamba_ctx_to_deferred_conv(
    mamba_ctx: Any,
    static_forward_context: dict[str, Any] | None = None,
    max_num_reqs: int = 32,
    num_spec_tokens: int = 4,
    kv_cache_config: Any = None,
    block_tables: Any = None,
) -> None:
    _DEFERRED_GDN_CONV.attach_mamba_ctx(
        mamba_ctx,
        static_forward_context=static_forward_context,
        max_num_reqs=max_num_reqs,
        num_spec_tokens=num_spec_tokens,
        kv_cache_config=kv_cache_config,
        block_tables=block_tables,
    )


def run_deferred_spec_conv1d(
    x: torch.Tensor,
    conv_state_view: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: bool | str | None,
    conv_state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    batch_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    return _DEFERRED_GDN_CONV.run_spec_conv1d(
        x=x,
        conv_state_view=conv_state_view,
        weight=weight,
        bias=bias,
        activation=activation,
        conv_state_indices=conv_state_indices,
        query_start_loc=query_start_loc,
        batch_indices=batch_indices,
    )


def commit_deferred_gdn_conv_states(
    num_reqs: int,
    num_accepted_tokens_gpu: torch.Tensor,
    idx_mapping: torch.Tensor,
    num_computed_tokens_gpu: torch.Tensor | None = None,
) -> None:
    if gdn_deferred_conv_enabled():
        _DEFERRED_GDN_CONV.commit(
            num_reqs,
            num_accepted_tokens_gpu,
            idx_mapping,
            num_computed_tokens_gpu=num_computed_tokens_gpu,
        )


def get_gdn_deferred_conv_mask(mamba_ctx: Any) -> torch.Tensor | None:
    if not gdn_deferred_conv_enabled():
        return None
    if mamba_ctx is not None:
        m = getattr(mamba_ctx, "_gdn_deferred_conv_mask", None)
        if m is not None:
            return m
    return _DEFERRED_GDN_CONV.gdn_conv_state_mask


def get_conv_committed_req_mask() -> torch.Tensor | None:
    if not gdn_deferred_conv_enabled():
        return None
    return _DEFERRED_GDN_CONV.conv_committed_req_mask


def clear_conv_committed_req_mask() -> None:
    if _DEFERRED_GDN_CONV.conv_committed_req_mask is not None:
        _DEFERRED_GDN_CONV.conv_committed_req_mask.zero_()


def debug_on_non_spec_conv1d(
    conv_state_view: torch.Tensor,
    weight: torch.Tensor,
    indices: torch.Tensor | None,
    tag: str,
) -> None:
    if gdn_deferred_conv_debug_enabled():
        _DEFERRED_GDN_CONV.debug_on_non_spec_conv1d(
            conv_state_view, weight, indices, tag
        )


def debug_on_precopy(
    mamba_ctx: Any,
    num_reqs: int,
    dst_col_gpu: torch.Tensor,
    src_col_gpu: torch.Tensor,
    token_bias_gpu: torch.Tensor,
    idx_mapping: torch.Tensor,
) -> None:
    if gdn_deferred_conv_debug_enabled():
        _DEFERRED_GDN_CONV.debug_on_precopy(
            mamba_ctx, num_reqs, dst_col_gpu, src_col_gpu, token_bias_gpu, idx_mapping
        )
