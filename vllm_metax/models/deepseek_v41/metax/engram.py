# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MetaX Engram tables for DeepSeek V4.1.

vLLM 0.32 implements the FP8 Engram path (E4M3 rows with UE8M0 block scales)
plus the host-offload / DP-shared storage helpers in
``vllm_metax.models.deepseek_v41.common.engram``. MACA runs the INT8 (W4A8)
checkpoints, whose n-gram tables ship INT8 rows with one FP32 block scale per
32 columns, so this module subclasses the upstream classes and swaps only the
table layout and the lookup. Prefetch streams, DP gathering, huge pages and
the WKV path stay upstream.
"""

import os
import platform

import torch

from vllm.config import get_current_vllm_config
from vllm.distributed import (
    get_engram_dp_group,
    get_engram_dp_size,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
)
from vllm.distributed.device_communicators.shm_broadcast import (
    SHM_PATH,
    check_shm_free_space,
)
from vllm.logger import init_logger
from vllm_metax.models.deepseek_v41.common.engram import (
    DPSharedEngramStorage,
    EngramLayout,
    ParallelEngramEmbedding,
    _allocate_huge_page_storage,
    _gather_engram_rows,
    can_share_engram_tables,
    gather_engram_hashes,
)
from vllm_metax.models.deepseek_v41.common.engram import Engram as BaseEngram
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.triton_utils import tl, triton

import vllm_metax.envs as mx_envs

from vllm_metax.model_executor.layers.online_rotation import (
    build_rotation,
    get_online_rotation_module_config,
)
from vllm_metax.model_executor.kernels.online_rotate import fused_engram_gate
from vllm.platforms import current_platform

logger = init_logger(__name__)

# On MetaX C550 (8-GPU MCCL), AllGather falls back to RING_SIMPLE above ~16 MiB
# (5.8 ms for 48 MiB embed, 14.0 ms for 200 MiB wkv), while AllReduce uses FC8
# up to 160 MiB (0.44 ms for 48 MiB, 1.29 ms for 160 MiB) and AllToAll runs in
# ~0.20 ms for 25 MiB/rank. Keep small tensors (all decode steps) on stock AG.
_MACA_ENGRAM_AG_AR_MIN_BYTES = 16 * 1024 * 1024
_MACA_ENGRAM_AR_FC8_MAX_BYTES = 160 * 1024 * 1024
_KERNEL_THP_SUPPORTED: bool | None = None
_KERNEL_MADV_COLLAPSE_SUPPORTED: bool | None = None


def _is_kernel_madv_collapse_supported() -> bool:
    """MADV_COLLAPSE (25) was added in Linux 6.1."""
    global _KERNEL_MADV_COLLAPSE_SUPPORTED
    if _KERNEL_MADV_COLLAPSE_SUPPORTED is not None:
        return _KERNEL_MADV_COLLAPSE_SUPPORTED
    try:
        parts = platform.release().split(".", 2)
        major, minor = int(parts[0]), int(parts[1].split("-", 1)[0])
        _KERNEL_MADV_COLLAPSE_SUPPORTED = (major, minor) >= (6, 1)
    except (IndexError, ValueError):
        _KERNEL_MADV_COLLAPSE_SUPPORTED = False
    return _KERNEL_MADV_COLLAPSE_SUPPORTED


def _is_kernel_thp_supported() -> bool:
    global _KERNEL_THP_SUPPORTED
    if _KERNEL_THP_SUPPORTED is not None:
        return _KERNEL_THP_SUPPORTED
    try:
        with open("/sys/kernel/mm/transparent_hugepage/enabled") as f:
            _KERNEL_THP_SUPPORTED = "[never]" not in f.read()
    except OSError:
        _KERNEL_THP_SUPPORTED = False
    return _KERNEL_THP_SUPPORTED


def _is_maca_engram_thp_enabled(use_thp: bool) -> bool:
    """Enable MADV_HUGEPAGE on MACA by default when the host kernel allows THP.

    The 195 GiB CPU-offloaded Engram tables thrash 4 KB TLBs across PCIe UVA
    reads and cause >2.5x cross-rank skew during prefill. 2 MiB huge pages
    increase TLB reach 512x; set ``KERNVANE_C550_ENGRAM_THP=0`` to opt out.
    """
    if use_thp:
        return True
    if not current_platform.is_maca():
        return False
    raw = os.environ.get("KERNVANE_C550_ENGRAM_THP", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return _is_kernel_thp_supported()


def _is_maca_fast_engram_comm_enabled() -> bool:
    return (
        current_platform.is_maca()
        and os.environ.get("KERNVANE_C550_FAST_ENGRAM_COMM", "1") == "1"
    )


def _all_reduce_chunked_fc8(tensor: torch.Tensor, group) -> None:
    """In-place AllReduce chunked along dim 0 to stay within MCCL FC8 <=160 MiB."""
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes <= _MACA_ENGRAM_AR_FC8_MAX_BYTES or tensor.ndim == 0:
        torch.distributed.all_reduce(tensor, group=group)
        return
    row_bytes = tensor[0].numel() * tensor.element_size()
    max_rows = max(1, _MACA_ENGRAM_AR_FC8_MAX_BYTES // row_bytes)
    num_rows = tensor.shape[0]
    for start in range(0, num_rows, max_rows):
        torch.distributed.all_reduce(tensor[start : start + max_rows], group=group)


def _tp_all_gather_engram_maca(local: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Exact TP AllGather along `dim` using FC8 AllReduce above 16 MiB on MACA."""
    tp_size = get_tensor_model_parallel_world_size()
    if tp_size <= 1:
        return local
    full_bytes = local.numel() * local.element_size() * tp_size
    if (
        not _is_maca_fast_engram_comm_enabled()
        or not local.is_cuda
        or dim != 1
        or local.ndim != 3
        or full_bytes <= _MACA_ENGRAM_AG_AR_MIN_BYTES
    ):
        return tensor_model_parallel_all_gather(local, dim=dim)
    tp_rank = get_tensor_model_parallel_rank()
    tp_group = get_tp_group()
    t, local_h, d = local.shape
    full = torch.zeros((t, tp_size, local_h, d), dtype=local.dtype, device=local.device)
    full[:, tp_rank].copy_(local)
    _all_reduce_chunked_fc8(full, tp_group.device_group)
    return full.view(t, tp_size * local_h, d)


@triton.jit(
    do_not_specialize=[
        "vocab_start",
        "vocab_end",
        "num_rows",
        "ids_stride_t",
        "ids_stride_h",
        "GRID",
    ]
)
def _engram_lookup_kernel_int8(
    weight,
    scales,
    ids,
    out,
    vocab_start,
    vocab_end,
    num_rows,
    ids_stride_t,
    ids_stride_h,
    HEAD_START: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    TOTAL_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    QUANT_BLOCK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    GRID,
):
    """Gather INT8 rows, apply their FP32 block scales, write BF16.

    Same shape/grid contract as the upstream FP8 lookup; only the
    dequantization differs (INT8 values times FP32 block scales instead of
    E4M3 times decoded UE8M0 exponents). Only this rank's heads are read;
    padded heads write zeros for the all-gather. ``weight``/``scales`` may
    address pinned host memory through UVA.
    """
    cols = tl.arange(0, DIM)
    scale_cols = cols // QUANT_BLOCK
    for base in tl.range(tl.program_id(0) * BLOCK_R, num_rows, GRID * BLOCK_R):
        rows = base + tl.arange(0, BLOCK_R)
        valid = rows < num_rows
        head = HEAD_START + rows % LOCAL_HEADS
        token = (rows // LOCAL_HEADS).to(tl.int64)
        index = tl.load(
            ids + token * ids_stride_t + head * ids_stride_h,
            mask=valid & (head < TOTAL_HEADS),
            other=-1,
        ).to(tl.int64)
        owned = valid & (head < TOTAL_HEADS)
        owned &= (index >= vocab_start) & (index < vocab_end)
        local = tl.where(owned, index - vocab_start, 0)
        values = tl.load(
            weight + local[:, None] * DIM + cols[None, :],
            mask=owned[:, None],
            other=0,
        )
        scale = tl.load(
            scales + local[:, None] * (DIM // QUANT_BLOCK) + scale_cols[None, :],
            mask=owned[:, None],
            other=0.0,
        )
        tl.store(
            out + rows[:, None] * DIM + cols[None, :],
            (values.to(tl.float32) * scale).to(tl.bfloat16),
            mask=valid[:, None],
        )


class MacaInt8DPSharedEngramStorage(DPSharedEngramStorage):
    """DP-shared host tables with INT8 rows and FP32 block scales.

    Reuses the upstream allocation, ``cudaHostRegister`` and finalizer code;
    only the byte layout of the single shared mapping differs from the FP8
    tables.
    """

    def __init__(self, num_rows: int, dim: int, block_size: int, group) -> None:
        self.group = group
        weight_bytes = num_rows * dim
        scale_bytes = num_rows * (dim // block_size) * 4
        num_bytes = weight_bytes + scale_bytes

        def split_table(table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            weight = table[:weight_bytes].view(torch.int8).view(-1, dim)
            scales = (
                table[weight_bytes:].view(torch.float32).view(-1, dim // block_size)
            )
            return weight, scales

        views = None
        if current_platform.is_cuda():
            from vllm_metax.models.deepseek_v41.metax.ops import engram_host_table

            views = engram_host_table.share_host_table(num_bytes, group)
        self.huge_pages = views is not None
        host, gpu = views or self._allocate_shm(num_bytes)
        self.weight, self.weight_scale_inv = split_table(host)
        self._views: tuple[torch.Tensor, torch.Tensor] = split_table(gpu)


class MacaInt8EngramEmbedding(ParallelEngramEmbedding):
    """Engram tables for the W4A8 checkpoints: INT8 rows + FP32 block scales.

    The W4A8 export ships ``engram.embed.weight`` (INT8) plus
    ``engram.embed.weight_scale`` (one FP32 scale per 32 columns). The check
    keeps the upstream ``weight_scale_inv`` parameter name; the checkpoint key
    is routed to it by ``weights_mapper_patch`` in the companion patch module.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.cpu_offload and hasattr(self.weight_scale_inv, "dummy_weight_value"):
            # Upstream fills the UE8M0 byte for scale 1.0 (127); these tables
            # store FP32 scales, whose identity is 1.0.
            self.weight_scale_inv.dummy_weight_value = 1.0

    def _allocate_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        scale_dim = self.dim // self.block_size
        if self.dp_shared_memory:
            group = get_engram_dp_group()
            assert group is not None
            storage = MacaInt8DPSharedEngramStorage(
                self.part_num_embeddings, self.dim, self.block_size, group
            )
            self._shared_memory = storage
            self._weight_loader = storage.load_weight
            return storage.weight, storage.weight_scale_inv
        if not self.cpu_offload:
            return (
                torch.empty(self.part_num_embeddings, self.dim, dtype=torch.int8),
                torch.empty(self.part_num_embeddings, scale_dim, dtype=torch.float32),
            )
        if _is_maca_engram_thp_enabled(self.use_thp):
            weight_bytes = self.part_num_embeddings * self.dim
            packed = _allocate_huge_page_storage(
                weight_bytes + self.part_num_embeddings * scale_dim * 4
            )
            if packed is not None:
                self._packed = packed
                return (
                    packed[:weight_bytes].view(torch.int8).view(-1, self.dim),
                    packed[weight_bytes:].view(torch.float32).view(-1, scale_dim),
                )
        # Model initialization may be inside a CUDA device context.
        return (
            torch.empty(
                self.part_num_embeddings,
                self.dim,
                dtype=torch.int8,
                device="cpu",
                pin_memory=True,
            ),
            torch.empty(
                self.part_num_embeddings,
                scale_dim,
                dtype=torch.float32,
                device="cpu",
                pin_memory=True,
            ),
        )

    def lookup(
        self, indices: torch.Tensor, out: torch.Tensor, background: bool = False
    ) -> None:
        """Look up local heads into BF16 rows.

        ``out`` may only be BF16: the packed FP8 path (``EngramBatch``, which
        hands ``uint8`` rows to a FlashInfer MXFP8 WKV) is FP8-only and is
        disabled on MACA because it needs fused MXFP8 query quantization.
        """
        if out.dtype != torch.bfloat16:
            raise NotImplementedError(
                "INT8 Engram tables can only be gathered as BF16 rows; the "
                "packed FP8 EngramBatch path requires an FP8 checkpoint."
            )
        rows = indices.shape[0] * self.part_n_hash_cols
        if not rows:
            return
        weight, scales = self._storage()
        # The table dwarfs TLB reach, so a persistent grid near the SM count
        # beats one program per row; halve it to leave SMs for the main stream.
        tiles = triton.cdiv(rows, 16)
        grid = min(tiles, self._num_sms // 2 if background else self._num_sms)
        _engram_lookup_kernel_int8[(grid,)](
            weight,
            scales,
            indices,
            out,
            self.vocab_start_idx,
            self.vocab_end_idx,
            rows,
            indices.stride(0),
            indices.stride(1),
            HEAD_START=self.head_start,
            LOCAL_HEADS=self.part_n_hash_cols,
            TOTAL_HEADS=self.n_hash_cols,
            DIM=self.dim,
            QUANT_BLOCK=self.block_size,
            BLOCK_R=16,
            GRID=grid,
        )

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """Override TP gather to use FC8 AllReduce for large prefill chunks."""
        num_tokens = indices.shape[0]
        if self.dp_size > 1:
            indices = gather_engram_hashes(indices)
        out = torch.empty(
            (indices.shape[0], self.part_n_hash_cols, self.dim),
            dtype=torch.bfloat16,
            device=indices.device,
        )
        self.lookup(indices, out)
        if self.dp_size > 1:
            out = _gather_engram_rows(out, num_tokens)
        if self.tp_size > 1:
            out = _tp_all_gather_engram_maca(out, dim=1)
        return out[:, : self.n_hash_cols]


def maca_can_share_engram_tables(layout: EngramLayout, block_size: int = 32) -> bool:
    """Whether co-located DP replicas exist and /dev/shm can hold the tables.

    Same contract as the upstream check, but the INT8 tables store FP32 block
    scales (4 bytes per 32 columns) instead of UE8M0 bytes.
    """
    if current_platform.supports_fp8():
        return can_share_engram_tables(layout, block_size)
    if get_engram_dp_size() == 1:
        logger.warning_once(
            "Engram DP replicas are not co-located on one node; "
            "storing the offloaded tables per rank instead of sharing them."
        )
        return False
    num_bytes = sum(layout.num_embeddings) * (
        layout.head_dim + (layout.head_dim // block_size) * 4
    )
    group = get_engram_dp_group()
    assert group is not None
    # Only the leader allocates, so every replica follows its check.
    error = None
    if group.rank_in_group == 0:
        if not os.path.isdir(SHM_PATH):
            error = f"{SHM_PATH} is not mounted"
        else:
            try:
                check_shm_free_space(num_bytes, allocation_name="Engram tables")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
    error = group.broadcast_object(error)
    if error is not None:
        logger.warning_once(
            "Sharding the offloaded Engram tables across DP replicas: %s", error
        )
    return error is None


class MacaEngram(BaseEngram):
    """Upstream Engram with the checkpoint's n-gram table dtype."""

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None,
        layout: EngramLayout,
        layer_hash_index: int,
        use_sequence_parallel: bool,
        prefix: str,
        prefetch_stream: torch.cuda.Stream | None = None,
    ) -> None:
        super().__init__(
            config,
            quant_config,
            layout,
            layer_hash_index,
            use_sequence_parallel,
            prefix,
            prefetch_stream,
        )

        layer_id = layout.layer_ids[layer_hash_index]
        rotation_name = f"model.layers.{layer_id}.engram.global_rotation"
        rotation_config = get_online_rotation_module_config(config, rotation_name)

        if rotation_config is not None:
            self.global_rotation = build_rotation(rotation_config)
        elif not hasattr(self, "global_rotation"):
            self.global_rotation = None
        self._has_prepared_embeddings = False

    def prepare_embeddings(self, hash_ids: torch.Tensor) -> None:
        self._has_prepared_embeddings = True
        super().prepare_embeddings(hash_ids)

    def _create_embedding(
        self, layout: EngramLayout, layer_hash_index: int
    ) -> ParallelEngramEmbedding:
        engram_config = get_current_vllm_config().engram_config
        assert engram_config is not None
        use_fp8 = current_platform.supports_fp8()
        embedding_cls = ParallelEngramEmbedding if use_fp8 else MacaInt8EngramEmbedding
        logger.info_once(
            "Engram n-gram tables use %s ",
            embedding_cls.__name__,
        )
        return embedding_cls(
            layout.num_embeddings[layer_hash_index],
            layout.head_dim,
            tuple(size for order in layout.primes[layer_hash_index] for size in order),
            cpu_offload=engram_config.cpu_offload,
            dp_shared_memory=bool(engram_config.dp_shared_memory),
            use_thp=engram_config.use_thp,
        )

    def embed(self, hash_ids: torch.Tensor) -> torch.Tensor:
        if self.embed_tokens.tp_size > 1 and not self.use_sequence_parallel:
            rows = self._ready_rows(hash_ids.shape[0])
            rows = _tp_all_gather_engram_maca(rows, dim=1)
            return rows[:, : self.embed_tokens.n_hash_cols]
        return super().embed(hash_ids)

    def _forward_rotated_a2a_fc8(
        self,
        hidden_states: torch.Tensor,
        emb: torch.Tensor,
        token_mask: torch.Tensor | None,
        gate_input: torch.Tensor | None,
    ) -> torch.Tensor:
        """Replace 200 MiB wkv AllGather with AllToAll(25 MiB) + sharded gate
        + FC8 AllReduce(160 MiB) for large prefill chunks on MetaX C550."""
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        tp_group = get_tp_group()
        num_tokens = hidden_states.shape[0]

        wkv_in = emb.flatten(-2)
        bias = self.wkv.bias if not self.wkv.skip_bias_add else None
        assert self.wkv.quant_method is not None
        kv_local = self.wkv.quant_method.apply(self.wkv, wkv_in, bias)
        if isinstance(kv_local, tuple):
            kv_local = kv_local[0]

        chunk = (num_tokens + tp_size - 1) // tp_size
        t_pad = chunk * tp_size
        local_cols = kv_local.shape[-1]
        if t_pad > num_tokens:
            kv_pad = torch.zeros(
                (t_pad, local_cols),
                dtype=kv_local.dtype,
                device=kv_local.device,
            )
            kv_pad[:num_tokens].copy_(kv_local)
        else:
            kv_pad = kv_local.contiguous()

        kv_send = kv_pad.view(tp_size, chunk, local_cols)
        kv_recv = torch.empty_like(kv_send)
        torch.distributed.all_to_all_single(
            kv_recv, kv_send, group=tp_group.device_group
        )
        kv_shard = kv_recv.transpose(0, 1).contiguous().view(chunk, -1)
        if kv_shard.dtype not in (torch.bfloat16, torch.float32):
            kv_shard = kv_shard.to(torch.bfloat16)

        start = tp_rank * chunk
        end = min(start + chunk, num_tokens)
        local_n = max(0, end - start)

        out_full = torch.zeros_like(hidden_states)
        if local_n > 0:
            hs_local = hidden_states[start:end].contiguous()
            gi_local = (
                gate_input[start:end].contiguous() if gate_input is not None else None
            )
            out_local = fused_engram_gate(
                hs_local,
                kv_shard[:local_n].contiguous(),
                self.q_weight,
                self.k_weight,
                self.eps,
                self.clamp_value,
                gate_input=gi_local,
            )
            if token_mask is not None:
                out_local = torch.where(
                    token_mask[start:end].view(-1, 1, 1), out_local, hs_local
                )
            out_full[start:end].copy_(out_local)

        _all_reduce_chunked_fc8(out_full, tp_group.device_group)
        return out_full

    def forward(
        self,
        hidden_states: torch.Tensor,
        hash_ids: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        gate_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if getattr(self, "global_rotation", None) is None and gate_input is None:
            return super().forward(hidden_states, hash_ids, token_mask)

        # Use the prefetched staged rows + FC8 AllReduce path when
        # prepare_embeddings() ran this step (the normal decoder path); fall
        # back to direct embed_tokens() only for standalone direct calls.
        emb = (
            self.embed(hash_ids)
            if getattr(self, "_has_prepared_embeddings", False)
            else self.embed_tokens(hash_ids)
        )
        tp_size = get_tensor_model_parallel_world_size()
        num_tokens = hidden_states.shape[0]
        full_wkv_bytes = (
            num_tokens * (self.hc_mult + 1) * self.dim * hidden_states.element_size()
        )
        if (
            tp_size > 1
            and not self.use_sequence_parallel
            and _is_maca_fast_engram_comm_enabled()
            and hidden_states.is_cuda
            and num_tokens > 0
            and num_tokens == hash_ids.shape[0]
            and getattr(self.wkv, "gather_output", False)
            and self.wkv.quant_method is not None
            and full_wkv_bytes > _MACA_ENGRAM_AG_AR_MIN_BYTES
        ):
            return self._forward_rotated_a2a_fc8(
                hidden_states, emb, token_mask, gate_input
            )

        wkv_out = self.wkv(emb.flatten(-2))
        kv = wkv_out[0] if isinstance(wkv_out, tuple) else wkv_out

        if kv.dtype not in (torch.bfloat16, torch.float32):
            kv = kv.to(torch.bfloat16)
        kv = kv.contiguous()

        if gate_input is not None:
            gate_input = gate_input.contiguous()

        out = fused_engram_gate(
            hidden_states.contiguous(),
            kv,
            self.q_weight,
            self.k_weight,
            self.eps,
            self.clamp_value,
            gate_input=gate_input,
        )

        if token_mask is not None:
            out = torch.where(token_mask.view(-1, 1, 1), out, hidden_states)

        return out
