# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable
from dataclasses import dataclass, replace

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.spec_decode.dynamic.utils import (
    adaptive_k_enabled,
    build_dynamic_sd_schedule_lookup,
    dynamic_sd_graph_pruning_enabled,
    get_adaptive_k_config,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
    prepare_inputs_to_capture,
)
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.utils import AttentionGroup


@dataclass(frozen=True)
class SpeculatorBatchDescriptor(BatchExecutionDescriptor):
    num_speculative_tokens: int = 0


class SpeculatorCudaGraphManager(CudaGraphManager):
    """CudaGraphManager for draft prefill and decode.

    Builds fresh dummy inputs and attention metadata for every warmup and
    capture pass so that the contents of the shared persistent buffers
    (e.g. query_start_loc, seq_lens, FA3 scheduler metadata) always match
    the batch descriptor being captured. Reusing metadata built during an
    earlier capture would execute kernels with stale buffer contents.
    """

    def specialize_spec_tokens(
        self, desc: BatchExecutionDescriptor, num_speculative_tokens: int
    ) -> BatchExecutionDescriptor:
        if desc.cg_mode != CUDAGraphMode.FULL or desc in self.graphs:
            return desc
        desc = SpeculatorBatchDescriptor(
            **vars(desc), num_speculative_tokens=num_speculative_tokens
        )
        return (
            desc if desc in self.graphs else replace(desc, cg_mode=CUDAGraphMode.NONE)
        )

    def capture(
        self,
        forward_fn: Callable,
        model_state: ModelState,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        progress_bar_desc: str = "Capturing CUDA graphs",
        specialize_spec_tokens: bool = False,
        slot_mappings_buffer: torch.Tensor | None = None,
    ) -> None:
        if specialize_spec_tokens:
            speculative_config = self.vllm_config.speculative_config
            assert speculative_config is not None
            dense_schedule = build_dynamic_sd_schedule_lookup(
                speculative_config.num_speculative_tokens_per_batch_size,
                vllm_max_batch_size=self.max_num_reqs,
                vllm_num_speculative_tokens=self.vllm_config.num_speculative_tokens,
            )
            prune_sd_cg = dynamic_sd_graph_pruning_enabled()
            adapt_tiers: tuple[int, ...] = ()
            adapt_max_bs = 0
            if adaptive_k_enabled() and self.vllm_config.num_speculative_tokens >= 2:
                adapt_tiers, adapt_max_bs, *_ = get_adaptive_k_config(
                    self.vllm_config.num_speculative_tokens
                )
            spec_ks = sorted(
                (set(dense_schedule) | set(adapt_tiers)) - {0, 1}, reverse=True
            )
            max_bs_by_k: dict[int, int] = {}
            min_bs_by_k: dict[int, int] = {}
            if prune_sd_cg:
                for bs, ns in enumerate(dense_schedule[1:], 1):
                    if bs > max_bs_by_k.get(ns, 0):
                        max_bs_by_k[ns] = bs
                    if ns not in min_bs_by_k:
                        min_bs_by_k[ns] = bs
                for ak in adapt_tiers:
                    if adapt_max_bs > max_bs_by_k.get(ak, 0):
                        max_bs_by_k[ak] = adapt_max_bs
                    min_bs_by_k[ak] = 1
            new_capture_descs = {}
            for mode, descs in self._capture_descs.items():
                cap_by_k: dict[int, int] | None = None
                floor_by_k: dict[int, int] | None = None
                if prune_sd_cg and mode == CUDAGraphMode.FULL:
                    cap_by_k = {}
                    floor_by_k = {}
                    for k in spec_ks:
                        max_bs = max_bs_by_k.get(k, self.max_num_reqs)
                        ge_sizes = [
                            d.num_tokens for d in descs if d.num_tokens >= max_bs
                        ]
                        cap_by_k[k] = min(ge_sizes) if ge_sizes else max_bs
                        # For decode s2..sk, k_next is chosen from current bs directly,
                        # so bs_cap < min_bs_by_k[k] is strictly unreachable.
                        floor_by_k[k] = min_bs_by_k.get(k, 1)
                new_capture_descs[mode] = [
                    SpeculatorBatchDescriptor(**vars(desc), num_speculative_tokens=k)
                    for desc in descs
                    for k in spec_ks
                    if cap_by_k is None
                    or (floor_by_k[k] <= desc.num_tokens <= cap_by_k[k])
                ]
            self._capture_descs = new_capture_descs

        def create_forward_fn(
            desc: BatchExecutionDescriptor,
        ) -> Callable[[CUDAGraphMode], None]:
            num_tokens = desc.num_tokens
            num_reqs = desc.num_reqs or min(num_tokens, self.max_num_reqs)
            num_tokens_across_dp = (
                torch.full((self.dp_size,), num_tokens, dtype=torch.int32, device="cpu")
                if self.dp_size > 1
                else None
            )
            attn_metadata, slot_mappings = prepare_inputs_to_capture(
                num_reqs,
                num_tokens,
                model_state,
                input_buffers,
                block_tables,
                attn_groups,
                kv_cache_config,
                full_cudagraph=desc.cg_mode == CUDAGraphMode.FULL,
                max_query_len=desc.max_query_len or desc.uniform_token_count,
                slot_mappings_buffer=slot_mappings_buffer,
            )

            forward_kwargs = {}
            if self.decode_query_len == 1:
                forward_kwargs["num_speculative_steps"] = (
                    desc.num_speculative_tokens
                    if isinstance(desc, SpeculatorBatchDescriptor)
                    else self.vllm_config.num_speculative_tokens
                )
            return lambda cg_mode: forward_fn(
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cg_mode,
                **forward_kwargs,
            )

        super().capture(create_forward_fn, progress_bar_desc)
