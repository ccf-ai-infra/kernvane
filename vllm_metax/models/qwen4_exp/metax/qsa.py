# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVIDIA QSA owner with Triton kernels."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import ClassVar, cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.config.cache import CacheDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import (
    set_default_quant_scales,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding, get_rope
from vllm_metax.models.qwen3_next import Qwen3NextAttention
from vllm_metax.models.qwen3_vl import mrope_positions_factor
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    kv_cache_dtype_str_to_dtype,
    nvfp4_kv_cache_full_dim,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImplBase,
    AttentionType,
    MultipleOf,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    SparseCacheRole,
    get_kv_quant_mode,
)

from vllm_metax import envs as metax_envs
from vllm_metax.models.qwen4_exp.common.qsa import (
    Qwen4ExpQSAMetadata,
    Qwen4ExpQSAMetadataBuilder,
)
from vllm_metax.models.qwen4_exp.common.qsa_indexer import (
    QSAIndexerMetadata,
    qsa_kv_cache_dtype,
)
from vllm_metax.models.qwen4_exp.metax import model
from vllm_metax.models.qwen4_exp.metax.ops.qsa_indexer import _TOPK_WORKSPACE_BYTES
from vllm_metax.models.qwen4_exp.metax.qsa_indexer import QSAIndexer


class Qwen4ExpQSAQKVIndexerLinear(MergedColumnParallelLinear):
    """Pack sharded Q/gate, K, V and replicated indexer Q/K in one GEMM."""

    tp_rank: int

    def __init__(
        self,
        qkv_proj: QKVParallelLinear,
        index_size: int,
        quant_config: QuantizationConfig | None,
    ) -> None:
        self.num_kv_head_replicas = qkv_proj.num_kv_head_replicas
        super().__init__(
            input_size=qkv_proj.input_size,
            output_sizes=[*qkv_proj.output_sizes, index_size * qkv_proj.tp_size],
            bias=False,
            params_dtype=qkv_proj.params_dtype,
            quant_config=quant_config,
            prefix=qkv_proj.prefix,
        )

    def _load_shard(
        self,
        loader: Callable[..., None],
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | tuple[int, ...] | None,
    ) -> None:
        tp_rank = cast(int, self.tp_rank)
        param_tp_rank = getattr(param, "tp_rank", None)
        if loaded_shard_id == 3:
            shard_rank = 0
        elif loaded_shard_id in (1, 2):
            shard_rank = tp_rank // self.num_kv_head_replicas
        else:
            shard_rank = tp_rank
        self.tp_rank = shard_rank
        if param_tp_rank is not None:
            param.tp_rank = shard_rank
        try:
            loader(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank

    def weight_loader(self, param, loaded_weight, loaded_shard_id=None) -> None:
        self._load_shard(super().weight_loader, param, loaded_weight, loaded_shard_id)

    def weight_loader_v2(self, param, loaded_weight, loaded_shard_id=None) -> None:
        self._load_shard(
            super().weight_loader_v2, param, loaded_weight, loaded_shard_id
        )

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        def remap_shards():
            for name, weight in weights:
                shard_id = getattr(weight, "shard_id", None)
                if isinstance(shard_id, str):
                    weight = weight.detach()
                    weight.shard_id = {"q": 0, "k": 1, "v": 2}[shard_id]
                yield name, weight

        return super().load_weights(remap_shards())


class Qwen4ExpQSABackend(AttentionBackend):
    """Full-attention backend used by the merged QSA owner."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    # fp8/fp8_e4m3: e4m3 bytes in a uint8 cache, written by reshape_and_cache
    # with the layer's per-tensor scales and dequantized on load inside the QSA
    # Triton kernel.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "nvfp4",
    ]

    # The owner writes K/V before calling the sparse attention implementation.
    forward_includes_kv_cache_update: bool = False

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """Pack K/V NVFP4 data (128B) + block-16 E4M3FN scales (16B) per side (288B/head)."""
        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_nvfp4:
            return spec
        return replace(
            spec,
            state_content_bytes=2 * nvfp4_kv_cache_full_dim(spec.head_size),
        )

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype is None or kv_cache_dtype in cls.supported_kv_cache_dtypes

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_TRITON"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # QSA consumes manager pages directly and does not use FA4 paged attention.
        return [MultipleOf(16)]

    @staticmethod
    def get_impl_cls() -> type[Qwen4ExpQSAImpl]:
        return Qwen4ExpQSAImpl

    @staticmethod
    def get_builder_cls() -> type[Qwen4ExpQSAMetadataBuilder]:
        return Qwen4ExpQSAMetadataBuilder

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        # NIXL transfers complete requests, including QSA circular scratch,
        # GDN recurrence and PLE history. Native local CPU OffloadingConnector
        # offloads prefix-cacheable KV blocks locally on the same node.
        # Layerwise/external connectors are not supported.
        from vllm.config import get_current_vllm_config

        from .pd import supports_qwen4_kv_connector

        try:
            config = get_current_vllm_config()
        except (AssertionError, RuntimeError):
            return False
        return supports_qwen4_kv_connector(config)


# Backward-compatible alias retained for legacy tests/callers.
Qwen4ExpQSAFlashAttentionBackend = Qwen4ExpQSABackend


class Qwen4ExpQSAImpl(AttentionImplBase[Qwen4ExpQSAMetadata]):
    """Run paged sparse GQA with the QSA Triton kernel."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        kv_cache_dtype: str,
    ) -> None:
        if kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3", "nvfp4"):
            raise NotImplementedError(
                "Qwen4Exp QSA requires a BF16, FP8-e4m3, or NVFP4 main KV cache"
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.supports_quant_query_input = False

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Scatter K/V using the same layout and scales as the fused writer."""
        if self.kv_cache_dtype == "nvfp4":
            from vllm_metax.models.qwen4_exp.metax.ops.qsa import (
                qsa_store_nvfp4_kv_cache,
            )

            side_dim = nvfp4_kv_cache_full_dim(self.head_size)
            key_cache, value_cache = kv_cache.transpose(1, 2).split(side_dim, dim=-1)
            qsa_store_nvfp4_kv_cache(
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
                k_scale=float(layer._k_scale_float),
                v_scale=float(layer._v_scale_float),
            )
            return
        if self.kv_cache_dtype in (
            "fp8",
            "fp8_e4m3",
        ) and not current_platform.has_device_capability(89):
            from vllm_metax.models.qwen4_exp.metax.ops.qsa import (
                qsa_store_fp8_kv_cache,
            )

            key_cache, value_cache = kv_cache.transpose(1, 2).split(
                self.head_size, dim=-1
            )
            qsa_store_fp8_kv_cache(
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
                k_scale=float(layer._k_scale_float),
                v_scale=float(layer._v_scale_float),
            )
            return
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        ops.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Qwen4ExpQSAMetadata,
        output: torch.Tensor,
        *,
        token_to_req: torch.Tensor,
        use_prefill_config: bool,
        output_gate: torch.Tensor,
        shared_decode_query_len: int = 0,
        mixed_decode_query_len: int = 0,
        mixed_decode_tokens: int = 0,
    ) -> torch.Tensor:
        """Run sparse attention over the owner's indexer-selected K/V rows."""
        num_tokens = attn_metadata.num_actual_tokens
        if num_tokens == 0:
            output.zero_()
            return output
        if num_tokens < output.shape[0]:
            output[num_tokens:].zero_()

        topk_buffer = getattr(layer, "topk_indices_buffer", None)
        if topk_buffer is None:
            raise RuntimeError("QSA owner did not provide its top-k buffer")
        logical_indices = topk_buffer[:num_tokens]
        token_to_req = token_to_req[:num_tokens]
        k_scale = v_scale = None
        if self.kv_cache_dtype == "nvfp4":
            side_dim = nvfp4_kv_cache_full_dim(self.head_size)
            key_cache, value_cache = kv_cache.transpose(1, 2).split(side_dim, dim=-1)
            k_scale = float(layer._k_scale_float)
            v_scale = float(layer._v_scale_float)
        else:
            key_cache, value_cache = kv_cache.transpose(1, 2).split(
                self.head_size, dim=-1
            )
            if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
                # The cache is allocated as uint8; on sm_89+ reinterpret as native
                # float8_e4m3fn, while on MetaX C500/C550 (sm < 8.9) keep uint8 for
                # the 5-op bit-exact FP8->FP16*2^-8 Triton decoder.
                if current_platform.has_device_capability(89):
                    key_cache = key_cache.view(torch.float8_e4m3fn)
                    value_cache = value_cache.view(torch.float8_e4m3fn)
                # Host-side per-tensor dequant scales (Python floats), as used by
                # other host-scale backends; folded into the kernel's scales.
                k_scale = float(layer._k_scale_float)
                v_scale = float(layer._v_scale_float)
        if query.dtype != torch.bfloat16 or key_cache.dtype not in (
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.uint8,
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires BF16 Q and BF16 or FP8-e4m3 (uint8) K/V"
            )

        if (
            use_prefill_config
            and self.kv_cache_dtype == "nvfp4"
            and num_tokens > 128
            and not torch.cuda.is_current_stream_capturing()
            and not torch.compiler.is_compiling()
            and os.environ.get("VLLM_METAX_QSA_HYBRID_PREFILL", "1") != "0"
        ):
            from vllm_metax.models.qwen4_exp.metax.ops.qsa_hybrid_prefill import (
                try_qsa_hybrid_nvfp4_prefill,
            )

            if try_qsa_hybrid_nvfp4_prefill(
                query[:num_tokens],
                key_cache,
                value_cache,
                logical_indices,
                attn_metadata,
                token_to_req,
                output[:num_tokens],
                k_scale=float(k_scale) if k_scale is not None else 1.0,
                v_scale=float(v_scale) if v_scale is not None else 1.0,
                softmax_scale=self.scale,
                output_gate=output_gate[:num_tokens],
                mixed_decode_query_len=mixed_decode_query_len,
                mixed_decode_tokens=mixed_decode_tokens,
            ):
                return output

        from .ops.qsa import qsa_sparse_paged_attention

        if (
            use_prefill_config
            and self.kv_cache_dtype == "nvfp4"
            and mixed_decode_tokens > 0
            and mixed_decode_tokens < num_tokens
            and mixed_decode_query_len >= 2
            and mixed_decode_tokens % mixed_decode_query_len == 0
            and not torch.cuda.is_current_stream_capturing()
            and not torch.compiler.is_compiling()
            and os.environ.get("VLLM_METAX_MIXED_QSA_SMALL", "1") != "0"
        ):
            # Split small mixed batches (e.g. 1(16)+7(6)=58 <= 128 where hybrid
            # prefill is skipped) so decode rows hit the C550 decode MMA path
            # while prefill rows stay on the exact prefill kernel.
            qsa_sparse_paged_attention(
                query[:mixed_decode_tokens],
                key_cache,
                value_cache,
                logical_indices[:mixed_decode_tokens],
                attn_metadata.block_table,
                token_to_req[:mixed_decode_tokens],
                False,
                output[:mixed_decode_tokens],
                k_scale=float(k_scale) if k_scale is not None else 1.0,
                v_scale=float(v_scale) if v_scale is not None else 1.0,
                output_gate=output_gate[:mixed_decode_tokens],
                shared_decode_query_len=mixed_decode_query_len,
            )
            qsa_sparse_paged_attention(
                query[mixed_decode_tokens:num_tokens],
                key_cache,
                value_cache,
                logical_indices[mixed_decode_tokens:num_tokens],
                attn_metadata.block_table,
                token_to_req[mixed_decode_tokens:num_tokens],
                True,
                output[mixed_decode_tokens:num_tokens],
                k_scale=float(k_scale) if k_scale is not None else 1.0,
                v_scale=float(v_scale) if v_scale is not None else 1.0,
                output_gate=output_gate[mixed_decode_tokens:num_tokens],
                shared_decode_query_len=0,
            )
            return output

        qsa_sparse_paged_attention(
            query[:num_tokens],
            key_cache,
            value_cache,
            logical_indices,
            attn_metadata.block_table,
            token_to_req,
            use_prefill_config,
            output[:num_tokens],
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=output_gate[:num_tokens],
            shared_decode_query_len=shared_decode_query_len,
        )
        return output

    def forward_qsa_pruned(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Qwen4ExpQSAMetadata,
        output: torch.Tensor,
        logical_indices: torch.Tensor,
        token_to_req: torch.Tensor,
        output_gate: torch.Tensor,
    ) -> torch.Tensor:
        """Run sparse QSA only on pre-gathered pruned rows (e.g. MTP s1 last tokens)."""
        num_rows = query.shape[0]
        if num_rows == 0 or attn_metadata.num_actual_tokens == 0:
            output.zero_()
            return output
        k_scale = v_scale = None
        if self.kv_cache_dtype == "nvfp4":
            side_dim = nvfp4_kv_cache_full_dim(self.head_size)
            key_cache, value_cache = kv_cache.transpose(1, 2).split(side_dim, dim=-1)
            k_scale = float(layer._k_scale_float)
            v_scale = float(layer._v_scale_float)
        else:
            key_cache, value_cache = kv_cache.transpose(1, 2).split(
                self.head_size, dim=-1
            )
            if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
                if current_platform.has_device_capability(89):
                    key_cache = key_cache.view(torch.float8_e4m3fn)
                    value_cache = value_cache.view(torch.float8_e4m3fn)
                k_scale = float(layer._k_scale_float)
                v_scale = float(layer._v_scale_float)

        from vllm_metax.models.qwen4_exp.metax.ops.qsa import qsa_sparse_paged_attention

        qsa_sparse_paged_attention(
            query,
            key_cache,
            value_cache,
            logical_indices,
            attn_metadata.block_table,
            token_to_req,
            False,
            output,
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=output_gate,
            shared_decode_query_len=0,
        )
        return output


class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):
    """Merged Qwen full-attention owner with a QSA indexer branch."""

    supports_dcp = False

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        topk_indices_buffer: torch.Tensor,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        if cache_config is None:
            raise ValueError("Qwen4Exp QSA requires a paged KV cache")
        if model_config.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen4Exp QSA currently requires BF16")
        if cache_config.cache_dtype not in (
            "auto",
            "bfloat16",
            "fp8",
            "fp8_e4m3",
            "nvfp4",
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires a BF16, FP8-e4m3, or NVFP4 main KV cache"
            )
        if getattr(
            quant_config, "kv_cache_scheme", None
        ) is not None and cache_config.cache_dtype not in ("fp8", "fp8_e4m3", "nvfp4"):
            raise NotImplementedError(
                "Qwen4Exp QSA only supports BF16, FP8-e4m3, or NVFP4 KV cache quantization"
            )
        parallel_config = vllm_config.parallel_config
        if (
            parallel_config.prefill_context_parallel_size > 1
            or parallel_config.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA does not support context parallelism"
            )
        if not getattr(config, "is_causal", True):
            raise NotImplementedError("Qwen4Exp QSA requires causal decoder attention")

        # model imports this attention class at module scope.
        from vllm_metax.models.qwen4_exp.metax import model

        self.config = config
        self.hidden_size = int(config.hidden_size)
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        if self.total_num_heads % tp_size:
            raise ValueError("QSA attention heads must be divisible by TP size")
        self.num_heads = self.total_num_heads // tp_size
        # Decode/verify batches have at most 1 + num_spec query tokens per
        # request; use_prefill_config (max_query_len > this) steers the
        # config table. Shorter batches take the decode profile — harmless,
        # the difference is tile-shape tuning, not correctness.
        self._max_decode_query_len = 1 + vllm_config.num_speculative_tokens
        self.total_num_kv_heads = int(config.num_key_value_heads)
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size:
                raise ValueError("QSA KV heads must be divisible by TP size")
        elif tp_size % self.total_num_kv_heads:
            raise ValueError("TP size must be divisible by replicated QSA KV heads")
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = int(config.head_dim or self.hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        if self.dual_chunk_attention_config is not None:
            raise NotImplementedError("Qwen4Exp QSA does not support dual-chunk RoPE")
        # Qwen4Exp full-attention checkpoints always pack a sigmoid output
        # gate next to Q, even when an inherited config default says otherwise.
        self.attn_output_gate = True

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=False,
            quant_config=model.without_modelopt_fp4(quant_config),
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
            mrope_positions_factor=mrope_positions_factor(vllm_config),
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        mm_config = model_config.multimodal_config
        text_only = mm_config is None or mm_config.language_model_only
        mrope_section = getattr(self.rotary_emb, "mrope_section", None)
        supports_mrope = bool(
            isinstance(self.rotary_emb, MRotaryEmbedding)
            and mrope_section
            and len(mrope_section) == 3
            and sum(mrope_section) == self.rotary_emb.rotary_dim // 2
            and getattr(self.rotary_emb, "mrope_interleaved", False)
        )
        supports_dtype = getattr(self.rotary_emb, "dtype", None) in (
            torch.float16,
            torch.bfloat16,
        )
        self.use_fused_qk_norm_rope_gate = (
            metax_envs.VLLM_METAX_QSA_FUSED_QK_NORM
            and self.attn_output_gate
            and getattr(self.rotary_emb, "is_neox_style", False)
            and current_platform.is_cuda_alike()
            and supports_dtype
            and (text_only or supports_mrope)
        )

        self.layer_name = f"{prefix}.attn"
        self.attn_type = AttentionType.DECODER
        self.kv_cache_dtype = qsa_kv_cache_dtype(cache_config, prefix)
        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, model_config
        )
        if self.kv_cache_torch_dtype not in (
            torch.bfloat16,
            torch.uint8,
            torch.float8_e4m3fn,
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires BF16 or FP8-e4m3 (uint8) cache storage"
            )
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)
        self.quant_method = (
            quant_config.get_quant_method(self, prefix=prefix)
            if quant_config is not None
            else None
        )
        if (
            self.quant_method is None
            and quant_config is not None
            and (
                getattr(quant_config, "kv_cache_scheme", None) is not None
                or self.kv_cache_dtype in ("fp8", "fp8_e4m3", "nvfp4")
            )
        ):
            self.quant_method = BaseKVCacheMethod(quant_config)
        if self.quant_method is not None:
            self.quant_method.create_weights(self)

        self.attn_backend = Qwen4ExpQSABackend
        self.impl: Qwen4ExpQSAImpl = Qwen4ExpQSAImpl(  # type: ignore[assignment]
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            self.kv_cache_dtype,
        )
        self.indexer = QSAIndexer(
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=self.rotary_emb,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )
        # One launch does the indexer prepare, the main QK-norm/RoPE/gate and
        # the main K/V cache write (see QSAIndexer.forward); otherwise all of
        # them take the separate kernels. The fused writer receives an fp8
        # pointer, which Triton cannot lower below sm_89.
        self.use_fused_qsa_prepare = (
            metax_envs.VLLM_METAX_QSA_FUSED_PREPARE
            and self.use_fused_qk_norm_rope_gate
            and self.indexer.use_fused_pre_indexer
            and (
                self.kv_cache_dtype not in ("fp8", "fp8_e4m3")
                or current_platform.has_device_capability(89)
            )
        )
        # Without a quant config here (BF16, or ModelOpt FP4, which keeps
        # attention in BF16) the fused layer is unquantized. Otherwise the
        # indexer shares the q/k/v GEMM only if it uses the same quant method
        # and scheme.
        fused_quant_config = model.without_modelopt_fp4(quant_config)
        same_indexer_quant = type(self.qkv_proj.quant_method) is type(
            self.indexer.index_qk_proj.quant_method
        ) and getattr(self.qkv_proj, "scheme", None) == getattr(
            self.indexer.index_qk_proj, "scheme", None
        )
        self.fuse_indexer_projection = vllm_config.lora_config is None and (
            fused_quant_config is None or same_indexer_quant
        )
        if self.fuse_indexer_projection:
            self.index_qk_size = self.indexer.index_qk_proj.output_size
            self.qkv_proj = Qwen4ExpQSAQKVIndexerLinear(
                self.qkv_proj,
                self.index_qk_size,
                fused_quant_config,
            )
            del self.indexer.index_qk_proj

        # MTP skip_topk steps reuse rows frozen from step 0; the valid count
        # is a row column, so compaction/reuse keep it paired with the content.
        self.topk_indices_buffer = topk_indices_buffer
        self._decode_arange_i32: torch.Tensor
        self.register_buffer(
            "_decode_arange_i32",
            torch.arange(128, dtype=torch.int32),
            persistent=False,
        )

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self

    def process_weights_after_loading(self) -> None:
        self._k_scale_float = self._k_scale.item()
        self._v_scale_float = self._v_scale.item()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        scale_prefix = {
            "attn.k_scale": "k_scale",
            "attn.v_scale": "v_scale",
            "attn.q_scale": "q_scale",
            "attn.prob_scale": "prob_scale",
        }
        if self.fuse_indexer_projection:
            mapper = WeightsMapper(
                orig_to_new_prefix=scale_prefix,
                orig_to_new_stacked={
                    "indexer.index_qk_proj.": ("qkv_proj.", 3),
                },
            )
        else:
            mapper = WeightsMapper(orig_to_new_prefix=scale_prefix)
        return AutoWeightsLoader(self).load_weights(weights, mapper=mapper)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.attn_backend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        kv_quant_mode = get_kv_quant_mode(self.kv_cache_dtype)
        state_content_bytes = (
            2 * nvfp4_kv_cache_full_dim(self.head_dim)
            if kv_quant_mode.is_nvfp4
            else None
        )
        spec = AttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=self.kv_cache_torch_dtype,
            kv_quant_mode=kv_quant_mode,
            state_content_bytes=state_content_bytes,
            cache_role=SparseCacheRole.SPARSE,
            topk_buffer_width=self.indexer.output_width,
            is_index_group_leader=True,
        )
        return FullAttentionManager.layer_config(spec)

    @eager_break_during_capture
    def _run_qsa(
        self,
        projected_qk: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor | None,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        output: torch.Tensor,
        output_gate: torch.Tensor | None,
        qkv: torch.Tensor,
        prune_indices: torch.Tensor | None = None,
    ) -> None:
        # query/key/value/output_gate are None when the fused prepare runs
        # inside the indexer launch.
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            # Profiling/dummy run: the indexer allocates its selection scratch
            # on demand, so touch its peak here for the memory profiler (as
            # sparse_attn_indexer does): the prefill logits budget or the
            # worst-case decode logits [decode tokens, compressed columns],
            # plus the top-k workspace.
            logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
            cfg = get_current_vllm_config_or_none()
            if cfg is not None:
                spec = cfg.speculative_config
                num_spec = spec.num_speculative_tokens if spec is not None else 0
                decode_tokens = min(
                    cfg.scheduler_config.max_num_seqs * (num_spec + 1),
                    cfg.scheduler_config.max_num_batched_tokens,
                )
                block_size = cfg.cache_config.block_size
                columns = cdiv(cfg.model_config.max_model_len, block_size) * cdiv(
                    block_size, self.indexer.compress_ratio
                )
                logits_bytes = max(logits_bytes, decode_tokens * columns * 4)
            _ = torch.empty(
                logits_bytes + _TOPK_WORKSPACE_BYTES,
                dtype=torch.uint8,
                device=output.device,
            )
            output.zero_()
            return
        main_metadata = cast(Qwen4ExpQSAMetadata, metadata[self.layer_name])
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")

        num_tokens = main_metadata.num_actual_tokens
        indexer_metadata = cast(
            QSAIndexerMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )
        if indexer_metadata.num_actual_tokens != num_tokens:
            raise RuntimeError("QSA main and indexer metadata token counts disagree")
        # The indexer must update KV for all rows. Prune only the attention
        # inputs below, after both main and side caches have been populated.
        selected, main_outputs = self.indexer(
            projected_qk,
            positions,
            self.topk_indices_buffer[:num_tokens],
            attn=self,
            qkv=qkv,
            slot_mapping=main_metadata.slot_mapping,
        )
        if selected.shape != (num_tokens, self.indexer.packed_output_width):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        if main_outputs is None:
            assert key is not None and value is not None
            self.impl.do_kv_cache_update(
                self,
                key,
                value,
                self.kv_cache,
                main_metadata.slot_mapping,
            )
        else:
            query, output_gate = main_outputs
        assert query is not None and output_gate is not None
        if prune_indices is not None:
            query_p = query[:num_tokens].index_select(0, prune_indices)
            gate_p = output_gate[:num_tokens].index_select(0, prune_indices)
            idx_p = selected.index_select(0, prune_indices)
            t2r_p = indexer_metadata.token_to_req[:num_tokens].index_select(
                0, prune_indices
            )
            self.impl.forward_qsa_pruned(
                self,
                query_p,
                self.kv_cache,
                main_metadata,
                output,
                logical_indices=idx_p,
                token_to_req=t2r_p,
                output_gate=gate_p,
            )
            return
        self.impl.forward(
            self,
            query,
            self.kv_cache,
            main_metadata,
            output,
            token_to_req=indexer_metadata.token_to_req,
            use_prefill_config=main_metadata.max_query_len > self._max_decode_query_len,
            output_gate=output_gate,
            shared_decode_query_len=getattr(
                self.indexer, "_last_shared_decode_query_len", 0
            ),
            mixed_decode_query_len=getattr(
                self.indexer, "_last_mixed_decode_query_len", 0
            ),
            mixed_decode_tokens=getattr(self.indexer, "_last_mixed_decode_tokens", 0),
        )

    def _ensure_fused_qkv_idx_w8a8(self) -> bool:
        """Lazily pack W8A8 qkv_proj + online-INT8 index_qk_proj into one zero-copy buffer.

        Replaces qkv_proj.weight with contiguous slice w_full[:n_qkv].t() so prefill /
        PIECEWISE (tf_ctx512/tf_ctx4096) remain 0-bit-diff exact while FULL CUDAGraph
        decode executes a single cutlass_scaled_mm([M, 2048] @ [2048, 9856]).
        """
        state = getattr(self, "_w9_qkv_idx_state", 0)
        if state != 0:
            return state > 0
        if (
            self.fuse_indexer_projection
            or os.environ.get("VLLM_METAX_QSA_FUSE_QKV_INDEX", "0") == "0"
        ):
            self._w9_qkv_idx_state = -1
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        qkv_mod = getattr(self, "qkv_proj", None)
        idx_mod = getattr(self.indexer, "index_qk_proj", None)
        if (
            getattr(self, "tp_size", 1) != 1
            or qkv_mod is None
            or idx_mod is None
            or getattr(qkv_mod, "bias", None) is not None
            or getattr(idx_mod, "bias", None) is not None
        ):
            self._w9_qkv_idx_state = -1
            return False
        wq = getattr(qkv_mod, "weight", None)
        ws = getattr(qkv_mod, "weight_scale", None)
        widx = getattr(idx_mod, "weight", None)
        kernel = getattr(getattr(qkv_mod, "scheme", None), "kernel", None)
        n_qkv = 2 * self.q_size + 2 * self.kv_size
        if (
            wq is None
            or ws is None
            or widx is None
            or wq.dtype != torch.int8
            or widx.dtype != torch.bfloat16
            or wq.ndim != 2
            or widx.ndim != 2
            or wq.shape[1] != n_qkv
            or widx.shape[1] != wq.shape[0]
            or not wq.t().is_contiguous()
            or kernel is None
            or not hasattr(kernel, "can_use_prequantized_symmetric_dynamic")
            or not kernel.can_use_prequantized_symmetric_dynamic(qkv_mod)
        ):
            self._w9_qkv_idx_state = -1
            return False
        n_idx = widx.shape[0]
        if n_qkv % 64 != 0 or n_idx % 16 != 0 or (n_qkv + n_idx) % 16 != 0:
            self._w9_qkv_idx_state = -1
            return False

        from vllm.model_executor.utils import replace_parameter

        with torch.inference_mode(False), torch.no_grad():
            wf = widx.data.float()
            idx_s = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_(min=1e-12)
            idx_q = (wf / idx_s).round().clamp_(-127.0, 127.0).to(torch.int8)
            orig_s_shape = ws.data.shape
            w_full_nk = torch.cat([wq.t().data, idx_q], dim=0).contiguous()
            s_full = torch.cat([ws.data.reshape(n_qkv, 1), idx_s], dim=0).contiguous()
            replace_parameter(
                qkv_mod,
                "weight",
                torch.nn.Parameter(w_full_nk[:n_qkv].t(), requires_grad=False),
            )
            replace_parameter(
                qkv_mod,
                "weight_scale",
                torch.nn.Parameter(
                    s_full[:n_qkv].view(orig_s_shape), requires_grad=False
                ),
            )
            self._w9_qkv_idx_w_kn = w_full_nk.t()
            self._w9_qkv_idx_w_s = s_full
            self._w9_n_qkv = n_qkv
            if self._decode_arange_i32.device != w_full_nk.device:
                self._decode_arange_i32 = self._decode_arange_i32.to(w_full_nk.device)
        self._w9_qkv_idx_state = 1
        return True

    def _get_w8a8_qg_weights(
        self, ensure_init: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return zero-copy (w_kn[:, :2*q_size], w_s[:2*q_size]) for W8A8 Q+gate GEMM."""
        n_qg = 2 * self.q_size
        if self.fuse_indexer_projection:
            qkv_mod = getattr(self, "qkv_proj", None)
            if (
                getattr(self, "tp_size", 1) != 1
                or qkv_mod is None
                or getattr(qkv_mod, "bias", None) is not None
            ):
                return None
            wq = getattr(qkv_mod, "weight", None)
            ws = getattr(qkv_mod, "weight_scale", None)
            kernel = getattr(getattr(qkv_mod, "scheme", None), "kernel", None)
            if (
                wq is None
                or ws is None
                or wq.dtype != torch.int8
                or ws.dtype != torch.float32
                or wq.ndim != 2
                or wq.shape[1] < n_qg
                or not wq.t().is_contiguous()
                or ws.numel() != wq.shape[1]
                or not ws.is_contiguous()
                or kernel is None
                or not hasattr(kernel, "can_use_prequantized_symmetric_dynamic")
                or not kernel.can_use_prequantized_symmetric_dynamic(qkv_mod)
            ):
                return None
            if self._decode_arange_i32.device != wq.device:
                if ensure_init and not torch.cuda.is_current_stream_capturing():
                    self._decode_arange_i32 = self._decode_arange_i32.to(wq.device)
                else:
                    return None
            return wq[:, :n_qg], ws.view(-1, 1)[:n_qg]
        if ensure_init and getattr(self, "_w9_qkv_idx_state", 0) == 0:
            self._ensure_fused_qkv_idx_w8a8()
        if (
            getattr(self, "_w9_qkv_idx_state", 0) <= 0
            or n_qg > getattr(self, "_w9_n_qkv", 0)
            or self._w9_qkv_idx_w_kn is None
            or self._w9_qkv_idx_w_s is None
        ):
            return None
        return self._w9_qkv_idx_w_kn[:, :n_qg], self._w9_qkv_idx_w_s[:n_qg]

    def can_use_skip_topk_fast(
        self,
        num_tokens: int,
        positions: torch.Tensor,
        hidden_dtype: torch.dtype,
        *,
        check_ctx: bool = True,
        ensure_init: bool = False,
    ) -> bool:
        """Return True when MTP s2..sk (skip_topk=True) can skip dead KV/indexer writes."""
        if (
            os.environ.get("VLLM_METAX_MTP_SKIP_DEAD_KV", "0") == "0"
            or not getattr(self.indexer, "skip_topk", False)
            or not self.attn_output_gate
            or self.num_heads != 16
            or self.head_dim != 256
            or num_tokens <= 0
            or num_tokens > 128
            or hidden_dtype != torch.bfloat16
            or self.q_norm.weight.dtype != torch.bfloat16
            or not self.q_norm.weight.is_contiguous()
        ):
            return False
        pos_1d = (
            positions[0]
            if (positions.ndim == 2 and positions.shape[0] == 3)
            else positions
        )
        if (
            pos_1d.ndim != 1
            or pos_1d.shape[0] != num_tokens
            or not pos_1d.is_contiguous()
            or pos_1d.dtype not in (torch.int32, torch.int64)
        ):
            return False
        cs = getattr(self.rotary_emb, "cos_sin_cache", None)
        if (
            cs is None
            or cs.ndim != 2
            or not cs.is_contiguous()
            or cs.dtype not in (torch.bfloat16, torch.float32)
            or cs.shape[-1] not in (64, 128)
        ):
            return False
        qg_weights = self._get_w8a8_qg_weights(ensure_init=ensure_init)
        if qg_weights is None or self._decode_arange_i32.device != pos_1d.device:
            return False
        from vllm_metax.ops.c550_qwen4_ops import (
            get_qwen4_c550_ops,
            is_w9_full_decode_ctx,
        )

        ext = get_qwen4_c550_ops()
        if ext is None or not hasattr(ext, "qsa_q_norm_rope_only_c550"):
            return False
        if check_ctx and not is_w9_full_decode_ctx():
            return False
        return True

    @eager_break_during_capture
    def _run_qsa_skip_topk_fast(
        self,
        query: torch.Tensor,
        output_gate: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            output.zero_()
            return
        main_metadata = cast(Qwen4ExpQSAMetadata, metadata[self.layer_name])
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")
        num_tokens = main_metadata.num_actual_tokens
        impl = cast(Qwen4ExpQSAImpl, self.impl)
        impl.forward_qsa_pruned(
            self,
            query[:num_tokens],
            self.kv_cache,
            main_metadata,
            output[:num_tokens],
            logical_indices=self.topk_indices_buffer[:num_tokens],
            token_to_req=self._decode_arange_i32[:num_tokens],
            output_gate=output_gate[:num_tokens],
        )
        if num_tokens < output.shape[0]:
            output[num_tokens:].zero_()

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        prune_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if getattr(self, "_w9_qkv_idx_state", 0) == 0:
            self._ensure_fused_qkv_idx_w8a8()
        if (
            prune_indices is None
            and hidden_states.ndim == 2
            and self.can_use_skip_topk_fast(
                hidden_states.shape[0],
                positions,
                hidden_states.dtype,
                ensure_init=not torch.cuda.is_current_stream_capturing(),
            )
        ):
            from vllm import _custom_ops as _vops
            from vllm_metax.model_executor.layers.quantization import (
                _python_api_ops as _mctlass_ops,
            )
            from vllm_metax.ops.c550_qwen4_ops import get_qwen4_c550_ops

            num_tokens = hidden_states.shape[0]
            qg_pair = self._get_w8a8_qg_weights(ensure_init=False)
            assert qg_pair is not None
            qg_w_kn, qg_w_s = qg_pair
            pos_1d = (
                positions[0]
                if (positions.ndim == 2 and positions.shape[0] == 3)
                else positions
            )
            x_q, x_s, _ = _vops.scaled_int8_quant(
                hidden_states.contiguous(), None, None, symmetric=True
            )
            qg = _mctlass_ops.cutlass_scaled_mm(
                x_q,
                qg_w_kn,
                scale_a=x_s,
                scale_b=qg_w_s,
                out_dtype=hidden_states.dtype,
                bias=None,
            )
            query = qg.new_empty(num_tokens, self.num_heads, self.head_dim)
            gate = torch.empty_like(query)
            ext = get_qwen4_c550_ops()
            assert ext is not None
            cs = self.rotary_emb.cos_sin_cache
            ext.qsa_q_norm_rope_only_c550(
                qg,
                pos_1d,
                cs,
                self.q_norm.weight,
                query,
                gate,
                float(self.q_norm.variance_epsilon),
                int(cs.shape[-1] // 2),
            )
            attn_output = qg.new_empty(num_tokens, self.num_heads, self.head_dim)
            self._run_qsa_skip_topk_fast(query, gate, attn_output)
            output, _ = self.o_proj(attn_output.view(num_tokens, -1))
            return output
        used_fused_qkv_idx = False
        if (
            not self.fuse_indexer_projection
            and getattr(self, "_w9_qkv_idx_state", 0) > 0
            and hidden_states.ndim == 2
            and 0 < hidden_states.shape[0] <= 128
            and hidden_states.dtype == torch.bfloat16
        ):
            from vllm_metax.ops.c550_qwen4_ops import is_w9_full_decode_ctx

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
                    self._w9_qkv_idx_w_kn,
                    scale_a=x_s,
                    scale_b=self._w9_qkv_idx_w_s,
                    out_dtype=hidden_states.dtype,
                    bias=None,
                )
                n_qkv = self._w9_n_qkv
                qkv = fused_out[:, :n_qkv]
                projected_qk = fused_out[:, n_qkv:]
                used_fused_qkv_idx = True
        if not used_fused_qkv_idx:
            qkv, _ = self.qkv_proj(hidden_states)
            if self.fuse_indexer_projection:
                qkv, projected_qk = qkv.split(
                    [2 * self.q_size + 2 * self.kv_size, self.index_qk_size], dim=-1
                )
            else:
                idx_proj = self.indexer.index_qk_proj
                if (
                    getattr(idx_proj, "bias", None) is None
                    and getattr(idx_proj, "weight", None) is not None
                    and idx_proj.weight.dtype == torch.bfloat16
                    and idx_proj.weight.shape == (640, 2048)
                    and hidden_states.ndim == 2
                    and os.environ.get("VLLM_METAX_QSA_INDEX_QK_SPLITK", "1") != "0"
                ):
                    from vllm_metax.models.qwen4_exp.metax.ops.qsa import (
                        qsa_index_qk_proj_decode_splitk,
                    )

                    projected_qk = qsa_index_qk_proj_decode_splitk(
                        hidden_states, idx_proj.weight
                    )
                else:
                    projected_qk, _ = idx_proj(hidden_states)
        num_tokens = hidden_states.shape[0]
        if not self.use_fused_qsa_prepare:
            q, k, v, gate = self._project_qkv_gate(qkv, positions)
            assert gate is not None
            query = q.view(num_tokens, self.num_heads, self.head_dim)
            key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
            value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        else:
            # Norm/RoPE/gate and the K/V cache write happen inside _run_qsa.
            query = key = value = gate = None
        out_rows = prune_indices.shape[0] if prune_indices is not None else num_tokens
        attn_output = qkv.new_empty(out_rows, self.num_heads, self.head_dim)
        self._run_qsa(
            projected_qk,
            positions,
            query,
            key,
            value,
            attn_output,
            gate,
            qkv,
            prune_indices=prune_indices,
        )
        flat_output = attn_output.view(out_rows, -1)
        output, _ = self.o_proj(flat_output)
        return output


__all__ = [
    "QSAIndexer",
    "Qwen4ExpQSAAttention",
    "Qwen4ExpQSABackend",
    "Qwen4ExpQSAImpl",
]
