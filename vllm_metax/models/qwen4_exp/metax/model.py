# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen4Exp model."""

import os
from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn
from transformers import PreTrainedConfig, Qwen4ExpConfig, Qwen4ExpTextConfig

from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateCopyFuncsByType,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import (
    QuantizationConfig,
    get_quantization_config,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsHCSP,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    _require_is_multimodal,
)
from vllm_metax.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
)
from vllm_metax.models.qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextSparseMoeBlock,
)
from vllm_metax.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    StageMissingLayer,
    WeightsMapper,
    _merge_multimodal_embeddings,
    extract_layer_index,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_all_gather_packed,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.sequence import IntermediateTensors
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_metax.models.qwen4_exp.common.hyperconnection import (
    resolve_aux_hidden_state_source,
)
from vllm_metax.models.qwen4_exp.metax.hyperconnection import (
    GatedResidual,
    HyperConnectionConfig,
)
from vllm_metax.models.qwen4_exp.metax.low_latency_gemm import (
    enable_qwen4_exp_low_latency_gemm,
)
from vllm_metax.models.qwen4_exp.metax.ple_layer import Qwen4ExpPLELayer
from vllm_metax.models.qwen4_exp.metax.qsa import Qwen4ExpQSAAttention

# Transformers v5.18 renamed `qwen_sparse_attention` to `indexed_attention`
# TODO: Delete qwen_... once Transformers 5.18.0 is the minimum required version.
_QSA_LAYER_TYPES = ("qwen_sparse_attention", "indexed_attention")


def is_hc_sequence_parallel_enabled(vllm_config: VllmConfig) -> bool:
    """Enable GR/PLE SP explicitly or automatically with sequence-parallel MoE."""
    parallel_config = vllm_config.parallel_config
    return parallel_config.tensor_parallel_size > 1 and (
        parallel_config.enable_hc_sp or parallel_config.use_sequence_parallel_moe
    )


def without_modelopt_fp4(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Return ``None`` for weights excluded from Qwen4Exp ModelOpt-FP4."""
    if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
        return None
    return quant_config


def _remap_qsa_cache_scale_name(
    name: str,
    qsa_layer_ids: frozenset[int],
) -> str:
    """Map serialized main-cache scales onto the merged QSA owner.

    Regular attention keeps cache scales below its ``attn`` child. QSA owns
    that cache directly, so only QSA layers need the final path component
    moved to the owner's persistent ``_k_scale``/``_v_scale`` buffers.
    """
    scale_suffixes = {
        "k_proj.k_scale": "_k_scale",
        "k_proj.output_scale": "_k_scale",
        "attn.k_scale": "_k_scale",
        "attn._k_scale": "_k_scale",
        "k_scale": "_k_scale",
        "_k_scale": "_k_scale",
        "v_proj.v_scale": "_v_scale",
        "v_proj.output_scale": "_v_scale",
        "attn.v_scale": "_v_scale",
        "attn._v_scale": "_v_scale",
        "v_scale": "_v_scale",
        "_v_scale": "_v_scale",
    }
    for layer_id in qsa_layer_ids:
        marker = f"layers.{layer_id}.self_attn."
        marker_start = name.find(marker)
        if marker_start < 0 or (marker_start > 0 and name[marker_start - 1] != "."):
            continue
        suffix = name[marker_start + len(marker) :]
        mapped_suffix = scale_suffixes.get(suffix)
        if mapped_suffix is not None:
            return f"{name[: marker_start + len(marker)]}{mapped_suffix}"
    return name


_QWEN4_EXP_IGNORED_MISSING_SUFFIXES = [
    ".bias",
    "_bias",
    ".k_scale",
    "_k_scale",
    ".v_scale",
    "_v_scale",
    "_weight_scale",
    "_input_scale",
]

# The checkpoint stores these projections separately; runtime packs each group
# into adjacent logical shards of a MergedColumnParallelLinear.
_EXTRA_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        "hyper_connection.input_mix_weight_down.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            0,
        ),
        "hyper_connection.block_inject_weight.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            1,
        ),
        "ple.key_proj": ("ple.kv_proj", 0),
        "ple.value_proj": ("ple.kv_proj", 1),
    }
)


class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):
    """Qwen3Next MoE with Qwen4Exp HC validation and lossless MetaX MoE fusions."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        reduce_results: bool = True,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, prefix=prefix, reduce_results=reduce_results
        )
        if self.replicate_shared_expert and not self.is_sequence_parallel:
            # Reduce routed outputs before adding replicated shared outputs.
            # SP then slices the result to avoid summing shared outputs again via RS.
            self.experts.moe_config.skip_final_all_reduce = False
        config = vllm_config.model_config.hf_text_config
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)
        self._has_lora = vllm_config.lora_config is not None
        self._use_merged_gate = False
        self._merged_gate_sig: tuple[int, int, int, int] | None = None
        self._orig_experts_gate = None
        self._orig_shared_experts = None
        self._orig_shared_expert_gate = None
        self._gate_out_dtype: torch.dtype | None = None
        self._fused_shared_w8a8_checked = False
        self._can_fuse_shared_w8a8 = False
        self._shared_down_kernel = None
        self._shared_gate_up_kernel = None
        self._w9_sh_gate_state = 0
        self._w9_sh_gate_w_kn: torch.Tensor | None = None
        self._w9_sh_gate_w_s: torch.Tensor | None = None

    def _is_gate_lora_active(self) -> bool:
        return (
            self._has_lora
            or hasattr(self.gate, "base_layer")
            or hasattr(self.shared_expert_gate, "base_layer")
            or getattr(self.gate, "punica_wrapper", None) is not None
            or getattr(self.shared_expert_gate, "punica_wrapper", None) is not None
        )

    def _build_merged_gate_tensor(
        self, gw_data: torch.Tensor, sw_data: torch.Tensor
    ) -> torch.Tensor:
        total_out = gw_data.shape[0] + sw_data.shape[0]
        pad = (-total_out) % 16
        parts = [gw_data, sw_data]
        if pad:
            parts.append(
                torch.zeros(
                    (pad, gw_data.shape[1]),
                    dtype=gw_data.dtype,
                    device=gw_data.device,
                )
            )
        return torch.cat(parts, dim=0).contiguous()

    def maybe_merge_gates_after_loading(self) -> None:
        """Opt-in lossless merge of router gate + shared_expert_gate into one GEMM."""
        from vllm_metax import envs as metax_envs

        if not metax_envs.VLLM_METAX_MERGE_MOE_GATE:
            return
        if (
            self._is_gate_lora_active()
            or self.is_fused_shared_expert_enabled
            or self.replicate_shared_expert
            or self.is_sequence_parallel
            or self.tp_size > 1
            or self.ep_size > 1
            or self.shared_expert is None
            or getattr(self.experts, "routed_input_transform", None) is not None
            or getattr(self.experts, "routed_output_transform", None) is not None
            or getattr(self.experts, "routed_scaling_factor", 1.0) != 1.0
        ):
            return
        if not self._use_merged_gate and (
            getattr(self.experts, "gate", None) is None
            or getattr(self.shared_expert, "expert_gate", None) is None
        ):
            return
        moe_cfg = getattr(self.experts, "moe_config", None)
        if moe_cfg is not None and (
            getattr(moe_cfg, "dp_size", 1) > 1 or getattr(moe_cfg, "pcp_size", 1) > 1
        ):
            return
        if (
            getattr(self.gate, "bias", None) is not None
            or getattr(self.shared_expert_gate, "bias", None) is not None
        ):
            return
        gw = getattr(self.gate, "weight", None)
        sw = getattr(self.shared_expert_gate, "weight", None)
        if gw is None or sw is None:
            return
        gw_data = gw.data
        sw_data = sw.data
        if (
            gw_data.ndim != 2
            or sw_data.ndim != 2
            or gw_data.dtype != sw_data.dtype
            or gw_data.shape[1] != sw_data.shape[1]
            or gw_data.shape[0] != self.n_routed_experts
            or sw_data.shape[0] != 1
        ):
            return
        if not (torch.isfinite(gw_data).all() and torch.isfinite(sw_data).all()):
            return

        self._gate_out_dtype = getattr(self.gate, "out_dtype", None)
        merged = self._build_merged_gate_tensor(gw_data, sw_data)
        self.register_buffer("_merged_gate_w", merged, persistent=False)
        self._merged_gate_sig = (
            gw.data_ptr(),
            gw._version,
            sw.data_ptr(),
            sw._version,
        )

        if not self._use_merged_gate:
            self._orig_experts_gate = self.experts.gate
            self._orig_shared_experts = self.experts._shared_experts
            self._orig_shared_expert_gate = self.shared_expert.expert_gate
            self.experts.gate = None
            self.experts._shared_experts = None
            self.experts._forward_entry = self.experts._select_forward()
            self.shared_expert.expert_gate = None
            self._use_merged_gate = True

    def _restore_unmerged_gates(self) -> None:
        if not self._use_merged_gate:
            return
        self.experts.gate = self._orig_experts_gate
        self.experts._shared_experts = self._orig_shared_experts
        self.experts._forward_entry = self.experts._select_forward()
        if self.shared_expert is not None:
            self.shared_expert.expert_gate = self._orig_shared_expert_gate
        self._use_merged_gate = False
        self._merged_gate_sig = None

    def _check_fused_shared_w8a8(self) -> bool:
        """Lazily check post-process_weights_after_loading W8A8 shared down_proj."""
        if self._fused_shared_w8a8_checked:
            return self._can_fuse_shared_w8a8
        self._fused_shared_w8a8_checked = True
        dp = getattr(self.shared_expert, "down_proj", None)
        if dp is None:
            return False
        scheme = getattr(dp, "scheme", None)
        kernel = getattr(scheme, "kernel", None)
        if (
            getattr(dp, "weight", None) is not None
            and dp.weight.dtype == torch.int8
            and getattr(dp, "bias", None) is None
            and getattr(dp, "input_size_per_partition", None) == 512
            and getattr(dp, "output_size_per_partition", None) == 2048
            and kernel is not None
            and hasattr(kernel, "can_use_prequantized_symmetric_dynamic")
            and hasattr(kernel, "apply_prequantized_weights")
            and kernel.can_use_prequantized_symmetric_dynamic(dp)
        ):
            self._shared_down_kernel = kernel
            self._can_fuse_shared_w8a8 = True
            gu = getattr(self.shared_expert, "gate_up_proj", None)
            gu_k = (
                getattr(getattr(gu, "scheme", None), "kernel", None)
                if gu is not None
                else None
            )
            if (
                gu is not None
                and getattr(gu, "weight", None) is not None
                and gu.weight.dtype == torch.int8
                and getattr(gu, "bias", None) is None
                and gu_k is not None
                and hasattr(gu_k, "can_use_prequantized_symmetric_dynamic")
                and hasattr(gu_k, "apply_prequantized_weights")
                and gu_k.can_use_prequantized_symmetric_dynamic(gu)
            ):
                self._shared_gate_up_kernel = gu_k
        if self._w9_sh_gate_state == 0:
            self._ensure_fused_shared_gate_w8a8()
        return self._can_fuse_shared_w8a8

    def _ensure_fused_shared_gate_w8a8(self) -> bool:
        """Lazily pack shared_expert.gate_up_proj [1024, 2048] + INT8 merged_gate [257+63, 2048].

        Keeps gate_up_proj.weight as zero-copy contiguous w_full[:1024].t() so prefill /
        PIECEWISE (tf_ctx512/tf_ctx4096) remain 0-bit-diff exact, while FULL CUDAGraph
        decode runs a single cutlass_scaled_mm([M, 2048] @ [2048, 1344]).
        """
        if self._w9_sh_gate_state != 0:
            return self._w9_sh_gate_state > 0
        if os.environ.get("VLLM_METAX_MOE_FUSE_SHARED_GATE", "0") == "0":
            self._w9_sh_gate_state = -1
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        gu = getattr(self.shared_expert, "gate_up_proj", None)
        mgw = getattr(self, "_merged_gate_w", None)
        if (
            not self._use_merged_gate
            or self._shared_gate_up_kernel is None
            or self._shared_down_kernel is None
            or gu is None
            or mgw is None
            or self.n_routed_experts != 256
            or mgw.shape != (272, 2048)
            or mgw.dtype != torch.bfloat16
            or self._gate_out_dtype not in (None, torch.float32, torch.bfloat16)
        ):
            self._w9_sh_gate_state = -1
            return False
        wq = getattr(gu, "weight", None)
        ws = getattr(gu, "weight_scale", None)
        if (
            wq is None
            or ws is None
            or wq.dtype != torch.int8
            or wq.shape != (2048, 1024)
            or not wq.t().is_contiguous()
        ):
            self._w9_sh_gate_state = -1
            return False

        from vllm.model_executor.utils import replace_parameter

        with torch.inference_mode(False), torch.no_grad():
            gw_f = mgw.data[:257].float()
            gt_s = (gw_f.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_(min=1e-12)
            gt_q = (gw_f / gt_s).round().clamp_(-127.0, 127.0).to(torch.int8)
            pad_q = torch.zeros((63, 2048), dtype=torch.int8, device=wq.device)
            pad_s = torch.ones((63, 1), dtype=torch.float32, device=wq.device)
            orig_s_shape = ws.data.shape
            w_full_nk = torch.cat([wq.t().data, gt_q, pad_q], dim=0).contiguous()
            s_full = torch.cat(
                [ws.data.reshape(1024, 1), gt_s, pad_s], dim=0
            ).contiguous()
            replace_parameter(
                gu, "weight", nn.Parameter(w_full_nk[:1024].t(), requires_grad=False)
            )
            replace_parameter(
                gu,
                "weight_scale",
                nn.Parameter(s_full[:1024].view(orig_s_shape), requires_grad=False),
            )
            self._w9_sh_gate_w_kn = w_full_nk.t()
            self._w9_sh_gate_w_s = s_full
        self._w9_sh_gate_state = 1
        return True

    def forward(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        if self._use_merged_gate and self._is_gate_lora_active():
            self._restore_unmerged_gates()
        if not self._use_merged_gate:
            return super().forward(
                hidden_states, already_sequence_parallel=already_sequence_parallel
            )
        gw = self.gate.weight
        sw = self.shared_expert_gate.weight
        cur_sig = (
            gw.data_ptr(),
            gw._version,
            sw.data_ptr(),
            sw._version,
        )
        if cur_sig != self._merged_gate_sig:
            self._merged_gate_w = self._build_merged_gate_tensor(gw.data, sw.data)
            self._merged_gate_sig = cur_sig
        orig_shape = hidden_states.shape
        hidden_dim = hidden_states.shape[-1]
        x = hidden_states.view(-1, hidden_dim)

        from vllm_metax import envs as metax_envs

        use_fused_shared = metax_envs.VLLM_METAX_FUSED_SHARED_EXPERT
        can_fused_shared = (
            use_fused_shared
            and x.is_cuda
            and hidden_dim == 2048
            and self._check_fused_shared_w8a8()
        )
        if can_fused_shared and self._w9_sh_gate_state == 0:
            self._ensure_fused_shared_gate_w8a8()

        prequant_a1_set = False
        used_w9_fused_gate_sh = False
        if (
            can_fused_shared
            and self._w9_sh_gate_state > 0
            and 0 < x.shape[0] <= 128
            and x.dtype == torch.bfloat16
        ):
            from vllm_metax.ops.c550_qwen4_ops import is_w9_full_decode_ctx

            if is_w9_full_decode_ctx():
                import vllm._custom_ops as _vops
                from vllm_metax.model_executor.layers.quantization import (
                    _python_api_ops as _mctlass_ops,
                )
                from .ops.moe_fuse import (
                    clear_pending_moe_prequant_a1,
                    set_pending_moe_prequant_a1,
                    silu_mul_int8_quant_512_extract_router,
                )

                x_c = x.contiguous()
                x_q, x_s, _ = _vops.scaled_int8_quant(x_c, None, None, symmetric=True)
                assert self._w9_sh_gate_w_kn is not None
                assert self._w9_sh_gate_w_s is not None
                fused_out = _mctlass_ops.cutlass_scaled_mm(
                    x_q,
                    self._w9_sh_gate_w_kn,
                    scale_a=x_s,
                    scale_b=self._w9_sh_gate_w_s,
                    out_dtype=x.dtype,
                    bias=None,
                )
                set_pending_moe_prequant_a1(x, x_q, x_s)
                prequant_a1_set = True
                act_q, act_s, router_logits = silu_mul_int8_quant_512_extract_router(
                    fused_out, self._gate_out_dtype
                )
                shared_gate = fused_out[:, 1280:1281]
                assert self._shared_down_kernel is not None
                sh_out = self._shared_down_kernel.apply_prequantized_weights(
                    self.shared_expert.down_proj, act_q, act_s, x.dtype, None
                )
                used_w9_fused_gate_sh = True

        if not used_w9_fused_gate_sh:
            if (
                x.is_cuda
                and x.shape[0] <= 64
                and hidden_dim == 2048
                and self.n_routed_experts == 256
                and self._merged_gate_w.shape == (272, 2048)
                and x.dtype == torch.bfloat16
                and self._merged_gate_w.dtype == torch.bfloat16
                and (self._gate_out_dtype in (None, torch.float32, torch.bfloat16))
            ):
                from .ops.moe_fuse import merged_gate_splitk

                router_logits, shared_gate = merged_gate_splitk(
                    x, self._merged_gate_w, self._gate_out_dtype
                )
            else:
                merged = torch.nn.functional.linear(x, self._merged_gate_w)
                router_slice = merged[:, : self.n_routed_experts]
                if (
                    self._gate_out_dtype is not None
                    and router_slice.dtype != self._gate_out_dtype
                ):
                    router_logits = router_slice.to(self._gate_out_dtype).contiguous()
                else:
                    router_logits = router_slice.contiguous()
                shared_gate = merged[
                    :, self.n_routed_experts : self.n_routed_experts + 1
                ]

            if can_fused_shared:
                from .ops.moe_fuse import (
                    clear_pending_moe_prequant_a1,
                    set_pending_moe_prequant_a1,
                    silu_mul_int8_quant_512,
                )

                if self._shared_gate_up_kernel is not None:
                    import vllm._custom_ops as _vops

                    x_c = x.contiguous()
                    x_q, x_s, _ = _vops.scaled_int8_quant(
                        x_c, None, None, symmetric=True
                    )
                    gate_up = self._shared_gate_up_kernel.apply_prequantized_weights(
                        self.shared_expert.gate_up_proj, x_q, x_s, x.dtype, None
                    )
                    set_pending_moe_prequant_a1(x, x_q, x_s)
                    prequant_a1_set = True
                else:
                    gate_up, _ = self.shared_expert.gate_up_proj(x)
                act_q, act_s = silu_mul_int8_quant_512(gate_up)
                assert self._shared_down_kernel is not None
                sh_out = self._shared_down_kernel.apply_prequantized_weights(
                    self.shared_expert.down_proj, act_q, act_s, x.dtype, None
                )
            else:
                sh_out = self.shared_expert(x)

        can_fuse_2048 = (
            x.is_cuda
            and hidden_dim == 2048
            and x.dtype == torch.bfloat16
            and sh_out.dtype == torch.bfloat16
            and sh_out.shape == x.shape
        )
        use_fused_finalize = (
            can_fuse_2048
            and metax_envs.VLLM_METAX_FUSED_MOE_FINALIZE
            and not torch.compiler.is_compiling()
        )
        if use_fused_finalize:
            from .ops.moe_fuse import (
                clear_pending_moe_shared_add,
                consume_pending_moe_shared_add_if_unused,
                set_pending_moe_shared_add,
                sigmoid_mul_add_2048,
            )

            set_pending_moe_shared_add(shared_gate, sh_out)
            try:
                final_hidden_states = self.experts(
                    hidden_states=x, router_logits=router_logits
                )
            except BaseException:
                clear_pending_moe_shared_add()
                raise
            finally:
                if prequant_a1_set:
                    clear_pending_moe_prequant_a1()
            if consume_pending_moe_shared_add_if_unused():
                if use_fused_shared and final_hidden_states.dtype == torch.bfloat16:
                    final_hidden_states = sigmoid_mul_add_2048(
                        shared_gate, sh_out, final_hidden_states
                    )
                else:
                    final_hidden_states = (
                        final_hidden_states
                        + torch.nn.functional.sigmoid(shared_gate) * sh_out
                    )
        else:
            try:
                routed_out = self.experts(hidden_states=x, router_logits=router_logits)
            finally:
                if prequant_a1_set:
                    from .ops.moe_fuse import clear_pending_moe_prequant_a1

                    clear_pending_moe_prequant_a1()
            if (
                use_fused_shared
                and can_fuse_2048
                and routed_out.dtype == torch.bfloat16
            ):
                from .ops.moe_fuse import sigmoid_mul_add_2048

                final_hidden_states = sigmoid_mul_add_2048(
                    shared_gate, sh_out, routed_out
                )
            else:
                final_hidden_states = (
                    routed_out + torch.nn.functional.sigmoid(shared_gate) * sh_out
                )
        return final_hidden_states.view(orig_shape)


def _maybe_merge_moe_gates(layers: Iterable[nn.Module]) -> None:
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, Qwen4ExpSparseMoeBlock):
            mlp.maybe_merge_gates_after_loading()


def get_qsa_topk_buffer_width(config: Qwen4ExpTextConfig) -> int:
    """Selected indices, including the open group's tail, plus a valid count."""
    return config.indexer_budget + config.indexer_compress_ratio


class Qwen4ExpDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.layer_type = layer_type
        # MoE SP also enables HC SP, while HC SP can be enabled independently.
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        self.layer_idx = extract_layer_index(prefix)
        self.use_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.ple: Qwen4ExpPLELayer | None = None
        ple_layer_ids = config.ple_layer_ids
        if (self.layer_idx + 1) in ple_layer_ids:
            ple_layer_ids_sorted = sorted(set(ple_layer_ids))
            ple_dense_layer_id_map = {
                abs_id: idx for idx, abs_id in enumerate(ple_layer_ids_sorted)
            }
            ple_dense_layer_id = ple_dense_layer_id_map[self.layer_idx + 1]
            self.ple = Qwen4ExpPLELayer(
                config,
                vllm_config=vllm_config,
                layer_idx=self.layer_idx,
                ple_dense_layer_id=ple_dense_layer_id,
                prefix=f"{prefix}.ple",
                use_sequence_parallel=self.use_hc_sequence_parallel,
            )

        if layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
                reduce_results=not self.use_hc_sequence_parallel,
            )
        elif layer_type in _QSA_LAYER_TYPES:
            use_qsa = getattr(config, "indexer_n_heads", None) is not None
            if not use_qsa:
                self.self_attn = Qwen3NextAttention(
                    config,
                    model_config=vllm_config.model_config,
                    cache_config=vllm_config.cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    reduce_results=not self.use_hc_sequence_parallel,
                )
            else:
                if topk_indices_buffer is None:
                    raise ValueError("QSA layers require a shared top-k buffer")
                self.self_attn = Qwen4ExpQSAAttention(
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=self.layer_idx,
                    topk_indices_buffer=topk_indices_buffer,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    reduce_results=not self.use_hc_sequence_parallel,
                )
        else:
            raise ValueError(f"Invalid layer_type {layer_type}")

        self.mlp = Qwen4ExpSparseMoeBlock(
            vllm_config=vllm_config,
            prefix=f"{prefix}.mlp",
            reduce_results=not self.use_hc_sequence_parallel,
        )

        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "attn_hyper_connection"),
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
        prune_indices: torch.Tensor | None = None,
        return_aux_hidden_state: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        if prev_block_output is None:
            assert prev_injection is None
        attn_hc = self.attn_hyper_connection
        if self.ple is not None:
            # PLE adds directly to the multi-stream state, so pending HC state
            # must be materialized before the addition.
            if prev_block_output is not None:
                hidden_states = attn_hc.combine(
                    hidden_states, prev_block_output, prev_injection
                )
                prev_block_output = prev_injection = None

            if input_ids is None or query_start_loc is None or ngram_context is None:
                raise RuntimeError("PLE inputs were not prepared")
            hidden_states = self.ple(
                hidden_states,
                input_ids,
                query_start_loc,
                ngram_context,
            )

        # Fuse a pending combine with this HC module's mix when possible.
        if prev_block_output is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)

        captured_aux = block_input if return_aux_hidden_state else None
        if self.use_hc_sequence_parallel:
            # Positions retain the full token axis for both text and MRoPE inputs.
            block_input = sp_all_gather(block_input)[: positions.shape[-1]]
        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(hidden_states=block_input)
        elif self.layer_type in _QSA_LAYER_TYPES:
            if prune_indices is not None:
                attn_out = self.self_attn(
                    hidden_states=block_input,
                    positions=positions,
                    prune_indices=prune_indices,
                )
            else:
                attn_out = self.self_attn(
                    hidden_states=block_input,
                    positions=positions,
                )
        else:
            raise ValueError("Invalid layer_type")

        mlp_hc = self.mlp_hyper_connection
        if self.use_hc_sequence_parallel:
            attn_out = sp_reduce_scatter(attn_out)
        if prune_indices is not None:
            hidden_states = hidden_states.index_select(0, prune_indices)
            if injection is not None:
                injection = injection.index_select(0, prune_indices)
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )
        if self.use_sequence_parallel:
            # MoE consumes local tokens and returns complete local outputs.
            mlp_out = self.mlp(block_input, already_sequence_parallel=True)
        else:
            if self.use_hc_sequence_parallel:
                block_input = sp_all_gather(block_input)[: positions.shape[-1]]
            mlp_out = self.mlp(block_input)
            if self.use_hc_sequence_parallel:
                assert isinstance(self.mlp, Qwen4ExpSparseMoeBlock)
                reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce
                # Only sum partial outputs. Reduced outputs already include all ranks.
                mlp_out = (
                    sp_reduce_scatter(mlp_out) if reduce_output else sp_shard(mlp_out)
                )
        if captured_aux is not None:
            return hidden_states, mlp_out, injection, captured_aux
        return hidden_states, mlp_out, injection


class Qwen4ExpMixtureOfExperts(MixtureOfExperts):
    """Expose Qwen4Exp routed experts through vLLM's EPLB protocol."""

    def set_moe_parameters(self, layers: Iterable[nn.Module]) -> None:
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in layers:
            if isinstance(layer, Qwen4ExpDecoderLayer) and isinstance(
                layer.mlp, Qwen4ExpSparseMoeBlock
            ):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)

        self.num_moe_layers = len(self.moe_layers)
        if example_moe is None:
            self.num_expert_groups = 0
            self.num_shared_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_redundant_experts = 0
            return

        self.num_expert_groups = 1
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_physical_experts = num_physical_experts
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


class Qwen4ExpModel(EagleModelMixin, nn.Module):
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _EXTRA_WEIGHTS_MAPPER
    supports_aux_hidden_states_over_pp = False
    _aux_hidden_state_source: str = "hc_mean"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        from .pd import validate_pd_config

        validate_pd_config(vllm_config)
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        # MoE SP also enables HC SP, while HC SP can be enabled independently.
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        self.use_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.vocab_size = config.vocab_size
        self._qsa_layer_ids = frozenset(
            layer_idx
            for layer_idx, layer_type in enumerate(config.layer_types)
            if layer_type in _QSA_LAYER_TYPES
            and getattr(config, "indexer_n_heads", None) is not None
        )
        # Reserved for all QSA layers to reuse; on the model, not a local, so
        # the MTP proposer shares it with the draft.
        self.topk_indices_buffer: torch.Tensor | None
        if self._qsa_layer_ids:
            self.topk_indices_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                get_qsa_topk_buffer_width(config),
                dtype=torch.int32,
            )
        else:
            self.topk_indices_buffer = None
        self.embed_tokens: VocabParallelEmbedding | PPMissingLayer
        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size, config.hidden_size
            )
        else:
            self.embed_tokens = PPMissingLayer()

        def get_layer(prefix: str) -> Qwen4ExpDecoderLayer:
            layer_idx = extract_layer_index(prefix)
            return Qwen4ExpDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[layer_idx],
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            Qwen4ExpSparseMoeBlock,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )
        intermediate_size = config.hidden_size * config.hc_count
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], intermediate_size
        )

        self.hyper_connection_mixer: GatedResidual | None
        if get_pp_group().is_last_rank:
            hc_config = HyperConnectionConfig(
                hc_count=config.hc_count,
                hidden_size=config.hidden_size,
                params_dtype=torch.bfloat16,
                hc_lowrank=config.hc_lowrank,
                rms_norm_eps=config.rms_norm_eps,
                hc_per_branch_norm=True,
            )
            self.hyper_connection_mixer = GatedResidual(
                hc_config,
                use_combine=False,
                prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
            )
        else:
            self.hyper_connection_mixer = None

        spec_config = vllm_config.speculative_config
        self._aux_hidden_state_source = resolve_aux_hidden_state_source(spec_config)
        # MTP HC multi-stream outputs: when speculative method=="mtp" and the
        # model uses HC with hc_count>1, retain the pre-final-mixer multi-stream
        # hidden state [T, hc_count*H] so the MTP drafter can feed a real
        # multi-stream backbone hidden on its first step (scheme A). Derived
        # purely from config (NOT node identity) so P/D nodes stay consistent.
        needs_mtp_hidden = (
            spec_config is not None
            and getattr(spec_config, "method", None) == "mtp"
            and get_pp_group().is_last_rank
        )
        if needs_mtp_hidden:
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.hc_count * config.hidden_size,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    @staticmethod
    def _start_layer_ple_prefetch(
        layer: nn.Module,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> None:
        """Start a layer's PLE prefetch when the required inputs exist."""
        ple: Qwen4ExpPLELayer | None = getattr(layer, "ple", None)
        if ple is None:
            return
        if input_ids is None or query_start_loc is None or ngram_context is None:
            raise RuntimeError("PLE inputs were not prepared")
        ple.start_prefetch(input_ids, query_start_loc, ngram_context)

    def _reduce_hc_aux_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states.unflatten(
            -1, (self.config.hc_count, self.config.hidden_size)
        ).mean(dim=1)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            if self.use_hc_sequence_parallel:
                if (
                    self.use_sequence_parallel
                    and envs.VLLM_MOE_SKIP_PADDING
                    and is_forward_context_available()
                ):
                    forward_context = get_forward_context()
                    forward_context.is_padding = sp_padding_mask(
                        forward_context.is_padding, hidden_states
                    )
                hidden_states = sp_shard(hidden_states)
            # Expand only the local token rows when SP is enabled.
            hidden_states = hidden_states.repeat(1, self.config.hc_count)
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        full_num_tokens = positions.shape[-1]
        use_hc_mix = self._aux_hidden_state_source == "hc_mix"
        aux_hidden_states: list[torch.Tensor] = []
        if not use_hc_mix and 0 in self.aux_hidden_state_layers:
            aux_hidden_states.append(self._reduce_hc_aux_hidden(hidden_states))
        block_output = None
        injection = None
        last_layer = None
        if self.start_layer < self.end_layer:
            self._start_layer_ple_prefetch(
                self.layers[self.start_layer],
                input_ids,
                query_start_loc,
                ngram_context,
            )
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            if layer_idx + 1 < self.end_layer:
                self._start_layer_ple_prefetch(
                    self.layers[layer_idx + 1],
                    input_ids,
                    query_start_loc,
                    ngram_context,
                )
            capture_here = use_hc_mix and layer_idx in self.aux_hidden_state_layers
            layer_out = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                return_aux_hidden_state=capture_here,
            )
            if capture_here:
                hidden_states, block_output, injection, aux_state = layer_out
                aux_hidden_states.append(aux_state)
            else:
                hidden_states, block_output, injection = layer_out
            if deepstack_input_embeds is not None and layer_idx < len(
                deepstack_input_embeds
            ):
                deepstack_embed = deepstack_input_embeds[
                    f"deepstack_input_embeds_{layer_idx}"
                ]
                if self.use_hc_sequence_parallel:
                    deepstack_embed = sp_shard(deepstack_embed)
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                # Deepstack is an external addition to the materialized
                # multi-stream state and therefore terminates delayed combine.
                hidden_states = layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed
            if not use_hc_mix and (layer_idx + 1) in self.aux_hidden_state_layers:
                # Materialize the pending combine before tapping the multi-stream
                # state; MACA may run with injection=None (unit-weight combine).
                if block_output is not None:
                    hidden_states = layer.mlp_hyper_connection.combine(
                        hidden_states, block_output, injection
                    )
                    block_output = None
                    injection = None
                aux_hidden_states.append(self._reduce_hc_aux_hidden(hidden_states))

        if not get_pp_group().is_last_rank:
            # PP transports one tensor, not the delayed HC tuple. Materialize
            # with the HC module that produced the pending injection.
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors({"hidden_states": hidden_states})

        # The final mixer consumes the last pending combine and returns both
        # the sampled single stream and the materialized multi-stream state.
        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        if block_output is not None:
            multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
                hidden_states, block_output, injection
            )
        else:
            multi_hidden, sample_hidden_states, _ = final_mixer.mix(hidden_states)
        if use_hc_mix and self.config.num_hidden_layers in self.aux_hidden_state_layers:
            aux_hidden_states.append(sample_hidden_states)
        if self.use_hc_sequence_parallel:
            mtp = [multi_hidden] if self._mtp_hidden_buffer is not None else []
            gathered = sp_all_gather_packed(
                [sample_hidden_states, *mtp, *aux_hidden_states], full_num_tokens
            )
            sample_hidden_states = gathered[0].contiguous()
            if mtp:
                multi_hidden = gathered[1]
            aux_hidden_states = gathered[1 + len(mtp) :]
        if self._mtp_hidden_buffer is not None:
            # Capture the pre-final-mixer multi-stream hidden state
            # [T, hc_count*H] for the MTP drafter (zero extra compute:
            # this tensor is needed by the final mixer regardless).
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        if aux_hidden_states:
            return sample_hidden_states, aux_hidden_states
        return sample_hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = (
            (
                _remap_qsa_cache_scale_name(name, self._qsa_layer_ids),
                weight,
            )
            for name, weight in weights
        )
        weights = maybe_fuse_shared_experts(
            weights,
            fused_shared_expert_layers=self.fused_shared_expert_layers,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        # Non-persistent PLE state rebuilt in __init__; skip any ckpt
        # column for them.
        skip_substrs = (
            "hashstats_",
            "token_lookup",
            "hyper_connection_mixer.block_inject_weight",
        )
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={substr: None for substr in skip_substrs}
        )
        # The final HC mixer only exists on the last PP rank; earlier ranks
        # must drop its checkpoint weights instead of failing to place them.
        ignore_prefixes = (
            None
            if self.hyper_connection_mixer is not None
            else ["hyper_connection_mixer."]
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_prefixes=ignore_prefixes,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(
            weights,
            mapper=mapper,
        )
        return loaded


def _pattern_matches_layer(layer_name: str, patterns: Iterable[str]) -> bool:
    """Match a module path against compressed-tensors ignore rules (literal,
    suffix/prefix, or ``re:`` regular expression)."""
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
            find_matching_patterns,
        )

        return bool(find_matching_patterns(layer_name, patterns)[0])
    except Exception:
        import regex as re

        for pattern in patterns:
            pat = str(pattern)
            if pat.startswith("re:"):
                if re.match(pat[3:], layer_name):
                    return True
            elif pat == layer_name or layer_name.endswith(f".{pat}"):
                return True
        return False


def _should_unfuse_qkv_indexer(vllm_config: VllmConfig) -> bool:
    if vllm_config.lora_config is not None:
        return True
    quant_config = vllm_config.quant_config
    ignore = getattr(quant_config, "ignore", None)
    if not ignore:
        return False
    ignore_list = [str(p) for p in ignore]
    model_cfg = getattr(vllm_config, "model_config", None)
    hf_cfg = (
        getattr(model_cfg, "hf_text_config", None)
        or getattr(model_cfg, "hf_config", None)
        if model_cfg is not None
        else None
    )
    num_layers = int(getattr(hf_cfg, "num_hidden_layers", 4) or 4)
    layer_types = getattr(hf_cfg, "layer_types", None)
    if layer_types:
        qsa_indices = [
            index
            for index, layer_type in enumerate(layer_types)
            if layer_type in _QSA_LAYER_TYPES or "full_attention" in str(layer_type)
        ] or [0]
    else:
        qsa_indices = list(range(min(num_layers, 8)))
    for prefix in (
        "model.layers",
        "model.language_model.layers",
        "language_model.model.layers",
        "layers",
    ):
        for idx in qsa_indices:
            base = f"{prefix}.{idx}.self_attn"
            idx_ignored = _pattern_matches_layer(
                f"{base}.indexer.index_qk_proj", ignore_list
            )
            qkv_ignored = any(
                _pattern_matches_layer(f"{base}.{proj}", ignore_list)
                for proj in ("q_proj", "k_proj", "v_proj")
            )
            if idx_ignored != qkv_ignored:
                return True
    return False


class Qwen4ExpForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsHCSP,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    SupportsEagle3,
    Qwen4ExpMixtureOfExperts,
    IsHybrid,
):
    # The QSA indexer is not listed: quant configs read this mapping before the
    # model is built, and `Qwen4ExpQSAAttention` fuses `indexer.index_qk_proj`
    # into `qkv_proj` only when it is quantized like q/k/v.
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "kv_proj": ["key_proj", "value_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )
    requires_raw_input_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.scheduler_config = vllm_config.scheduler_config
        self.model = Qwen4ExpModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head: ParallelLMHead | PPMissingLayer
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)
        enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype)

    @staticmethod
    def get_model_state_cls():
        from vllm_metax.models.qwen4_exp.metax.model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        # Forward kwargs unchanged so the runner's _maybe_add_ngram_kwargs
        # path (query_start_loc / ngram_context) reaches Qwen4ExpModel.
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            **kwargs,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    @classmethod
    def get_ple_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
        )

    @classmethod
    def get_ple_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int]]:
        hf_config = vllm_config.model_config.hf_text_config
        conv_kernel_size = hf_config.ple_conv_kernel_size
        short_conv_dilation = hf_config.ngram_size
        conv_state_len = (conv_kernel_size - 1) * short_conv_dilation
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        hc_count = hf_config.hc_count
        hc_hidden_size = hf_config.hidden_size * hc_count
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=hc_hidden_size,
            conv_kernel=conv_state_len + 1,
            num_spec=num_spec,
        )

    @classmethod
    def get_gdn_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_gdn_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        if (
            os.environ.get("VLLM_METAX_GDN_DEFERRED_CONV", "0") == "1"
            and os.environ.get("VLLM_METAX_GDN_WY_SPEC_BLKS0", "0") == "1"
        ):
            num_spec = 0
        else:
            num_spec = (
                vllm_config.speculative_config.num_speculative_tokens
                if vllm_config.speculative_config
                else 0
            )
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return cls.get_gdn_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return cls.get_gdn_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        copy_funcs_by_type = {
            MambaAttentionBackendEnum.GDN_ATTN: cls.get_mamba_state_copy_func(),
            MambaAttentionBackendEnum.SHORT_CONV: (
                MambaStateCopyFuncCalculator.short_conv_state_copy_func()
            ),
        }
        missing_types = mamba_types - copy_funcs_by_type.keys()
        assert not missing_types, f"missing state copy funcs for {missing_types}"
        return {
            mamba_type: copy_funcs_by_type[mamba_type] for mamba_type in mamba_types
        }

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        """Return all MambaSpecs for this model (GDN layers + PLE layer).

        The PLE layer uses a separate short_conv MambaSpec whose page_size_bytes
        may exceed the GDN spec; callers should take the maximum.
        """
        return (
            MambaSpec(
                shapes=cls.get_gdn_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_gdn_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
            ),
            MambaSpec(
                shapes=cls.get_ple_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_ple_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
                tp_replicated=True,
            ),
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.model._mtp_hidden_buffer

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=mapper)
        if not getattr(self, "_defer_merge_gates", False):
            _maybe_merge_moe_gates(self.model.layers)
        return loaded


class Qwen4ExpProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen4ExpConfig:
        import transformers

        qwen4_moe_cfg = getattr(transformers, "Qwen4MoeConfig", None)
        if isinstance(qwen4_moe_cfg, type):
            return self.ctx.get_hf_config((Qwen4ExpConfig, qwen4_moe_cfg))
        return self.ctx.get_hf_config(Qwen4ExpConfig)


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen4ExpProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen4ExpForConditionalGeneration(
    Qwen3_5ForConditionalGeneration,
    HasInnerState,
    SupportsHCSP,
    SupportsEagle3,
    Qwen4ExpMixtureOfExperts,
):
    """Qwen3-VL vision tower backed by the Qwen4Exp language model."""

    requires_raw_input_tokens = True

    packed_modules_mapping = Qwen3_5ForConditionalGeneration.packed_modules_mapping | {
        "qkv_proj": Qwen4ExpForCausalLM.packed_modules_mapping["qkv_proj"],
        "kv_proj": ["key_proj", "value_proj"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }

    @staticmethod
    def get_model_state_cls():
        from vllm_metax.models.qwen4_exp.metax.model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    @classmethod
    def _get_vision_quant_config(
        cls,
        vision_config: PreTrainedConfig,
        model_quant_config: QuantizationConfig | None,
    ) -> QuantizationConfig | None:
        # A missing field inherits the checkpoint config; an explicit null disables it.
        if hasattr(vision_config, "quantization_config"):
            config = vision_config.quantization_config
        elif hasattr(vision_config, "compression_config"):
            config = vision_config.compression_config
        else:
            return model_quant_config
        if config is None:
            return None
        if not isinstance(config, dict) or not isinstance(
            config.get("quant_method"), str
        ):
            raise ValueError(
                "Qwen4Exp vision quantization config requires quant_method"
            )

        quant_config = get_quantization_config(config["quant_method"]).from_config(
            config
        )
        configure_quant_config(quant_config, cls)
        return quant_config

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        config: Qwen4ExpConfig = vllm_config.model_config.hf_config
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is None:
            raise ValueError(
                "Qwen4ExpForConditionalGeneration requires multimodal_config"
            )

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.language_model_only = multimodal_config.language_model_only
        if self.language_model_only:
            self.use_data_parallel = False
            self.is_multimodal_pruning_enabled = False
            self.video_pruning_method = None
            self.video_pruning_rate = 0.0
            self._tokenizer = None
            self.visual = StageMissingLayer("vision_tower")
            self._tower_model_names: list[str] = []
        else:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            self._init_video_pruning(multimodal_config)
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)

            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3_VisionTransformer(
                    config.vision_config,
                    norm_eps=config.text_config.rms_norm_eps,
                    quant_config=self._get_vision_quant_config(
                        config.vision_config, vllm_config.quant_config
                    ),
                    input_norm=build_mm_input_norm(self.model_config),
                    prefix=maybe_prefix(prefix, "visual"),
                )

        self.use_deepstack = (
            not self.language_model_only
            and bool(config.vision_config.deepstack_visual_indexes)
            and not isinstance(self.visual, StageMissingLayer)
        )
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.use_deepstack:
            self.deepstack_input_embeds = [
                torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.hidden_size,
                )
                for _ in range(self.deepstack_num_level)
            ]
            self.deepstack_input_embeds_num_tokens = 0

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen4ExpForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )
            # Defer gate merging until Qwen4ExpForConditionalGeneration.load_weights
            # finishes all shards (AutoWeightsLoader may invoke language_model per shard).
            self.language_model._defer_merge_gates = True

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        if not get_pp_group().is_first_rank and self.use_deepstack:
            assert self.language_model.model.start_layer >= len(
                config.vision_config.deepstack_visual_indexes
            ), (
                "start_layer should be greater than or equal to "
                "len(deepstack_visual_indexes)"
            )
        self.set_moe_parameters(self.language_model.model.layers)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        if self.language_model_only:
            raise ValueError(
                "Qwen4Exp language_model_only does not accept multimodal embeddings"
            )

        is_multimodal = _require_is_multimodal(is_multimodal)
        if self.use_deepstack:
            deepstack_input_embeds, multimodal_embeddings = (
                self._compute_deepstack_embeds(
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=multimodal_embeddings,
                    is_multimodal=is_multimodal,
                )
            )
        else:
            deepstack_input_embeds = None

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )
        if deepstack_input_embeds is not None:
            self._set_deepstack_input_embeds(deepstack_input_embeds)
        return inputs_embeds

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.language_model.get_mtp_target_hidden_states()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            deepstack_input_embeds = self._get_deepstack_input_embeds(
                inputs_embeds.size(0)
            )
        else:
            deepstack_input_embeds = None

        hidden_states = self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            query_start_loc=kwargs.get("query_start_loc"),
            ngram_context=kwargs.get("ngram_context"),
            deepstack_input_embeds=deepstack_input_embeds,
        )
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            self._clear_deepstack_input_embeds(inputs_embeds.size(0))
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None},
            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=mapper)
        _maybe_merge_moe_gates(self.language_model.model.layers)
        return loaded

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return Qwen4ExpForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return Qwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_funcs(mamba_types)

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        return Qwen4ExpForCausalLM.get_mamba_specs_from_config(vllm_config)


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpMixtureOfExperts",
    "Qwen4ExpModel",
    "Qwen4ExpSparseMoeBlock",
]
