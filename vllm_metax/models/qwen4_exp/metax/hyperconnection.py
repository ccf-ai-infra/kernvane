# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities — NVIDIA model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This NVIDIA variant
delays each HC combine to the following HC mix boundary. HC glue kernels,
including fused combine+RMSNorm, live in ``ops/hc.py``; projections remain
standard vLLM Linear modules.

Hidden states between layers have shape ``[..., HC*HS]`` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

import os

import torch
from torch import nn

import vllm.envs as envs
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.platforms import current_platform

from vllm_metax.models.qwen4_exp.common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from vllm_metax.models.qwen4_exp.metax.ops.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_combine_norm_int8_quant,
    hc_combine_norm_int8_quant_v2,
    hc_down_bf16_tc_decode,
    hc_gate_mix,
    hc_silu,
    hc_silu_int8_quant_256,
    hc_up_gate_mix,
    hc_up_gate_mix_w8a8,
)


# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------
class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    ``combine_and_mix()`` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output, it fuses its
    residual combine with the RMSNorm. A missing injection selects unit-weight
    combine. Final mixers use ``use_combine=False`` and do not produce a new
    injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules (merged replicated linear for down+inject).
    Eligible down+inject projections use the fused SiLU GEMM; other projections
    use their Linear module's GEMM dispatch.
    """

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.lora_rank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is physically padded to 16 rows to ensure
        # good alignment and performant implementation chosen by CuBLAS heuristics.
        self.pad_size = (-(self.lora_rank + self.hc_count)) % 16 if use_combine else 0
        if use_combine:
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                [self.lora_rank, self.hc_count]
                + ([self.pad_size] if self.pad_size else []),
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                return_bias=False,
                disable_tp=True,
            )
            weight = self.input_mix_weight_down_block_inject.weight
            self._use_hc_down_silu = (
                weight.shape[1] % 8 == 0
                and weight.dtype == torch.bfloat16
                and current_platform.has_device_capability(90)
            )
        else:
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                self.lora_rank,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        self.input_mix_weight_up = ReplicatedLinear(
            self.lora_rank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )
        self._w9_hc_checked = False
        self._w9_up_q: torch.Tensor | None = None
        self._w9_up_s: torch.Tensor | None = None
        self._w9_down_bf16: torch.Tensor | None = None
        self._w9_down_w_kn: torch.Tensor | None = None
        self._w9_down_w_s: torch.Tensor | None = None

    def _down_and_inject(
        self, xn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Down projection + SiLU; also returns injection logits if combined."""
        if not self.use_combine:
            return hc_silu(self.input_mix_weight_down(xn), self.hc_count), None

        # NOTE(metax): maca does not support cutedsl `fused hc_down_silu`
        use_fused = False  # noqa: F804
        down_and_injection = self.input_mix_weight_down_block_inject(xn)
        split_sizes = [self.lora_rank, self.hc_count, self.pad_size]
        lora, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        return hc_silu(lora, self.hc_count), injection

    def _ensure_w9_hc_weights(self) -> None:
        """Lazily prepare decode-only INT8 weights for HC Up W8A8 & HC Down Opt.

        Original BF16 weights remain untouched so prefill/PIECEWISE (tf_ctx512/4096)
        stay 100% 0-bit-diff exact.
        """
        if getattr(self, "_w9_hc_checked", False):
            return
        if torch.cuda.is_current_stream_capturing():
            return
        self._w9_hc_checked = True
        self._w9_up_q = None
        self._w9_up_s = None
        self._w9_down_bf16 = None
        self._w9_down_w_kn = None
        self._w9_down_w_s = None
        if not (
            self.hc_count == 4 and self.hidden_size == 2048 and self.lora_rank == 256
        ):
            return

        with torch.inference_mode(False), torch.no_grad():
            if os.environ.get("VLLM_METAX_HC_UP_W8A8", "0") != "0":
                w_up = self.input_mix_weight_up.weight
                if (
                    w_up.is_cuda
                    and w_up.dtype == torch.bfloat16
                    and w_up.shape == (8192, 256)
                ):
                    wf = w_up.data.float()
                    sc = (wf.abs().amax(dim=-1) / 127.0).clamp_(min=1e-12)
                    wq = (
                        (wf / sc[:, None])
                        .round()
                        .clamp_(-127.0, 127.0)
                        .to(torch.int8)
                        .contiguous()
                    )
                    self._w9_up_q = wq
                    self._w9_up_s = sc.contiguous()

            if os.environ.get("VLLM_METAX_HC_DOWN_OPT", "0") != "0":
                w_dn = (
                    self.input_mix_weight_down_block_inject.weight
                    if self.use_combine
                    else self.input_mix_weight_down.weight
                )
                exp_rows = 256 + 4 + self.pad_size if self.use_combine else 256
                if (
                    w_dn.is_cuda
                    and w_dn.dtype == torch.bfloat16
                    and w_dn.shape == (exp_rows, 8192)
                ):
                    n_active = 260 if self.use_combine else 256
                    self._w9_down_bf16 = w_dn.data[:n_active].contiguous()
                    wf = w_dn.data.float()
                    sc = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_(min=1e-12)
                    wq = (
                        (wf / sc)
                        .round()
                        .clamp_(-127.0, 127.0)
                        .to(torch.int8)
                        .contiguous()
                    )
                    self._w9_down_w_kn = wq.t()
                    self._w9_down_w_s = sc.contiguous()

    def _is_w9_full_decode(self, x: torch.Tensor) -> bool:
        if not (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and 0 < x.shape[0] <= 128
            and self.hc_count == 4
            and self.hidden_size == 2048
            and self.lora_rank == 256
            and self.hc_norm.weight.dtype == torch.bfloat16
        ):
            return False
        from vllm_metax.ops.c550_qwen4_ops import (
            is_w9_full_decode_ctx,
        )

        return is_w9_full_decode_ctx()

    def _run_w9_decode_pipeline(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        m = hidden_states.shape[0]
        use_up_w8 = self._w9_up_q is not None
        use_dn_opt = self._w9_down_bf16 is not None

        if use_dn_opt and m > 32 and self._w9_down_w_kn is not None:
            # M >= 48 (k>=5 c=8, c=32): fused 4-stream-parallel NT=512 combine+norm+quant_v2
            # (-29us/it @M=48, -81us/it @M=56, -89us/it @M=64; 32<M<48 stays unfused).
            from vllm_metax.model_executor.layers.quantization import (
                _python_api_ops as _mctlass_ops,
            )

            if (
                m >= 48
                and os.environ.get("VLLM_METAX_HC_COMBINE_NORM_QUANT_V2", "1") != "0"
            ):
                nt = int(
                    os.environ.get("VLLM_METAX_HC_COMBINE_NORM_QUANT_V2_NT", "512")
                )
                hs_out, xn, xn_q, xn_s = hc_combine_norm_int8_quant_v2(
                    hidden_states,
                    prev_block_output,
                    prev_injection,
                    self.hc_norm.weight,
                    self.config.rms_norm_eps,
                    self.hc_count,
                    nthreads=nt,
                )
                if hs_out is not None:
                    hidden_states = hs_out
            else:
                import vllm._custom_ops as _vops

                if prev_block_output is not None:
                    hidden_states, xn = hc_combine_norm(
                        hidden_states,
                        prev_block_output,
                        prev_injection,
                        self.hc_norm.weight,
                        self.config.rms_norm_eps,
                        self.hc_count,
                    )
                else:
                    xn = grouped_gemma_rmsnorm(
                        hidden_states,
                        self.hc_norm.weight,
                        self.config.rms_norm_eps,
                        self.hc_count,
                    )
                xn_q, xn_s, _ = _vops.scaled_int8_quant(
                    xn if xn.is_contiguous() else xn.contiguous(),
                    None,
                    None,
                    symmetric=True,
                )
            down_out = _mctlass_ops.cutlass_scaled_mm(
                xn_q,
                self._w9_down_w_kn,
                scale_a=xn_s,
                scale_b=self._w9_down_w_s,
                out_dtype=xn.dtype,
                bias=None,
            )
            injection = down_out[:, 256:260] if self.use_combine else None
            lora_raw = down_out[:, :256]
            if use_up_w8:
                lora_q, lora_s = hc_silu_int8_quant_256(lora_raw, self.hc_count)
                assert self._w9_up_q is not None and self._w9_up_s is not None
                block_input = hc_up_gate_mix_w8a8(
                    lora_q, lora_s, self._w9_up_q, self._w9_up_s, xn
                )
            else:
                lora = hc_silu(lora_raw, self.hc_count)
                block_input = hc_up_gate_mix(lora, self.input_mix_weight_up.weight, xn)
            return hidden_states, block_input, injection

        # M <= 32 (or HC_DOWN_OPT=0): standard fast combine_norm -> BF16 TC hc_down -> HC Up W8A8
        if prev_block_output is not None:
            hidden_states, xn = hc_combine_norm(
                hidden_states,
                prev_block_output,
                prev_injection,
                self.hc_norm.weight,
                self.config.rms_norm_eps,
                self.hc_count,
            )
        else:
            xn = grouped_gemma_rmsnorm(
                hidden_states,
                self.hc_norm.weight,
                self.config.rms_norm_eps,
                self.hc_count,
            )

        if use_dn_opt and m <= 32:
            assert self._w9_down_bf16 is not None
            lora_out, lora_s, injection = hc_down_bf16_tc_decode(
                xn, self._w9_down_bf16, self.hc_count, self.use_combine, use_up_w8
            )
            if use_up_w8:
                assert (
                    lora_s is not None
                    and self._w9_up_q is not None
                    and self._w9_up_s is not None
                )
                block_input = hc_up_gate_mix_w8a8(
                    lora_out, lora_s, self._w9_up_q, self._w9_up_s, xn
                )
            else:
                block_input = hc_up_gate_mix(
                    lora_out, self.input_mix_weight_up.weight, xn
                )
            return hidden_states, block_input, injection

        # Fallback: HC_DOWN_OPT=0 with HC_UP_W8A8=1
        if self.use_combine:
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lora_raw, injection, _ = down_and_injection.split(
                [self.lora_rank, self.hc_count, self.pad_size], dim=-1
            )
        else:
            lora_raw = self.input_mix_weight_down(xn)
            injection = None
        if use_up_w8:
            lora_q, lora_s = hc_silu_int8_quant_256(lora_raw, self.hc_count)
            assert self._w9_up_q is not None and self._w9_up_s is not None
            block_input = hc_up_gate_mix_w8a8(
                lora_q, lora_s, self._w9_up_q, self._w9_up_s, xn
            )
        else:
            lora = hc_silu(lora_raw, self.hc_count)
            block_input = hc_up_gate_mix(lora, self.input_mix_weight_up.weight, xn)
        return hidden_states, block_input, injection

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        self._ensure_w9_hc_weights()
        if (
            self._w9_up_q is not None or self._w9_down_bf16 is not None
        ) and self._is_w9_full_decode(hidden_states):
            return self._run_w9_decode_pipeline(hidden_states, None, None)

        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lora, injection = self._down_and_inject(xn)
        w_up = self.input_mix_weight_up.weight
        if (
            self.hc_count == 4
            and self.hidden_size == 2048
            and self.lora_rank == 256
            and lora.shape[0] <= 128
            and lora.dtype == torch.bfloat16
            and xn.dtype == torch.bfloat16
            and w_up.dtype == torch.bfloat16
            and w_up.is_contiguous()
            and lora.is_cuda
        ):
            block_input = hc_up_gate_mix(lora, w_up, xn)
        else:
            gate = self.input_mix_weight_up(lora)  # [M, D]
            block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        ``hidden_states`` is the multi-stream state from before the pending
        block's mix. Its combine with ``block_output`` is fused with this
        module's input RMSNorm. A missing injection applies the block output
        to every stream with unit weight.
        """
        self._ensure_w9_hc_weights()
        if (
            (self._w9_up_q is not None or self._w9_down_bf16 is not None)
            and self._is_w9_full_decode(hidden_states)
            and prev_block_output.dtype == torch.bfloat16
            and (prev_injection is None or prev_injection.dtype == torch.bfloat16)
        ):
            return self._run_w9_decode_pipeline(
                hidden_states, prev_block_output, prev_injection
            )

        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lora, injection = self._down_and_inject(xn)
        w_up = self.input_mix_weight_up.weight
        if (
            self.hc_count == 4
            and self.hidden_size == 2048
            and self.lora_rank == 256
            and lora.shape[0] <= 128
            and lora.dtype == torch.bfloat16
            and xn.dtype == torch.bfloat16
            and w_up.dtype == torch.bfloat16
            and w_up.is_contiguous()
            and lora.is_cuda
        ):
            block_input = hc_up_gate_mix(lora, w_up, xn)
        else:
            gate = self.input_mix_weight_up(lora)  # [M, D]
            block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
