# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
from functools import lru_cache
from importlib import import_module

import torch

from vllm import envs, ir
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm, RMSNormGated
from vllm_metax.ops.c550_decode_ops import try_rmsnorm_bf16
from vllm_metax.ops.c550_moe_kda_ops import (
    is_c550_fast_rmsnorm_gated_enabled,
    try_fast_rmsnorm_gated_d128_bf16,
)

try:
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated
except ImportError:
    FusedRMSNormGated = None  # type: ignore[assignment,misc]

from vllm_metax import envs as metax_envs


@lru_cache(maxsize=1)
def _gemma_rmsnorm_wave64():
    try:
        import_module("vllm_metax._C_gemma_rmsnorm_wave64")
    except ModuleNotFoundError as exc:
        if exc.name != "vllm_metax._C_gemma_rmsnorm_wave64":
            raise
        return None

    @torch.library.register_fake("_C_gemma_rmsnorm_wave64::gemma_rmsnorm")
    def fake(input, weight, residual=None):
        return (
            torch.empty_like(input),
            torch.empty_like(input) if residual is not None else None,
        )

    return torch.ops._C_gemma_rmsnorm_wave64.gemma_rmsnorm


def _use_gemma_rmsnorm_wave64(x, weight, residual, eps):
    if (
        envs.VLLM_BATCH_INVARIANT
        or torch.compiler.is_compiling()
        or x.device.type != "cuda"
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[1] != 5120
        or not 1024 <= x.shape[0] <= 4096
        or weight.shape != (5120,)
        or eps != 1e-6
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    if residual is not None and residual.shape != x.shape:
        return False
    args = (x, weight) if residual is None else (x, weight, residual)
    if not all(
        t.device == x.device
        and t.dtype == x.dtype
        and t.is_contiguous()
        and t.data_ptr() % 8 == 0
        for t in args
    ):
        return False
    op = ir.ops.rms_norm if residual is None else ir.ops.fused_add_rms_norm
    # Gemma's effective weight is FP32, which the vllm_c provider
    # rejects for BF16 inputs. Preserve any other configured provider.
    if not all(p in ("native", "vllm_c") for p in op.get_priority()):
        return False
    props = torch.cuda.get_device_properties(x.device)
    return "C500" in props.name and props.warp_size == 64


@RMSNorm.register_oot
class MacaRMSNorm(RMSNorm):
    def forward_oot(self, x, residual=None):
        if self.variance_size_override is None and self.has_weight:
            out = try_rmsnorm_bf16(x, self.weight, self.variance_epsilon, residual)
            if out is not None:
                return out
        return self.forward_cuda(x, residual)


@GemmaRMSNorm.register_oot
class MacaGemmaRMSNorm(GemmaRMSNorm):
    def forward_oot(self, x, residual=None):
        if (
            metax_envs.VLLM_METAX_ENABLE_GEMMA_RMSNORM_WAVE64
            and _use_gemma_rmsnorm_wave64(
                x, self.weight, residual, self.variance_epsilon
            )
        ):
            op = _gemma_rmsnorm_wave64()
            if op is not None:
                y, residual_out = op(x, self.weight, residual)
                return y if residual is None else (y, residual_out)
        return self.forward_cuda(x, residual)


@RMSNormGated.register_oot
class MacaRMSNormGated(RMSNormGated):
    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)


if FusedRMSNormGated is not None:

    @FusedRMSNormGated.register_oot
    class MacaFusedRMSNormGated(FusedRMSNormGated):
        def forward_oot(
            self,
            x: torch.Tensor,
            g: torch.Tensor,
            residual: torch.Tensor | None = None,
            prenorm: bool = False,
            residual_in_fp32: bool = False,
        ) -> torch.Tensor:
            if (
                is_c550_fast_rmsnorm_gated_enabled()
                and residual is None
                and not prenorm
                and x.is_cuda
                and g.is_cuda
                and x.dtype == torch.bfloat16
                and g.dtype == torch.bfloat16
                and x.shape[-1] == 128
                and x.numel() == g.numel()
                and (
                    self.weight is None
                    or (self.weight.is_cuda and self.weight.dtype == torch.bfloat16)
                )
            ):
                fast_out = try_fast_rmsnorm_gated_d128_bf16(
                    x,
                    g,
                    self.weight,
                    self.eps,
                    self.activation,
                    residual=residual,
                    prenorm=prenorm,
                )
                if fast_out is not None:
                    return fast_out
                from vllm_metax.models.glm5next.metax.sage21_prefill_kernels import (
                    fused_rms_norm_gated_maca,
                )

                return fused_rms_norm_gated_maca(
                    x, g, self.weight, eps=self.eps, activation=self.activation
                )
            return self.forward_native(x, g, residual, prenorm, residual_in_fp32)
