# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CPU-only checks for variant- and version-agnostic devmode discovery."""

from types import SimpleNamespace as NS
import unittest

import torch
import torch.nn as nn

from edit_sites import Binding
from native_sites import LocalCompute
from vllm_compat import (
    check_model_mode_invariants,
    find_attention,
    find_local_gemm,
    find_mlp_target,
    find_moe_sum_target,
    find_rms_norm,
    has_cudagraph_runner,
)


class _CustomNorm(nn.Module):
    def __init__(self, width=4096):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=torch.bfloat16))
        self.variance_epsilon = 1e-6

    def forward(self, x):
        return x


class _CustomAct(nn.Module):
    def forward(self, x):
        return x


class _CustomLinearMethod:
    def apply(self, layer, x, bias=None):
        return x @ layer.weight.t()


class _CustomProj(nn.Module):
    def __init__(self, out_dim=4096, in_dim=1024):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros((out_dim, in_dim), dtype=torch.bfloat16))
        self.bias = None
        self.quant_method = _CustomLinearMethod()


class _CustomAttnImpl:
    def __init__(self, num_heads=8, num_kv_heads=2, head_size=128):
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.scale = head_size**-0.5
        self.dcp_world_size = 1
        self.alibi_slopes = None
        self.sliding_window = (-1, -1)
        self.logits_soft_cap = 0.0

    def forward(self, *args, **kwargs):
        return args[-1]


class _CustomAttnWrapper(nn.Module):
    def __init__(self, impl):
        super().__init__()
        self.impl = impl


class _CustomFusedExpertsImpl:
    def moe_sum(self, x, out):
        out.copy_(x.sum(dim=1))


class _CustomDenseModel(nn.Module):
    """Non-Qwen3 custom hierarchy and arbitrary variant class names."""

    def __init__(self):
        super().__init__()
        layer = nn.Module()
        layer.input_layernorm = _CustomNorm(4096)
        self_attn = nn.Module()
        self_attn.out_proj = _CustomProj(4096, 1024)
        self_attn.attn = _CustomAttnWrapper(_CustomAttnImpl(8, 2, 128))
        layer.self_attn = self_attn
        mlp = nn.Module()
        mlp.act_fn = _CustomAct()
        layer.mlp = mlp
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList([layer])


class _CustomMoEModel(nn.Module):
    """Arbitrary MoE hierarchy without Qwen3MoeSparseMoeBlock or TritonExperts."""

    def __init__(self):
        super().__init__()
        layer = nn.Module()
        layer.input_layernorm = _CustomNorm(2048)
        mlp = nn.Module()
        mlp.enable_eplb = False
        mlp.shared_expert = None
        mlp.experts = NS(
            routed_experts=NS(
                quant_method=NS(
                    moe_kernel=NS(fused_experts=_CustomFusedExpertsImpl())
                )
            )
        )
        layer.mlp = mlp
        self.layers = nn.ModuleList([layer])


def _make_worker(model, *, model_type="custom_arch", with_v2_attr=False, tp=4):
    cfg = NS(
        compilation_config=NS(mode=0, cudagraph_mode=NS(name="FULL_DECODE_ONLY")),
        cache_config=NS(enable_prefix_caching=False),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
        parallel_config=NS(
            enable_dbo=False,
            world_size=tp,
            tensor_parallel_size=tp,
            data_parallel_size=1,
            enable_expert_parallel=False,
        ),
        model_config=NS(
            max_model_len=256,
            hf_config=NS(
                model_type=model_type,
                hidden_size=2048,
                num_experts=64,
                num_experts_per_tok=8,
            ),
        ),
    )
    runner = NS(
        cudagraph_manager=object(),
        model_state=NS(supports_mm_inputs=False),
        execute_model_state=None,
        block_tables=NS(redirect_writes_to_null_block=False),
    )
    attrs = dict(vllm_config=cfg, model_runner=runner, get_model=lambda: model)
    if with_v2_attr:
        attrs["use_v2_model_runner"] = True
    return NS(**attrs)


class CompatTests(unittest.TestCase):
    def test_v035_worker_without_use_v2_attr_passes_invariants(self):
        worker = _make_worker(_CustomDenseModel(), model_type="llama4", with_v2_attr=False)
        self.assertTrue(has_cudagraph_runner(worker))
        check_model_mode_invariants(worker)

    def test_legacy_v1_worker_is_rejected(self):
        worker = _make_worker(_CustomDenseModel(), with_v2_attr=True)
        worker.use_v2_model_runner = False
        self.assertFalse(has_cudagraph_runner(worker))
        with self.assertRaises(RuntimeError):
            check_model_mode_invariants(worker)

    def test_dense_discovery_ignores_variant_class_and_model_names(self):
        model = _CustomDenseModel()
        norm = find_rms_norm(model)
        self.assertIs(norm, model.transformer.layers[0].input_layernorm)

        mlp, act = find_mlp_target(model, moe=False)
        self.assertIs(mlp, model.transformer.layers[0].mlp)
        self.assertIs(act, model.transformer.layers[0].mlp.act_fn)

        proj, qmethod, attr = find_local_gemm(model)
        self.assertIs(proj, model.transformer.layers[0].self_attn.out_proj)
        self.assertIs(qmethod, proj.quant_method)
        self.assertEqual(attr, "apply")

        attn_layer, attn_impl = find_attention(model)
        self.assertIs(attn_layer, model.transformer.layers[0].self_attn.attn)
        self.assertIs(attn_impl, attn_layer.impl)

    def test_moe_discovery_ignores_qwen3_and_triton_names(self):
        model = _CustomMoEModel()
        mlp, experts = find_mlp_target(model, moe=True)
        self.assertIs(mlp, model.layers[0].mlp)
        self.assertIs(experts, model.layers[0].mlp.experts)

        block, target = find_moe_sum_target(model)
        self.assertIs(block, model.layers[0].mlp)
        self.assertTrue(callable(target.moe_sum))

    def test_explicit_site_path_override(self):
        model = _CustomDenseModel()
        norm = find_rms_norm(model, site_path="transformer.layers.0.input_layernorm")
        self.assertIs(norm, model.transformer.layers[0].input_layernorm)

    def test_bindings_install_and_restore_cleanly_on_custom_variants(self):
        dense = _CustomDenseModel()
        worker = _make_worker(dense, model_type="deepseek_v4", tp=4)
        state = NS(hits=None, impl=None, fault=None)

        for cls, site in (
            (Binding, "rms"),
            (LocalCompute, "gemm"),
            (LocalCompute, "attn"),
        ):
            b = cls(worker, state, site)
            self.assertTrue(b.clean())
            b.install(True)
            self.assertFalse(b.clean())
            b.install(False)
            self.assertTrue(b.clean())

        moe = _CustomMoEModel()
        moe_worker = _make_worker(moe, model_type="custom_moe", tp=4)
        b_moe = LocalCompute(moe_worker, state, "moe_sum")
        self.assertTrue(b_moe.clean())
        b_moe.install(True)
        self.assertFalse(b_moe.clean())
        b_moe.install(False)
        self.assertTrue(b_moe.clean())


if __name__ == "__main__":
    unittest.main()
