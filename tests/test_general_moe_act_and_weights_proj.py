# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CPU-safe contract tests for general MoE SiLU+clamp+INT8 fusion and indexer weights_proj."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_triton_moe_general_fused_swiglu_int8_contract() -> None:
    src = (
        REPO_ROOT / "vllm_metax/model_executor/layers/fused_moe/experts/triton_moe.py"
    ).read_text(encoding="utf-8")

    # Supports both W8A8 and W4A8 dynamic per-token INT8 MoE with arbitrary (E, K, N, limit)
    assert "self.quant_config.use_int8_w8a8" in src
    assert 'getattr(self.quant_config, "use_int4_w4a8", False)' in src
    assert "_c550_ops.is_c550_fast_decode_ops_enabled()" in src
    assert "_c550_ops.fused_silu_mul_clamp_int8_quant(" in src
    assert "float(self.activation_config.clamp_limit)" in src
    # Graceful fallback when extension is unavailable
    assert "if fused_int8_act is not None:" in src


def test_indexer_weights_proj_bf16_fp32_contract() -> None:
    src = (REPO_ROOT / "vllm_metax/models/glm5next/common/attention.py").read_text(
        encoding="utf-8"
    )

    assert "self._wp_bf16: torch.Tensor | None = None" in src
    assert "1 <= hidden_states.shape[0] <= 64" in src
    assert "_c550_ops.is_c550_fast_decode_ops_enabled()" in src
    assert "_c550_ops.fused_gate_linear_fp32(" in src
    # Preserves FP32 fallback for prefill (M > 64) or when extension is absent
    assert "if weights is None:" in src
    assert "torch.mm(hidden_states.float(), self._wp_fp32)" in src
