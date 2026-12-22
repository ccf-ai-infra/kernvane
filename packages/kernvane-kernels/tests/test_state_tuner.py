# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CPU-runnable unit tests for unified L1+L2+L3 state autotuner and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kernvane_kernels.runtime.state_tuner import (
    HardwareCaps,
    ModelSignature,
    WorkloadEnvelope,
    recommend_state_config,
    save_state_policy,
    solve_hybrid_alignment,
)

C550 = HardwareCaps(
    arch="xcore1000",
    wave_size=64,
    num_cus=104,
    hbm_gb=64.0,
    hbm_bw_gbps=1500.0,
    native_mma_dtypes=("int8", "bf16", "fp16"),
)


def _qwen3_8b_sig() -> ModelSignature:
    return ModelSignature.from_config_dict(
        "Qwen3-8B",
        {
            "num_hidden_layers": 36,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "max_position_embeddings": 40960,
        },
    )


def _sage21_sig() -> ModelSignature:
    return ModelSignature.from_config_dict(
        "Sage-S2.1-Flash",
        {
            "text_config": {
                "num_hidden_layers": 45,
                "num_attention_heads": 64,
                "kv_lora_rank": 512,
                "qk_rope_head_dim": 0,
                "index_head_dim": 128,
                "index_kpool": 4,
                "index_topk": 2048,
                "layer_types": ["linear_attention"] * 34 + ["deepseek_sparse_attention"] * 11,
                "linear_attn_config": {"num_heads": 64, "head_dim": 128},
            }
        },
    )


def _qwen38_27b_sig() -> ModelSignature:
    return ModelSignature.from_config_dict(
        "Qwen3.8-27B",
        {
            "text_config": {
                "num_hidden_layers": 64,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "layer_types": ["linear_attention"] * 48 + ["full_attention"] * 16,
            }
        },
    )


def test_gqa_quality_tiers_select_shield_vs_bf16_vs_k8v4():
    sig = _qwen3_8b_sig()
    wl = WorkloadEnvelope(tp_size=1, avail_kv_gib_per_rank=37.5, concurrency=12, avg_ctx_len=33300, turns=2)

    strict = recommend_state_config(sig, C550, wl, quality_tier="strict")
    assert strict["recommended"]["plugin"] == "GQA-BF16"

    lossless = recommend_state_config(sig, C550, wl, quality_tier="lossless")
    assert lossless["recommended"]["plugin"] == "MX-GQA-K8V4-SHIELD"
    assert lossless["recommended"]["env_flags"]["KERNVANE_MX_GQA_SHIELD"] == "1"
    assert lossless["recommended"]["max_kv_tokens"] > 600_000

    maxcap = recommend_state_config(sig, C550, wl, quality_tier="max-cap")
    assert maxcap["recommended"]["plugin"] in ("MX-GQA-K8V4", "MX-GQA-K8V4-SHIELD")


def test_sage21_mla_selects_mx_mla_320_lossless_and_288_maxcap():
    sig = _sage21_sig()
    wl = WorkloadEnvelope(tp_size=8, avail_kv_gib_per_rank=9.46, concurrency=20, avg_ctx_len=77200, turns=2)

    lossless = recommend_state_config(sig, C550, wl, quality_tier="lossless")
    assert lossless["recommended"]["plugin"] == "MX-MLA-320"
    assert lossless["recommended"]["block_size"] == 256
    assert lossless["recommended"]["linear_state_dtype"] == "bfloat16"
    assert "--mamba-ssm-cache-dtype" in lossless["recommended"]["cli_flags"]
    assert "bfloat16" in lossless["recommended"]["cli_flags"]

    maxcap = recommend_state_config(sig, C550, wl, quality_tier="max-cap")
    assert maxcap["recommended"]["plugin"] == "MX-MLA-288"
    assert maxcap["recommended"]["max_kv_tokens"] > 2_000_000


def test_hybrid_fp16_reduces_mamba_padding_and_increases_capacity():
    sig = _qwen38_27b_sig()
    fp32 = solve_hybrid_alignment(sig, 2 * 416, tp_size=2, avail_gib=24.0, linear_state_dtype="float32")
    fp16 = solve_hybrid_alignment(sig, 2 * 416, tp_size=2, avail_gib=24.0, linear_state_dtype="float16")
    assert fp16["max_kv_tokens"] > fp32["max_kv_tokens"]
    assert fp16["mamba_pad_pct"] <= 5.0


def test_save_and_reload_policy_json(tmp_path: Path):
    sig = _qwen3_8b_sig()
    wl = WorkloadEnvelope()
    rep = recommend_state_config(sig, C550, wl, quality_tier="lossless")
    out = save_state_policy(rep, output=tmp_path / "policy.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["recommended"]["plugin"] == "MX-GQA-K8V4-SHIELD"
    assert loaded["arch"] == "xcore1000"


def test_unsupported_quality_tier_raises():
    with pytest.raises(ValueError):
        recommend_state_config(_qwen3_8b_sig(), C550, WorkloadEnvelope(), quality_tier="invalid")
