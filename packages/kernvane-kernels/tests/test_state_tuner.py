# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CPU-runnable unit tests for unified L1+L2+L3 state autotuner and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from dataclasses import replace

import pytest

from kernvane_kernels.runtime.state_tuner import (
    HardwareCaps,
    ModelSignature,
    WorkloadEnvelope,
    recommend_state_config,
    load_or_recommend,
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
                "layer_types": ["linear_attention"] * 34
                + ["deepseek_sparse_attention"] * 11,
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
    wl = WorkloadEnvelope(
        tp_size=1,
        avail_kv_gib_per_rank=37.5,
        concurrency=12,
        avg_ctx_len=33300,
        turns=2,
    )

    strict = recommend_state_config(sig, C550, wl, quality_tier="strict")
    assert strict["recommended"]["plugin"] == "GQA-BF16"

    # Synthetic calibration to exercise the gate, not model accuracy evidence.
    assert (
        recommend_state_config(sig, C550, wl, quality_tier="lossless")["recommended"][
            "plugin"
        ]
        == "GQA-BF16"
    )
    lossless = recommend_state_config(
        sig,
        C550,
        wl,
        quality_tier="lossless",
        l1_overrides={"MX-GQA-K8V4-SHIELD": 0.998},
    )
    assert lossless["recommended"]["plugin"] == "MX-GQA-K8V4-SHIELD"
    assert lossless["recommended"]["env_flags"]["KERNVANE_MX_GQA_SHIELD"] == "1"
    assert lossless["recommended"]["max_kv_tokens"] > 600_000

    maxcap = recommend_state_config(sig, C550, wl, quality_tier="max-cap")
    assert maxcap["recommended"]["plugin"] in ("MX-GQA-K8V4", "MX-GQA-K8V4-SHIELD")


def test_sage21_mla_selects_mx_mla_320_lossless_and_288_maxcap():
    sig = _sage21_sig()
    wl = WorkloadEnvelope(
        tp_size=8,
        avail_kv_gib_per_rank=9.46,
        concurrency=20,
        avg_ctx_len=77200,
        turns=2,
    )

    assert (
        recommend_state_config(
            sig, C550, wl, quality_tier="lossless", l1_overrides={"MX-MLA-320": 0.998}
        )["recommended"]
        is None
    )
    lossless = recommend_state_config(
        sig,
        C550,
        wl,
        quality_tier="lossless",
        l1_overrides={"MX-MLA-320:bfloat16": 0.998},
    )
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
    fp32 = solve_hybrid_alignment(
        sig, 2 * 416, tp_size=2, avail_gib=24.0, linear_state_dtype="float32"
    )
    fp16 = solve_hybrid_alignment(
        sig, 2 * 416, tp_size=2, avail_gib=24.0, linear_state_dtype="float16"
    )
    assert fp16["max_kv_tokens"] > fp32["max_kv_tokens"]
    assert fp16["mamba_pad_pct"] <= 5.0


def test_save_and_reload_policy_json(tmp_path: Path):
    sig = _qwen3_8b_sig()
    wl = WorkloadEnvelope()
    rep = recommend_state_config(
        sig,
        C550,
        wl,
        quality_tier="lossless",
        l1_overrides={"MX-GQA-K8V4-SHIELD": 0.998},
    )
    out = save_state_policy(rep, output=tmp_path / "policy.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["recommended"]["plugin"] == "MX-GQA-K8V4-SHIELD"
    assert loaded["arch"] == "xcore1000"


def test_unsupported_quality_tier_raises():
    with pytest.raises(ValueError):
        recommend_state_config(
            _qwen3_8b_sig(), C550, WorkloadEnvelope(), quality_tier="invalid"
        )


def test_auto_only_reuses_matching_observations(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    sig = _qwen3_8b_sig()
    wl = WorkloadEnvelope()
    rep = recommend_state_config(
        sig, C550, wl, l1_overrides={"MX-GQA-K8V4-SHIELD": 0.998}
    )
    # Serialized flags are not trusted as launch arguments.
    rep["recommended"]["env_flags"] = {"UNRELATED": "1"}
    save_state_policy(rep)
    match = load_or_recommend(sig, C550, wl, "lossless")["recommended"]
    assert match["plugin"] == "MX-GQA-K8V4-SHIELD"
    assert "UNRELATED" not in match["env_flags"]
    for model, hw, load, tier in (
        (sig, C550, replace(wl, tp_size=4), "lossless"),
        (sig, C550, replace(wl, concurrency=3), "lossless"),
        (sig, C550, replace(wl, avail_kv_gib_per_rank=24.0), "lossless"),
        (sig, replace(C550, hbm_gb=128.0), wl, "lossless"),
        (replace(sig, num_attn_layers=40), C550, wl, "lossless"),
        (sig, C550, wl, "strict"),
    ):
        assert (
            load_or_recommend(model, hw, load, tier)["recommended"]["plugin"]
            == "GQA-BF16"
        )


def test_fail_closed_on_unknown_hardware_bad_geometry_and_nan(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert HardwareCaps.detect().arch == "unknown"
    wl = WorkloadEnvelope()
    assert (
        recommend_state_config(
            _qwen3_8b_sig(), HardwareCaps.detect(), wl, quality_tier="max-cap"
        )["recommended"]["plugin"]
        == "GQA-BF16"
    )
    assert (
        recommend_state_config(
            replace(_sage21_sig(), kv_lora_rank=256), C550, wl, quality_tier="max-cap"
        )["recommended"]
        is None
    )
    with pytest.raises(ValueError):
        recommend_state_config(
            _qwen3_8b_sig(), C550, wl, l1_overrides={"fake": float("nan")}
        )
    with pytest.raises(ValueError):
        WorkloadEnvelope(tp_size=0)
    prior = recommend_state_config(_qwen3_8b_sig(), C550, wl, quality_tier="max-cap")[
        "recommended"
    ]
    assert prior["l1_source"] == "prior" and prior["l3_source"] == "estimate"


def test_cli_imports_only_matching_calibration(tmp_path, monkeypatch, capsys):
    from kernvane_kernels import cli

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(HardwareCaps, "detect", lambda: C550)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 36,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
            }
        )
    )
    base = ["tune-state", "--model", str(model), "--tp", "4"]
    cli.main(base)
    plan = json.loads(capsys.readouterr().out)
    assert plan["recommended"]["l1_source"] == "reference"
    measurements = tmp_path / "scores.json"
    measurements.write_text(
        json.dumps(
            {
                "policy_key": plan["policy_key"],
                "l1_scores": {"MX-GQA-K8V4-SHIELD": 0.998},
            }
        )
    )
    options = ["--l1-results", str(measurements), "--install"]
    cli.main(base + options)
    calibrated = json.loads(capsys.readouterr().out)
    assert calibrated["recommended"]["l1_source"] == "calibration"
    assert Path(calibrated["installed_path"]).is_file()
    with pytest.raises(SystemExit, match="2"):
        cli.main(base + options + ["--avg-ctx", "1024"])
