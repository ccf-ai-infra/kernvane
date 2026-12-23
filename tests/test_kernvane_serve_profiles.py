# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for tools/kernvane.py serve --profile presets and guardrails."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
KERNVANE_TOOL = REPO_ROOT / "tools/kernvane.py"


def _load_kernvane_tool():
    spec = importlib.util.spec_from_file_location("kernvane_tool_mod", KERNVANE_TOOL)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sage21_agent_tp8_pure_hbm_defaults():
    kv = _load_kernvane_tool()
    flags, env, added = kv.apply_serve_profile("sage21-agent-tp8", [], {})

    assert env["KERNVANE_SAGE21_INT8_KV_656"] == "1"
    assert added == {"KERNVANE_SAGE21_INT8_KV_656": "1"}
    assert kv._get_cli_flag_value(flags, "--tensor-parallel-size") == "8"
    assert kv._get_cli_flag_value(flags, "--max-model-len") == "524288"
    assert kv._get_cli_flag_value(flags, "--block-size") == "256"
    assert kv._get_cli_flag_value(flags, "--kv-cache-dtype") == "fp8_ds_mla"
    assert kv._get_cli_flag_value(flags, "--max-num-batched-tokens") == "4096"
    assert kv._get_cli_flag_value(flags, "--gpu-memory-utilization") == "0.90"
    assert kv._get_cli_flag_value(flags, "--max-num-active-seqs") == "16"
    assert kv._get_cli_flag_value(flags, "--prefix-cache-retention-interval") == "1280"
    assert "--enable-prefix-caching" in flags
    assert "--async-scheduling" in flags
    assert "--disable-log-requests" in flags
    assert "--disable-uvicorn-access-log" in flags
    assert "--long-prefill-token-threshold" not in flags
    assert "--enable-mamba-shared-prefix-checkpoint" not in flags

    spec_raw = kv._get_cli_flag_value(flags, "--speculative-config")
    assert spec_raw is not None
    spec_cfg = json.loads(spec_raw)
    assert spec_cfg["method"] == "mtp"
    assert spec_cfg["num_speculative_tokens"] == 4
    assert spec_cfg["num_speculative_tokens_per_batch_size"] == [
        [1, 4, 4],
        [5, 16, 3],
    ]


def test_sage21_agent_tp8_mooncake_lowers_mem_util_and_strips_expandable_segments():
    kv = _load_kernvane_tool()
    base_env = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,max_split_size_mb:512",
        "PYTORCH_ALLOC_CONF": "expandable_segments:true",
    }
    flags, env, _ = kv.apply_serve_profile(
        "sage21-agent-tp8", [], base_env, mooncake_dram_gb=32
    )

    assert kv._get_cli_flag_value(flags, "--gpu-memory-utilization") == "0.88"
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:512"
    assert "PYTORCH_ALLOC_CONF" not in env


def test_sage21_prefill_tp8_defaults():
    kv = _load_kernvane_tool()
    flags, env, _ = kv.apply_serve_profile("sage21-prefill-tp8", [], {})

    assert env["KERNVANE_SAGE21_INT8_KV_656"] == "1"
    assert kv._get_cli_flag_value(flags, "--max-num-batched-tokens") == "16384"
    assert kv._get_cli_flag_value(flags, "--gpu-memory-utilization") == "0.85"
    assert kv._get_cli_flag_value(flags, "--block-size") == "256"
    assert "--speculative-config" not in flags
    assert "--max-num-active-seqs" not in flags


def test_user_overrides_take_precedence_without_duplicates():
    kv = _load_kernvane_tool()
    user_extra = [
        "-tp",
        "4",
        "--max-num-batched-tokens=8192",
        "--gpu-memory-utilization",
        "0.85",
        "--enable-log-requests",
        "--no-async-scheduling",
    ]
    user_env = {"KERNVANE_SAGE21_INT8_KV_656": "0"}
    flags, env, added = kv.apply_serve_profile("sage21-agent-tp8", user_extra, user_env)

    assert env["KERNVANE_SAGE21_INT8_KV_656"] == "0"
    assert added == {}
    assert "--tensor-parallel-size" not in flags
    assert kv._infer_tp_size(flags) == 4
    assert flags.count("--max-num-batched-tokens") == 0
    assert kv._get_cli_flag_value(flags, "--max-num-batched-tokens") == "8192"
    assert flags.count("--gpu-memory-utilization") == 1
    assert kv._get_cli_flag_value(flags, "--gpu-memory-utilization") == "0.85"
    assert "--disable-log-requests" not in flags
    assert "--enable-log-requests" in flags
    assert "--async-scheduling" not in flags
    assert "--no-async-scheduling" in flags


def test_sage21_rejects_non_256_block_size_with_int8_kv():
    kv = _load_kernvane_tool()
    with pytest.raises(ValueError, match="requires --block-size 256"):
        kv.apply_serve_profile("sage21-agent-tp8", ["--block-size", "64"], {})


def test_sage21_retention_interval_override_and_guardrail():
    kv = _load_kernvane_tool()
    flags, _, _ = kv.apply_serve_profile(
        "sage21-agent-tp8", ["--prefix-cache-retention-interval", "5120"], {}
    )
    assert kv._get_cli_flag_value(flags, "--prefix-cache-retention-interval") == "5120"

    flags_zero, _, _ = kv.apply_serve_profile(
        "sage21-agent-tp8", ["--prefix-cache-retention-interval=0"], {}
    )
    assert (
        kv._get_cli_flag_value(flags_zero, "--prefix-cache-retention-interval") == "0"
    )

    with pytest.raises(ValueError, match="multiple of the 1280-token"):
        kv.apply_serve_profile(
            "sage21-agent-tp8", ["--prefix-cache-retention-interval", "4096"], {}
        )
    with pytest.raises(ValueError, match="multiple of the 1280-token"):
        kv.apply_serve_profile(
            "sage21-agent-tp8", ["--prefix-cache-retention-interval", "-1280"], {}
        )


def test_unknown_profile_rejected():
    kv = _load_kernvane_tool()
    with pytest.raises(ValueError, match="Unknown serve profile"):
        kv.apply_serve_profile("does-not-exist", [], {})


def test_cli_dry_run_agent_and_mooncake():
    proc = subprocess.run(
        [
            sys.executable,
            str(KERNVANE_TOOL),
            "serve",
            "--model",
            "/path/to/model",
            "--port",
            "8100",
            "--profile",
            "sage21-agent-tp8",
            "--mooncake-dram-gb",
            "32",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["profile"] == "sage21-agent-tp8"
    assert payload["tp_size"] == 8
    assert payload["env_overrides"] == {"KERNVANE_SAGE21_INT8_KV_656": "1"}
    cmd = payload["vllm_cmd"]
    assert "--max-num-batched-tokens" in cmd
    assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "4096"
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.88"
    assert "--kv-transfer-config" in cmd
    assert payload["mooncake_store"]["global_segment_size"] == "32GB"


def test_cli_dry_run_kv_policy_gqa_and_hybrid_models(tmp_path: Path):
    # Standard GQA model (Qwen3-8B style) -> no measured scores: preserve reference precision
    gqa_dir = tmp_path / "qwen3_gqa"
    gqa_dir.mkdir()
    (gqa_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "num_hidden_layers": 36,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
            }
        ),
        encoding="utf-8",
    )
    proc_gqa = subprocess.run(
        [
            sys.executable,
            str(KERNVANE_TOOL),
            "serve",
            "--model",
            str(gqa_dir),
            "--port",
            "8101",
            "--kv-policy",
            "lossless",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload_gqa = json.loads(proc_gqa.stdout)
    assert payload_gqa["kv_policy"]["plugin"] == "GQA-BF16"
    assert payload_gqa["env_overrides"]["KERNVANE_MX_GQA_K8V4"] == "0"
    assert payload_gqa["env_overrides"]["KERNVANE_MX_GQA_SHIELD"] == "0"

    # Hybrid GQA + GDN model (D=256) -> unverified linear-state reduction is disabled
    hyb_dir = tmp_path / "qwen38_hybrid"
    hyb_dir.mkdir()
    (hyb_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_next",
                "num_hidden_layers": 64,
                "full_attention_interval": 4,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
            }
        ),
        encoding="utf-8",
    )
    proc_hyb = subprocess.run(
        [
            sys.executable,
            str(KERNVANE_TOOL),
            "serve",
            "--model",
            str(hyb_dir),
            "--port",
            "8102",
            "--kv-policy",
            "lossless",
            "--dry-run",
            "--",
            "-tp",
            "2",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload_hyb = json.loads(proc_hyb.stdout)
    assert payload_hyb["kv_policy"]["plugin"] == "GQA-BF16"
    assert payload_hyb["kv_policy"]["linear_state_dtype"] == "float32"
    assert "--mamba-ssm-cache-dtype" in payload_hyb["vllm_cmd"]
    assert payload_hyb["kv_policy"]["l1_source"] == "reference"


def test_kv_policy_respects_user_env_and_flag_overrides(tmp_path: Path, monkeypatch):
    kv = _load_kernvane_tool()
    gqa_dir = tmp_path / "qwen3_gqa"
    gqa_dir.mkdir()
    (gqa_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "num_hidden_layers": 36,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    st = kv._import_state_tuner()
    hw = st.HardwareCaps("xcore1000", 64, 104, 64.0, 1500.0, ("int8", "bf16", "fp16"))
    monkeypatch.setattr(st.HardwareCaps, "detect", lambda: hw)
    st.save_state_policy(
        st.recommend_state_config(
            st.ModelSignature.from_model_dir(gqa_dir),
            hw,
            st.WorkloadEnvelope(),
            l1_overrides={"MX-GQA-K8V4-SHIELD": 0.998},
        )
    )
    fresh = kv.apply_kv_policy("auto", str(gqa_dir), [], {}, {})[3]
    assert fresh["plugin"] == "MX-GQA-K8V4-SHIELD"
    changed = kv.apply_kv_policy("auto", str(gqa_dir), ["-tp", "4"], {}, {})[3]
    assert changed["plugin"] == "GQA-BF16"
    assert changed["max_kv_tokens"] != fresh["max_kv_tokens"]
    flags, env, added, summary = kv.apply_kv_policy(
        "lossless",
        str(gqa_dir),
        ["--block-size", "64"],
        {"KERNVANE_MX_GQA_SHIELD": "0"},
        {},
        user_extra=["--block-size", "64"],
        user_env={"KERNVANE_MX_GQA_SHIELD": "0"},
    )
    assert summary is not None and summary["plugin"] is None
    assert summary["status"] == "OVERRIDDEN"
    assert summary["proposed_plugin"] == "MX-GQA-K8V4-SHIELD"
    assert summary["block_size"] == "64"
    assert "max_kv_tokens" not in summary
    assert env["KERNVANE_MX_GQA_SHIELD"] == "0"
    assert "KERNVANE_MX_GQA_K8V4" not in env
    assert added == {}
    assert kv._get_cli_flag_value(flags, "--block-size") == "64"
    assert flags.count("--block-size") == 1
