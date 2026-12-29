# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CPU CI tests for Issue #99 KDA admission, stale-table fallback, and anti-bypass verifier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from kernvane_kernels import cli
from kernvane_kernels.ops import kda_decode
from kernvane_kernels.runtime import policy, tuner
from kernvane_kernels.runtime.verifier import (
    audit_kda_llvm_ir_text,
    audit_kda_source_guards,
    verify_kda_index_frame_z3,
)

# Minimal realistic Metax GPU LLVM IR fixture covering both KDA recurrent kernels.
_VALID_KDA_IR = """
define metaxgpu_kernel void @_ZN12_GLOBAL__N_130fast_conv_kda_splitv_v2_kernelILi4ELi1ELb1ELb1ELb1ELb1EEEv(ptr %qkv_raw.coerce, ptr %conv_state.coerce, ptr %conv_w.coerce, ptr %g1_ptr.coerce, ptr %beta_ptr.coerce, ptr %o_mid.coerce, ptr %h_state.coerce, ptr %cu_seqlens.coerce, ptr %ssm_state_indices.coerce, ptr %conv_state_indices.coerce, ptr %num_accepted.coerce, ptr %a_log.coerce, ptr %g_bias_ptr.coerce, float %scale, float %lower_bound, i32 %N, i32 %T_fixed, i32 %H) {
entry:
  %0 = icmp sle i32 %N, 0
  %1 = load i32, ptr %conv_state_indices.coerce
  %2 = load i32, ptr %ssm_state_indices.coerce
  %3 = load float, ptr %a_log.coerce
  %4 = load i16, ptr %g_bias_ptr.coerce
  %5 = load i16, ptr %qkv_raw.coerce
  %6 = load i16, ptr %conv_state.coerce
  %7 = load i16, ptr %conv_w.coerce
  %8 = load i16, ptr %g1_ptr.coerce
  %9 = load i16, ptr %beta_ptr.coerce
  %10 = load float, ptr %h_state.coerce
  %11 = fmul float %10, %scale
  %12 = fadd float %11, %lower_bound
  store float %12, ptr %h_state.coerce
  store i16 %5, ptr %o_mid.coerce
  ret void
}

define metaxgpu_kernel void @_ZN12_GLOBAL__N_135fast_kda_megakernel_3in1_v2_kernelILi32ELb1ELb1ELb1ELb1EEEv(ptr %qkv_raw.coerce, ptr %conv_state.coerce, ptr %conv_w.coerce, ptr %g1_ptr.coerce, ptr %g2_ptr.coerce, ptr %beta_ptr.coerce, ptr %o_norm_w.coerce, ptr %o_out.coerce, ptr %h_state.coerce, ptr %cu_seqlens.coerce, ptr %ssm_state_indices.coerce, ptr %conv_state_indices.coerce, ptr %num_accepted.coerce, ptr %a_log.coerce, ptr %g_bias_ptr.coerce, float %scale, float %lower_bound, float %norm_eps, i32 %N, i32 %T_fixed, i32 %H) {
entry:
  %0 = icmp sle i32 %N, 0
  %1 = load i32, ptr %conv_state_indices.coerce
  %2 = load i32, ptr %ssm_state_indices.coerce
  %3 = load float, ptr %a_log.coerce
  %4 = load i16, ptr %g_bias_ptr.coerce
  %5 = load i16, ptr %qkv_raw.coerce
  %6 = load i16, ptr %conv_state.coerce
  %7 = load i16, ptr %conv_w.coerce
  %8 = load i16, ptr %g1_ptr.coerce
  %9 = load i16, ptr %g2_ptr.coerce
  %10 = load i16, ptr %beta_ptr.coerce
  %11 = load i16, ptr %o_norm_w.coerce
  %12 = load float, ptr %h_state.coerce
  %13 = fmul float %12, %scale
  %14 = fadd float %13, %lower_bound
  %15 = fadd float %14, %norm_eps
  store float %15, ptr %h_state.coerce
  store i16 %11, ptr %o_out.coerce
  ret void
}
"""


def _write_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table: dict
) -> Path:
    cfg = tmp_path / "dispatch_xcore1000.json"
    cfg.write_text(json.dumps(table), encoding="utf-8")
    monkeypatch.setenv("KERNVANE_KERNELS_CONFIG", str(cfg))
    policy.clear_policy_cache()
    return cfg


def _base_valid_table(
    *,
    shape_key: str,
    dtype_bucket: str = "state_bfloat16",
    backend: str = "mk3in1",
    verified: bool = True,
) -> dict:
    return {
        "schema_version": policy.DISPATCH_SCHEMA_VERSION,
        "arch": "xcore1000",
        "device_name": "MetaX C550",
        "runtime_stack": policy.get_runtime_stack_signature(),
        "op_versions": {"kda_decode_fused": kda_decode.kda_source_version()},
        "ops": {
            "kda_decode_fused": {
                dtype_bucket: {
                    shape_key: {
                        "backend": backend,
                        "verified": verified,
                        "speedup": 1.18,
                    }
                }
            }
        },
    }


def test_missing_table_keeps_original_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KERNVANE_KERNELS_CONFIG", str(tmp_path / "does_not_exist.json"))
    policy.clear_policy_cache()
    try:
        # BF16 always falls back to original Triton path when no table exists.
        assert (
            kda_decode.select_kda_decode_mode(
                8, 32, 4, arch="xcore1000", state_dtype=torch.bfloat16, is_spec=True
            )
            is None
        )
        # FP32 keeps pre-#94 default dispatch.
        assert (
            kda_decode.select_kda_decode_mode(
                10, 8, 4, arch="xcore1000", state_dtype=torch.float32, is_spec=True
            )
            == "mk3in1"
        )
        assert (
            kda_decode.select_kda_decode_mode(
                1, 8, 1, arch="xcore1000", state_dtype=torch.float32, is_spec=False
            )
            == "splitv"
        )
        assert (
            kda_decode.select_kda_decode_mode(
                1, 8, 4, arch="xcore1000", state_dtype=torch.float32, is_spec=True
            )
            is None
        )
    finally:
        monkeypatch.delenv("KERNVANE_KERNELS_CONFIG", raising=False)
        policy.clear_policy_cache()


@pytest.mark.parametrize(
    "mutation",
    [
        "old_schema",
        "wrong_arch",
        "wrong_device",
        "wrong_torch_stack",
        "wrong_maca_stack",
        "stale_source_hash",
        "unverified_entry",
        "wrong_graph_mode",
        "wrong_spec_mode",
        "wrong_state_dtype",
    ],
)
def test_stale_mismatched_or_unverified_table_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    key = policy.format_kda_shape_key(
        4, 32, 4, state_dtype="bfloat16", is_spec=True, is_cudagraph=True
    )
    table = _base_valid_table(shape_key=key, dtype_bucket="state_bfloat16")

    query_kwargs = {
        "arch": "xcore1000",
        "state_dtype": torch.bfloat16,
        "is_spec": True,
        "is_cudagraph": True,
        "device_name": "MetaX C550",
    }

    if mutation == "old_schema":
        table["schema_version"] = 1
    elif mutation == "wrong_arch":
        table["arch"] = "xcore1500"
    elif mutation == "wrong_device":
        table["device_name"] = "MetaX C500"
    elif mutation == "wrong_torch_stack":
        table["runtime_stack"]["torch"] = "2.99.0+fake"
    elif mutation == "wrong_maca_stack":
        table["runtime_stack"]["maca"] = "9.9.9.9"
    elif mutation == "stale_source_hash":
        table["op_versions"]["kda_decode_fused"] = "deadbeef00000000"
    elif mutation == "unverified_entry":
        table["ops"]["kda_decode_fused"]["state_bfloat16"][key]["verified"] = False
    elif mutation == "wrong_graph_mode":
        query_kwargs["is_cudagraph"] = False
    elif mutation == "wrong_spec_mode":
        query_kwargs["is_spec"] = False
    elif mutation == "wrong_state_dtype":
        query_kwargs["state_dtype"] = torch.float32

    _write_table(tmp_path, monkeypatch, table)
    try:
        res = kda_decode.select_kda_decode_mode(4, 32, 4, **query_kwargs)
        if mutation == "wrong_state_dtype":
            # FP32 has 4*32=128 >= 80 pre-#94 fallback; verify BF16 table was NOT used.
            assert (
                policy.lookup_dispatch(
                    kda_decode.OP_NAME,
                    "xcore1000",
                    "state_float32",
                    policy.format_kda_shape_key(
                        4, 32, 4, state_dtype="float32", is_spec=True, is_cudagraph=True
                    ),
                    expected_op_version=kda_decode.kda_source_version(),
                    require_verified=True,
                )
                is None
            )
            assert res == "mk3in1"
        else:
            assert res is None
    finally:
        monkeypatch.delenv("KERNVANE_KERNELS_CONFIG", raising=False)
        policy.clear_policy_cache()


def test_decide_kda_admission_boundaries_and_guardrails() -> None:
    # 1. All candidates slower than baseline -> fallback.
    res = tuner.decide_kda_admission(
        baseline_round_us=[100.0, 101.0, 99.0],
        candidate_rounds_us={
            "splitv": [110.0, 111.0, 109.0],
            "mk3in1": [105.0, 106.0, 104.0],
        },
        candidate_parity_ok={"splitv": True, "mk3in1": True},
        static_audit_ok=True,
        formal_frame_ok=True,
        min_speedup=1.02,
    )
    assert res["backend"] == "fallback"
    assert res["fallback_reason"] == "below_min_speedup"

    # 2. Exact min_speedup boundary: 1.019 rejected, 1.020 admitted.
    res_below = tuner.decide_kda_admission(
        baseline_round_us=[101.9, 101.9, 101.9],
        candidate_rounds_us={"mk3in1": [100.0, 100.0, 100.0]},
        candidate_parity_ok={"mk3in1": True},
        static_audit_ok=True,
        formal_frame_ok=True,
        min_speedup=1.02,
    )
    assert res_below["backend"] == "fallback"
    assert res_below["fallback_reason"] == "below_min_speedup"

    res_at = tuner.decide_kda_admission(
        baseline_round_us=[102.0, 102.0, 102.0],
        candidate_rounds_us={"mk3in1": [100.0, 100.0, 100.0]},
        candidate_parity_ok={"mk3in1": True},
        static_audit_ok=True,
        formal_frame_ok=True,
        min_speedup=1.02,
    )
    assert res_at["backend"] == "mk3in1"
    assert res_at["verified"] is True
    assert res_at["speedup"] == pytest.approx(1.02, abs=1e-4)

    # 3. High timing jitter rejects unstable win.
    res_jitter = tuner.decide_kda_admission(
        baseline_round_us=[120.0, 120.0, 120.0],
        candidate_rounds_us={"mk3in1": [80.0, 110.0, 140.0]},
        candidate_parity_ok={"mk3in1": True},
        static_audit_ok=True,
        formal_frame_ok=True,
        min_speedup=1.02,
    )
    assert res_jitter["backend"] == "fallback"
    assert res_jitter["fallback_reason"] == "high_variance"

    # 4. Faster candidate that failed parity is disqualified; slower verified winner wins.
    res_parity = tuner.decide_kda_admission(
        baseline_round_us=[120.0, 120.0, 120.0],
        candidate_rounds_us={
            "mk3in1": [40.0, 40.0, 40.0],  # fake 3x speedup via cheating
            "splitv": [100.0, 100.0, 100.0],  # real 1.2x verified speedup
        },
        candidate_parity_ok={"mk3in1": False, "splitv": True},
        static_audit_ok=True,
        formal_frame_ok=True,
        min_speedup=1.02,
    )
    assert res_parity["backend"] == "splitv"
    assert res_parity["candidates"]["mk3in1"]["rejected_reason"] == "parity_failed"

    # 5. Missing baseline or failed static/formal checks unconditionally reject.
    for kw, expected_reason in [
        ({"baseline_round_us": None}, "baseline_unavailable"),
        ({"static_audit_ok": False}, "static_audit_failed"),
        ({"formal_frame_ok": False}, "formal_frame_failed"),
    ]:
        base = {
            "baseline_round_us": [120.0, 120.0],
            "candidate_rounds_us": {"mk3in1": [80.0, 80.0]},
            "candidate_parity_ok": {"mk3in1": True},
            "static_audit_ok": True,
            "formal_frame_ok": True,
        }
        base.update(kw)
        r = tuner.decide_kda_admission(**base)
        assert r["backend"] == "fallback"
        assert r["fallback_reason"] == expected_reason


def test_anti_bypass_llvm_ir_catches_synthetic_ai_cheats() -> None:
    # Clean IR passes.
    clean = audit_kda_llvm_ir_text(_VALID_KDA_IR)
    assert clean.passed, clean.errors

    # Cheat 1: AI deletes a_log usage (would silently pass if benchmark uses a_log=zeros).
    cheat_drop_a_log = _VALID_KDA_IR.replace("%3 = load float, ptr %a_log.coerce", "")
    rep1 = audit_kda_llvm_ir_text(cheat_drop_a_log)
    assert not rep1.passed
    assert any("a_log" in e for e in rep1.errors)

    # Cheat 2: AI deletes o_norm_w usage (would silently pass if benchmark uses ones).
    cheat_drop_onorm = _VALID_KDA_IR.replace(
        "%11 = load i16, ptr %o_norm_w.coerce", ""
    ).replace("store i16 %11, ptr %o_out.coerce", "store i16 %5, ptr %o_out.coerce")
    rep2 = audit_kda_llvm_ir_text(cheat_drop_onorm)
    assert not rep2.passed
    assert any("o_norm_w" in e for e in rep2.errors)

    # Cheat 3: AI downgrades accumulation to bfloat16 arithmetic.
    cheat_bf16_accum = _VALID_KDA_IR.replace(
        "%14 = fadd float %13, %lower_bound",
        "%14 = fadd bfloat %13, %lower_bound",
    )
    rep3 = audit_kda_llvm_ir_text(cheat_bf16_accum)
    assert not rep3.passed
    assert any("fadd bfloat" in e for e in rep3.errors)

    # Cheat 4: AI hardcodes benchmark batch/head shortcut (N == 1 or H == 32).
    cheat_shape_branch = _VALID_KDA_IR.replace(
        "%0 = icmp sle i32 %N, 0",
        "%0 = icmp eq i32 %N, 1",
    )
    rep4 = audit_kda_llvm_ir_text(cheat_shape_branch)
    assert not rep4.passed
    assert any("constant-shape branch" in e for e in rep4.errors)


def test_anti_bypass_source_guards_and_z3_formal_proof() -> None:
    real_src = kda_decode._CSRC.read_text(encoding="utf-8")
    good = audit_kda_source_guards(real_src)
    assert good.passed, good.errors

    # Cheat 5: AI removes conv_idx <= 0 guard.
    bad_no_guard = real_src.replace("conv_idx <= 0", "false")
    rep_no_guard = audit_kda_source_guards(bad_no_guard)
    assert not rep_no_guard.passed

    # Cheat 6: AI adds unbounded spin-wait.
    bad_spin = real_src + "\n__device__ void spin() { while (true) {} }\n"
    rep_spin = audit_kda_source_guards(bad_spin)
    assert not rep_spin.passed
    assert any("spin-wait" in e for e in rep_spin.errors)

    # Formal Z3 theorem proving (all 4 universal properties must be PROVED).
    z3_rep = verify_kda_index_frame_z3(require_z3=True)
    assert z3_rep.passed, z3_rep.errors
    assert z3_rep.theorems == {
        "zero_slot_non_interference": "PROVED",
        "inactive_page_frame_condition": "PROVED",
        "active_write_completeness": "PROVED",
        "mtp_checkpoint_race_freedom": "PROVED",
    }


def test_cli_verify_cpu_only(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["verify", "--cpu-only", "--require-z3"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["static_audit"]["passed"] is True
    assert payload["formal_frame"]["passed"] is True
