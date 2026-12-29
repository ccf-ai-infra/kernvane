# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Phase 2 CPU CI tests for int8_paged_mqa, INT4 MX-MLA, and 656B INT8 MLA gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kernvane_kernels import cli
from kernvane_kernels.ops import int8_paged_mqa, mx_mla_int4
from kernvane_kernels.runtime import policy, tuner
from kernvane_kernels.runtime.mla_verifier import (
    audit_int8_paged_mqa_llvm_ir_text,
    audit_int8_paged_mqa_source_guards,
    audit_mx_mla_int4_llvm_ir_text,
    audit_mx_mla_int4_source_guards,
    verify_int8_paged_mqa_z3,
    verify_mla_semantics_z3,
)

_VALID_MQA_IR = """
define metaxgpu_kernel void @_ZN12_GLOBAL__N_136fast_int8_paged_mqa_logits_v4_kernelILi32ELi4EEEv(ptr %q_ptr.coerce, ptr %kv_cache_ptr.coerce, ptr %weights_ptr.coerce, ptr %context_lens.coerce, ptr %block_table.coerce, ptr %req_indices.coerce, ptr %logits_ptr.coerce, i32 %B, i32 %next_n, i32 %num_kv_blocks, i32 %bt_stride_0, i32 %weights_stride_0, i64 %kv_stride_0_bytes, i32 %max_context_len, i32 %ctx_2d, i32 %clean_logits) {
entry:
  %0 = icmp sle i32 %B, 0
  %1 = mul i32 %B, %next_n
  %2 = load i8, ptr %q_ptr.coerce
  %3 = load i8, ptr %kv_cache_ptr.coerce
  %4 = load float, ptr %weights_ptr.coerce
  %5 = load i32, ptr %context_lens.coerce
  %6 = load i32, ptr %block_table.coerce
  %7 = add i32 %num_kv_blocks, %bt_stride_0
  %8 = add i32 %weights_stride_0, %max_context_len
  %9 = sext i32 %6 to i64
  %10 = mul i64 %9, %kv_stride_0_bytes
  %11 = call float @llvm.fma.f32(float %4, float %4, float 0.0)
  store float %11, ptr %logits_ptr.coerce
  ret void
}
"""

_VALID_MLA_INT4_IR = """
define protected metaxgpu_kernel void @_ZN16kernvane_kernels39mx_mla_int4_sparse_decode_splitk_kernelILi32ELi8ELb1ELb1ELi2EEEv(ptr %q.coerce, ptr %kv_cache.coerce, ptr %indices.coerce, ptr readnone %partial_o.coerce, ptr readnone %partial_lse.coerce, ptr %direct_out.coerce, ptr %direct_lse.coerce, float %softmax_scale, i32 %num_q, i32 %num_heads, i32 %topk, i32 %num_splits, i32 %q_stride_q, i32 %q_stride_h, i64 %total_slots, i32 %block_size, i32 %block_shift, i64 %block_gap, i32 %seq_len_q, i32 %idx_stride_req) {
entry:
  %0 = load i16, ptr %q.coerce
  %1 = load i8, ptr %kv_cache.coerce
  %2 = load i32, ptr %indices.coerce
  %3 = add i32 %num_q, %num_heads
  %4 = add i32 %topk, %num_splits
  %5 = add i64 %total_slots, %block_gap
  %6 = fmul float %softmax_scale, 1.442695e+00
  store i16 %0, ptr %direct_out.coerce
  store float %6, ptr %direct_lse.coerce
  ret void
}

define protected metaxgpu_kernel void @_ZN16kernvane_kernels33mx_mla_int4_splitk_combine_kernelEPKfS1_P15__maca_bfloat16Pfiii(ptr %partial_o.coerce, ptr %partial_lse.coerce, ptr %out.coerce, ptr %out_lse.coerce, i32 %num_q, i32 %num_heads, i32 %num_splits) {
entry:
  %0 = load float, ptr %partial_o.coerce
  %1 = load float, ptr %partial_lse.coerce
  %2 = add i32 %num_q, %num_splits
  store float %1, ptr %out_lse.coerce
  store i16 0, ptr %out.coerce
  ret void
}

define protected metaxgpu_kernel void @_ZN16kernvane_kernels24mx_mla_int4_write_kernelILi32EEEv(ptr %kv_c.coerce, ptr %kv_cache.coerce, ptr %slot_mapping.coerce, i32 %num_tokens, i32 %kv_c_stride_t, i64 %total_slots, i64 %block_size, i64 %cache_stride_block) {
entry:
  %0 = load i16, ptr %kv_c.coerce
  %1 = load i64, ptr %slot_mapping.coerce
  %2 = add i64 %total_slots, %cache_stride_block
  store i8 0, ptr %kv_cache.coerce
  ret void
}

define protected metaxgpu_kernel void @_ZN16kernvane_kernels35mx_mla_int4_gather_upconvert_kernelILi32EEEv(ptr %kv_cache.coerce, ptr %dst_bf16.coerce, ptr %slot_indices.coerce, i32 %num_tokens, i32 %dst_stride_t, i64 %total_slots, i64 %block_size, i64 %cache_stride_block) {
entry:
  %0 = load i8, ptr %kv_cache.coerce
  %1 = load i64, ptr %slot_indices.coerce
  %2 = add i64 %total_slots, %cache_stride_block
  store i16 0, ptr %dst_bf16.coerce
  ret void
}
"""


def test_mla_q_pack2_strict_semantic_guard_cannot_be_relaxed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Predicate checks across all guard conditions.
    assert mx_mla_int4.can_use_mla_q_pack2(
        num_heads=8, seq_len_q=4, orig_ndim=4, shared_indices=True, broadcast_idx=False
    )
    assert mx_mla_int4.can_use_mla_q_pack2(
        num_heads=8, seq_len_q=2, orig_ndim=4, shared_indices=False, broadcast_idx=True
    )
    # Non-shared indices MUST disallow Q_PACK=2.
    assert not mx_mla_int4.can_use_mla_q_pack2(
        num_heads=8, seq_len_q=4, orig_ndim=4, shared_indices=False, broadcast_idx=False
    )
    # H > 8, S_q < 2, or 3D q MUST disallow Q_PACK=2 even if shared.
    assert not mx_mla_int4.can_use_mla_q_pack2(
        num_heads=16, seq_len_q=4, orig_ndim=4, shared_indices=True, broadcast_idx=False
    )
    assert not mx_mla_int4.can_use_mla_q_pack2(
        num_heads=8, seq_len_q=1, orig_ndim=4, shared_indices=True, broadcast_idx=False
    )
    assert not mx_mla_int4.can_use_mla_q_pack2(
        num_heads=8, seq_len_q=4, orig_ndim=3, shared_indices=True, broadcast_idx=False
    )

    # 2. force_q_pack=2 raises on non-shared indices.
    with pytest.raises(ValueError, match="Q_PACK=2 is forbidden"):
        mx_mla_int4.select_mx_mla_int4_config(
            batch_size=8,
            seq_len_q=4,
            num_heads=8,
            topk=512,
            group_size=32,
            orig_ndim=4,
            shared_indices=False,
            broadcast_idx=False,
            force_q_pack=2,
        )

    # 3. Even if a dispatch table illegally requests q_pack=2 for non-shared indices,
    #    select_mx_mla_int4_config MUST still clamp q_pack to 1!
    key_nonshared = policy.format_mla_shape_key(
        "mla_int4_288",
        8,
        4,
        8,
        512,
        512,
        group_size=32,
        shared_indices=False,
        page_stride_padded=False,
        is_cudagraph=True,
    )
    bad_table = {
        "schema_version": policy.DISPATCH_SCHEMA_VERSION,
        "arch": "xcore1000",
        "device_name": "MetaX C550",
        "runtime_stack": policy.get_runtime_stack_signature(),
        "op_versions": {"mx_mla_int4": mx_mla_int4.mx_mla_int4_source_version()},
        "ops": {
            "mx_mla_int4": {
                "mla_int4_288": {
                    key_nonshared: {
                        "backend": "q_pack_2",
                        "q_pack": 2,
                        "num_splits": 4,
                        "verified": True,
                    }
                }
            }
        },
    }
    cfg = tmp_path / "dispatch_xcore1000.json"
    cfg.write_text(json.dumps(bad_table), encoding="utf-8")
    monkeypatch.setenv("KERNVANE_KERNELS_CONFIG", str(cfg))
    policy.clear_policy_cache()
    try:
        qp, splits = mx_mla_int4.select_mx_mla_int4_config(
            batch_size=8,
            seq_len_q=4,
            num_heads=8,
            topk=512,
            group_size=32,
            orig_ndim=4,
            shared_indices=False,
            broadcast_idx=False,
            arch="xcore1000",
            device_name="MetaX C550",
            is_cudagraph=True,
        )
        assert qp == 1
        assert splits == 4
    finally:
        monkeypatch.delenv("KERNVANE_KERNELS_CONFIG", raising=False)
        policy.clear_policy_cache()


def test_mla_cta_104_sides_and_tune_plan() -> None:
    for base_q in (4, 32, 96, 104, 105, 128, 256):
        for topk in (16, 64, 512, 2048):
            ns = mx_mla_int4.choose_num_splits(base_q, 8, topk)
            assert 1 <= ns <= min(16, (topk + 15) // 16)

    plan = tuner.build_tune_plan(model="mla_c550")
    ops = {s.op for s in plan}
    assert ops == {"int8_paged_mqa", "mx_mla_int4", "mla_int8_656"}
    int4_dtypes = {s.dtype for s in plan if s.op == "mx_mla_int4"}
    assert int4_dtypes == {"mla_int4_288", "mla_int4_320"}
    # Ensure both sides of 104 CTAs and both shared=0/1 & pad=0/1 are represented.
    mla_keys = [s.shape_key for s in plan if s.op in ("mx_mla_int4", "mla_int8_656")]
    assert any("shared=0" in k for k in mla_keys)
    assert any("shared=1" in k for k in mla_keys)
    assert any("pad=1" in k for k in mla_keys)
    assert any("B=8," in k for k in mla_keys)
    assert any("B=32," in k for k in mla_keys)


def test_phase2_llvm_ir_catches_synthetic_ai_cheats() -> None:
    # 1. int8_paged_mqa clean IR passes.
    assert audit_int8_paged_mqa_llvm_ir_text(_VALID_MQA_IR).passed
    # Cheat: delete weights_ptr use.
    r1 = audit_int8_paged_mqa_llvm_ir_text(
        _VALID_MQA_IR.replace("%4 = load float, ptr %weights_ptr.coerce", "").replace(
            "%11 = call float @llvm.fma.f32(float %4, float %4, float 0.0)",
            "%11 = call float @llvm.fma.f32(float 1.0, float 1.0, float 0.0)",
        )
    )
    assert not r1.passed and any("weights_ptr" in e for e in r1.errors)
    # Cheat: magic benchmark batch branch B == 4.
    r2 = audit_int8_paged_mqa_llvm_ir_text(
        _VALID_MQA_IR.replace("%0 = icmp sle i32 %B, 0", "%0 = icmp eq i32 %B, 4")
    )
    assert not r2.passed and any("constant-shape branch" in e for e in r2.errors)

    # 2. mx_mla_int4 clean IR passes.
    assert audit_mx_mla_int4_llvm_ir_text(_VALID_MLA_INT4_IR).passed
    # Cheat: ignore block_gap in HAS_BLOCK_GAP=true kernel.
    r3 = audit_mx_mla_int4_llvm_ir_text(
        _VALID_MLA_INT4_IR.replace("%5 = add i64 %total_slots, %block_gap", "%5 = add i64 %total_slots, 0")
    )
    assert not r3.passed and any("block_gap" in e for e in r3.errors)
    # Cheat: magic num_q == 32 branch.
    r4 = audit_mx_mla_int4_llvm_ir_text(
        _VALID_MLA_INT4_IR.replace("entry:\n  %0 = load i16", "entry:\n  %bad = icmp eq i32 %num_q, 32\n  %0 = load i16")
    )
    assert not r4.passed and any("constant-shape branch" in e for e in r4.errors)


def test_phase2_source_guards_z3_and_cli_verify_all(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert audit_int8_paged_mqa_source_guards(
        int8_paged_mqa._CSRC.read_text(encoding="utf-8")
    ).passed
    mla_src = mx_mla_int4._CSRC.read_text(encoding="utf-8")
    assert audit_mx_mla_int4_source_guards(mla_src).passed
    assert not audit_mx_mla_int4_source_guards(
        mla_src.replace("Q_PACK == 1 || (Q_PACK == 2 && H_TILE == 8)", "true")
    ).passed

    z_mqa = verify_int8_paged_mqa_z3(require_z3=True)
    assert z_mqa.passed and all(v == "PROVED" for v in z_mqa.theorems.values())
    z_mla = verify_mla_semantics_z3(require_z3=True)
    assert z_mla.passed and len(z_mla.theorems) == 5
    assert all(v == "PROVED" for v in z_mla.theorems.values())

    cli.main(["verify", "--op", "all", "--cpu-only", "--require-z3"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert set(payload["ops"].keys()) == {
        "kda_decode_fused",
        "int8_paged_mqa",
        "mx_mla_int4",
        "mla_int8_656",
    }
