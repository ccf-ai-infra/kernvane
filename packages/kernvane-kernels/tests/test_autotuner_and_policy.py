# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit and C550 GPU tests for Pure-CUDAGraph autotuner and dispatch policy."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from kernvane_kernels import cli
from kernvane_kernels.ops.kda_decode import kda_source_version, select_kda_decode_mode
from kernvane_kernels.runtime import policy, tuner
from kernvane_kernels.runtime.arch import get_arch_info


def test_build_tune_plan_presets_and_keys() -> None:
    plan = tuner.build_tune_plan(model="sage21")
    assert len(plan) >= 15
    ops = {s.op for s in plan}
    assert ops == {"int8_paged_mqa", "wave64_radix_topk", "kda_decode_fused"}
    kda_specs = [s for s in plan if s.op == "kda_decode_fused"]
    assert {s.dtype for s in kda_specs} == {"state_float32", "state_bfloat16"}
    assert any("state=bfloat16,mode=mtp,graph=1" in s.shape_key for s in kda_specs)
    assert any("state=float32,mode=ar,graph=1" in s.shape_key for s in kda_specs)

    kda_only = tuner.build_tune_plan(model="kda_c550", ops=["kda_decode_fused"])
    assert len(kda_only) >= 40
    assert all(s.op == "kda_decode_fused" for s in kda_only)


def test_policy_json_override_and_arch_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "dispatch_xcore1000.json"
    kda_ver = kda_source_version()
    k1 = policy.format_kda_shape_key(
        1, 32, 4, state_dtype="bfloat16", is_spec=True, is_cudagraph=True
    )
    k2 = policy.format_kda_shape_key(
        8, 32, 4, state_dtype="float32", is_spec=True, is_cudagraph=True
    )
    table = {
        "schema_version": policy.DISPATCH_SCHEMA_VERSION,
        "arch": "xcore1000",
        "device_name": "MetaX C550",
        "runtime_stack": policy.get_runtime_stack_signature(),
        "op_versions": {"kda_decode_fused": kda_ver},
        "ops": {
            "kda_decode_fused": {
                "state_bfloat16": {
                    k1: {"backend": "mk3in1", "verified": True, "speedup": 1.15},
                },
                "state_float32": {
                    k2: {"backend": "fallback", "verified": True},
                },
            },
            "wave64_radix_topk": {
                "float32": {
                    "rows=16,cols=131072,topk=2048": {
                        "backend": "native",
                        "verified": True,
                    },
                },
                "policy": {"max_rows": 24, "min_cols": 16384},
            },
        },
    }
    cfg.write_text(json.dumps(table), encoding="utf-8")
    monkeypatch.setenv("KERNVANE_KERNELS_CONFIG", str(cfg))
    policy.clear_policy_cache()
    try:
        # Exact verified shape overrides win over default heuristics.
        assert (
            select_kda_decode_mode(
                1,
                32,
                4,
                arch="xcore1000",
                state_dtype=torch.bfloat16,
                is_spec=True,
                is_cudagraph=True,
                device_name="MetaX C550",
            )
            == "mk3in1"
        )
        # Same shape in float32 state does NOT inherit bfloat16 win.
        assert (
            select_kda_decode_mode(
                1,
                32,
                4,
                arch="xcore1000",
                state_dtype=torch.float32,
                is_spec=True,
                is_cudagraph=True,
                device_name="MetaX C550",
            )
            is None
        )
        # Explicit fallback overrides FP32 default mk3in1 (8*32=256 >= 80).
        assert (
            select_kda_decode_mode(
                8,
                32,
                4,
                arch="xcore1000",
                state_dtype=torch.float32,
                is_spec=True,
                is_cudagraph=True,
                device_name="MetaX C550",
            )
            is None
        )
        # Unmeasured BF16 shape stays on original Triton fallback (no extrapolation).
        assert (
            select_kda_decode_mode(
                2,
                32,
                4,
                arch="xcore1000",
                state_dtype=torch.bfloat16,
                is_spec=True,
                is_cudagraph=True,
                device_name="MetaX C550",
            )
            is None
        )
        assert (
            policy.get_op_policy_param("wave64_radix_topk", "xcore1000", "max_rows", 16)
            == 24
        )
        # Mismatched arch ignores the xcore1000 table cleanly.
        assert (
            policy.lookup_dispatch(
                "kda_decode_fused",
                "xcore1500",
                "state_bfloat16",
                k1,
                expected_op_version=kda_ver,
                require_verified=True,
            )
            is None
        )
    finally:
        monkeypatch.delenv("KERNVANE_KERNELS_CONFIG", raising=False)
        policy.clear_policy_cache()


def test_derive_op_policies_and_save_roundtrip(tmp_path: Path) -> None:
    k_ar = policy.format_kda_shape_key(1, 32, 1, state_dtype="float32", is_spec=False)
    k_mtp = policy.format_kda_shape_key(4, 32, 4, state_dtype="bfloat16", is_spec=True)
    ops_res = {
        "wave64_radix_topk": {
            "float32": {
                "rows=1,cols=16384,topk=2048": {"backend": "fallback", "speedup": 0.91},
                "rows=1,cols=32768,topk=2048": {"backend": "native", "speedup": 1.45},
                "rows=16,cols=131072,topk=2048": {"backend": "native", "speedup": 2.10},
                "rows=32,cols=131072,topk=2048": {"backend": "fallback", "speedup": 0.88},
            }
        },
        "kda_decode_fused": {
            "state_float32": {
                k_ar: {"backend": "splitv", "verified": True, "speedup": 1.12},
            },
            "state_bfloat16": {
                k_mtp: {"backend": "mk3in1", "verified": True, "speedup": 1.25},
            },
        },
    }
    tuner.derive_op_policies(ops_res)
    assert ops_res["wave64_radix_topk"]["policy"] == {
        "max_rows": 16,
        "min_cols": 32768,
    }
    # KDA must NOT extrapolate a global scalar policy from single winning points.
    assert "policy" not in ops_res["kda_decode_fused"]

    table = {
        "schema_version": policy.DISPATCH_SCHEMA_VERSION,
        "arch": "xcore1000",
        "device_name": "MetaX C550",
        "ops": ops_res,
    }
    out_file = tmp_path / "out.json"
    written = tuner.save_dispatch_table(table, output=out_file, install=False)
    assert written == [out_file]
    reloaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert reloaded["ops"]["wave64_radix_topk"]["policy"]["max_rows"] == 16
    md = tuner.format_summary_markdown(table)
    assert "wave64_radix_topk" in md and "kda_decode_fused" in md


def test_cli_tune_dry_run_and_info(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["tune", "--model", "sage21", "--dry-run"])
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["schema_version"] == policy.DISPATCH_SCHEMA_VERSION
    assert len(out["planned_cases"]) >= 15

    cli.main(["info"])
    info = json.loads(capsys.readouterr().out)
    assert "arch" in info and "ops" in info
    assert {
        "int8_paged_mqa",
        "wave64_radix_topk",
        "kda_decode_fused",
        "mx_mla_int4",
        "mx_gqa_k8v4",
    }.issubset(set(info["ops"].keys()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires MetaX GPU")
def test_autotuner_cudagraph_c550_smoke(tmp_path: Path) -> None:
    if not get_arch_info().is_xcore1000:
        pytest.skip("C550 xcore1000 only")
    table = tuner.run_autotune(
        model="sage21",
        ops=["wave64_radix_topk", "kda_decode_fused", "int8_paged_mqa"],
        state_dtypes=["bfloat16"],
        graph_iters=3,
        repeats=2,
    )
    assert table["schema_version"] == policy.DISPATCH_SCHEMA_VERSION
    assert table["arch"] == "xcore1000"
    assert "runtime_stack" in table
    assert "kda_decode_fused" in table["op_versions"]
    assert "wave64_radix_topk" in table["ops"]
    assert "kda_decode_fused" in table["ops"]
    assert "int8_paged_mqa" in table["ops"]
    out_path = tmp_path / "dispatch_c550.json"
    tuner.save_dispatch_table(table, output=out_path)
    assert out_path.is_file()
