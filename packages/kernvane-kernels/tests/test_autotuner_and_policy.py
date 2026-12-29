# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Tests for the Pure-CUDAGraph autotuner CLI and JSON (arch, dtype, shape) policy."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from kernvane_kernels import cli
from kernvane_kernels.ops.kda_decode import select_kda_decode_mode
from kernvane_kernels.runtime import policy, tuner
from kernvane_kernels.runtime.arch import get_arch_info


def test_build_tune_plan_presets_and_dedup() -> None:
    sage = tuner.build_tune_plan(model="sage21")
    assert len(sage) >= 10
    ops = {s.op for s in sage}
    assert ops == {"int8_paged_mqa", "wave64_radix_topk", "kda_decode_fused"}

    all_plan = tuner.build_tune_plan(model="all")
    keys = [(s.op, s.shape_key) for s in all_plan]
    assert len(keys) == len(set(keys)), "Duplicate (op, shape_key) in 'all' plan"

    only_topk = tuner.build_tune_plan(model="all", ops=["wave64_radix_topk"])
    assert only_topk and all(s.op == "wave64_radix_topk" for s in only_topk)

    with pytest.raises(ValueError, match="Unknown model preset"):
        tuner.build_tune_plan(model="nonexistent")


def test_dispatch_table_override_and_arch_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "dispatch_xcore1000.json"
    table = {
        "schema_version": 1,
        "arch": "xcore1000",
        "ops": {
            "kda_decode_fused": {
                "bfloat16": {
                    "seqs=1,heads=32,t_seq=4": {"backend": "mk3in1", "mk3in1_us": 18.2},
                    "seqs=8,heads=32,t_seq=4": {"backend": "fallback"},
                },
                "policy": {"min_mk3in1_ctas": 64},
            },
            "wave64_radix_topk": {
                "float32": {
                    "rows=16,cols=131072,topk=2048": {"backend": "native"},
                },
                "policy": {"max_rows": 24, "min_cols": 16384},
            },
        },
    }
    cfg.write_text(json.dumps(table), encoding="utf-8")
    monkeypatch.setenv("KERNVANE_KERNELS_CONFIG", str(cfg))
    policy.clear_policy_cache()
    try:
        # Exact shape overrides win over heuristics.
        assert select_kda_decode_mode(1, 32, 4, arch="xcore1000") == "mk3in1"
        assert select_kda_decode_mode(8, 32, 4, arch="xcore1000") is None
        # Tuned threshold (min_mk3in1_ctas=64) overrides default (80).
        assert select_kda_decode_mode(2, 32, 4, arch="xcore1000") == "mk3in1"
        assert (
            policy.get_op_policy_param("wave64_radix_topk", "xcore1000", "max_rows", 16)
            == 24
        )
        # Mismatched arch ignores the xcore1000 table cleanly.
        assert (
            policy.lookup_dispatch(
                "kda_decode_fused", "xcore1500", "bfloat16", "seqs=1,heads=32,t_seq=4"
            )
            is None
        )
        assert select_kda_decode_mode(2, 32, 4, arch="xcore1500") is None
    finally:
        monkeypatch.delenv("KERNVANE_KERNELS_CONFIG", raising=False)
        policy.clear_policy_cache()


def test_derive_op_policies_and_save_roundtrip(tmp_path: Path) -> None:
    ops_res = {
        "wave64_radix_topk": {
            "float32": {
                "rows=1,cols=16384,topk=2048": {"backend": "fallback", "speedup": 0.91},
                "rows=1,cols=32768,topk=2048": {"backend": "native", "speedup": 1.45},
                "rows=16,cols=131072,topk=2048": {"backend": "native", "speedup": 2.10},
                "rows=32,cols=131072,topk=2048": {
                    "backend": "fallback",
                    "speedup": 0.88,
                },
            }
        },
        "kda_decode_fused": {
            "bfloat16": {
                "seqs=1,heads=32,t_seq=1": {"backend": "splitv"},
                "seqs=4,heads=32,t_seq=4": {"backend": "mk3in1"},
                "seqs=8,heads=32,t_seq=4": {"backend": "mk3in1"},
            }
        },
    }
    tuner.derive_op_policies(ops_res)
    assert ops_res["wave64_radix_topk"]["policy"] == {
        "max_rows": 16,
        "min_cols": 32768,
    }
    assert ops_res["kda_decode_fused"]["policy"] == {"min_mk3in1_ctas": 128}

    table = {
        "schema_version": 1,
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
    assert out["schema_version"] == 1
    assert len(out["planned_cases"]) >= 10

    cli.main(["info"])
    info = json.loads(capsys.readouterr().out)
    assert "arch" in info and "ops" in info
    assert set(info["ops"].keys()) == {
        "int8_paged_mqa",
        "wave64_radix_topk",
        "kda_decode_fused",
        "mx_mla_int4",
        "mx_gqa_k8v4",
        "c550_decode_ops",
        "c550_moe_kda_ops",
        "c550_int8_paged_mqa",
        "c550_prefill_ops",
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires MetaX GPU")
def test_autotuner_cudagraph_c550_smoke(tmp_path: Path) -> None:
    if not get_arch_info().is_xcore1000:
        pytest.skip("C550 xcore1000 only")
    table = tuner.run_autotune(
        model="sage21",
        ops=["wave64_radix_topk", "kda_decode_fused", "int8_paged_mqa"],
        graph_iters=5,
        repeats=2,
    )
    assert table["arch"] == "xcore1000"
    assert "wave64_radix_topk" in table["ops"]
    assert "kda_decode_fused" in table["ops"]
    assert "int8_paged_mqa" in table["ops"]
    out_path = tmp_path / "dispatch_c550.json"
    tuner.save_dispatch_table(table, output=out_path)
    assert out_path.is_file()
