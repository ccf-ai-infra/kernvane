# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CLI for prebuilding, inspecting, and autotuning kernvane-kernels libraries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from kernvane_kernels.ops import (
    c550_int8_paged_mqa,
    c550_moe_kda_ops,
    c550_prefill_ops,
    int8_paged_mqa,
    kda_decode,
    mx_gqa_k8v4,
    mx_mla_int4,
    radix_topk,
)
from kernvane_kernels.runtime.arch import get_arch_info
from kernvane_kernels.runtime import c550_build
from kernvane_kernels.runtime.policy import resolve_dispatch_table_path
from kernvane_kernels.runtime.state_tuner import (
    QUALITY_TIER_MIN_COS,
    HardwareCaps,
    ModelSignature,
    WorkloadEnvelope,
    recommend_state_config,
    policy_key,
    save_state_policy,
)
from kernvane_kernels.runtime.tuner import (
    ALL_TUNABLE_OPS,
    MODEL_PRESETS,
    format_summary_markdown,
    run_autotune,
    save_dispatch_table,
)

_ALL_OPS = (
    int8_paged_mqa,
    radix_topk,
    kda_decode,
    mx_mla_int4,
    mx_gqa_k8v4,
)


def _build_c550_decode_ops(install: bool):
    ext = c550_build.build_decode_ops_ext(install=install)
    return c550_build.DECODE_OPS_DEFAULT_SO if install else Path(ext.__file__)


def _build_c550_moe_kda_ops(install: bool):
    dest = c550_build.MOE_KDA_DEFAULT_SO if install else None
    return c550_moe_kda_ops.build_moe_kda_so(dest)


def _build_c550_paged_mqa_ops(install: bool):
    dest = c550_build.PAGED_MQA_DEFAULT_SO if install else None
    return c550_int8_paged_mqa.build_int8_paged_mqa_so(dest)


def _build_c550_prefill_ops(install: bool):
    dest = c550_build.PREFILL_OPS_DEFAULT_SO if install else None
    return c550_prefill_ops.build_prefill_ops_so(dest)


_C550_BUILD_OPS = (
    ("c550_decode_ops", _build_c550_decode_ops),
    ("c550_moe_kda_ops", _build_c550_moe_kda_ops),
    ("c550_int8_paged_mqa", _build_c550_paged_mqa_ops),
    ("c550_prefill_ops", _build_c550_prefill_ops),
)

_C550_INFO = (
    (
        "c550_decode_ops",
        c550_build.DECODE_OPS_DEFAULT_SO,
        c550_build.DECODE_OPS_CSRC,
    ),
    (
        "c550_moe_kda_ops",
        c550_build.MOE_KDA_DEFAULT_SO,
        c550_build.MOE_KDA_CSRC,
    ),
    (
        "c550_int8_paged_mqa",
        c550_build.PAGED_MQA_DEFAULT_SO,
        c550_build.PAGED_MQA_CSRC,
    ),
    (
        "c550_prefill_ops",
        c550_build.PREFILL_OPS_DEFAULT_SO,
        c550_build.PREFILL_OPS_CSRC,
    ),
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="kernvane-kernels",
        description="Build, inspect, and autotune standalone MetaX native GPU kernels.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser(
        "build", help="Prebuild native .so libraries with SHA-256 sidecars"
    )
    b.add_argument("--all", action="store_true", help="Build all registered kernels")
    b.add_argument(
        "--install", action="store_true", help="Install .so next to Python ops"
    )

    sub.add_parser("info", help="Show detected GPU arch, prebuilt ops, and policy path")

    t = sub.add_parser(
        "tune",
        help="Run offline Pure-CUDAGraph autotuner and emit versioned dispatch JSON",
    )
    t.add_argument(
        "--model",
        default="all",
        choices=(*sorted(MODEL_PRESETS.keys()), "all"),
        help="Model shape preset to sweep (default: all)",
    )
    t.add_argument(
        "--ops",
        default="all",
        help=(
            "Comma-separated ops to tune or 'all' "
            f"(available: {', '.join(ALL_TUNABLE_OPS)})"
        ),
    )
    t.add_argument(
        "--graph-iters",
        type=int,
        default=20,
        help="Kernel launches captured per CUDAGraph (default: 20)",
    )
    t.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="CUDAGraph replay timing repeats for median (default: 5)",
    )
    t.add_argument(
        "--min-speedup",
        type=float,
        default=1.02,
        help="Minimum native/baseline speedup to pick native (default: 1.02)",
    )
    t.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit path to write the dispatch JSON table",
    )
    t.add_argument(
        "--install",
        action="store_true",
        help="Install dispatch_<arch>.json into ~/.cache/kernvane-kernels/",
    )
    t.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned (op, dtype, shape) sweep without running on GPU",
    )

    ts = sub.add_parser(
        "tune-state",
        help="Run unified L1+L2+L3 KV/Linear-state autotuner for any model directory",
    )
    ts.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Model directory containing config.json",
    )
    ts.add_argument(
        "--quality-tier",
        default="lossless",
        choices=tuple(QUALITY_TIER_MIN_COS.keys()),
        help="Accuracy gate tier (default: lossless)",
    )
    ts.add_argument(
        "--tp", type=int, default=1, help="Tensor parallel size (default: 1)"
    )
    ts.add_argument(
        "--avail-kv-gib", type=float, default=32.0, help="Available KV HBM GiB/rank"
    )
    ts.add_argument(
        "--concurrency", type=int, default=16, help="Target concurrent sessions"
    )
    ts.add_argument(
        "--avg-ctx", type=int, default=32768, help="Average context length in tokens"
    )
    ts.add_argument("--turns", type=int, default=2, help="Expected multi-turn count")
    ts.add_argument(
        "--bench-l2", action="store_true", help="Run live GPU L2 kernel microbenchmarks"
    )
    ts.add_argument(
        "--output", type=Path, default=None, help="Optional JSON output path"
    )
    ts.add_argument(
        "--l1-results",
        type=Path,
        help="Calibration JSON with matching policy_key and l1_scores; scores use PLUGIN[:STATE_DTYPE] keys",
    )
    ts.add_argument(
        "--install", action="store_true", help="Save policy JSON into cache dir"
    )

    args = parser.parse_args(argv)

    if args.cmd == "build" and args.all:
        for mod in _ALL_OPS:
            dest = mod.LIBRARY.prebuilt_path if args.install else None
            out = mod.LIBRARY.build(dest)
            print(f"Built {mod.OP_NAME}: {out}")
        for name, builder in _C550_BUILD_OPS:
            out = builder(args.install)
            print(f"Built {name}: {out}")
        return

    if args.cmd == "info":
        arch_dict: dict[str, object]
        arch_family: str | None = None
        if torch.cuda.is_available():
            ai = get_arch_info()
            arch_family = ai.family
            arch_dict = {
                "device_name": ai.device_name,
                "family": ai.family,
                "num_sms": ai.num_sms,
                "wave_size": ai.wave_size,
            }
        else:
            arch_dict = {"device_name": None, "family": "cpu"}
        policy_path = resolve_dispatch_table_path(arch_family)
        payload = {
            "arch": arch_dict,
            "dispatch_table": str(policy_path) if policy_path else None,
            "jit_only": [
                "c550_qwen4_ops",
                "c550_qsa_prefill_ops",
                "c550_qsa_decode_ops",
                "c550_gdn_prefill_ops",
                "masked_mha_ctk64",
            ],
            "ops": {
                mod.OP_NAME: {
                    "prebuilt": bool(
                        mod.LIBRARY.prebuilt_path
                        and mod.LIBRARY.prebuilt_path.is_file()
                    ),
                    "source": str(mod.LIBRARY.source_path),
                }
                for mod in _ALL_OPS
            },
        }
        payload["ops"].update(
            {
                name: {
                    "prebuilt": bool(prebuilt.is_file()),
                    "source": str(source),
                }
                for name, prebuilt, source in _C550_INFO
            }
        )
        print(json.dumps(payload, indent=2))
        return

    if args.cmd == "tune":
        selected_ops = (
            None
            if args.ops.strip().lower() == "all"
            else [tok.strip() for tok in args.ops.split(",") if tok.strip()]
        )
        table = run_autotune(
            model=args.model,
            ops=selected_ops,
            graph_iters=args.graph_iters,
            repeats=args.repeats,
            min_speedup=args.min_speedup,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            print(json.dumps(table, indent=2))
            return
        written = save_dispatch_table(table, output=args.output, install=args.install)
        print(format_summary_markdown(table))
        if written is not None:
            print(f"\nSaved dispatch table: {written}")
        return

    if args.cmd == "tune-state":
        sig = ModelSignature.from_model_dir(args.model)
        hw = HardwareCaps.detect()
        wl = WorkloadEnvelope(
            tp_size=args.tp,
            avail_kv_gib_per_rank=args.avail_kv_gib,
            concurrency=args.concurrency,
            avg_ctx_len=args.avg_ctx,
            turns=args.turns,
        )
        scores = None
        if args.l1_results:
            evidence = json.loads(args.l1_results.read_text(encoding="utf-8"))
            if (
                not isinstance(evidence, dict)
                or not isinstance(evidence.get("l1_scores"), dict)
                or evidence.get("policy_key")
                != policy_key(sig, hw, wl, args.quality_tier)
            ):
                parser.error(
                    "L1 calibration does not match model, hardware, tier or workload"
                )
            scores = evidence["l1_scores"]
        report = recommend_state_config(
            sig,
            hw,
            wl,
            quality_tier=args.quality_tier,
            run_l2_bench=args.bench_l2,
            l1_overrides=scores,
        )
        if args.output is not None:
            report["saved_path"] = str(save_state_policy(report, output=args.output))
        if args.install:
            report["installed_path"] = str(save_state_policy(report))
        print(json.dumps(report, indent=2))
        return


if __name__ == "__main__":
    main()
