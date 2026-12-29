# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CLI for prebuilding, inspecting, and autotuning kernvane-kernels libraries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from kernvane_kernels.ops import (
    int8_paged_mqa,
    kda_decode,
    mx_gqa_k8v4,
    mx_mla_int4,
    radix_topk,
)
from kernvane_kernels.runtime.arch import get_arch_info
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
    DEFAULT_KDA_STATE_DTYPES,
    MODEL_PRESETS,
    format_summary_markdown,
    run_autotune,
    save_dispatch_table,
)
from kernvane_kernels.runtime.mla_verifier import (
    audit_int8_paged_mqa_static,
    audit_mx_mla_int4_static,
    verify_int8_paged_mqa_gpu,
    verify_int8_paged_mqa_z3,
    verify_mla_int8_656_gpu,
    verify_mla_semantics_z3,
    verify_mx_mla_int4_gpu,
)
from kernvane_kernels.runtime.verifier import (
    audit_kda_kernel_static,
    verify_kda_candidate_gpu,
    verify_kda_index_frame_z3,
)

_ALL_OPS = (
    int8_paged_mqa,
    radix_topk,
    kda_decode,
    mx_mla_int4,
    mx_gqa_k8v4,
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
        "--state-dtypes",
        default=",".join(DEFAULT_KDA_STATE_DTYPES),
        help="Comma-separated KDA recurrent state dtypes to sweep (default: float32,bfloat16)",
    )
    t.add_argument(
        "--graph-modes",
        default="graph",
        help="Comma-separated KDA execution modes: graph,eager (default: graph)",
    )
    t.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned (op, dtype, shape) sweep without running on GPU",
    )

    v = sub.add_parser(
        "verify",
        help="Run anti-bypass static LLVM-IR, Z3 formal frame proof, and adversarial GPU parity gate",
    )
    v.add_argument(
        "--op",
        default="kda_decode_fused",
        choices=(
            "kda_decode_fused",
            "int8_paged_mqa",
            "mx_mla_int4",
            "mla_int8_656",
            "all",
        ),
        help="Operator to verify (default: kda_decode_fused; use 'all' for KDA + Phase 2 MLA)",
    )
    v.add_argument(
        "--cpu-only",
        action="store_true",
        help="Run only static LLVM-IR/source audit and Z3 formal proof (no GPU needed)",
    )
    v.add_argument(
        "--require-ir",
        action="store_true",
        help="Fail if mxcc cannot emit -O1 device LLVM IR",
    )
    v.add_argument(
        "--require-z3",
        action="store_true",
        help="Fail if z3-solver is not installed",
    )
    v.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit path to write clean JSON verification report",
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
        print(json.dumps(payload, indent=2))
        return

    if args.cmd == "tune":
        selected_ops = (
            None
            if args.ops.strip().lower() == "all"
            else [tok.strip() for tok in args.ops.split(",") if tok.strip()]
        )
        state_dtypes = [
            tok.strip() for tok in args.state_dtypes.split(",") if tok.strip()
        ]
        graph_modes = tuple(
            tok.strip().lower() in ("graph", "cudagraph", "1", "true")
            for tok in args.graph_modes.split(",")
            if tok.strip()
        )
        table = run_autotune(
            model=args.model,
            ops=selected_ops,
            state_dtypes=state_dtypes,
            graph_modes=graph_modes or (True,),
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

    if args.cmd == "verify":
        targets = (
            ("kda_decode_fused", "int8_paged_mqa", "mx_mla_int4", "mla_int8_656")
            if args.op == "all"
            else (args.op,)
        )
        run_gpu = (not args.cpu_only) and torch.cuda.is_available()
        results_by_op: dict[str, dict[str, object]] = {}
        overall_passed = True

        for op_name in targets:
            if op_name == "kda_decode_fused":
                s_rep = audit_kda_kernel_static(
                    kda_decode._CSRC,
                    (kda_decode._COMMON_INC,),
                    require_ir=args.require_ir,
                )
                f_rep = verify_kda_index_frame_z3(require_z3=args.require_z3)
                gpu_reps: list[dict[str, object]] = []
                op_ok = s_rep.passed and f_rep.passed
                if run_gpu:
                    for mode, seqs, t_seq, is_spec, sd in (
                        ("splitv", 2, 1, False, torch.float32),
                        ("mk3in1", 2, 1, False, torch.bfloat16),
                        ("mk3in1", 4, 4, True, torch.float32),
                        ("mk3in1", 4, 4, True, torch.bfloat16),
                    ):
                        r = verify_kda_candidate_gpu(
                            mode=mode,
                            num_seqs=seqs,
                            num_heads=8,
                            t_seq=t_seq,
                            state_dtype=sd,
                            is_spec=is_spec,
                            run_static_audit=False,
                            run_formal_z3=False,
                        )
                        gpu_reps.append(r.to_dict())
                        op_ok = op_ok and r.passed
                results_by_op[op_name] = {
                    "passed": op_ok,
                    "static_audit": s_rep.to_dict(),
                    "formal_frame": f_rep.to_dict(),
                    "gpu_parity": gpu_reps,
                }
            elif op_name == "int8_paged_mqa":
                s_rep = audit_int8_paged_mqa_static(
                    int8_paged_mqa._CSRC,
                    (int8_paged_mqa._COMMON_INC,),
                    require_ir=args.require_ir,
                )
                f_rep = verify_int8_paged_mqa_z3(require_z3=args.require_z3)
                gpu_reps = []
                op_ok = s_rep.passed and f_rep.passed
                if run_gpu:
                    for kw in (
                        dict(
                            num_heads=32,
                            batch_size=4,
                            next_n=4,
                            max_model_len=512,
                            padded_kv_stride=True,
                        ),
                        dict(
                            num_heads=64,
                            batch_size=4,
                            next_n=1,
                            max_model_len=512,
                            varlen=True,
                            padded_kv_stride=False,
                        ),
                    ):
                        r = verify_int8_paged_mqa_gpu(**kw)
                        gpu_reps.append(r.to_dict())
                        op_ok = op_ok and r.passed
                results_by_op[op_name] = {
                    "passed": op_ok,
                    "static_audit": s_rep.to_dict(),
                    "formal_frame": f_rep.to_dict(),
                    "gpu_parity": gpu_reps,
                }
            elif op_name == "mx_mla_int4":
                s_rep = audit_mx_mla_int4_static(
                    mx_mla_int4._CSRC,
                    (mx_mla_int4._COMMON_INC,),
                    require_ir=args.require_ir,
                )
                f_rep = verify_mla_semantics_z3(require_z3=args.require_z3)
                gpu_reps = []
                op_ok = s_rep.passed and f_rep.passed
                if run_gpu:
                    for kw in (
                        dict(
                            batch_size=8,
                            seq_len_q=4,
                            num_heads=8,
                            topk=256,
                            eff_topk=191,
                            group_size=32,
                            shared_indices=False,
                            page_stride_padded=True,
                            q_pack=1,
                        ),
                        dict(
                            batch_size=8,
                            seq_len_q=4,
                            num_heads=8,
                            topk=256,
                            eff_topk=191,
                            group_size=32,
                            shared_indices=True,
                            page_stride_padded=True,
                            q_pack=2,
                        ),
                        dict(
                            batch_size=32,
                            seq_len_q=4,
                            num_heads=8,
                            topk=512,
                            eff_topk=383,
                            group_size=32,
                            shared_indices=False,
                            page_stride_padded=True,
                            q_pack=1,
                        ),
                        dict(
                            batch_size=32,
                            seq_len_q=4,
                            num_heads=8,
                            topk=512,
                            eff_topk=383,
                            group_size=16,
                            shared_indices=True,
                            page_stride_padded=False,
                            q_pack=2,
                        ),
                    ):
                        r = verify_mx_mla_int4_gpu(**kw)
                        gpu_reps.append(r.to_dict())
                        op_ok = op_ok and r.passed
                results_by_op[op_name] = {
                    "passed": op_ok,
                    "static_audit": s_rep.to_dict(),
                    "formal_frame": f_rep.to_dict(),
                    "gpu_parity": gpu_reps,
                }
            elif op_name == "mla_int8_656":
                f_rep = verify_mla_semantics_z3(require_z3=args.require_z3)
                gpu_reps = []
                op_ok = f_rep.passed
                if run_gpu:
                    for kw in (
                        dict(
                            batch_size=8,
                            seq_len_q=4,
                            num_heads=8,
                            topk=256,
                            eff_topk=191,
                            has_rope=True,
                            use_i8_q_mma=True,
                            shared_indices=False,
                        ),
                        dict(
                            batch_size=8,
                            seq_len_q=4,
                            num_heads=8,
                            topk=256,
                            eff_topk=191,
                            has_rope=True,
                            use_i8_q_mma=True,
                            shared_indices=True,
                        ),
                        dict(
                            batch_size=32,
                            seq_len_q=4,
                            num_heads=8,
                            topk=512,
                            eff_topk=383,
                            has_rope=False,
                            use_i8_q_mma=True,
                            shared_indices=True,
                        ),
                    ):
                        r = verify_mla_int8_656_gpu(**kw)
                        gpu_reps.append(r.to_dict())
                        op_ok = op_ok and r.passed
                results_by_op[op_name] = {
                    "passed": op_ok,
                    "static_audit": None,
                    "formal_frame": f_rep.to_dict(),
                    "gpu_parity": gpu_reps,
                }
            overall_passed = overall_passed and bool(results_by_op[op_name]["passed"])

        if args.op != "all":
            single = results_by_op[args.op]
            payload: dict[str, object] = {"op": args.op, **single}
        else:
            payload = {"op": "all", "passed": overall_passed, "ops": results_by_op}
        serialized = json.dumps(payload, indent=2) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized, encoding="utf-8")
        print(serialized, end="")
        if not overall_passed:
            sys.exit(1)
        return


if __name__ == "__main__":
    main()
