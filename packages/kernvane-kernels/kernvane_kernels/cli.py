# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CLI for prebuilding, inspecting, and autotuning kernvane-kernels libraries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from kernvane_kernels.ops import int8_paged_mqa, kda_decode, radix_topk
from kernvane_kernels.runtime.arch import get_arch_info
from kernvane_kernels.runtime.policy import resolve_dispatch_table_path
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
        for path in written:
            print(f"Saved dispatch table: {path}")


if __name__ == "__main__":
    main()
