# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Reusable build, numerical verification, and block_threads autotuner for
MetaX C550 (xcore1000 / wave64) native decode fusion kernels.

Usage:
    python -m vllm_metax.models.glm5next.metax.c550_autotune \
        --build-dir /tmp/c550_build \
        --install \
        --out-config /tmp/c550_tuned.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from vllm_metax.ops._build import (
    CSRC_DIR,
    DECODE_OPS_DEFAULT_SO,
    build_decode_ops_ext,
)

DEFAULT_SO_DEST = DECODE_OPS_DEFAULT_SO
CANDIDATE_BLOCK_THREADS = (128, 256, 512)


def build_extension(build_dir: Path, install: bool = False):
    return build_decode_ops_ext(
        build_dir=build_dir,
        install=install,
        install_dest=DEFAULT_SO_DEST,
    )


def _bench_us(fn: Callable[[], object], warmup: int = 30, iters: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def autotune_all(
    ext,
    m_values: tuple[int, ...] = (1, 3, 12, 24, 32),
    gate_shapes: tuple[tuple[int, int], ...] = ((288, 4096),),
    silu_dims: tuple[int, ...] = (512, 1024),
    norm_dims: tuple[int, ...] = (4096,),
) -> dict[str, int]:
    from vllm import _custom_ops as ops

    torch.manual_seed(42)
    device = "cuda"
    best_cfg: dict[str, int] = {}

    for n_exp, k_dim in gate_shapes:
        w = torch.randn(n_exp, k_dim, device=device, dtype=torch.bfloat16) * 0.02
        for m in m_values:
            x = torch.randn(m, k_dim, device=device, dtype=torch.bfloat16)
            ref_fp32 = F.linear(x.float(), w.float())
            t_ref = _bench_us(lambda: F.linear(x, w).to(torch.float32))
            best_bt, best_us = 256, float("inf")
            for bt in CANDIDATE_BLOCK_THREADS:
                out = ext.fused_gate_linear_fp32(x, w, bt)
                diff = (out - ref_fp32).abs().max().item()
                if diff > 1e-3:
                    raise RuntimeError(f"gate_linear diff={diff} for M={m}, bt={bt}")

                def run_gate(threads: int = bt) -> object:
                    return ext.fused_gate_linear_fp32(x, w, threads)

                t_us = _bench_us(run_gate)
                if t_us < best_us:
                    best_bt, best_us = bt, t_us
            key = f"gate_linear:M={m},N={n_exp},K={k_dim}"
            best_cfg[key] = best_bt
            print(
                f"{key}: ref={t_ref:6.2f}us  best={best_us:6.2f}us "
                f"({t_ref / best_us:4.2f}x)  bt={best_bt}"
            )

    for d in silu_dims:
        for m in m_values:
            gu = torch.randn(m, 2 * d, device=device, dtype=torch.bfloat16) * 2.0

            def ref_fn():
                y = torch.empty((m, d), device=device, dtype=torch.bfloat16)
                torch.ops._C.silu_and_mul_with_clamp(y, gu, 7.0, 1.0, 0.0)
                return ops.scaled_int8_quant(y, None, None, symmetric=True)

            rq, _, _ = ref_fn()
            t_ref = _bench_us(ref_fn)
            best_bt, best_us = 256, float("inf")
            for bt in CANDIDATE_BLOCK_THREADS:
                fq, _ = ext.fused_silu_mul_clamp_int8_quant(gu, 7.0, bt)
                q_diff = (fq.int() - rq.int()).abs().max().item()
                if q_diff > 2:
                    raise RuntimeError(f"silu_int8 q_diff={q_diff} for M={m}, bt={bt}")

                def run_silu(threads: int = bt) -> object:
                    return ext.fused_silu_mul_clamp_int8_quant(gu, 7.0, threads)

                t_us = _bench_us(run_silu)
                if t_us < best_us:
                    best_bt, best_us = bt, t_us
            key = f"silu_int8:M={m},D={d}"
            best_cfg[key] = best_bt
            print(
                f"{key}: ref={t_ref:6.2f}us  best={best_us:6.2f}us "
                f"({t_ref / best_us:4.2f}x)  bt={best_bt}"
            )

    for h in norm_dims:
        w = torch.ones(h, device=device, dtype=torch.bfloat16)
        for m in m_values:
            x = torch.randn(m, h, device=device, dtype=torch.bfloat16)

            def ref_fn():
                y = torch.empty_like(x)
                ops.rms_norm(y, x, w, 1e-6)
                return ops.scaled_int8_quant(y, None, None, symmetric=True)

            rq, _, _ = ref_fn()
            t_ref = _bench_us(ref_fn)
            best_bt, best_us = 256, float("inf")
            for bt in CANDIDATE_BLOCK_THREADS:
                fq, _ = ext.fused_rmsnorm_int8_quant(x, w, 1e-6, bt)
                q_diff = (fq.int() - rq.int()).abs().max().item()
                if q_diff > 2:
                    raise RuntimeError(
                        f"rmsnorm_int8 q_diff={q_diff} for M={m}, bt={bt}"
                    )

                def run_rmsnorm(threads: int = bt) -> object:
                    return ext.fused_rmsnorm_int8_quant(x, w, 1e-6, threads)

                t_us = _bench_us(run_rmsnorm)
                if t_us < best_us:
                    best_bt, best_us = bt, t_us
            key = f"rmsnorm_int8:M={m},H={h}"
            best_cfg[key] = best_bt
            print(
                f"{key}: ref={t_ref:6.2f}us  best={best_us:6.2f}us "
                f"({t_ref / best_us:4.2f}x)  bt={best_bt}"
            )

    return best_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and autotune C550 decode ops.")
    parser.add_argument("--build-dir", type=Path, default=Path("/tmp/c550_decode_ops"))
    parser.add_argument(
        "--install", action="store_true", help="Copy built .so next to module"
    )
    parser.add_argument("--out-config", type=Path, default=None)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()

    ext = build_extension(args.build_dir, install=args.install)
    print(f"Built extension: {ext.__file__}")
    if args.build_only:
        return
    cfg = autotune_all(ext)
    if args.out_config is not None:
        args.out_config.parent.mkdir(parents=True, exist_ok=True)
        args.out_config.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote tuned config to {args.out_config}")


if __name__ == "__main__":
    main()
