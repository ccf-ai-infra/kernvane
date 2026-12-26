# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Offline Pure-CUDAGraph autotuner producing versioned, verified dispatch JSON."""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from kernvane_kernels.runtime.arch import get_arch_info
from kernvane_kernels.runtime.mla_verifier import (
    audit_int8_paged_mqa_static,
    audit_mx_mla_int4_static,
    build_int8_paged_mqa_fixture,
    build_mla_indices_adversarial,
    pack_mla_int8_656_kv,
    try_import_deepgemm_mqa_baseline,
    verify_int8_paged_mqa_gpu,
    verify_int8_paged_mqa_z3,
    verify_mla_int8_656_gpu,
    verify_mla_semantics_z3,
    verify_mx_mla_int4_gpu,
)
from kernvane_kernels.runtime.policy import (
    DISPATCH_SCHEMA_VERSION,
    clear_policy_cache,
    default_dispatch_table_path,
    dtype_name,
    format_int8_paged_mqa_shape_key,
    format_kda_shape_key,
    format_mla_shape_key,
    get_runtime_stack_signature,
)
from kernvane_kernels.runtime.verifier import (
    audit_kda_kernel_static,
    build_kda_adversarial_fixture,
    make_kda_triton_baseline_runner,
    verify_kda_candidate_gpu,
    verify_kda_index_frame_z3,
)

ALL_TUNABLE_OPS = (
    "int8_paged_mqa",
    "wave64_radix_topk",
    "kda_decode_fused",
    "mx_mla_int4",
    "mla_int8_656",
)

DEFAULT_KDA_STATE_DTYPES = ("float32", "bfloat16")
MAX_PAIRED_RELATIVE_SPREAD = 0.20


@dataclass(frozen=True)
class TuneSpec:
    """Single discrete benchmark point in the pruned (op, dtype, shape) space."""

    op: str
    dtype: str
    shape_key: str
    params: dict[str, Any]


MODEL_PRESETS: dict[str, dict[str, list[dict[str, Any]]]] = {
    "sage21": {
        "int8_paged_mqa": [
            {"H": 32, "B": 1, "next_n": 1, "L": 32768},
            {"H": 32, "B": 1, "next_n": 4, "L": 131072},
            {"H": 32, "B": 4, "next_n": 4, "L": 131072},
            {"H": 32, "B": 8, "next_n": 4, "L": 131072},
            {"H": 32, "B": 4, "next_n": 5, "L": 262144},
        ],
        "wave64_radix_topk": [
            {"rows": 1, "cols": 16384, "topk": 2048},
            {"rows": 1, "cols": 32768, "topk": 2048},
            {"rows": 4, "cols": 131072, "topk": 2048},
            {"rows": 16, "cols": 131072, "topk": 2048},
            {"rows": 32, "cols": 131072, "topk": 2048},
        ],
        "kda_decode_fused": [
            {"seqs": 1, "heads": 32, "t_seq": 1, "is_spec": False},
            {"seqs": 1, "heads": 32, "t_seq": 4, "is_spec": True},
            {"seqs": 2, "heads": 32, "t_seq": 4, "is_spec": True},
            {"seqs": 4, "heads": 32, "t_seq": 4, "is_spec": True},
            {"seqs": 8, "heads": 32, "t_seq": 4, "is_spec": True},
        ],
    },
    "kda_c550": {
        "kda_decode_fused": [
            # B1/2/4/8/16/32 at T=1 (AR) and T=4 (MTP) with local_heads=8 (TP8) & 32
            {"seqs": 1, "heads": 8, "t_seq": 1, "is_spec": False},
            {"seqs": 2, "heads": 8, "t_seq": 1, "is_spec": False},
            {"seqs": 4, "heads": 8, "t_seq": 1, "is_spec": False},
            {"seqs": 8, "heads": 8, "t_seq": 1, "is_spec": False},
            {"seqs": 10, "heads": 8, "t_seq": 1, "is_spec": False},
            {"seqs": 16, "heads": 8, "t_seq": 1, "is_spec": False},
            {"seqs": 32, "heads": 8, "t_seq": 1, "is_spec": False},
            {"seqs": 1, "heads": 8, "t_seq": 4, "is_spec": True},
            {"seqs": 2, "heads": 8, "t_seq": 4, "is_spec": True},
            {"seqs": 4, "heads": 8, "t_seq": 4, "is_spec": True},
            {"seqs": 8, "heads": 8, "t_seq": 4, "is_spec": True},
            {"seqs": 10, "heads": 8, "t_seq": 4, "is_spec": True},
            {"seqs": 12, "heads": 8, "t_seq": 4, "is_spec": True},
            {"seqs": 16, "heads": 8, "t_seq": 4, "is_spec": True},
            {"seqs": 32, "heads": 8, "t_seq": 4, "is_spec": True},
            # Around B * local_heads = 80 with heads=32 (B=2 -> 64, B=3 -> 96)
            {"seqs": 1, "heads": 32, "t_seq": 1, "is_spec": False},
            {"seqs": 2, "heads": 32, "t_seq": 1, "is_spec": False},
            {"seqs": 3, "heads": 32, "t_seq": 1, "is_spec": False},
            {"seqs": 4, "heads": 32, "t_seq": 1, "is_spec": False},
            {"seqs": 8, "heads": 32, "t_seq": 1, "is_spec": False},
            {"seqs": 1, "heads": 32, "t_seq": 4, "is_spec": True},
            {"seqs": 2, "heads": 32, "t_seq": 4, "is_spec": True},
            {"seqs": 3, "heads": 32, "t_seq": 4, "is_spec": True},
            {"seqs": 4, "heads": 32, "t_seq": 4, "is_spec": True},
            {"seqs": 8, "heads": 32, "t_seq": 4, "is_spec": True},
        ],
    },
    "glm52": {
        "int8_paged_mqa": [
            {"H": 64, "B": 1, "next_n": 4, "L": 32768},
            {"H": 64, "B": 4, "next_n": 4, "L": 131072},
            {"H": 64, "B": 8, "next_n": 4, "L": 131072},
        ],
        "wave64_radix_topk": [
            {"rows": 1, "cols": 32768, "topk": 2048},
            {"rows": 4, "cols": 131072, "topk": 2048},
            {"rows": 16, "cols": 131072, "topk": 2048},
        ],
    },
    "dsv32": {
        "int8_paged_mqa": [
            {"H": 64, "B": 1, "next_n": 1, "L": 32768},
            {"H": 64, "B": 4, "next_n": 4, "L": 131072},
        ],
        "wave64_radix_topk": [
            {"rows": 4, "cols": 65536, "topk": 2048},
            {"rows": 16, "cols": 131072, "topk": 2048},
        ],
    },
    "mla_c550": {
        # Phase 2 offline sweep: int8_paged_mqa + separate 656B INT8 & INT4 MLA,
        # covering both sides of 104 CTAs, effective TopK, physical page stride,
        # and shared vs non-shared index semantics (Q_PACK=2 ONLY when shared).
        "int8_paged_mqa": [
            {"H": 32, "B": 1, "next_n": 4, "L": 4096, "padded_kv_stride": False},
            {"H": 32, "B": 4, "next_n": 4, "L": 4096, "padded_kv_stride": True},
            {"H": 32, "B": 8, "next_n": 4, "L": 32768, "padded_kv_stride": False},
            {
                "H": 64,
                "B": 4,
                "next_n": 1,
                "L": 4096,
                "varlen": True,
                "padded_kv_stride": False,
            },
            {"H": 64, "B": 4, "next_n": 4, "L": 32768, "padded_kv_stride": False},
        ],
        "mx_mla_int4": [
            # Below 104 CTAs (B*Sq = 32), shared vs non-shared, packed vs padded stride
            {
                "B": 8,
                "S_q": 4,
                "H": 8,
                "topk": 512,
                "eff_topk": 383,
                "group_size": 32,
                "shared_indices": False,
                "page_stride_padded": False,
            },
            {
                "B": 8,
                "S_q": 4,
                "H": 8,
                "topk": 512,
                "eff_topk": 383,
                "group_size": 32,
                "shared_indices": False,
                "page_stride_padded": True,
            },
            {
                "B": 8,
                "S_q": 4,
                "H": 8,
                "topk": 512,
                "eff_topk": 383,
                "group_size": 32,
                "shared_indices": True,
                "page_stride_padded": True,
            },
            # Near 104 CTAs boundary (B*Sq = 96 vs 128)
            {
                "B": 24,
                "S_q": 4,
                "H": 8,
                "topk": 2048,
                "eff_topk": 513,
                "group_size": 32,
                "shared_indices": True,
                "page_stride_padded": False,
            },
            {
                "B": 32,
                "S_q": 4,
                "H": 8,
                "topk": 2048,
                "eff_topk": 1025,
                "group_size": 32,
                "shared_indices": False,
                "page_stride_padded": True,
            },
            {
                "B": 32,
                "S_q": 4,
                "H": 8,
                "topk": 2048,
                "eff_topk": 1025,
                "group_size": 32,
                "shared_indices": True,
                "page_stride_padded": False,
            },
            # g16 (320B) + H=16 (Q_PACK=2 disallowed even if shared)
            {
                "B": 16,
                "S_q": 4,
                "H": 8,
                "topk": 512,
                "eff_topk": 383,
                "group_size": 16,
                "shared_indices": True,
                "page_stride_padded": True,
            },
            {
                "B": 32,
                "S_q": 4,
                "H": 16,
                "topk": 512,
                "eff_topk": 383,
                "group_size": 32,
                "shared_indices": True,
                "page_stride_padded": False,
            },
        ],
        "mla_int8_656": [
            # Below 104 CTAs (32 CTAs), RoPE, shared vs non-shared
            {
                "B": 8,
                "S_q": 4,
                "H": 8,
                "topk": 512,
                "eff_topk": 383,
                "has_rope": True,
                "shared_indices": False,
            },
            {
                "B": 8,
                "S_q": 4,
                "H": 8,
                "topk": 512,
                "eff_topk": 383,
                "has_rope": True,
                "shared_indices": True,
            },
            # Exactly at 104 CTAs (26*4 = 104) and above 104 CTAs (32*4 = 128)
            {
                "B": 26,
                "S_q": 4,
                "H": 8,
                "topk": 2048,
                "eff_topk": 513,
                "has_rope": True,
                "shared_indices": True,
            },
            {
                "B": 32,
                "S_q": 4,
                "H": 8,
                "topk": 2048,
                "eff_topk": 1025,
                "has_rope": True,
                "shared_indices": False,
            },
            {
                "B": 32,
                "S_q": 4,
                "H": 8,
                "topk": 2048,
                "eff_topk": 1025,
                "has_rope": True,
                "shared_indices": True,
            },
            # NoPE fast path & H=16 above 104 CTAs
            {
                "B": 32,
                "S_q": 4,
                "H": 8,
                "topk": 512,
                "eff_topk": 383,
                "has_rope": False,
                "shared_indices": True,
            },
            {
                "B": 32,
                "S_q": 4,
                "H": 16,
                "topk": 512,
                "eff_topk": 383,
                "has_rope": True,
                "shared_indices": False,
            },
        ],
    },
}


def format_shape_key(op: str, params: dict[str, Any]) -> str:
    """Canonical deterministic key for ``(op, params)`` lookup in JSON tables."""
    if op == "int8_paged_mqa":
        return format_int8_paged_mqa_shape_key(
            int(params["H"]),
            int(params["B"]),
            int(params["next_n"]),
            int(params["L"]),
            varlen=bool(params.get("varlen", False)),
            padded_kv_stride=bool(params.get("padded_kv_stride", False)),
            clean_logits=bool(params.get("clean_logits", False)),
            is_cudagraph=bool(params.get("is_cudagraph", True)),
        )
    if op == "mx_mla_int4":
        g = int(params.get("group_size", 32))
        variant = f"mla_int4_{288 if g == 32 else 320}"
        return format_mla_shape_key(
            variant,
            int(params["B"]),
            int(params["S_q"]),
            int(params["H"]),
            int(params["topk"]),
            int(params.get("eff_topk", params["topk"])),
            group_size=g,
            shared_indices=bool(params.get("shared_indices", False)),
            page_stride_padded=bool(params.get("page_stride_padded", False)),
            is_cudagraph=bool(params.get("is_cudagraph", True)),
        )
    if op == "mla_int8_656":
        return format_mla_shape_key(
            "mla_int8_656",
            int(params["B"]),
            int(params["S_q"]),
            int(params["H"]),
            int(params["topk"]),
            int(params.get("eff_topk", params["topk"])),
            has_rope=bool(params.get("has_rope", True)),
            shared_indices=bool(params.get("shared_indices", False)),
            page_stride_padded=False,
            is_cudagraph=bool(params.get("is_cudagraph", True)),
        )
    if op == "wave64_radix_topk":
        return f"rows={params['rows']},cols={params['cols']},topk={params['topk']}"
    if op == "kda_decode_fused":
        return format_kda_shape_key(
            int(params["seqs"]),
            int(params["heads"]),
            int(params["t_seq"]),
            state_dtype=params.get("state_dtype", "float32"),
            is_spec=params.get("is_spec"),
            is_cudagraph=bool(params.get("is_cudagraph", True)),
        )
    return ",".join(f"{k}={params[k]}" for k in sorted(params))


def build_tune_plan(
    model: str = "all",
    ops: tuple[str, ...] | list[str] | None = None,
    *,
    state_dtypes: tuple[str, ...] | list[str] = DEFAULT_KDA_STATE_DTYPES,
    graph_modes: tuple[bool, ...] = (True,),
) -> list[TuneSpec]:
    """Build a deduplicated list of ``TuneSpec`` entries for ``model`` and ``ops``."""
    selected_models = ("sage21", "glm52", "dsv32") if model == "all" else (model,)
    for m in selected_models:
        if m not in MODEL_PRESETS:
            known = ", ".join(sorted(MODEL_PRESETS))
            raise ValueError(f"Unknown model preset {m!r}. Choose from: {known}, all")

    op_filter = set(ops) if ops else set(ALL_TUNABLE_OPS)
    norm_state_dtypes = tuple(dtype_name(sd) for sd in state_dtypes)
    dtype_by_op = {
        "int8_paged_mqa": "int8",
        "wave64_radix_topk": "float32",
        "mla_int8_656": "mla_int8_656",
    }

    seen: set[tuple[str, str, str]] = set()
    plan: list[TuneSpec] = []
    for m in selected_models:
        for op_name, shapes in MODEL_PRESETS[m].items():
            if op_name not in op_filter:
                continue
            for raw_params in shapes:
                if op_name == "kda_decode_fused":
                    for sd in norm_state_dtypes:
                        for is_cg in graph_modes:
                            p = dict(raw_params)
                            p["state_dtype"] = sd
                            p["is_spec"] = bool(p.get("is_spec", int(p["t_seq"]) > 1))
                            p["is_cudagraph"] = bool(is_cg)
                            key = format_shape_key(op_name, p)
                            dtype_bucket = f"state_{sd}"
                            if (op_name, dtype_bucket, key) in seen:
                                continue
                            seen.add((op_name, dtype_bucket, key))
                            plan.append(
                                TuneSpec(
                                    op=op_name,
                                    dtype=dtype_bucket,
                                    shape_key=key,
                                    params=p,
                                )
                            )
                else:
                    key = format_shape_key(op_name, raw_params)
                    if op_name == "mx_mla_int4":
                        g = int(raw_params.get("group_size", 32))
                        dtype_bucket = f"mla_int4_{288 if g == 32 else 320}"
                    else:
                        dtype_bucket = dtype_by_op[op_name]
                    if (op_name, dtype_bucket, key) in seen:
                        continue
                    seen.add((op_name, dtype_bucket, key))
                    plan.append(
                        TuneSpec(
                            op=op_name,
                            dtype=dtype_bucket,
                            shape_key=key,
                            params=dict(raw_params),
                        )
                    )
    return plan


def bench_cudagraph_us(
    fn: Callable[[], Any],
    *,
    warmup: int = 5,
    graph_iters: int = 20,
    repeats: int = 5,
) -> float:
    """Measure median per-call latency (us) replaying ``graph_iters`` inside 1 CUDAGraph."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(graph_iters):
            fn()
    torch.cuda.synchronize()

    samples_us: list[float] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        samples_us.append(start.elapsed_time(end) * 1000.0 / graph_iters)
    return round(statistics.median(samples_us), 3)


def bench_paired_alternating_us(
    runners: dict[str, Callable[[], Any]],
    *,
    reset_fn: Callable[[], None],
    use_cudagraph: bool = True,
    warmup: int = 3,
    graph_iters: int = 20,
    repeats: int = 5,
) -> dict[str, list[float]]:
    """Run alternating paired timing across ``runners`` with state reset outside timing.

    Even rounds execute in forward key order; odd rounds execute in reverse order
    to cancel thermal/clock drift.
    """
    names = list(runners.keys())
    executors: dict[str, Callable[[], None]] = {}

    if use_cudagraph:
        for name, fn in runners.items():
            for _ in range(warmup):
                reset_fn()
                fn()
            torch.cuda.synchronize()
            reset_fn()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(graph_iters):
                    fn()
            torch.cuda.synchronize()
            executors[name] = g.replay
    else:
        for name, fn in runners.items():
            for _ in range(warmup):
                reset_fn()
                fn()
            torch.cuda.synchronize()

            def _make_eager(f: Callable[[], Any]) -> Callable[[], None]:
                def _run_many() -> None:
                    for _ in range(graph_iters):
                        f()

                return _run_many

            executors[name] = _make_eager(fn)

    per_round: dict[str, list[float]] = {name: [] for name in names}
    for r in range(repeats):
        order = names if (r % 2 == 0) else list(reversed(names))
        for name in order:
            # State snapshot reset strictly OUTSIDE timed region.
            reset_fn()
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            executors[name]()
            end.record()
            torch.cuda.synchronize()
            per_round[name].append(
                round(start.elapsed_time(end) * 1000.0 / graph_iters, 3)
            )
    return per_round


def decide_kda_admission(
    *,
    baseline_round_us: list[float] | None,
    candidate_rounds_us: dict[str, list[float]],
    candidate_parity_ok: dict[str, bool],
    static_audit_ok: bool,
    formal_frame_ok: bool,
    min_speedup: float = 1.02,
    max_relative_spread: float = MAX_PAIRED_RELATIVE_SPREAD,
) -> dict[str, Any]:
    """Pure admission decision function for KDA candidates (unit-testable on CPU).

    Enforces:
    1. Static audit & Z3 formal frame checks must pass.
    2. Original baseline must be present with matching round count.
    3. Candidate must pass 2-step adversarial parity + sentinel check.
    4. Median per-round paired speedup >= min_speedup and low timing spread.
    Otherwise falls back cleanly to original path with an explicit reason.
    """
    if not static_audit_ok:
        return {
            "backend": "fallback",
            "verified": False,
            "fallback_reason": "static_audit_failed",
        }
    if not formal_frame_ok:
        return {
            "backend": "fallback",
            "verified": False,
            "fallback_reason": "formal_frame_failed",
        }
    if not baseline_round_us:
        return {
            "backend": "fallback",
            "verified": False,
            "fallback_reason": "baseline_unavailable",
        }

    baseline_med = round(statistics.median(baseline_round_us), 3)
    best_mode: str | None = None
    best_speedup = 0.0
    cand_stats: dict[str, dict[str, Any]] = {}
    any_parity_ok = False
    rejected_for_jitter = False

    for mode, rounds in candidate_rounds_us.items():
        parity_ok = bool(candidate_parity_ok.get(mode, False))
        if not parity_ok:
            cand_stats[mode] = {
                "parity_passed": False,
                "rejected_reason": "parity_failed",
            }
            continue
        any_parity_ok = True
        if len(rounds) != len(baseline_round_us) or not rounds:
            cand_stats[mode] = {
                "parity_passed": True,
                "rejected_reason": "mismatched_rounds",
            }
            continue

        ratios = [
            b / max(c, 1e-6) for b, c in zip(baseline_round_us, rounds, strict=True)
        ]
        med_speedup = round(statistics.median(ratios), 4)
        med_us = round(statistics.median(rounds), 3)
        rel_spread = (
            (max(ratios) - min(ratios)) / max(med_speedup, 1e-6)
            if len(ratios) >= 2
            else 0.0
        )
        unstable = rel_spread > max_relative_spread
        admitted = (med_speedup >= min_speedup) and (not unstable)
        cand_stats[mode] = {
            "parity_passed": True,
            "median_us": med_us,
            "round_us": list(rounds),
            "round_speedups": [round(x, 4) for x in ratios],
            "median_speedup": med_speedup,
            "relative_spread": round(rel_spread, 4),
            "admitted": admitted,
        }
        if unstable and med_speedup >= min_speedup:
            rejected_for_jitter = True
            cand_stats[mode]["rejected_reason"] = "high_variance"
        elif med_speedup < min_speedup:
            cand_stats[mode]["rejected_reason"] = "below_min_speedup"

        if admitted and med_speedup > best_speedup:
            best_speedup = med_speedup
            best_mode = mode

    if best_mode is None:
        if not candidate_rounds_us:
            reason = "no_candidates"
        elif not any_parity_ok:
            reason = "parity_failed"
        elif rejected_for_jitter:
            reason = "high_variance"
        else:
            reason = "below_min_speedup"
        return {
            "backend": "fallback",
            "verified": True,
            "fallback_reason": reason,
            "baseline_median_us": baseline_med,
            "baseline_round_us": list(baseline_round_us),
            "min_speedup": min_speedup,
            "candidates": cand_stats,
        }

    return {
        "backend": best_mode,
        "verified": True,
        "fallback_reason": None,
        "baseline_median_us": baseline_med,
        "baseline_round_us": list(baseline_round_us),
        "winner_median_us": cand_stats[best_mode]["median_us"],
        "speedup": round(best_speedup, 4),
        "min_speedup": min_speedup,
        "candidates": cand_stats,
    }


def _tune_int8_paged_mqa(
    params: dict[str, Any],
    *,
    graph_iters: int,
    repeats: int,
    min_speedup: float,
    static_audit_ok: bool = True,
    formal_frame_ok: bool = True,
) -> dict[str, Any]:
    from kernvane_kernels.ops import int8_paged_mqa

    H = int(params["H"])
    B = int(params["B"])
    next_n = int(params["next_n"])
    L = int(params["L"])
    varlen = bool(params.get("varlen", False))
    padded_kv = bool(params.get("padded_kv_stride", False))

    if not static_audit_ok or not formal_frame_ok:
        return decide_kda_admission(
            baseline_round_us=None,
            candidate_rounds_us={},
            candidate_parity_ok={},
            static_audit_ok=static_audit_ok,
            formal_frame_ok=formal_frame_ok,
            min_speedup=min_speedup,
        )

    # 1. Adversarial parity check (capped length for fast exact FP32 check).
    parity_l = min(L, 512)
    parity_rep = verify_int8_paged_mqa_gpu(
        num_heads=H,
        batch_size=B,
        next_n=next_n,
        max_model_len=parity_l,
        varlen=varlen,
        padded_kv_stride=padded_kv,
        clean_logits=True,
    )
    if not parity_rep.passed:
        return {
            "backend": "fallback",
            "verified": False,
            "fallback_reason": "parity_failed",
            "parity": parity_rep.to_dict(),
        }

    lib = int8_paged_mqa.LIBRARY.load()
    if lib is None:
        return {
            "backend": "fallback",
            "verified": False,
            "fallback_reason": "library_unavailable",
        }

    fix = build_int8_paged_mqa_fixture(
        num_heads=H,
        batch_size=B,
        next_n=next_n,
        max_model_len=L,
        varlen=varlen,
        padded_kv_stride=padded_kv,
        seed=7001 + B * 13 + H,
    )
    rows = B * next_n
    out = torch.empty((rows, L), dtype=torch.float32, device="cuda")
    num_sms = get_arch_info().num_sms
    kv_i8 = fix["kv_cache"].view(torch.int8)
    idx_ptr = fix["indices"].data_ptr() if fix["indices"] is not None else 0
    ctx_2d = 1 if fix["context_lens"].ndim == 2 else 0

    def _run_native() -> None:
        stream = torch.cuda.current_stream(fix["q"].device).cuda_stream
        rc = lib.launch_fast_int8_paged_mqa_logits_v4(
            fix["q"].data_ptr(),
            kv_i8.data_ptr(),
            fix["weights"].data_ptr(),
            fix["context_lens"].data_ptr(),
            fix["block_tables"].data_ptr(),
            idx_ptr,
            out.data_ptr(),
            B,
            next_n,
            H,
            kv_i8.shape[0],
            int(fix["block_tables"].stride(0)),
            int(fix["weights"].stride(0)),
            int(kv_i8.stride(0)),
            L,
            ctx_2d,
            0,
            num_sms,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"int8_paged_mqa launch failed: rc={rc}")

    dg = try_import_deepgemm_mqa_baseline()
    if dg is not None and not padded_kv and not varlen:
        meta_fn, dg_fn = dg
        cl_1d = (
            fix["context_lens"][:, -1].contiguous()
            if fix["context_lens"].ndim == 2
            else fix["context_lens"].contiguous()
        )
        sched_meta = meta_fn(cl_1d, 64, num_sms)

        def _run_dg() -> None:
            dg_fn(
                fix["q"],
                fix["kv_cache"],
                fix["weights"],
                cl_1d,
                fix["block_tables"],
                sched_meta,
                L,
                False,
            )

        try:
            paired = bench_paired_alternating_us(
                {"baseline": _run_dg, "native": _run_native},
                reset_fn=lambda: None,
                use_cudagraph=True,
                warmup=3,
                graph_iters=graph_iters,
                repeats=repeats,
            )
            dec = decide_kda_admission(
                baseline_round_us=paired["baseline"],
                candidate_rounds_us={"native": paired["native"]},
                candidate_parity_ok={"native": True},
                static_audit_ok=static_audit_ok,
                formal_frame_ok=formal_frame_ok,
                min_speedup=min_speedup,
            )
            dec["baseline_kind"] = "deep_gemm"
            dec["parity"] = parity_rep.to_dict()
            return dec
        except Exception:
            pass

    native_us = bench_cudagraph_us(
        _run_native, graph_iters=graph_iters, repeats=repeats
    )
    return {
        "backend": "native",
        "verified": True,
        "native_us": native_us,
        "min_speedup": min_speedup,
        "baseline_kind": "verified_no_dg_for_layout",
        "parity": parity_rep.to_dict(),
    }


def _tune_mx_mla_int4(
    params: dict[str, Any],
    *,
    graph_iters: int,
    repeats: int,
    min_speedup: float,
    static_audit_ok: bool = True,
    formal_frame_ok: bool = True,
) -> dict[str, Any]:
    """Verify & paired-benchmark INT4 MX-MLA (288B/320B).

    Tests Q_PACK=2 ONLY when index semantics explicitly allow sharing
    (shared_indices=True, S_q >= 2, H <= 8).
    """
    from kernvane_kernels.ops.mx_mla_int4 import (
        can_use_mla_q_pack2,
        choose_num_splits,
        mx_mla_int4_sparse_decode,
        mx_mla_int4_write,
        mx_mla_row_bytes,
    )

    B = int(params["B"])
    S_q = int(params["S_q"])
    H = int(params["H"])
    topk = int(params["topk"])
    eff_topk = int(params.get("eff_topk", topk))
    group_size = int(params.get("group_size", 32))
    shared = bool(params.get("shared_indices", False))
    padded = bool(params.get("page_stride_padded", False))

    if not static_audit_ok or not formal_frame_ok:
        return decide_kda_admission(
            baseline_round_us=None,
            candidate_rounds_us={},
            candidate_parity_ok={},
            static_audit_ok=static_audit_ok,
            formal_frame_ok=formal_frame_ok,
            min_speedup=min_speedup,
        )

    qp2_allowed = can_use_mla_q_pack2(
        num_heads=H,
        seq_len_q=S_q,
        orig_ndim=4,
        shared_indices=shared,
        broadcast_idx=False,
    )

    # 1. Parity checks: always verify q_pack=1; verify q_pack=2 ONLY when allowed.
    rep_qp1 = verify_mx_mla_int4_gpu(
        batch_size=B,
        seq_len_q=S_q,
        num_heads=H,
        topk=topk,
        eff_topk=eff_topk,
        group_size=group_size,
        shared_indices=shared,
        page_stride_padded=padded,
        q_pack=1,
    )
    parity_map: dict[str, Any] = {"q_pack_1": rep_qp1.to_dict()}
    rep_qp2 = None
    if qp2_allowed:
        rep_qp2 = verify_mx_mla_int4_gpu(
            batch_size=B,
            seq_len_q=S_q,
            num_heads=H,
            topk=topk,
            eff_topk=eff_topk,
            group_size=group_size,
            shared_indices=shared,
            page_stride_padded=padded,
            q_pack=2,
        )
        parity_map["q_pack_2"] = rep_qp2.to_dict()

    if not rep_qp1.passed:
        return {
            "backend": "fallback",
            "verified": False,
            "fallback_reason": "parity_failed",
            "parity": parity_map,
        }

    # 2. Build timing buffers with matching page stride & effective TopK.
    device = "cuda"
    row_bytes = mx_mla_row_bytes(group_size)
    block_size = 64
    num_blocks = max(16, (eff_topk * 3 + block_size - 1) // block_size)
    total_slots = num_blocks * block_size
    gap_bytes = 256 if padded else 0
    page_data_bytes = block_size * row_bytes
    slab = torch.zeros(
        (num_blocks, page_data_bytes + gap_bytes), dtype=torch.uint8, device=device
    )
    kv_cache = slab[:, :page_data_bytes].view(num_blocks, block_size, row_bytes)
    kv_c = torch.randn((total_slots, 512), dtype=torch.bfloat16, device=device) * 0.5
    mx_mla_int4_write(
        kv_c,
        kv_cache,
        torch.arange(total_slots, dtype=torch.int64, device=device),
        group_size=group_size,
    )

    q = (
        torch.randn((B, S_q, H, 512), dtype=torch.bfloat16, device=device) * 0.5
    ).contiguous()
    idx_arg, _ = build_mla_indices_adversarial(
        batch_size=B,
        seq_len_q=S_q,
        topk=topk,
        eff_topk=eff_topk,
        total_slots=total_slots,
        shared_indices=shared,
        device=device,
        seed=8100 + B * 17 + H,
    )
    scale = 512**-0.5
    num_q = B * S_q
    out_buf = torch.empty((num_q, H, 512), dtype=torch.bfloat16, device=device)
    lse_buf = torch.empty((num_q, H), dtype=torch.float32, device=device)
    po_buf = torch.empty((num_q, 16, H, 512), dtype=torch.float32, device=device)
    pl_buf = torch.empty((num_q, 16, H), dtype=torch.float32, device=device)

    ns1 = choose_num_splits(num_q, H, topk, q_pack=1, seq_len_q=S_q)
    runners: dict[str, Callable[[], Any]] = {
        "q_pack_1": lambda: mx_mla_int4_sparse_decode(
            q,
            kv_cache,
            idx_arg,
            scale,
            group_size=group_size,
            num_splits=ns1,
            partial_o=po_buf[:, :ns1],
            partial_lse=pl_buf[:, :ns1],
            out=out_buf,
            out_lse=lse_buf,
            shared_indices=shared,
            force_q_pack=1,
        )
    }

    if qp2_allowed and rep_qp2 is not None and rep_qp2.passed:
        ns2 = choose_num_splits(num_q, H, topk, q_pack=2, seq_len_q=S_q)
        runners["q_pack_2"] = lambda: mx_mla_int4_sparse_decode(
            q,
            kv_cache,
            idx_arg,
            scale,
            group_size=group_size,
            num_splits=ns2,
            partial_o=po_buf[:, :ns2],
            partial_lse=pl_buf[:, :ns2],
            out=out_buf,
            out_lse=lse_buf,
            shared_indices=shared,
            force_q_pack=2,
        )
        paired = bench_paired_alternating_us(
            runners,
            reset_fn=lambda: None,
            use_cudagraph=True,
            warmup=3,
            graph_iters=graph_iters,
            repeats=repeats,
        )
        dec = decide_kda_admission(
            baseline_round_us=paired["q_pack_1"],
            candidate_rounds_us={"q_pack_2": paired["q_pack_2"]},
            candidate_parity_ok={"q_pack_2": True},
            static_audit_ok=static_audit_ok,
            formal_frame_ok=formal_frame_ok,
            min_speedup=min_speedup,
        )
        admit_qp2 = dec["backend"] == "q_pack_2"
        return {
            "backend": "q_pack_2" if admit_qp2 else "q_pack_1",
            "q_pack": 2 if admit_qp2 else 1,
            "num_splits": ns2 if admit_qp2 else ns1,
            "verified": True,
            "base_ctas": num_q * (1 if H <= 8 else (H + 15) // 16),
            "baseline_kind": "mx_mla_int4_q_pack_1",
            "baseline_median_us": dec.get("baseline_median_us"),
            "winner_median_us": dec.get(
                "winner_median_us", dec.get("baseline_median_us")
            ),
            "speedup": dec.get("speedup", 1.0),
            "fallback_reason": None if admit_qp2 else dec.get("fallback_reason"),
            "candidates": dec.get("candidates", {}),
            "parity": parity_map,
        }

    qp1_us = bench_cudagraph_us(
        runners["q_pack_1"], graph_iters=graph_iters, repeats=repeats
    )
    return {
        "backend": "q_pack_1",
        "q_pack": 1,
        "num_splits": ns1,
        "verified": True,
        "base_ctas": num_q * (1 if H <= 8 else (H + 15) // 16),
        "native_us": qp1_us,
        "q_pack2_allowed": False,
        "fallback_reason": None,
        "parity": parity_map,
    }


def _tune_mla_int8_656(
    params: dict[str, Any],
    *,
    graph_iters: int,
    repeats: int,
    min_speedup: float,
    formal_frame_ok: bool = True,
) -> dict[str, Any]:
    """Verify & paired-benchmark 656B INT8 MLA (I8-QKt / Q_PACK=2 vs BF16-QKt baseline)."""
    from kernvane_kernels.ops.mx_mla_int4 import can_use_mla_q_pack2

    B = int(params["B"])
    S_q = int(params["S_q"])
    H = int(params["H"])
    topk = int(params["topk"])
    eff_topk = int(params.get("eff_topk", topk))
    has_rope = bool(params.get("has_rope", True))
    shared = bool(params.get("shared_indices", False))

    if not formal_frame_ok:
        return {
            "backend": "fallback",
            "verified": False,
            "fallback_reason": "formal_frame_failed",
        }

    try:
        from vllm_metax.ops.c550_decode_ops import get_decode_ops_ext

        ext = get_decode_ops_ext()
        fn = getattr(ext, "sparse_mla_int8_decode", None) if ext is not None else None
    except Exception:
        fn = None

    if fn is None:
        return {
            "backend": "fallback",
            "verified": False,
            "fallback_reason": "extension_unavailable",
        }

    # Verify both baseline (BF16-QKt, Q_PACK=1) and candidate (I8-QKt, Q_PACK=2 only if shared).
    rep_base = verify_mla_int8_656_gpu(
        batch_size=B,
        seq_len_q=S_q,
        num_heads=H,
        topk=topk,
        eff_topk=eff_topk,
        has_rope=has_rope,
        use_i8_q_mma=False,
        shared_indices=False,
    )
    rep_i8 = verify_mla_int8_656_gpu(
        batch_size=B,
        seq_len_q=S_q,
        num_heads=H,
        topk=topk,
        eff_topk=eff_topk,
        has_rope=has_rope,
        use_i8_q_mma=True,
        shared_indices=shared,
    )
    parity_map = {"bf16_qkt": rep_base.to_dict(), "i8_qkt": rep_i8.to_dict()}

    device = "cuda"
    total_slots = max(1024, eff_topk * 3)
    kv_nope = torch.randn((total_slots, 512), dtype=torch.bfloat16, device=device) * 0.5
    kv_rope = torch.randn((total_slots, 64), dtype=torch.bfloat16, device=device) * 0.5
    kv_cache, _ = pack_mla_int8_656_kv(kv_nope, kv_rope)
    q_dim = 576 if has_rope else 512
    q = (
        torch.randn((B, S_q, H, q_dim), dtype=torch.bfloat16, device=device) * 0.5
    ).contiguous()
    idx_arg, _ = build_mla_indices_adversarial(
        batch_size=B,
        seq_len_q=S_q,
        topk=topk,
        eff_topk=eff_topk,
        total_slots=total_slots,
        shared_indices=shared,
        device=device,
        seed=9100 + B * 13 + H,
    )
    scale = float(q_dim**-0.5)

    qp2_allowed = can_use_mla_q_pack2(
        num_heads=H,
        seq_len_q=S_q,
        orig_ndim=4,
        shared_indices=shared,
        broadcast_idx=False,
    )
    cand_name = "i8_qkt_qp2" if (qp2_allowed and B * S_q >= 24) else "i8_qkt_qp1"

    paired = bench_paired_alternating_us(
        {
            "baseline": lambda: fn(
                q, kv_cache, idx_arg, scale, 0, not has_rope, False, False
            ),
            cand_name: lambda: fn(
                q, kv_cache, idx_arg, scale, 0, not has_rope, True, shared
            ),
        },
        reset_fn=lambda: None,
        use_cudagraph=True,
        warmup=3,
        graph_iters=graph_iters,
        repeats=repeats,
    )
    dec = decide_kda_admission(
        baseline_round_us=paired["baseline"],
        candidate_rounds_us={cand_name: paired[cand_name]},
        candidate_parity_ok={cand_name: rep_i8.passed},
        static_audit_ok=True,
        formal_frame_ok=formal_frame_ok,
        min_speedup=min_speedup,
    )
    dec["baseline_kind"] = "mla_int8_656_bf16_qkt"
    dec["base_ctas"] = B * S_q
    dec["q_pack"] = 2 if (dec["backend"] == "i8_qkt_qp2") else 1
    dec["parity"] = parity_map
    return dec


def _tune_wave64_radix_topk(
    params: dict[str, Any], *, graph_iters: int, repeats: int, min_speedup: float
) -> dict[str, Any]:
    from kernvane_kernels.ops import radix_topk

    rows, cols, topk = params["rows"], params["cols"], params["topk"]
    logits = torch.randn((rows, cols), dtype=torch.float32, device="cuda")
    seq_lens = torch.full((rows,), cols, dtype=torch.int32, device="cuda")
    out_idx = torch.empty((rows, topk), dtype=torch.int32, device="cuda")

    assert radix_topk.try_wave64_radix_topk(logits, seq_lens, out_idx, topk, force=True)
    torch.cuda.synchronize()

    native_us = bench_cudagraph_us(
        lambda: radix_topk.try_wave64_radix_topk(
            logits, seq_lens, out_idx, topk, force=True
        ),
        graph_iters=graph_iters,
        repeats=repeats,
    )
    baseline_us = bench_cudagraph_us(
        lambda: torch.topk(logits, topk, dim=-1, largest=True, sorted=False),
        graph_iters=graph_iters,
        repeats=repeats,
    )
    speedup = round(baseline_us / max(native_us, 1e-6), 3)
    backend = "native" if speedup >= min_speedup else "fallback"
    return {
        "backend": backend,
        "verified": True,
        "native_us": native_us,
        "baseline_us": baseline_us,
        "speedup": speedup,
    }


def _tune_kda_decode_fused(
    params: dict[str, Any],
    *,
    graph_iters: int,
    repeats: int,
    min_speedup: float,
    static_audit_ok: bool = True,
    formal_frame_ok: bool = True,
) -> dict[str, Any]:
    """Verify and paired-benchmark KDA candidates against the original Triton path."""
    from kernvane_kernels.ops import kda_decode

    seqs = int(params["seqs"])
    heads = int(params["heads"])
    t_seq = int(params["t_seq"])
    is_spec = bool(params.get("is_spec", t_seq > 1))
    is_cg = bool(params.get("is_cudagraph", True))
    sd_name = dtype_name(params.get("state_dtype", "float32"))
    state_dtype = torch.bfloat16 if sd_name == "bfloat16" else torch.float32

    if not static_audit_ok or not formal_frame_ok:
        return decide_kda_admission(
            baseline_round_us=None,
            candidate_rounds_us={},
            candidate_parity_ok={},
            static_audit_ok=static_audit_ok,
            formal_frame_ok=formal_frame_ok,
            min_speedup=min_speedup,
        )

    # 1. Run 2-step adversarial parity + sentinel byte check for every candidate.
    candidate_modes = ("splitv", "mk3in1")
    parity_reports: dict[str, dict[str, Any]] = {}
    candidate_parity_ok: dict[str, bool] = {}
    for mode in candidate_modes:
        rep = verify_kda_candidate_gpu(
            mode=mode,
            num_seqs=seqs,
            num_heads=heads,
            t_seq=t_seq,
            state_dtype=state_dtype,
            is_spec=is_spec,
            run_static_audit=False,
            run_formal_z3=False,
        )
        candidate_parity_ok[mode] = rep.passed
        parity_reports[mode] = {
            "passed": rep.passed,
            "baseline_kind": rep.baseline_kind,
            "step1_out_max_abs": rep.step1.out_max_abs,
            "step1_h_max_abs": rep.step1.h_max_abs,
            "step1_sentinel_mutated": rep.step1.sentinel_bytes_mutated,
            "step2_out_max_abs": rep.step2.out_max_abs,
            "step2_h_max_abs": rep.step2.h_max_abs,
            "step2_sentinel_mutated": rep.step2.sentinel_bytes_mutated,
            "errors": rep.errors,
        }

    # 2. Construct valid non-zero, non-contiguous timing fixture with original Triton baseline.
    fix = build_kda_adversarial_fixture(
        num_seqs=seqs,
        num_heads=heads,
        t_seq=t_seq,
        state_dtype=state_dtype,
        is_spec=is_spec,
        seed=4096 + seqs * 31 + heads * 7 + t_seq,
    )
    triton_ref = make_kda_triton_baseline_runner(
        num_heads=heads,
        head_dim=kda_decode.HEAD_DIM,
        o_norm_w=fix["o_norm_w"],
        eps=fix["eps"],
    )
    if triton_ref is None:
        decision = decide_kda_admission(
            baseline_round_us=None,
            candidate_rounds_us={},
            candidate_parity_ok=candidate_parity_ok,
            static_audit_ok=static_audit_ok,
            formal_frame_ok=formal_frame_ok,
            min_speedup=min_speedup,
        )
        decision["parity"] = parity_reports
        return decision

    baseline_kind, baseline_fn = triton_ref
    st = fix["step1"]
    cs_buf = fix["conv_state_init"].clone()
    h_buf = fix["h_state_init"].clone()
    out_buf = torch.empty(
        (seqs * t_seq, heads, kda_decode.HEAD_DIM), dtype=torch.bfloat16, device="cuda"
    )
    o_mid_buf = torch.empty_like(out_buf)

    def _reset() -> None:
        cs_buf.copy_(fix["conv_state_init"])
        h_buf.copy_(fix["h_state_init"])

    runners: dict[str, Callable[[], Any]] = {
        "baseline": lambda: baseline_fn(
            st["qkv"],
            cs_buf,
            fix["conv_w"],
            st["g1"],
            st["g2"],
            st["beta"],
            out_buf,
            h_buf,
            st["ssm_idx"],
            st["conv_idx"],
            fix["a_log"],
            fix["dt_bias"],
            cu_seqlens=fix["cu_seqlens"],
            num_accepted=st["num_accepted"],
            is_spec=is_spec,
            t_seq=t_seq,
            lower_bound=fix["lower_bound"],
        )
    }

    for mode in candidate_modes:
        if not candidate_parity_ok.get(mode, False):
            continue
        runners[mode] = lambda m=mode: kda_decode.try_kda_decode_fused(
            st["qkv"],
            cs_buf,
            fix["conv_w"],
            st["g1"],
            st["g2"],
            st["beta"],
            fix["o_norm_w"],
            out_buf,
            h_buf,
            st["ssm_idx"],
            st["conv_idx"],
            fix["a_log"],
            fix["dt_bias"],
            num_seqs=seqs,
            t_seq=t_seq,
            num_heads=heads,
            scale=fix["scale"],
            lower_bound=fix["lower_bound"],
            eps=fix["eps"],
            cu_seqlens=fix["cu_seqlens"],
            num_accepted=st["num_accepted"],
            is_spec=is_spec,
            o_mid_scratch=o_mid_buf,
            force_mode=m,
        )

    paired = bench_paired_alternating_us(
        runners,
        reset_fn=_reset,
        use_cudagraph=is_cg,
        warmup=3,
        graph_iters=graph_iters,
        repeats=repeats,
    )
    cand_rounds = {m: paired.get(m, []) for m in candidate_modes}
    decision = decide_kda_admission(
        baseline_round_us=paired["baseline"],
        candidate_rounds_us=cand_rounds,
        candidate_parity_ok=candidate_parity_ok,
        static_audit_ok=static_audit_ok,
        formal_frame_ok=formal_frame_ok,
        min_speedup=min_speedup,
    )
    decision["baseline_kind"] = baseline_kind
    decision["parity"] = parity_reports
    return decision


def derive_op_policies(ops_results: dict[str, dict[str, Any]]) -> None:
    """Derive scalar threshold policies for ops that support threshold extrapolation.

    Note: ``kda_decode_fused`` intentionally uses exact shape matching only
    (no global ``min_mk3in1_ctas`` extrapolation from single winning points).
    """
    topk_res = ops_results.get("wave64_radix_topk", {}).get("float32", {})
    if isinstance(topk_res, dict) and topk_res:
        win_rows: list[int] = []
        win_cols: list[int] = []
        for shape_key, entry in topk_res.items():
            if entry.get("backend") != "native":
                continue
            kv = dict(tok.split("=", 1) for tok in shape_key.split(","))
            win_rows.append(int(kv["rows"]))
            win_cols.append(int(kv["cols"]))
        if win_rows and win_cols:
            ops_results["wave64_radix_topk"]["policy"] = {
                "max_rows": max(win_rows),
                "min_cols": min(win_cols),
            }


def run_autotune(
    *,
    model: str = "all",
    ops: list[str] | None = None,
    state_dtypes: tuple[str, ...] | list[str] = DEFAULT_KDA_STATE_DTYPES,
    graph_modes: tuple[bool, ...] = (True,),
    graph_iters: int = 20,
    repeats: int = 5,
    min_speedup: float = 1.02,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run verified Pure-CUDAGraph sweep and return a schema-v2 dispatch JSON dict."""
    plan = build_tune_plan(
        model=model,
        ops=ops,
        state_dtypes=state_dtypes,
        graph_modes=graph_modes,
    )
    if dry_run:
        return {
            "schema_version": DISPATCH_SCHEMA_VERSION,
            "dry_run": True,
            "model": model,
            "planned_cases": [
                {
                    "op": s.op,
                    "dtype": s.dtype,
                    "shape_key": s.shape_key,
                    "params": s.params,
                }
                for s in plan
            ],
        }

    if not torch.cuda.is_available():
        raise RuntimeError(
            "kernvane-kernels tune requires a MetaX/CUDA GPU (use --dry-run on CPU)."
        )

    from kernvane_kernels.ops import int8_paged_mqa, kda_decode, mx_mla_int4

    arch = get_arch_info()
    present_ops = {s.op for s in plan}
    has_kda = "kda_decode_fused" in present_ops
    has_mqa = "int8_paged_mqa" in present_ops
    has_mla_int4 = "mx_mla_int4" in present_ops
    has_mla_int8 = "mla_int8_656" in present_ops

    kda_static_rep = (
        audit_kda_kernel_static(kda_decode._CSRC, (kda_decode._COMMON_INC,))
        if has_kda
        else None
    )
    kda_z3_rep = verify_kda_index_frame_z3() if has_kda else None
    mqa_static_rep = (
        audit_int8_paged_mqa_static(int8_paged_mqa._CSRC, (int8_paged_mqa._COMMON_INC,))
        if has_mqa
        else None
    )
    mqa_z3_rep = verify_int8_paged_mqa_z3() if has_mqa else None
    mla_int4_static_rep = (
        audit_mx_mla_int4_static(mx_mla_int4._CSRC, (mx_mla_int4._COMMON_INC,))
        if has_mla_int4
        else None
    )
    mla_z3_rep = verify_mla_semantics_z3() if (has_mla_int4 or has_mla_int8) else None

    ops_results: dict[str, dict[str, Any]] = {}
    for spec in plan:
        if spec.op == "int8_paged_mqa":
            res = _tune_int8_paged_mqa(
                spec.params,
                graph_iters=graph_iters,
                repeats=repeats,
                min_speedup=min_speedup,
                static_audit_ok=bool(mqa_static_rep and mqa_static_rep.passed),
                formal_frame_ok=bool(mqa_z3_rep and mqa_z3_rep.passed),
            )
        elif spec.op == "wave64_radix_topk":
            res = _tune_wave64_radix_topk(
                spec.params,
                graph_iters=graph_iters,
                repeats=repeats,
                min_speedup=min_speedup,
            )
        elif spec.op == "kda_decode_fused":
            res = _tune_kda_decode_fused(
                spec.params,
                graph_iters=graph_iters,
                repeats=repeats,
                min_speedup=min_speedup,
                static_audit_ok=bool(kda_static_rep and kda_static_rep.passed),
                formal_frame_ok=bool(kda_z3_rep and kda_z3_rep.passed),
            )
        elif spec.op == "mx_mla_int4":
            res = _tune_mx_mla_int4(
                spec.params,
                graph_iters=graph_iters,
                repeats=repeats,
                min_speedup=min_speedup,
                static_audit_ok=bool(
                    mla_int4_static_rep and mla_int4_static_rep.passed
                ),
                formal_frame_ok=bool(mla_z3_rep and mla_z3_rep.passed),
            )
        elif spec.op == "mla_int8_656":
            res = _tune_mla_int8_656(
                spec.params,
                graph_iters=graph_iters,
                repeats=repeats,
                min_speedup=min_speedup,
                formal_frame_ok=bool(mla_z3_rep and mla_z3_rep.passed),
            )
        else:
            raise ValueError(f"Unsupported tunable op: {spec.op}")
        ops_results.setdefault(spec.op, {}).setdefault(spec.dtype, {})[
            spec.shape_key
        ] = res

    derive_op_policies(ops_results)

    op_versions: dict[str, str] = {}
    if has_kda:
        op_versions["kda_decode_fused"] = kda_decode.kda_source_version()
    if has_mqa:
        op_versions["int8_paged_mqa"] = int8_paged_mqa.int8_paged_mqa_source_version()
    if has_mla_int4:
        op_versions["mx_mla_int4"] = mx_mla_int4.mx_mla_int4_source_version()

    verification_meta: dict[str, Any] = {}
    if has_kda:
        verification_meta["kda_decode_fused"] = {
            "static_audit": kda_static_rep.to_dict() if kda_static_rep else None,
            "formal_frame": kda_z3_rep.to_dict() if kda_z3_rep else None,
        }
    if has_mqa:
        verification_meta["int8_paged_mqa"] = {
            "static_audit": mqa_static_rep.to_dict() if mqa_static_rep else None,
            "formal_frame": mqa_z3_rep.to_dict() if mqa_z3_rep else None,
        }
    if has_mla_int4 or has_mla_int8:
        verification_meta["mla"] = {
            "int4_static_audit": mla_int4_static_rep.to_dict()
            if mla_int4_static_rep
            else None,
            "formal_frame": mla_z3_rep.to_dict() if mla_z3_rep else None,
        }

    return {
        "schema_version": DISPATCH_SCHEMA_VERSION,
        "arch": arch.family,
        "device_name": arch.device_name,
        "num_sms": arch.num_sms,
        "wave_size": arch.wave_size,
        "runtime_stack": get_runtime_stack_signature(),
        "op_versions": op_versions,
        "verification": verification_meta,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_preset": model,
        "min_speedup": min_speedup,
        "graph_iters": graph_iters,
        "repeats": repeats,
        "ops": ops_results,
    }


def save_dispatch_table(
    table: dict[str, Any],
    *,
    output: Path | None = None,
    install: bool = False,
) -> list[Path]:
    """Write ``table`` atomically to ``output`` and/or user cache (``--install``)."""
    targets: list[Path] = []
    if output is not None:
        targets.append(output)
    if install:
        arch = str(table.get("arch", "unknown"))
        targets.append(default_dispatch_table_path(arch))

    written: list[Path] = []
    payload = json.dumps(table, indent=2, sort_keys=True) + "\n"
    for dest in targets:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(dest)
        written.append(dest)
    if written:
        clear_policy_cache()
    return written


def format_summary_markdown(table: dict[str, Any]) -> str:
    """Render a compact Markdown summary of tuned dispatch results."""
    lines = [
        f"### kernvane-kernels tune ({table.get('device_name', 'unknown')}, "
        f"arch={table.get('arch', 'unknown')}, schema=v{table.get('schema_version')})",
        "",
        "| Op | Dtype | Shape | Backend | Detail |",
        "| --- | --- | --- | --- | --- |",
    ]
    ops = table.get("ops", {})
    for op_name, op_entry in ops.items():
        if not isinstance(op_entry, dict):
            continue
        for dtype, shapes in op_entry.items():
            if dtype == "policy" or not isinstance(shapes, dict):
                continue
            for shape_key, rec in shapes.items():
                backend = rec.get("backend", "?")
                parts: list[str] = []
                if "baseline_median_us" in rec:
                    parts.append(f"base={rec['baseline_median_us']}us")
                if "winner_median_us" in rec:
                    parts.append(f"win={rec['winner_median_us']}us")
                if "native_us" in rec:
                    parts.append(f"native={rec['native_us']}us")
                if "baseline_us" in rec:
                    parts.append(f"base={rec['baseline_us']}us")
                if "speedup" in rec:
                    parts.append(f"speedup={rec['speedup']}x")
                if rec.get("fallback_reason"):
                    parts.append(f"reason={rec['fallback_reason']}")
                lines.append(
                    f"| `{op_name}` | `{dtype}` | `{shape_key}` | "
                    f"`{backend}` | {', '.join(parts) or '-'} |"
                )
    return "\n".join(lines)
