# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Offline Pure-CUDAGraph autotuner producing versioned (arch, dtype, shape) JSON."""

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
from kernvane_kernels.runtime.policy import (
    DISPATCH_SCHEMA_VERSION,
    clear_policy_cache,
    default_dispatch_table_path,
)

ALL_TUNABLE_OPS = (
    "int8_paged_mqa",
    "wave64_radix_topk",
    "kda_decode_fused",
)


@dataclass(frozen=True)
class TuneSpec:
    """Single discrete benchmark point in the pruned (op, dtype, shape) space."""

    op: str
    dtype: str
    shape_key: str
    params: dict[str, int]


MODEL_PRESETS: dict[str, dict[str, list[dict[str, int]]]] = {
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
            {"seqs": 1, "heads": 32, "t_seq": 1},
            {"seqs": 1, "heads": 32, "t_seq": 4},
            {"seqs": 2, "heads": 32, "t_seq": 4},
            {"seqs": 4, "heads": 32, "t_seq": 4},
            {"seqs": 8, "heads": 32, "t_seq": 4},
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
}


def format_shape_key(op: str, params: dict[str, int]) -> str:
    """Canonical deterministic key for ``(op, params)`` lookup in JSON tables."""
    if op == "int8_paged_mqa":
        return (
            f"H={params['H']},B={params['B']},next_n={params['next_n']},L={params['L']}"
        )
    if op == "wave64_radix_topk":
        return f"rows={params['rows']},cols={params['cols']},topk={params['topk']}"
    if op == "kda_decode_fused":
        return f"seqs={params['seqs']},heads={params['heads']},t_seq={params['t_seq']}"
    return ",".join(f"{k}={params[k]}" for k in sorted(params))


def build_tune_plan(
    model: str = "all",
    ops: tuple[str, ...] | list[str] | None = None,
) -> list[TuneSpec]:
    """Build a deduplicated list of ``TuneSpec`` entries for ``model`` and ``ops``."""
    selected_models = tuple(MODEL_PRESETS.keys()) if model == "all" else (model,)
    for m in selected_models:
        if m not in MODEL_PRESETS:
            known = ", ".join(sorted(MODEL_PRESETS))
            raise ValueError(f"Unknown model preset {m!r}. Choose from: {known}, all")

    op_filter = set(ops) if ops else set(ALL_TUNABLE_OPS)
    dtype_by_op = {
        "int8_paged_mqa": "int8",
        "wave64_radix_topk": "float32",
        "kda_decode_fused": "bfloat16",
    }

    seen: set[tuple[str, str]] = set()
    plan: list[TuneSpec] = []
    for m in selected_models:
        for op_name, shapes in MODEL_PRESETS[m].items():
            if op_name not in op_filter:
                continue
            for params in shapes:
                key = format_shape_key(op_name, params)
                if (op_name, key) in seen:
                    continue
                seen.add((op_name, key))
                plan.append(
                    TuneSpec(
                        op=op_name,
                        dtype=dtype_by_op[op_name],
                        shape_key=key,
                        params=dict(params),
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


def _tune_int8_paged_mqa(
    params: dict[str, int], *, graph_iters: int, repeats: int, min_speedup: float
) -> dict[str, Any]:
    from kernvane_kernels.ops import int8_paged_mqa

    H, B, next_n, L = params["H"], params["B"], params["next_n"], params["L"]
    block_size = 64
    blocks_per_seq = (L + block_size - 1) // block_size
    total_blocks = B * blocks_per_seq
    rows = B * next_n

    q = torch.randint(-64, 64, (B, next_n, H, 128), dtype=torch.int8, device="cuda")
    kv_cache = torch.randint(
        0, 128, (total_blocks, block_size, 1, 132), dtype=torch.uint8, device="cuda"
    )
    weights = torch.randn((rows, H), dtype=torch.float32, device="cuda")
    ctx_lens = torch.full((B,), L, dtype=torch.int32, device="cuda")
    block_tables = torch.arange(total_blocks, dtype=torch.int32, device="cuda").view(
        B, blocks_per_seq
    )
    indices = (
        torch.arange(rows, dtype=torch.int32, device="cuda") if next_n == 1 else None
    )

    lib = int8_paged_mqa.LIBRARY.load()
    if lib is None:
        return {"backend": "fallback", "reason": "library_unavailable"}

    out = torch.empty((rows, L), dtype=torch.float32, device="cuda")
    num_sms = get_arch_info().num_sms
    kv_stride_0 = int(kv_cache.stride(0)) * kv_cache.element_size()
    bt_stride_0 = int(block_tables.stride(0))
    w_stride_0 = int(weights.stride(0))
    idx_ptr = indices.data_ptr() if indices is not None else 0

    def _run_native() -> None:
        # Must query current_stream() inside the closure so CUDAGraph capture
        # records launches onto PyTorch's private capture stream.
        stream = torch.cuda.current_stream(q.device).cuda_stream
        rc = lib.launch_fast_int8_paged_mqa_logits_v4(
            q.data_ptr(),
            kv_cache.data_ptr(),
            weights.data_ptr(),
            ctx_lens.data_ptr(),
            block_tables.data_ptr(),
            idx_ptr,
            out.data_ptr(),
            B,
            next_n,
            H,
            total_blocks,
            bt_stride_0,
            w_stride_0,
            kv_stride_0,
            L,
            0,
            0,
            num_sms,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"int8_paged_mqa launch failed: rc={rc}")

    native_us = bench_cudagraph_us(
        _run_native, graph_iters=graph_iters, repeats=repeats
    )
    return {
        "backend": "native",
        "native_us": native_us,
        "min_speedup": min_speedup,
    }


def _tune_wave64_radix_topk(
    params: dict[str, int], *, graph_iters: int, repeats: int, min_speedup: float
) -> dict[str, Any]:
    from kernvane_kernels.ops import radix_topk

    rows, cols, topk = params["rows"], params["cols"], params["topk"]
    logits = torch.randn((rows, cols), dtype=torch.float32, device="cuda")
    seq_lens = torch.full((rows,), cols, dtype=torch.int32, device="cuda")
    out_idx = torch.empty((rows, topk), dtype=torch.int32, device="cuda")

    # Pre-allocate persistent workspace outside CUDAGraph capture.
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
        "native_us": native_us,
        "baseline_us": baseline_us,
        "speedup": speedup,
    }


def _tune_kda_decode_fused(
    params: dict[str, int], *, graph_iters: int, repeats: int, min_speedup: float
) -> dict[str, Any]:
    from kernvane_kernels.ops import kda_decode

    seqs, heads, t_seq = params["seqs"], params["heads"], params["t_seq"]
    hd = kda_decode.HEAD_DIM
    n_tok = seqs * t_seq
    d_qkv = 3 * heads * hd
    is_spec = t_seq > 1
    state_len = (kda_decode.CONV_WIDTH - 1) + (t_seq if is_spec else 0)

    qkv = torch.randn((n_tok, d_qkv), dtype=torch.bfloat16, device="cuda") * 0.2
    conv_state = (
        torch.randn((seqs, d_qkv, state_len), dtype=torch.bfloat16, device="cuda") * 0.2
    )
    conv_w = (
        torch.randn((d_qkv, kda_decode.CONV_WIDTH), dtype=torch.bfloat16, device="cuda")
        * 0.2
    )
    g1 = torch.randn((1, n_tok, heads, hd), dtype=torch.bfloat16, device="cuda") * 0.2
    g2 = torch.randn((n_tok, heads, hd), dtype=torch.bfloat16, device="cuda") * 0.2
    beta = torch.randn((1, n_tok, heads), dtype=torch.bfloat16, device="cuda") * 0.2
    a_log = torch.zeros((heads,), dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros((heads * hd,), dtype=torch.bfloat16, device="cuda")
    o_norm_w = torch.ones((hd,), dtype=torch.bfloat16, device="cuda")
    h_state = (
        torch.randn((seqs, heads, hd, hd), dtype=torch.float32, device="cuda") * 0.1
    )
    out = torch.empty((n_tok, heads, hd), dtype=torch.bfloat16, device="cuda")
    o_mid = torch.empty((n_tok, heads, hd), dtype=torch.float32, device="cuda")
    conv_idx = torch.arange(seqs, dtype=torch.int32, device="cuda")
    if is_spec:
        ssm_idx = (
            torch.arange(seqs, dtype=torch.int32, device="cuda")
            .unsqueeze(1)
            .expand(seqs, t_seq)
            .contiguous()
        )
        cu_sl = torch.arange(
            0, (seqs + 1) * t_seq, t_seq, dtype=torch.int32, device="cuda"
        )
        n_acc = torch.full((seqs,), t_seq, dtype=torch.int32, device="cuda")
    else:
        ssm_idx = torch.arange(seqs, dtype=torch.int32, device="cuda")
        cu_sl = None
        n_acc = None
    scale = hd**-0.5

    candidates: dict[str, float] = {}
    for mode in ("splitv", "mk3in1"):
        ok = kda_decode.try_kda_decode_fused(
            qkv,
            conv_state,
            conv_w,
            g1,
            g2,
            beta,
            o_norm_w,
            out,
            h_state,
            ssm_idx,
            conv_idx,
            a_log,
            dt_bias,
            num_seqs=seqs,
            t_seq=t_seq,
            num_heads=heads,
            scale=scale,
            cu_seqlens=cu_sl,
            num_accepted=n_acc,
            is_spec=is_spec,
            o_mid_scratch=o_mid,
            force_mode=mode,
        )
        if ok:
            torch.cuda.synchronize()
            candidates[mode] = bench_cudagraph_us(
                lambda m=mode: kda_decode.try_kda_decode_fused(
                    qkv,
                    conv_state,
                    conv_w,
                    g1,
                    g2,
                    beta,
                    o_norm_w,
                    out,
                    h_state,
                    ssm_idx,
                    conv_idx,
                    a_log,
                    dt_bias,
                    num_seqs=seqs,
                    t_seq=t_seq,
                    num_heads=heads,
                    scale=scale,
                    cu_seqlens=cu_sl,
                    num_accepted=n_acc,
                    is_spec=is_spec,
                    o_mid_scratch=o_mid,
                    force_mode=m,
                ),
                graph_iters=graph_iters,
                repeats=repeats,
            )

    if not candidates:
        return {"backend": "fallback", "reason": "library_unavailable"}

    best_mode = min(candidates, key=lambda k: candidates[k])
    rec: dict[str, Any] = {"backend": best_mode}
    for mode, us in candidates.items():
        rec[f"{mode}_us"] = us
    if "splitv" in candidates and "mk3in1" in candidates:
        rec["mk3in1_vs_splitv"] = round(
            candidates["splitv"] / max(candidates["mk3in1"], 1e-6), 3
        )
    return rec


def derive_op_policies(ops_results: dict[str, dict[str, Any]]) -> None:
    """Derive scalar threshold policies from per-shape Pure-CUDAGraph results."""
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

    kda_res = ops_results.get("kda_decode_fused", {}).get("bfloat16", {})
    if isinstance(kda_res, dict) and kda_res:
        mk_ctas: list[int] = []
        for shape_key, entry in kda_res.items():
            if entry.get("backend") != "mk3in1":
                continue
            kv = dict(tok.split("=", 1) for tok in shape_key.split(","))
            mk_ctas.append(int(kv["seqs"]) * int(kv["heads"]))
        if mk_ctas:
            ops_results["kda_decode_fused"]["policy"] = {
                "min_mk3in1_ctas": min(mk_ctas),
            }


def run_autotune(
    *,
    model: str = "all",
    ops: list[str] | None = None,
    graph_iters: int = 20,
    repeats: int = 5,
    min_speedup: float = 1.02,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run Pure-CUDAGraph sweep and return a versioned dispatch JSON dict."""
    plan = build_tune_plan(model=model, ops=ops)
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

    arch = get_arch_info()
    ops_results: dict[str, dict[str, Any]] = {}
    runners = {
        "int8_paged_mqa": _tune_int8_paged_mqa,
        "wave64_radix_topk": _tune_wave64_radix_topk,
        "kda_decode_fused": _tune_kda_decode_fused,
    }

    for spec in plan:
        res = runners[spec.op](
            spec.params,
            graph_iters=graph_iters,
            repeats=repeats,
            min_speedup=min_speedup,
        )
        ops_results.setdefault(spec.op, {}).setdefault(spec.dtype, {})[
            spec.shape_key
        ] = res

    derive_op_policies(ops_results)

    return {
        "schema_version": DISPATCH_SCHEMA_VERSION,
        "arch": arch.family,
        "device_name": arch.device_name,
        "num_sms": arch.num_sms,
        "wave_size": arch.wave_size,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_preset": model,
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
        f"### kernvane-kernels tune ({table.get('arch', '?')} / {table.get('device_name', '?')})",
        "",
        "| Op | Dtype | Shape | Winner | Metrics |",
        "| :--- | :--- | :--- | :---: | :--- |",
    ]
    ops = table.get("ops", {})
    for op_name, op_data in ops.items():
        for dtype, shapes in op_data.items():
            if dtype == "policy" or not isinstance(shapes, dict):
                continue
            for shape_key, entry in shapes.items():
                winner = entry.get("backend", "?")
                metrics = ", ".join(
                    f"{k}={v}" for k, v in entry.items() if k != "backend"
                )
                lines.append(
                    f"| `{op_name}` | `{dtype}` | `{shape_key}` | **`{winner}`** | {metrics} |"
                )
    return "\n".join(lines)
