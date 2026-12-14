#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Diff two KERNVANE ``layer_hash`` JSONL traces to locate the first divergence.

Example:
    python3 tools/diff_precision_trace.py \\
        /tmp/ref/layer_hash_rank0.jsonl \\
        /tmp/fast/layer_hash_rank0.jsonl \\
        --rel-l2-tol 1e-3 --max-abs-tol 1e-2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


def load_trace(path: Path) -> dict[tuple[int, int, str], dict[str, Any]]:
    records: dict[tuple[int, int, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            text = raw.strip()
            if not text:
                continue
            item = json.loads(text)
            if item.get("kind", "layer_hash") != "layer_hash":
                continue
            key = (int(item["step"]), int(item["layer"]), str(item["stage"]))
            records[key] = item
    return records


def compare_traces(
    baseline: dict[tuple[int, int, str], dict[str, Any]],
    suspect: dict[tuple[int, int, str], dict[str, Any]],
    *,
    rel_l2_tol: float = 1e-3,
    max_abs_tol: float = 1e-2,
) -> dict[str, Any]:
    common_keys = sorted(set(baseline) & set(suspect))
    rows: list[dict[str, Any]] = []
    first_divergence: dict[str, Any] | None = None

    for key in common_keys:
        b = baseline[key]
        s = suspect[key]
        b_l2 = float(b["l2_norm"])
        s_l2 = float(s["l2_norm"])
        l2_rel_diff = abs(s_l2 - b_l2) / max(abs(b_l2), 1e-12)
        mean_diff = abs(float(s["mean"]) - float(b["mean"]))
        b_std = float(b["std"])
        std_rel_diff = abs(float(s["std"]) - b_std) / max(abs(b_std), 1e-12)
        max_abs_diff = abs(float(s["max_abs"]) - float(b["max_abs"]))
        nan_inf_introduced = (
            int(s.get("nan_count", 0)) + int(s.get("inf_count", 0))
        ) > (int(b.get("nan_count", 0)) + int(b.get("inf_count", 0)))

        diverged = (
            nan_inf_introduced or l2_rel_diff > rel_l2_tol or max_abs_diff > max_abs_tol
        )
        row = {
            "step": key[0],
            "layer": key[1],
            "stage": key[2],
            "shape": s.get("shape"),
            "l2_rel_diff": l2_rel_diff,
            "mean_diff": mean_diff,
            "std_rel_diff": std_rel_diff,
            "max_abs_diff": max_abs_diff,
            "nan_inf_introduced": nan_inf_introduced,
            "diverged": diverged,
        }
        rows.append(row)
        if diverged and first_divergence is None:
            first_divergence = row

    return {
        "matched_points": len(common_keys),
        "baseline_only": len(set(baseline) - set(suspect)),
        "suspect_only": len(set(suspect) - set(baseline)),
        "diverged_count": sum(1 for r in rows if r["diverged"]),
        "first_divergence": first_divergence,
        "rows": rows,
    }


def format_report(summary: dict[str, Any], *, top_k: int = 15) -> str:
    lines = [
        (
            f"Matched points: {summary['matched_points']} "
            f"(baseline_only={summary['baseline_only']}, "
            f"suspect_only={summary['suspect_only']}, "
            f"diverged={summary['diverged_count']})"
        )
    ]
    first = summary["first_divergence"]
    if first is None:
        lines.append("RESULT: PASS (no layer divergence above tolerances)")
    else:
        lines.append(
            "FIRST DIVERGENCE: "
            f"step={first['step']} layer={first['layer']} stage={first['stage']} "
            f"l2_rel_diff={first['l2_rel_diff']:.6g} "
            f"max_abs_diff={first['max_abs_diff']:.6g} "
            f"nan_inf_introduced={first['nan_inf_introduced']}"
        )

    ranked = sorted(
        summary["rows"],
        key=lambda r: (
            1 if r["nan_inf_introduced"] else 0,
            r["l2_rel_diff"],
            r["max_abs_diff"],
        ),
        reverse=True,
    )[:top_k]
    if ranked:
        lines.append(
            f"{'step':>4} {'layer':>5} {'stage':<12} {'l2_rel':>12} "
            f"{'max_abs':>12} {'mean_diff':>12} {'nan/inf':>7} {'status':<8}"
        )
        for r in ranked:
            lines.append(
                f"{r['step']:>4} {r['layer']:>5} {r['stage']:<12} "
                f"{r['l2_rel_diff']:>12.4e} {r['max_abs_diff']:>12.4e} "
                f"{r['mean_diff']:>12.4e} "
                f"{'YES' if r['nan_inf_introduced'] else 'no':>7} "
                f"{'DIVERGE' if r['diverged'] else 'ok':<8}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Diff two Kernvane layer_hash JSONL precision traces."
    )
    parser.add_argument("baseline", type=Path, help="Baseline JSONL trace path")
    parser.add_argument("suspect", type=Path, help="Suspect JSONL trace path")
    parser.add_argument(
        "--rel-l2-tol",
        type=float,
        default=1e-3,
        help="Relative L2 norm divergence threshold (default: 1e-3)",
    )
    parser.add_argument(
        "--max-abs-tol",
        type=float,
        default=1e-2,
        help="Max-abs divergence threshold (default: 1e-2)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=15,
        help="Number of top divergent rows to print (default: 15)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full machine-readable JSON summary.",
    )
    parser.add_argument(
        "--fail-on-divergence",
        action="store_true",
        help="Exit with code 1 when any layer diverges above tolerance.",
    )
    args = parser.parse_args(argv)

    summary = compare_traces(
        load_trace(args.baseline),
        load_trace(args.suspect),
        rel_l2_tol=args.rel_l2_tol,
        max_abs_tol=args.max_abs_tol,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_report(summary, top_k=args.top_k))

    if args.fail_on_divergence and summary["diverged_count"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
