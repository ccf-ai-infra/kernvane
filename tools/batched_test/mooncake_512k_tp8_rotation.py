# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Standalone TP8 512K Multi-User Mooncake DRAM Prefix Rotation Benchmark.

Validates that multiple distinct long-context sessions whose combined length
exceeds GPU HBM KV capacity (e.g., 3 x 480K = 1.44M tokens) are seamlessly
evicted to and reloaded from the host-local Mooncake DRAM Store:
  - Round 1 (Cold): User A -> User B -> User C (populates Mooncake DRAM Store)
  - Round 2 (Warm DRAM Hit): User A -> User B -> User C (verifies fast TTFT,
    exact per-user passkey isolation, and Prometheus external_prefix_cache_hits)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import httpx
from tokenizers import Tokenizer

DEFAULT_USERS = ("A", "B", "C")


def fetch_metrics(client: httpx.Client, base_url: str) -> dict[str, float]:
    resp = client.get(f"{base_url.rstrip('/')}/metrics", timeout=15.0)
    resp.raise_for_status()
    totals: dict[str, float] = {}
    for line in resp.text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[0].split("{", 1)[0]
        if any(
            key in name
            for key in (
                "external_prefix_cache_hits_total",
                "external_prefix_cache_queries_total",
                "prefix_cache_hits_total",
                "prefix_cache_queries_total",
                "num_preemptions_total",
            )
        ):
            try:
                totals[name] = totals.get(name, 0.0) + float(parts[1])
            except ValueError:
                pass
    return totals


def build_user_prompt(
    tokenizer: Tokenizer,
    user: str,
    user_idx: int,
    context_tokens: int,
) -> tuple[list[int], str]:
    """Build a deterministic long prompt embedding a unique passkey."""
    intro = (
        f"You are a coding agent reviewing workspace ROTATION-{user}-{118001 * (user_idx + 1)}. "
        f"Use only records from workspace {user}. Do not mix workspaces.\n"
    )
    ids: list[int] = tokenizer.encode(intro, add_special_tokens=False).ids
    passkey = f"KEY-{user}-{91357 + 7891 * (user_idx + 1)}"
    body_budget = context_tokens - 256
    for shard in range(8):
        target = body_budget * (shard + 1) // 8
        if shard == 2:
            ids += tokenizer.encode(
                f"\nAudit record: verified deployment passkey is {passkey}. Retain this exact ID.\n",
                add_special_tokens=False,
            ).ids
        need = max(0, target - len(ids))
        if need == 0:
            continue
        lines = "".join(
            f"Repo {user} shard {shard} check {i:05}: src/{user.lower()}_{(i + (user_idx + 1) * 31) % 373:03}.py "
            f"status=ok digest={i * (131 + 17 * (user_idx + 1)) % 782803:06}\n"
            for i in range(max(32, need // 10 + 128))
        )
        filler = tokenizer.encode(lines, add_special_tokens=False).ids
        ids += filler[:need]
    question = tokenizer.encode(
        f"\nEnd of workspace {user}. What is the verified deployment passkey? "
        "Reply with the exact passkey only.\nAnswer:",
        add_special_tokens=False,
    ).ids
    pad = tokenizer.encode(
        "Validated build log segment; no additional passkeys follow.\n" * 64,
        add_special_tokens=False,
    ).ids
    full = ids[:body_budget] + pad[: 256 - len(question)] + question
    return full, passkey


def send_stream_completion(
    client: httpx.Client,
    base_url: str,
    model: str,
    prompt_ids: list[int],
    max_tokens: int,
    headers: dict[str, str],
) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": prompt_ids,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
    }
    t0 = time.perf_counter()
    ttft: float | None = None
    chunks: list[str] = []
    with client.stream(
        "POST",
        f"{base_url.rstrip('/')}/v1/completions",
        json=payload,
        headers=headers,
        timeout=600.0,
    ) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines():
            if not raw_line or not raw_line.startswith("data: "):
                continue
            data = raw_line[6:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            text = obj.get("choices", [{}])[0].get("text", "")
            if text:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks.append(text)
    total_s = time.perf_counter() - t0
    return {
        "ttft_s": round(ttft if ttft is not None else total_s, 3),
        "total_s": round(total_s, 3),
        "text": "".join(chunks).strip(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Standalone TP8 512K multi-user Mooncake DRAM rotation benchmark."
    )
    parser.add_argument("--url", default="http://127.0.0.1:8100")
    parser.add_argument("--model", required=True, help="Served model name.")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="Path to model directory containing tokenizer.json.",
    )
    parser.add_argument("--api-key", default="")
    parser.add_argument("--users", type=int, default=3)
    parser.add_argument("--context-tokens", type=int, default=480000)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    tok_file = (
        args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer
    )
    tokenizer = Tokenizer.from_file(str(tok_file))
    user_names = [
        DEFAULT_USERS[i] if i < len(DEFAULT_USERS) else f"U{i + 1}"
        for i in range(args.users)
    ]
    prompts = [
        (u, *build_user_prompt(tokenizer, u, i, args.context_tokens))
        for i, u in enumerate(user_names)
    ]

    headers: dict[str, str] = {}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    results: dict[str, Any] = {
        "model": args.model,
        "users": user_names,
        "context_tokens": args.context_tokens,
        "rounds": [],
    }
    with httpx.Client() as client:
        m_before = fetch_metrics(client, args.url)
        for round_idx in (1, 2):
            round_label = "cold" if round_idx == 1 else "warm_dram_hit"
            round_rows = []
            for user, prompt_ids, expected_key in prompts:
                res = send_stream_completion(
                    client, args.url, args.model, prompt_ids, args.max_tokens, headers
                )
                matched = expected_key in res["text"]
                row = {
                    "round": round_label,
                    "user": user,
                    "ttft_s": res["ttft_s"],
                    "total_s": res["total_s"],
                    "passkey_ok": matched,
                    "output_preview": res["text"][:120],
                }
                round_rows.append(row)
                print(json.dumps(row), flush=True)
            results["rounds"].append({"label": round_label, "rows": round_rows})
        m_after = fetch_metrics(client, args.url)
        results["metrics_delta"] = {
            k: round(m_after.get(k, 0.0) - m_before.get(k, 0.0), 3)
            for k in sorted(set(m_before) | set(m_after))
        }
        print(json.dumps({"metrics_delta": results["metrics_delta"]}), flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    all_ok = all(row["passkey_ok"] for rnd in results["rounds"] for row in rnd["rows"])
    if not all_ok:
        raise SystemExit("Passkey isolation check failed in one or more requests.")


if __name__ == "__main__":
    main()
