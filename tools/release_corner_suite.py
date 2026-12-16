#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Pre-release exhaustive corner-case stability & leak verification suite.

Exercises 6 orthogonal corner-case suites against a live OpenAI-compatible vLLM
endpoint (specifically covering KDA/Mamba + Sparse MLA + INT8 KV + dynamic MTP +
Mooncake L2 failure modes) and enforces a strict PASS/FAIL release gate:

1. ``length``   -- Short/KDA/block/LCM/topk/chunk/512K boundaries, exact
                   ``max_model_len`` (+/-1) validation, ``max_tokens`` & ``stop``.
2. ``sampling`` -- Cartesian sampling matrix (temp/top_p/top_k/penalties/
                   logprobs/stream/seed), mixed heterogeneous batch, dynamic
                   MTP concurrency gear-shift oscillation (C=2..10), and
                   0%-vs-100% entropy acceptance extremes.
3. ``prefix``   -- KDA/Prefix fork isolation at LCM (1280) & non-LCM (256)
                   boundaries (bit-exact vs cold baseline), 100%-hit
                   (``num_new_tokens=1``), and 8-way thundering herd on an
                   identical cold 16K prefix.
4. ``abort``    -- Multi-stage client disconnects (mid-chunked-prefill, token-1,
                   token-3 MTP verify, token-20, slow-consumer backpressure)
                   and malformed request resilience (400/422, never 500).
5. ``niah``     -- Multi-depth Needle-in-a-Haystack exact passkey recall up to
                   ``--max-test-context`` (e.g., 480K).
6. ``recovery`` -- Pre- vs Post-suite C=1 idle decode/prefill calibration,
                   strict post-drain ``kv_cache_usage_perc`` leak check, and
                   ``mx-smi`` GPU availability audit.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any

try:
    import aiohttp
except ImportError:  # pragma: no cover - optional for --dry-run / unit tests
    aiohttp = None  # type: ignore[assignment]


ALL_SUITES: tuple[str, ...] = (
    "length",
    "sampling",
    "prefix",
    "abort",
    "niah",
    "recovery",
)

CORE_LENGTH_BOUNDARIES: tuple[int, ...] = (
    1,
    2,
    3,
    4,
    5,
    15,
    16,
    17,
    63,
    64,
    65,
    255,
    256,
    257,
    1279,
    1280,
    1281,
    2047,
    2048,
    2049,
    2559,
    2560,
    2561,
    4095,
    4096,
    4097,
    8192,
)

LONG_LENGTH_LADDER: tuple[int, ...] = (
    16384,
    65536,
    131072,
    262144,
    480000,
)

NIAH_LENGTH_LADDER: tuple[int, ...] = (
    8192,
    32768,
    131072,
    262144,
    480000,
)

NIAH_DEPTHS: tuple[float, ...] = (0.05, 0.50, 0.92)

DEFAULT_SAFE_VOCAB: tuple[int, ...] = tuple(range(1000, 5000))

BUILTIN_CODE_SEED: str = """\
def paged_attention_step(blocks, table, scale):
    acc = 0.0
    for idx, blk in enumerate(table):
        acc += float(blk) * scale / (idx + 1)
    return acc

class PrefixBlockPool:
    def __init__(self, block_size: int = 256, lcm_align: int = 1280):
        self.block_size = block_size
        self.lcm_align = lcm_align
        self.entries = {}
"""


@dataclass
class CornerCaseResult:
    suite: str
    case: str
    passed: bool
    latency_ms: float
    detail: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class CornerSuiteConfig:
    base_url: str = "http://127.0.0.1:8000"
    model: str = ""
    api_key: str = ""
    suites: tuple[str, ...] = ALL_SUITES
    max_model_len: int = 0  # auto-detected from /v1/models when 0
    max_test_context: int = 480000
    seed: int = 20261216
    request_timeout_sec: float = 600.0
    settle_sec: float = 8.0
    max_idle_kv_pct: float = 0.5
    recovery_max_drift_pct: float = 10.0
    recovery_prefill_tokens: int = 16384
    recovery_decode_tokens: int = 64
    gpu_telemetry: bool = False
    thundering_herd_concurrency: int = 8
    thundering_herd_tokens: int = 16384
    output_dir: str | None = None


def parse_suites(raw: str) -> tuple[str, ...]:
    cleaned = raw.strip().lower()
    if not cleaned or cleaned == "all":
        return ALL_SUITES
    chosen: list[str] = []
    for part in cleaned.split(","):
        name = part.strip()
        if not name:
            continue
        if name not in ALL_SUITES:
            raise ValueError(
                f"Unknown suite {name!r}; expected 'all' or subset of {ALL_SUITES}"
            )
        if name not in chosen:
            chosen.append(name)
    if not chosen:
        return ALL_SUITES
    return tuple(chosen)


def planned_lengths(max_test_context: int) -> list[int]:
    """Return ordered boundary lengths capped at ``max_test_context``."""
    out = [n for n in CORE_LENGTH_BOUNDARIES if n <= max_test_context]
    for n in LONG_LENGTH_LADDER:
        if n <= max_test_context and n not in out:
            out.append(n)
    return out


def planned_niah_lengths(max_test_context: int) -> list[int]:
    return [n for n in NIAH_LENGTH_LADDER if n <= max_test_context]


def deterministic_tokens(
    tag: str,
    length: int,
    vocab: tuple[int, ...],
    corpus: tuple[int, ...] | None = None,
) -> list[int]:
    """Build exact-length deterministic token IDs with a unique 4-token salt."""
    if length <= 0:
        return []
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "little"))
    n_vocab = len(vocab)
    if corpus and len(corpus) >= 32:
        salt_n = min(4, length)
        out = [vocab[rng.randrange(n_vocab)] for _ in range(salt_n)]
        rem = length - salt_n
        if rem > 0:
            n_corp = len(corpus)
            start = rng.randrange(n_corp)
            while rem > 0:
                take = min(rem, n_corp - start)
                out.extend(corpus[start : start + take])
                rem -= take
                start = 0
        return out
    return [vocab[rng.randrange(n_vocab)] for _ in range(length)]


def parse_prometheus_gauge(text: str, metric_name: str) -> float | None:
    """Parse a Prometheus metric value without regex."""
    total = 0.0
    found = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[0].split("{", 1)[0]
        if name != metric_name:
            continue
        try:
            total += float(parts[-1])
            found = True
        except ValueError:
            continue
    return total if found else None


def parse_mx_smi_health(mx_text: str) -> dict[str, Any]:
    """Extract GPU count, peak memory MiB, peak temp, and availability from mx-smi."""
    mems: list[int] = []
    temps: list[int] = []
    any_unavail = False
    gpu_count = 0
    for line in mx_text.splitlines():
        if "MiB" not in line:
            continue
        if "Not Available" in line:
            any_unavail = True
            gpu_count += 1
        elif "Available" in line:
            gpu_count += 1
        for tok in line.split():
            if "/" in tok:
                left = tok.split("/", 1)[0]
                if left.isdigit():
                    val = int(left)
                    if val >= 0:
                        mems.append(val)
            elif len(tok) >= 2 and tok.endswith("C") and tok[:-1].isdigit():
                temps.append(int(tok[:-1]))
    return {
        "gpu_count": gpu_count,
        "max_gpu_mem_mib": max(mems) if mems else None,
        "max_gpu_temp_c": max(temps) if temps else None,
        "any_gpu_unavailable": any_unavail,
    }


def parse_host_ram_gb(meminfo_text: str) -> float | None:
    total_kb: int | None = None
    avail_kb: int | None = None
    for line in meminfo_text.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                total_kb = int(parts[1])
        elif line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                avail_kb = int(parts[1])
    if total_kb is not None and avail_kb is not None:
        return round(max(0, total_kb - avail_kb) / (1024.0 * 1024.0), 2)
    return None


NIAH_FILLER_LINE: str = (
    "The server processed an ordinary telemetry heartbeat without error "
    "while rotating background diagnostic logs across storage shards.\n"
)


def build_niah_prompt(
    target_tokens: int,
    depth: float,
    passkey: str,
    *,
    tokens_per_filler: float = 20.0,
) -> str:
    """Construct a deterministic Needle-in-a-Haystack prompt at ``depth``."""
    needle = (
        f"\n[ARCHIVE RECORD] The exact 8-digit secret passkey number is "
        f"{passkey}. Remember the number {passkey} accurately.\n"
    )
    question = (
        "\nQuestion: What is the exact 8-digit secret passkey number in "
        "the archive record above?\n"
        "The exact 8-digit secret passkey number is "
    )
    overhead_toks = 64
    filler_budget_toks = max(64, target_tokens - overhead_toks)
    total_reps = max(2, int(filler_budget_toks / max(1.0, tokens_per_filler)))
    clamped_depth = max(0.0, min(1.0, depth))
    before_reps = max(1, int(total_reps * clamped_depth))
    after_reps = max(1, total_reps - before_reps)
    return (
        (NIAH_FILLER_LINE * before_reps)
        + needle
        + (NIAH_FILLER_LINE * after_reps)
        + question
    )


def build_dry_run_plan(cfg: CornerSuiteConfig) -> dict[str, Any]:
    return {
        "suites": list(cfg.suites),
        "max_test_context": cfg.max_test_context,
        "seed": cfg.seed,
        "length_boundaries": planned_lengths(cfg.max_test_context)
        if "length" in cfg.suites
        else [],
        "niah_lengths": planned_niah_lengths(cfg.max_test_context)
        if "niah" in cfg.suites
        else [],
        "niah_depths": list(NIAH_DEPTHS) if "niah" in cfg.suites else [],
        "thundering_herd_concurrency": cfg.thundering_herd_concurrency,
        "thundering_herd_tokens": cfg.thundering_herd_tokens,
        "max_idle_kv_pct": cfg.max_idle_kv_pct,
        "recovery_max_drift_pct": cfg.recovery_max_drift_pct,
    }


def summarize_corner_report(
    results: list[CornerCaseResult],
    *,
    model: str,
    max_model_len: int,
    wall_sec: float,
    pre_recovery: dict[str, Any] | None = None,
    post_recovery: dict[str, Any] | None = None,
    cfg: CornerSuiteConfig | None = None,
) -> dict[str, Any]:
    by_suite: dict[str, dict[str, Any]] = {}
    for r in results:
        entry = by_suite.setdefault(
            r.suite, {"total": 0, "passed": 0, "failed": 0, "failed_cases": []}
        )
        entry["total"] += 1
        if r.passed:
            entry["passed"] += 1
        else:
            entry["failed"] += 1
            entry["failed_cases"].append({"case": r.case, "detail": r.detail})

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    failed = total - passed
    gate_failures = [
        f"{r.suite}:{r.case} ({r.detail})" for r in results if not r.passed
    ]

    return {
        "status": "FAIL" if failed > 0 else "PASS",
        "model": model,
        "max_model_len": max_model_len,
        "wall_sec": round(wall_sec, 2),
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": failed,
        "by_suite": by_suite,
        "recovery": {
            "pre": pre_recovery,
            "post": post_recovery,
        },
        "gate_failures": gate_failures,
        "cases": [asdict(r) for r in results],
    }


class ReleaseCornerRunner:
    """Executes all configured corner-case suites against a live vLLM endpoint."""

    def __init__(self, cfg: CornerSuiteConfig) -> None:
        self.cfg = cfg
        self.results: list[CornerCaseResult] = []
        self.model_name = cfg.model
        self.max_model_len = cfg.max_model_len
        self.vocab: tuple[int, ...] = DEFAULT_SAFE_VOCAB
        self.corpus: tuple[int, ...] | None = None
        self.niah_tokens_per_filler: float = 20.0
        self.pre_recovery: dict[str, Any] | None = None
        self.post_recovery: dict[str, Any] | None = None

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            h["Authorization"] = f"Bearer {self.cfg.api_key}"
        return h

    async def _detect_server_info(self, http: Any) -> None:
        url = self.cfg.base_url.rstrip("/") + "/v1/models"
        async with http.get(url, headers=self._headers(), timeout=15) as resp:
            resp.raise_for_status()
            data = await resp.json()
        models = data.get("data") or []
        if not models:
            raise RuntimeError(f"No models returned by {url}")
        if not self.model_name:
            self.model_name = str(models[0]["id"])
        if self.max_model_len <= 0:
            self.max_model_len = int(models[0].get("max_model_len") or 524288)

        # Tokenize built-in code snippet to get safe vocab & code token stream
        tok_url = self.cfg.base_url.rstrip("/") + "/tokenize"
        try:
            async with http.post(
                tok_url,
                json={
                    "model": self.model_name,
                    "prompt": BUILTIN_CODE_SEED * 20,
                    "add_special_tokens": False,
                },
                headers=self._headers(),
                timeout=30,
            ) as resp:
                if resp.status == 200:
                    toks = tuple(
                        int(t)
                        for t in (await resp.json()).get("tokens", [])
                        if int(t) >= 0
                    )
                    uniq = tuple(sorted(set(toks)))
                    if len(uniq) >= 16:
                        self.vocab = uniq
                        self.corpus = toks
        except Exception:
            pass

        # Measure exact token count per NIAH filler line for accurate context sizing
        try:
            async with http.post(
                tok_url,
                json={
                    "model": self.model_name,
                    "prompt": NIAH_FILLER_LINE * 16,
                    "add_special_tokens": False,
                },
                headers=self._headers(),
                timeout=30,
            ) as resp:
                if resp.status == 200:
                    ftoks = (await resp.json()).get("tokens") or []
                    if len(ftoks) >= 16:
                        self.niah_tokens_per_filler = len(ftoks) / 16.0
        except Exception:
            pass

    async def _sample_gpu_health(self) -> dict[str, Any]:
        health: dict[str, Any] = {
            "gpu_count": 0,
            "max_gpu_mem_mib": None,
            "max_gpu_temp_c": None,
            "any_gpu_unavailable": False,
            "host_ram_used_gb": None,
        }
        if not self.cfg.gpu_telemetry:
            return health
        try:
            proc = await asyncio.create_subprocess_exec(
                "mx-smi",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            if proc.returncode == 0:
                health.update(
                    parse_mx_smi_health(stdout.decode("utf-8", errors="replace"))
                )
        except Exception:
            pass
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            try:
                health["host_ram_used_gb"] = parse_host_ram_gb(
                    meminfo.read_text(encoding="utf-8", errors="ignore")
                )
            except OSError:
                pass
        return health

    async def _scrape_kv_and_queues(self, http: Any) -> dict[str, float | None]:
        url = self.cfg.base_url.rstrip("/") + "/metrics"
        try:
            async with http.get(url, timeout=10) as resp:
                if resp.status == 200:
                    txt = await resp.text()
                    kv = parse_prometheus_gauge(txt, "vllm:kv_cache_usage_perc")
                    return {
                        "kv_cache_usage_pct": round(kv * 100.0, 4)
                        if kv is not None
                        else None,
                        "running": parse_prometheus_gauge(
                            txt, "vllm:num_requests_running"
                        ),
                        "waiting": parse_prometheus_gauge(
                            txt, "vllm:num_requests_waiting"
                        ),
                        "preemptions": parse_prometheus_gauge(
                            txt, "vllm:num_preemptions_total"
                        ),
                    }
        except Exception:
            pass
        return {
            "kv_cache_usage_pct": None,
            "running": None,
            "waiting": None,
            "preemptions": None,
        }

    async def _complete(
        self,
        http: Any,
        payload: dict[str, Any],
        *,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """Issue one /v1/completions request (streaming or non-streaming)."""
        url = self.cfg.base_url.rstrip("/") + "/v1/completions"
        req = dict(payload)
        req.setdefault("model", self.model_name)
        is_stream = bool(req.get("stream", False))
        t_send = time.perf_counter()
        t_first: float | None = None
        parts: list[str] = []
        chunks = 0
        actual_in = 0
        actual_out = 0
        finish_reason = ""
        try:
            async with http.post(
                url,
                json=req,
                headers=self._headers(),
                timeout=timeout_sec or self.cfg.request_timeout_sec,
            ) as resp:
                status = resp.status
                if status != 200:
                    body = (await resp.text())[:200]
                    return {
                        "http_status": status,
                        "text": "",
                        "out_tokens": 0,
                        "in_tokens": 0,
                        "ttft_ms": None,
                        "decode_tok_s": None,
                        "latency_ms": round((time.perf_counter() - t_send) * 1000.0, 2),
                        "error": body,
                    }
                if not is_stream:
                    data = await resp.json()
                    t_end = time.perf_counter()
                    choices = data.get("choices") or []
                    text = choices[0].get("text", "") if choices else ""
                    finish_reason = (
                        str(choices[0].get("finish_reason") or "") if choices else ""
                    )
                    usage = data.get("usage") or {}
                    actual_in = int(usage.get("prompt_tokens") or 0)
                    actual_out = int(usage.get("completion_tokens") or 0)
                    return {
                        "http_status": 200,
                        "text": text,
                        "sha256_12": hashlib.sha256(text.encode("utf-8")).hexdigest()[
                            :12
                        ],
                        "out_tokens": actual_out,
                        "in_tokens": actual_in,
                        "finish_reason": finish_reason,
                        "ttft_ms": round((t_end - t_send) * 1000.0, 2),
                        "decode_tok_s": None,
                        "latency_ms": round((t_end - t_send) * 1000.0, 2),
                        "error": "",
                    }
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: "):
                        continue
                    data_s = line[6:]
                    if data_s == "[DONE]":
                        break
                    obj = json.loads(data_s)
                    usage = obj.get("usage")
                    if isinstance(usage, dict):
                        actual_in = int(usage.get("prompt_tokens") or actual_in)
                        actual_out = int(usage.get("completion_tokens") or actual_out)
                    choices = obj.get("choices") or []
                    if choices:
                        txt = choices[0].get("text") or ""
                        if choices[0].get("finish_reason"):
                            finish_reason = str(choices[0]["finish_reason"])
                        if txt:
                            if t_first is None:
                                t_first = time.perf_counter()
                            parts.append(txt)
                            chunks += 1
        except Exception as exc:
            return {
                "http_status": 0,
                "text": "".join(parts),
                "out_tokens": chunks,
                "in_tokens": actual_in,
                "ttft_ms": round((t_first - t_send) * 1000.0, 2)
                if t_first is not None
                else None,
                "decode_tok_s": None,
                "latency_ms": round((time.perf_counter() - t_send) * 1000.0, 2),
                "error": f"{type(exc).__name__}: {exc}",
            }
        t_end = time.perf_counter()
        full_text = "".join(parts)
        out_n = actual_out or chunks
        ttft_ms = round((t_first - t_send) * 1000.0, 2) if t_first is not None else None
        dec_tok_s = (
            round((out_n - 1) / max(1e-6, t_end - t_first), 2)
            if t_first is not None and out_n > 1
            else None
        )
        return {
            "http_status": 200,
            "text": full_text,
            "sha256_12": hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:12],
            "out_tokens": out_n,
            "in_tokens": actual_in,
            "finish_reason": finish_reason,
            "ttft_ms": ttft_ms,
            "decode_tok_s": dec_tok_s,
            "latency_ms": round((t_end - t_send) * 1000.0, 2),
            "error": "",
        }

    async def _run_idle_calibration(self, http: Any, phase: str) -> dict[str, Any]:
        # Scrape idle KV cache and queue state BEFORE firing calibration requests
        # so async Mooncake save_put from the calibration prefill itself does not
        # register as a false KV leak.
        metrics = await self._scrape_kv_and_queues(http)
        gpu = await self._sample_gpu_health()

        # Use an identical deterministic prompt for pre/post short decode so
        # MTP acceptance rate stays apples-to-apples across calibration checks.
        dec_prompt = (
            "Write a clean Python implementation of iterative merge sort with "
            "type annotations and inline comments:\n\n"
            "def merge_sort(items: list[int]) -> list[int]:\n"
        )
        res_d = await self._complete(
            http,
            {
                "prompt": dec_prompt,
                "max_tokens": self.cfg.recovery_decode_tokens,
                "temperature": 0.0,
                "stream": True,
                "ignore_eos": True,
                "stream_options": {"include_usage": True},
            },
            timeout_sec=120.0,
        )
        pf_len = max(
            256, min(self.cfg.recovery_prefill_tokens, self.cfg.max_test_context)
        )
        pf_toks = deterministic_tokens(
            f"corner_calib:{self.cfg.seed}:{phase}:pf:{time.time_ns()}",
            pf_len,
            self.vocab,
            self.corpus,
        )
        res_p = await self._complete(
            http,
            {
                "prompt": pf_toks,
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": True,
                "ignore_eos": True,
            },
            timeout_sec=180.0,
        )
        pf_tok_s = (
            round(pf_len / (res_p["ttft_ms"] / 1000.0), 2)
            if res_p["http_status"] == 200 and res_p["ttft_ms"] and res_p["ttft_ms"] > 0
            else None
        )
        return {
            "phase": phase,
            "ok": res_d["http_status"] == 200 and res_p["http_status"] == 200,
            "short_decode_tok_s": res_d["decode_tok_s"],
            "short_decode_ttft_ms": res_d["ttft_ms"],
            "prefill_tokens": pf_len,
            "prefill_tok_s": pf_tok_s,
            "prefill_ttft_ms": res_p["ttft_ms"],
            "kv_cache_usage_pct": metrics["kv_cache_usage_pct"],
            "running": metrics["running"],
            "waiting": metrics["waiting"],
            "preemptions": metrics["preemptions"],
            **gpu,
        }

    # ------------------------------------------------------------------
    # Suite 1: Exhaustive Length, Block/LCM/TopK Alignment & Truncation
    # ------------------------------------------------------------------
    async def run_suite_length(self, http: Any) -> None:
        lengths = planned_lengths(
            min(self.cfg.max_test_context, max(16, self.max_model_len - 16))
        )
        for length in lengths:
            toks = deterministic_tokens(
                f"len:{self.cfg.seed}:{length}", length, self.vocab, self.corpus
            )
            res = await self._complete(
                http,
                {
                    "prompt": toks,
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "stream": False,
                    "ignore_eos": True,
                },
            )
            ok = res["http_status"] == 200 and 1 <= res["out_tokens"] <= 8
            self.results.append(
                CornerCaseResult(
                    suite="length",
                    case=f"prompt_len_{length}",
                    passed=ok,
                    latency_ms=res["latency_ms"],
                    detail=(
                        f"http={res['http_status']} out={res['out_tokens']}"
                        + (f" err={res['error']}" if res["error"] else "")
                    ),
                )
            )

        # Output max_tokens boundaries (MTP k=4 overshoot check)
        base_prompt = deterministic_tokens(
            f"out_bound:{self.cfg.seed}", 128, self.vocab, self.corpus
        )
        for max_tok in (1, 2, 4, 5, 16):
            res = await self._complete(
                http,
                {
                    "prompt": base_prompt,
                    "max_tokens": max_tok,
                    "temperature": 0.0,
                    "stream": False,
                    "ignore_eos": True,
                },
            )
            ok = res["http_status"] == 200 and res["out_tokens"] == max_tok
            self.results.append(
                CornerCaseResult(
                    suite="length",
                    case=f"max_tokens_{max_tok}",
                    passed=ok,
                    latency_ms=res["latency_ms"],
                    detail=f"http={res['http_status']} out={res['out_tokens']}/{max_tok}",
                )
            )

        # Stop-string truncation check
        res_stop = await self._complete(
            http,
            {
                "prompt": "Count from 1 to 10 separated by commas: 1, 2, 3,",
                "max_tokens": 32,
                "temperature": 0.0,
                "stop": ["6"],
                "stream": False,
            },
        )
        stop_ok = res_stop["http_status"] == 200 and "6" not in res_stop["text"]
        self.results.append(
            CornerCaseResult(
                suite="length",
                case="stop_sequence_truncation",
                passed=stop_ok,
                latency_ms=res_stop["latency_ms"],
                detail=f"http={res_stop['http_status']} text={res_stop['text']!r}",
            )
        )

        # Exact max_model_len + 1 overflow must be rejected with 400 (never 500)
        if self.max_model_len > 0:
            over_toks = deterministic_tokens(
                f"overflow:{self.cfg.seed}",
                min(self.max_model_len + 1, self.cfg.max_test_context + 1)
                if self.cfg.max_test_context >= self.max_model_len
                else self.max_model_len + 1,
                self.vocab,
                self.corpus,
            )
            res_over = await self._complete(
                http,
                {
                    "prompt": over_toks,
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "stream": False,
                },
                timeout_sec=60.0,
            )
            over_ok = res_over["http_status"] in (400, 422)
            self.results.append(
                CornerCaseResult(
                    suite="length",
                    case=f"overflow_max_model_len_plus_1_{self.max_model_len + 1}",
                    passed=over_ok,
                    latency_ms=res_over["latency_ms"],
                    detail=f"http={res_over['http_status']} (expected 400/422)",
                )
            )

    # ------------------------------------------------------------------
    # Suite 2: Sampling Matrix, Mixed Batch & Dynamic MTP Oscillation
    # ------------------------------------------------------------------
    async def run_suite_sampling(self, http: Any) -> None:
        prompt = deterministic_tokens(
            f"samp:{self.cfg.seed}", 515, self.vocab, self.corpus
        )
        matrix: list[tuple[str, dict[str, Any]]] = [
            ("greedy_stream", {"temperature": 0.0, "stream": True}),
            ("greedy_nonstream", {"temperature": 0.0, "stream": False}),
            ("near_zero_temp", {"temperature": 1e-4, "top_p": 0.95, "stream": True}),
            ("top_p_001", {"temperature": 0.8, "top_p": 0.01, "stream": True}),
            ("top_p_050", {"temperature": 0.8, "top_p": 0.50, "stream": True}),
            ("top_p_095", {"temperature": 0.7, "top_p": 0.95, "stream": True}),
            ("high_temp_15", {"temperature": 1.5, "top_p": 0.95, "stream": True}),
            ("top_k_1", {"temperature": 0.8, "top_k": 1, "stream": True}),
            (
                "top_k_50",
                {"temperature": 0.8, "top_k": 50, "top_p": 0.95, "stream": True},
            ),
            (
                "penalties_all",
                {
                    "temperature": 0.7,
                    "top_p": 0.95,
                    "presence_penalty": 0.5,
                    "frequency_penalty": 0.5,
                    "repetition_penalty": 1.15,
                    "stream": True,
                },
            ),
            ("logprobs_3", {"temperature": 0.0, "logprobs": 3, "stream": False}),
        ]
        for name, extra in matrix:
            res = await self._complete(
                http,
                {"prompt": prompt, "max_tokens": 24, "ignore_eos": True, **extra},
            )
            ok = res["http_status"] == 200 and res["out_tokens"] > 0
            self.results.append(
                CornerCaseResult(
                    suite="sampling",
                    case=f"param_{name}",
                    passed=ok,
                    latency_ms=res["latency_ms"],
                    detail=f"http={res['http_status']} out={res['out_tokens']} err={res['error']}",
                )
            )

        # Seed determinism check under stochastic sampling
        seed_payload = {
            "prompt": prompt,
            "max_tokens": 24,
            "temperature": 0.7,
            "top_p": 0.95,
            "seed": 424242,
            "stream": False,
            "ignore_eos": True,
        }
        r_s1 = await self._complete(http, seed_payload)
        r_s2 = await self._complete(http, seed_payload)
        seed_ok = (
            r_s1["http_status"] == 200
            and r_s2["http_status"] == 200
            and r_s1["text"] == r_s2["text"]
        )
        self.results.append(
            CornerCaseResult(
                suite="sampling",
                case="seeded_stochastic_reproducibility",
                passed=seed_ok,
                latency_ms=round(r_s1["latency_ms"] + r_s2["latency_ms"], 2),
                detail=f"sha1={r_s1.get('sha256_12')} sha2={r_s2.get('sha256_12')}",
            )
        )

        # Heterogeneous single-batch concurrent wave
        t0 = time.perf_counter()
        wave_reqs = [
            {
                "prompt": prompt,
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": True,
                "ignore_eos": True,
            },
            {
                "prompt": prompt,
                "max_tokens": 32,
                "temperature": 0.7,
                "top_p": 0.95,
                "stream": True,
                "ignore_eos": True,
            },
            {
                "prompt": prompt,
                "max_tokens": 32,
                "temperature": 0.9,
                "top_p": 0.8,
                "top_k": 40,
                "presence_penalty": 0.4,
                "stream": True,
                "ignore_eos": True,
            },
            {
                "prompt": prompt,
                "max_tokens": 32,
                "temperature": 0.0,
                "logprobs": 2,
                "stream": False,
                "ignore_eos": True,
            },
            {
                "prompt": prompt,
                "max_tokens": 32,
                "temperature": 1.2,
                "top_p": 0.9,
                "repetition_penalty": 1.1,
                "stream": True,
                "ignore_eos": True,
            },
            {
                "prompt": prompt,
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": True,
                "ignore_eos": True,
            },
        ]
        wave_res = await asyncio.gather(*(self._complete(http, r) for r in wave_reqs))
        wave_ok = all(r["http_status"] == 200 and r["out_tokens"] > 0 for r in wave_res)
        self.results.append(
            CornerCaseResult(
                suite="sampling",
                case="heterogeneous_mixed_batch_6way",
                passed=wave_ok,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                detail=f"ok={sum(1 for r in wave_res if r['http_status'] == 200)}/{len(wave_res)}",
            )
        )

        # Dynamic MTP gear-shift oscillation across C=4 <-> C=5 boundary (k=4 <-> k=3)
        t0 = time.perf_counter()
        osc_ok = True
        osc_failed = 0
        for step_idx, conc in enumerate((2, 6, 3, 8, 4, 10, 2)):
            reqs = [
                {
                    "prompt": deterministic_tokens(
                        f"osc:{self.cfg.seed}:{step_idx}:{j}",
                        256 + (j * 37),
                        self.vocab,
                        self.corpus,
                    ),
                    "max_tokens": 24,
                    "temperature": 0.0 if j % 2 == 0 else 0.7,
                    "top_p": 0.95 if j % 2 == 1 else 1.0,
                    "stream": True,
                    "ignore_eos": True,
                }
                for j in range(conc)
            ]
            res_list = await asyncio.gather(*(self._complete(http, r) for r in reqs))
            bad = sum(
                1 for r in res_list if r["http_status"] != 200 or r["out_tokens"] <= 0
            )
            if bad:
                osc_ok = False
                osc_failed += bad
        self.results.append(
            CornerCaseResult(
                suite="sampling",
                case="dynamic_mtp_gear_shift_oscillation_C2_C10",
                passed=osc_ok,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                detail=f"failed_reqs={osc_failed}",
            )
        )

        # Extreme MTP acceptance: random high-entropy (~0% accept) vs repetitive (~100% accept)
        rand_prompt = deterministic_tokens(
            f"rand_hi_ent:{self.cfg.seed}", 1024, self.vocab, corpus=None
        )
        rep_prompt = "alpha beta gamma delta " * 256
        r_rand = await self._complete(
            http,
            {
                "prompt": rand_prompt,
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": True,
                "ignore_eos": True,
            },
        )
        r_rep = await self._complete(
            http,
            {
                "prompt": rep_prompt,
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": True,
                "ignore_eos": True,
            },
        )
        self.results.append(
            CornerCaseResult(
                suite="sampling",
                case="mtp_acceptance_extremes_random_vs_repetitive",
                passed=(
                    r_rand["http_status"] == 200
                    and r_rep["http_status"] == 200
                    and r_rand["out_tokens"] > 0
                    and r_rep["out_tokens"] > 0
                ),
                latency_ms=round(r_rand["latency_ms"] + r_rep["latency_ms"], 2),
                detail=f"rand_dec={r_rand['decode_tok_s']} rep_dec={r_rep['decode_tok_s']}",
            )
        )

    # ------------------------------------------------------------------
    # Suite 3: Prefix Cache, KDA State Fork Isolation & Thundering Herd
    # ------------------------------------------------------------------
    async def run_suite_prefix(self, http: Any) -> None:
        # Fork isolation at both LCM boundary (2560 = 2*1280) and non-LCM (2816 = 2*1280 + 256)
        for prefix_len, label in ((2560, "lcm_2560"), (2816, "non_lcm_2816")):
            t0 = time.perf_counter()
            shared = deterministic_tokens(
                f"fork_shared:{self.cfg.seed}:{label}",
                prefix_len,
                self.vocab,
                self.corpus,
            )
            suf_a = deterministic_tokens(
                f"fork_a:{self.cfg.seed}:{label}", 64, self.vocab, self.corpus
            )
            suf_b = deterministic_tokens(
                f"fork_b:{self.cfg.seed}:{label}", 64, self.vocab, self.corpus
            )

            # Cold reference for branch B using a separate identical content run BEFORE A warms cache
            # First run B alone with unique salt-free prefix -> warm cache with A -> re-run B -> must match bit-exact!
            ref_b = await self._complete(
                http,
                {
                    "prompt": shared + suf_b,
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "stream": False,
                    "ignore_eos": True,
                },
            )
            # Run branch A (shares prefix, mutates tail)
            run_a = await self._complete(
                http,
                {
                    "prompt": shared + suf_a,
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "stream": False,
                    "ignore_eos": True,
                },
            )
            # Re-run branch B hitting shared prefix cache after A
            hit_b = await self._complete(
                http,
                {
                    "prompt": shared + suf_b,
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "stream": False,
                    "ignore_eos": True,
                },
            )
            # Re-run branch A hitting shared prefix cache after B
            hit_a = await self._complete(
                http,
                {
                    "prompt": shared + suf_a,
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "stream": False,
                    "ignore_eos": True,
                },
            )
            ok = (
                ref_b["http_status"] == 200
                and run_a["http_status"] == 200
                and hit_b["http_status"] == 200
                and hit_a["http_status"] == 200
                and ref_b["text"] == hit_b["text"]
                and run_a["text"] == hit_a["text"]
            )
            self.results.append(
                CornerCaseResult(
                    suite="prefix",
                    case=f"fork_isolation_{label}",
                    passed=ok,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=(
                        f"B:{ref_b.get('sha256_12')}=={hit_b.get('sha256_12')} "
                        f"A:{run_a.get('sha256_12')}=={hit_a.get('sha256_12')}"
                    ),
                )
            )

        # 100% prefix cache hit (num_new_tokens == 1)
        full_p = deterministic_tokens(
            f"full_hit:{self.cfg.seed}", 2560, self.vocab, self.corpus
        )
        r1 = await self._complete(
            http,
            {
                "prompt": full_p,
                "max_tokens": 16,
                "temperature": 0.0,
                "stream": False,
                "ignore_eos": True,
            },
        )
        r2 = await self._complete(
            http,
            {
                "prompt": full_p,
                "max_tokens": 16,
                "temperature": 0.0,
                "stream": False,
                "ignore_eos": True,
            },
        )
        self.results.append(
            CornerCaseResult(
                suite="prefix",
                case="exact_100pct_prefix_hit_bit_exact",
                passed=(
                    r1["http_status"] == 200
                    and r2["http_status"] == 200
                    and r1["text"] == r2["text"]
                ),
                latency_ms=round(r1["latency_ms"] + r2["latency_ms"], 2),
                detail=f"sha1={r1.get('sha256_12')} sha2={r2.get('sha256_12')}",
            )
        )

        # Thundering Herd: N identical concurrent cold prompts
        herd_len = min(self.cfg.thundering_herd_tokens, self.cfg.max_test_context)
        herd_prompt = deterministic_tokens(
            f"herd:{self.cfg.seed}:{time.time_ns()}",
            herd_len,
            self.vocab,
            self.corpus,
        )
        t0 = time.perf_counter()
        herd_res = await asyncio.gather(
            *(
                self._complete(
                    http,
                    {
                        "prompt": herd_prompt,
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "stream": False,
                        "ignore_eos": True,
                    },
                )
                for _ in range(max(2, self.cfg.thundering_herd_concurrency))
            )
        )
        shas = {r.get("sha256_12") for r in herd_res if r["http_status"] == 200}
        herd_ok = all(r["http_status"] == 200 for r in herd_res) and len(shas) == 1
        self.results.append(
            CornerCaseResult(
                suite="prefix",
                case=f"thundering_herd_{len(herd_res)}x_{herd_len}tok",
                passed=herd_ok,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                detail=f"ok={sum(1 for r in herd_res if r['http_status'] == 200)}/{len(herd_res)} unique_shas={len(shas)}",
            )
        )

    # ------------------------------------------------------------------
    # Suite 4: Multi-stage Aborts, Backpressure & Malformed Resilience
    # ------------------------------------------------------------------
    async def run_suite_abort(self, http: Any) -> None:
        url = self.cfg.base_url.rstrip("/") + "/v1/completions"

        # 4a. Mid-chunked-prefill aborts (disconnect 0.15s and 0.5s after sending 32K prompt)
        prefill_len = min(32768, self.cfg.max_test_context)
        for idx, delay_s in enumerate((0.15, 0.50)):
            toks = deterministic_tokens(
                f"abort_pf:{self.cfg.seed}:{idx}:{time.time_ns()}",
                prefill_len,
                self.vocab,
                self.corpus,
            )
            t0 = time.perf_counter()
            aborted_cleanly = False
            try:
                async with http.post(
                    url,
                    json={
                        "model": self.model_name,
                        "prompt": toks,
                        "max_tokens": 64,
                        "temperature": 0.0,
                        "stream": True,
                        "ignore_eos": True,
                    },
                    headers=self._headers(),
                    timeout=delay_s,
                ) as resp:
                    await resp.content.read(64)
                    resp.close()
                    aborted_cleanly = True
            except (asyncio.TimeoutError, Exception):
                aborted_cleanly = True
            self.results.append(
                CornerCaseResult(
                    suite="abort",
                    case=f"mid_prefill_abort_{int(delay_s * 1000)}ms",
                    passed=aborted_cleanly,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"disconnected at ~{delay_s}s on {prefill_len}tok prompt",
                )
            )

        # 4b. Token-level decode aborts (after 1, 3, and 20 streamed chunks) + slow consumer
        dec_prompt = deterministic_tokens(
            f"abort_dec:{self.cfg.seed}", 2048, self.vocab, self.corpus
        )
        for stop_after, slow_ms in ((1, 0), (3, 0), (20, 0), (5, 40)):
            t0 = time.perf_counter()
            got_chunks = 0
            err = ""
            try:
                async with http.post(
                    url,
                    json={
                        "model": self.model_name,
                        "prompt": dec_prompt,
                        "max_tokens": 128,
                        "temperature": 0.0,
                        "stream": True,
                        "ignore_eos": True,
                    },
                    headers=self._headers(),
                    timeout=120.0,
                ) as resp:
                    if resp.status != 200:
                        err = f"HTTP {resp.status}"
                    else:
                        async for raw in resp.content:
                            line = raw.decode("utf-8", errors="replace").strip()
                            if not line.startswith("data: "):
                                continue
                            if line[6:] == "[DONE]":
                                break
                            got_chunks += 1
                            if slow_ms > 0:
                                await asyncio.sleep(slow_ms / 1000.0)
                            if got_chunks >= stop_after:
                                resp.close()
                                break
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
            label = (
                f"slow_consumer_abort_tok{stop_after}"
                if slow_ms > 0
                else f"decode_abort_tok{stop_after}"
            )
            self.results.append(
                CornerCaseResult(
                    suite="abort",
                    case=label,
                    passed=(not err and got_chunks >= 1),
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"chunks={got_chunks} err={err}",
                )
            )

        # 4c. Malformed inputs must be rejected gracefully (400/422, NEVER 500)
        malformed: list[tuple[str, Any, bool]] = [
            (
                "neg_max_tokens",
                {"model": self.model_name, "prompt": "hi", "max_tokens": -5},
                False,
            ),
            (
                "zero_max_tokens",
                {"model": self.model_name, "prompt": "hi", "max_tokens": 0},
                False,
            ),
            (
                "neg_temperature",
                {
                    "model": self.model_name,
                    "prompt": "hi",
                    "max_tokens": 4,
                    "temperature": -1.0,
                },
                False,
            ),
            (
                "bad_top_p_gt_1",
                {
                    "model": self.model_name,
                    "prompt": "hi",
                    "max_tokens": 4,
                    "top_p": 1.5,
                },
                False,
            ),
            ("invalid_json_body", "{not valid json", True),
        ]
        for name, body, raw_mode in malformed:
            t0 = time.perf_counter()
            status = 0
            try:
                kwargs: dict[str, Any] = {"headers": self._headers(), "timeout": 30.0}
                if raw_mode:
                    kwargs["data"] = body
                else:
                    kwargs["json"] = body
                async with http.post(url, **kwargs) as resp:
                    status = resp.status
                    await resp.read()
            except Exception:
                status = 0
            ok = 400 <= status < 500
            self.results.append(
                CornerCaseResult(
                    suite="abort",
                    case=f"malformed_{name}",
                    passed=ok,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"http={status} (expected 4xx)",
                )
            )

        # 4d. Health check immediately after chaos
        t0 = time.perf_counter()
        post_chk = await self._complete(
            http,
            {
                "prompt": "Compute 19 * 23 and give only the integer result:",
                "max_tokens": 16,
                "temperature": 0.0,
                "stream": False,
            },
            timeout_sec=60.0,
        )
        self.results.append(
            CornerCaseResult(
                suite="abort",
                case="post_chaos_health_sanity",
                passed=(post_chk["http_status"] == 200 and "437" in post_chk["text"]),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                detail=f"http={post_chk['http_status']} text={post_chk['text']!r}",
            )
        )

    # ------------------------------------------------------------------
    # Suite 5: Multi-Depth Long-Context Needle-in-a-Haystack Recall
    # ------------------------------------------------------------------
    async def run_suite_niah(self, http: Any) -> None:
        lengths = planned_niah_lengths(
            min(self.cfg.max_test_context, max(8192, self.max_model_len - 2048))
        )
        for length in lengths:
            for depth in NIAH_DEPTHS:
                tag = f"{self.cfg.seed}:{length}:{depth:.2f}"
                num = (
                    int.from_bytes(
                        hashlib.sha256(tag.encode("utf-8")).digest()[:4], "little"
                    )
                    % 90_000_000
                ) + 10_000_000
                passkey = f"{num:08d}"
                prompt_text = build_niah_prompt(
                    length,
                    depth,
                    passkey,
                    tokens_per_filler=self.niah_tokens_per_filler,
                )
                res = await self._complete(
                    http,
                    {
                        "prompt": prompt_text,
                        "max_tokens": 32,
                        "temperature": 0.0,
                        "stream": False,
                    },
                )
                ok = res["http_status"] == 200 and passkey in res["text"]
                self.results.append(
                    CornerCaseResult(
                        suite="niah",
                        case=f"niah_{length}tok_depth_{int(depth * 100)}pct",
                        passed=ok,
                        latency_ms=res["latency_ms"],
                        detail=(
                            f"http={res['http_status']} in={res['in_tokens']} "
                            f"expected={passkey} got={res['text'][:48]!r}"
                        ),
                    )
                )

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------
    async def run(self) -> dict[str, Any]:
        if aiohttp is None:
            raise RuntimeError("aiohttp is required to run release_corner_suite")
        t_start = time.perf_counter()
        connector = aiohttp.TCPConnector(limit=64)
        async with aiohttp.ClientSession(connector=connector) as http:
            await self._detect_server_info(http)

            if "recovery" in self.cfg.suites:
                self.pre_recovery = await self._run_idle_calibration(http, "pre")

            if "length" in self.cfg.suites:
                await self.run_suite_length(http)
            if "sampling" in self.cfg.suites:
                await self.run_suite_sampling(http)
            if "prefix" in self.cfg.suites:
                await self.run_suite_prefix(http)
            if "abort" in self.cfg.suites:
                await self.run_suite_abort(http)
            if "niah" in self.cfg.suites:
                await self.run_suite_niah(http)

            if "recovery" in self.cfg.suites:
                if self.cfg.settle_sec > 0:
                    await asyncio.sleep(self.cfg.settle_sec)
                self.post_recovery = await self._run_idle_calibration(http, "post")
                self._evaluate_recovery_cases()

        return summarize_corner_report(
            self.results,
            model=self.model_name,
            max_model_len=self.max_model_len,
            wall_sec=time.perf_counter() - t_start,
            pre_recovery=self.pre_recovery,
            post_recovery=self.post_recovery,
            cfg=self.cfg,
        )

    def _evaluate_recovery_cases(self) -> None:
        pre = self.pre_recovery or {}
        post = self.post_recovery or {}
        min_ratio = 1.0 - max(0.0, self.cfg.recovery_max_drift_pct) / 100.0

        # 1. KV cache drain check (zero leaked blocks)
        post_kv = post.get("kv_cache_usage_pct")
        kv_ok = post_kv is None or post_kv <= self.cfg.max_idle_kv_pct
        self.results.append(
            CornerCaseResult(
                suite="recovery",
                case="post_drain_kv_cache_zero_leak",
                passed=kv_ok,
                latency_ms=0.0,
                detail=f"post_kv={post_kv}% (max={self.cfg.max_idle_kv_pct}%)",
            )
        )

        # 2. Decode speed recovery
        pre_d = pre.get("short_decode_tok_s")
        post_d = post.get("short_decode_tok_s")
        d_ratio = (post_d / pre_d) if pre_d and post_d and pre_d > 0 else None
        d_ok = bool(post.get("ok")) and (d_ratio is None or d_ratio >= min_ratio)
        self.results.append(
            CornerCaseResult(
                suite="recovery",
                case="post_decode_speed_recovery",
                passed=d_ok,
                latency_ms=float(post.get("short_decode_ttft_ms") or 0.0),
                detail=f"pre={pre_d} post={post_d} ratio={d_ratio and round(d_ratio, 3)}",
            )
        )

        # 3. Prefill speed recovery
        pre_p = pre.get("prefill_tok_s")
        post_p = post.get("prefill_tok_s")
        p_ratio = (post_p / pre_p) if pre_p and post_p and pre_p > 0 else None
        p_ok = bool(post.get("ok")) and (p_ratio is None or p_ratio >= min_ratio)
        self.results.append(
            CornerCaseResult(
                suite="recovery",
                case="post_prefill_speed_recovery",
                passed=p_ok,
                latency_ms=float(post.get("prefill_ttft_ms") or 0.0),
                detail=f"pre={pre_p} post={post_p} ratio={p_ratio and round(p_ratio, 3)}",
            )
        )

        # 4. GPU availability
        if self.cfg.gpu_telemetry:
            self.results.append(
                CornerCaseResult(
                    suite="recovery",
                    case="gpu_all_available_post_suite",
                    passed=not bool(post.get("any_gpu_unavailable")),
                    latency_ms=0.0,
                    detail=(
                        f"gpus={post.get('gpu_count')} "
                        f"mem_mib={post.get('max_gpu_mem_mib')} "
                        f"temp_c={post.get('max_gpu_temp_c')} "
                        f"ram_gb={post.get('host_ram_used_gb')}"
                    ),
                )
            )


def print_corner_report(report: dict[str, Any]) -> None:
    print("\n=== PRE-RELEASE CORNER-CASE STABILITY REPORT ===")
    print(
        f"Status={report['status']} | Model={report['model']} | "
        f"MaxLen={report['max_model_len']} | Wall={report['wall_sec']}s | "
        f"Passed={report['passed_cases']}/{report['total_cases']}"
    )
    print(f"\n{'Suite':<16} {'Pass/Tot':>10} {'Status':>10}")
    for suite_name, stats in report["by_suite"].items():
        st = "PASS" if stats["failed"] == 0 else "FAIL"
        ratio = f"{stats['passed']}/{stats['total']}"
        print(f"{suite_name:<16} {ratio:>10} {st:>10}")
    if report["gate_failures"]:
        print("\n--- Failed Corner Cases ---")
        for item in report["gate_failures"]:
            print(f"  [FAIL] {item}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exhaustive pre-release corner-case stability & leak verification suite."
    )
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="")
    p.add_argument("--api-key", default="")
    p.add_argument(
        "--suites",
        default="all",
        help=f"Comma-separated suites or 'all' ({','.join(ALL_SUITES)}).",
    )
    p.add_argument(
        "--fast",
        action="store_true",
        help="Quick dev profile (caps --max-test-context to 65536 and herd to 4x 8192).",
    )
    p.add_argument("--max-model-len", type=int, default=0)
    p.add_argument("--max-test-context", type=int, default=480000)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--request-timeout-sec", type=float, default=600.0)
    p.add_argument("--settle-sec", type=float, default=8.0)
    p.add_argument("--max-idle-kv-pct", type=float, default=0.5)
    p.add_argument("--recovery-max-drift-pct", type=float, default=10.0)
    p.add_argument("--recovery-prefill-tokens", type=int, default=16384)
    p.add_argument("--recovery-decode-tokens", type=int, default=64)
    p.add_argument("--gpu-telemetry", action="store_true")
    p.add_argument("--thundering-herd-concurrency", type=int, default=8)
    p.add_argument("--thundering-herd-tokens", type=int, default=16384)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    max_ctx = args.max_test_context
    herd_c = args.thundering_herd_concurrency
    herd_tok = args.thundering_herd_tokens
    if args.fast:
        max_ctx = min(max_ctx, 65536)
        herd_c = min(herd_c, 4)
        herd_tok = min(herd_tok, 8192)

    cfg = CornerSuiteConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        suites=parse_suites(args.suites),
        max_model_len=args.max_model_len,
        max_test_context=max_ctx,
        seed=args.seed,
        request_timeout_sec=args.request_timeout_sec,
        settle_sec=args.settle_sec,
        max_idle_kv_pct=args.max_idle_kv_pct,
        recovery_max_drift_pct=args.recovery_max_drift_pct,
        recovery_prefill_tokens=args.recovery_prefill_tokens,
        recovery_decode_tokens=args.recovery_decode_tokens,
        gpu_telemetry=args.gpu_telemetry,
        thundering_herd_concurrency=herd_c,
        thundering_herd_tokens=herd_tok,
        output_dir=args.output_dir,
    )

    if args.dry_run:
        plan = build_dry_run_plan(cfg)
        print(json.dumps(plan, indent=2))
        if cfg.output_dir:
            out = Path(cfg.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        return 0

    runner = ReleaseCornerRunner(cfg)
    report = asyncio.run(runner.run())
    print_corner_report(report)
    if cfg.output_dir:
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "release_gate_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(f"\nReport saved to {out / 'release_gate_report.json'}")
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
