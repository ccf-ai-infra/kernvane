#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Realistic multi-user Agentic & Long-Context LLM traffic simulator.

Models a population of independent virtual users (Session Actors) interacting
asynchronously with an OpenAI-compatible vLLM / Kernvane server:

Default 4-persona traffic mix (exact stratified allocation in closed mode):
  1. ``coding_agent`` (45%):
     6-20 turns, 16K -> 150K context, +100..2K incremental tool-output tokens
     per turn (>85% prefix reuse), 0.5-5 s inter-turn pause, optional shared
     repository prefix across sibling agents.
  2. ``ultra_long`` (25%):
     3-8 turns, 150K-480K context, 15-60 s think/switch pause before returning
     to stress KV cache eviction, Mooncake DRAM swap-in/out, and long-context
     decode stability.
  3. ``short_qa`` (20%):
     1-3 turns, 1K-8K context, 64-256 output tokens, 3-15 s pause to detect
     head-of-line blocking behind long prefills.
  4. ``cold_burst_abort`` (10%):
     Fresh 32K-64K cold prefix; configurable fraction actively disconnects
     after receiving 20-50 streamed tokens to stress chunked-prefill stall
     isolation and KV reclamation after client abort.

Production benchmark hygiene features:
  - ``--warm-seed``: optional unscored pre-warming phase that seeds existing
    active sessions (Turn 0) into HBM / Mooncake DRAM before the timed window
    begins, separating daily steady-state testing from cold-start stampedes.
  - ``--corpus-mode code`` (default) + ``--corpus-dir``: constructs prompts from
    contiguous slices of real tokenized code blocks (salted per chunk/session)
    so MTP speculative acceptance rates mirror real code rather than inflated
    uniform-random patterns.
  - Clean phase separation: ``[warm_seed] -> [scored_window] -> [drain]`` so
    tail drain never biases steady-state throughput or degradation windows.
  - Mixed sampling (``--stochastic-ratio``) + periodic deterministic greedy
    accuracy canary probe (``--accuracy-probe-interval``) to detect numerical
    drift or KV cross-talk under high concurrency.
  - Optional Prometheus ``/metrics`` + host/GPU telemetry (``mx-smi`` &
    ``/proc/meminfo``) synchronized to the same timeline.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import statistics
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    import aiohttp
except ImportError:  # pragma: no cover - optional for --dry-run / unit tests
    aiohttp = None  # type: ignore[assignment]


DEFAULT_PERSONA_WEIGHTS: dict[str, float] = {
    "coding_agent": 0.45,
    "ultra_long": 0.25,
    "short_qa": 0.20,
    "cold_burst_abort": 0.10,
}

# Fallback safe non-special token ID range if /tokenize is unavailable.
DEFAULT_SAFE_VOCAB: tuple[int, ...] = tuple(range(1000, 17384))
TOKEN_CHUNK_SIZE = 256
CHUNK_SALT_TOKENS = 4

DEFAULT_CANARY_PROMPT = "Compute 37 * 43 step by step and give the exact final integer."
DEFAULT_CANARY_EXPECTED_SUBSTRING = "1591"

# Diverse built-in code/technical corpus tokenized once via /tokenize when
# --corpus-dir is not supplied, yielding realistic token transitions for MTP.
BUILTIN_CODE_CORPUS = """
from dataclasses import dataclass, field
from typing import Optional, Sequence, Dict, List, Tuple
import asyncio, hashlib, heapq, math, time

@dataclass
class BlockTableEntry:
    physical_block_id: int
    ref_count: int = 0
    last_access_ns: int = 0
    is_evictable: bool = True

class PagedKVCacheAllocator:
    def __init__(self, num_blocks: int, block_size: int = 64) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks: List[int] = list(range(num_blocks - 1, -1, -1))
        self.prefix_index: Dict[bytes, BlockTableEntry] = {}

    def lookup_prefix(self, block_hashes: Sequence[bytes]) -> List[int]:
        matched: List[int] = []
        now = time.monotonic_ns()
        for h in block_hashes:
            entry = self.prefix_index.get(h)
            if entry is None:
                break
            entry.last_access_ns = now
            matched.append(entry.physical_block_id)
        return matched

    def allocate(self, count: int) -> List[int]:
        if len(self.free_blocks) < count:
            self._evict_lru(count - len(self.free_blocks))
        if len(self.free_blocks) < count:
            raise MemoryError(f"Insufficient KV blocks: need {count}, have {len(self.free_blocks)}")
        return [self.free_blocks.pop() for _ in range(count)]

    def _evict_lru(self, target: int) -> int:
        candidates = [
            (e.last_access_ns, h, e)
            for h, e in self.prefix_index.items()
            if e.ref_count == 0 and e.is_evictable
        ]
        heapq.heapify(candidates)
        evicted = 0
        while candidates and evicted < target:
            _, h, e = heapq.heappop(candidates)
            del self.prefix_index[h]
            self.free_blocks.append(e.physical_block_id)
            evicted += 1
        return evicted

// C++ tiled matrix-vector kernel sketch for wave64 execution units
template <int BLOCK_K, int HEAD_DIM>
void paged_score_epilogue(const int32_t* acc, const float* weights,
                          const float* k_scales, float* out_logits, int cols) {
    for (int c = 0; c < cols; ++c) {
        float sum = 0.0f;
        for (int h = 0; h < 32; ++h) {
            int32_t v = acc[c * 32 + h];
            sum += (v > 0 ? static_cast<float>(v) : 0.0f) * weights[h];
        }
        out_logits[c] = sum * k_scales[c];
    }
}

class StreamRateLimiter:
    def __init__(self, max_tokens_per_sec: float, burst_tokens: float) -> None:
        self.rate = max_tokens_per_sec
        self.capacity = burst_tokens
        self.tokens = burst_tokens
        self.updated_at = time.monotonic()

    def allow(self, cost: float) -> bool:
        now = time.monotonic()
        elapsed = max(0.0, now - self.updated_at)
        self.updated_at = now
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False

SELECT tenant_id, route_key,
       percentile_cont(0.50) WITHIN GROUP (ORDER BY ttft_ms) AS ttft_p50,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY ttft_ms) AS ttft_p95,
       SUM(cached_tokens)::float / NULLIF(SUM(prompt_tokens), 0) AS hit_ratio
FROM inference_request_telemetry
WHERE created_at >= NOW() - INTERVAL '15 minutes' AND status = 'ok'
GROUP BY tenant_id, route_key
ORDER BY ttft_p95 DESC;

apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: inference-worker-tp8
spec:
  replicas: 2
  template:
    spec:
      containers:
        - name: engine
          resources:
            limits:
              memory: "256Gi"
          readinessProbe:
            httpGet:
              path: /health
              port: 8000
            periodSeconds: 5
"""


@dataclass(frozen=True)
class TurnPlan:
    turn_idx: int
    input_tokens: int
    prefix_tokens: int
    output_tokens: int
    pause_before_sec: float
    abort_after_tokens: int | None = None
    scheduled_offset_sec: float | None = None
    hash_ids: tuple[int, ...] = ()
    stochastic: bool = False

    @property
    def new_tokens(self) -> int:
        return max(0, self.input_tokens - self.prefix_tokens)

    @property
    def traffic_bucket(self) -> str:
        if self.input_tokens >= 131072:
            return "long_ctx_ge_128k"
        if self.prefix_tokens > 0 and self.new_tokens <= 2048:
            return "warm_incremental_le_2k"
        if self.prefix_tokens == 0:
            return "cold_prefill"
        return "warm_medium"


@dataclass(frozen=True)
class SessionPlan:
    session_id: str
    persona: str
    start_offset_sec: float
    turns: tuple[TurnPlan, ...]
    shared_prefix_id: str | None = None
    shared_prefix_tokens: int = 0
    chunk_hash_size: int = TOKEN_CHUNK_SIZE
    warm_seed: bool = False


@dataclass
class TurnRecord:
    session_id: str
    persona: str
    turn_idx: int
    bucket: str
    phase: str  # "warm_seed", "scored", "drain"
    planned_input_tokens: int
    planned_prefix_tokens: int
    planned_new_tokens: int
    planned_output_tokens: int
    actual_input_tokens: int
    actual_output_tokens: int
    status: str  # "ok", "aborted", "error"
    send_rel_sec: float
    end_rel_sec: float
    ttft_ms: float | None
    tpot_ms: float | None
    max_itl_ms: float | None
    decode_tok_s: float | None
    active_streams_at_send: int
    goodput_pass: bool
    ttft_budget_ms: float
    tpot_budget_ms: float
    stochastic: bool = False
    error: str = ""


@dataclass
class MetricsSnapshot:
    rel_sec: float
    prefix_cache_hits: float | None = None
    prefix_cache_queries: float | None = None
    ext_prefix_cache_hits: float | None = None
    ext_prefix_cache_queries: float | None = None
    preemptions: float | None = None
    spec_draft_tokens: float | None = None
    spec_accepted_tokens: float | None = None
    num_requests_running: float | None = None
    num_requests_waiting: float | None = None
    kv_cache_usage_perc: float | None = None


@dataclass
class GpuTelemetrySnapshot:
    rel_sec: float
    gpu_count: int = 0
    max_gpu_mem_mib: int | None = None
    max_gpu_temp_c: int | None = None
    avg_gpu_util_pct: float | None = None
    any_gpu_unavailable: bool = False
    host_ram_used_gb: float | None = None
    host_ram_total_gb: float | None = None


@dataclass
class CanaryProbeResult:
    rel_sec: float
    phase: str  # "baseline", "load", "post"
    status: str  # "ok", "error"
    sha256_12: str
    matched_baseline: bool
    answer_ok: bool
    ttft_ms: float | None
    out_tokens: int
    preview: str = ""
    error: str = ""


@dataclass
class SimulatorConfig:
    base_url: str = "http://127.0.0.1:8000"
    model: str = ""
    api_key: str = ""
    source: str = "synthetic"  # synthetic | jsonl | mooncake
    trace_path: str | None = None
    mode: str = "closed"  # closed | open
    users: int = 40
    duration_sec: float = 300.0
    ramp_up_sec: float = 20.0
    arrival_rate: float = 0.5  # sessions/sec in open mode
    burst_factor: float = 1.0  # >1.0 injects periodic arrival surges in open mode
    time_scale: float = 1.0  # >1.0 speeds up inter-turn pauses
    max_context_tokens: int = 491520
    context_scale: float = 1.0
    seed: int = 20261215
    persona_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_PERSONA_WEIGHTS)
    )
    abort_prob: float = 0.60
    shared_repo_prob: float = 0.25
    num_shared_repos: int = 4
    warm_seed: bool = False
    warm_seed_fraction: float = 0.75
    warm_seed_concurrency: int = 4
    corpus_mode: str = "code"  # code | random
    corpus_dir: str | None = None
    payload_mode: str = "token_ids"  # token_ids | text
    priority_mode: str = "none"  # none | sjf
    chunk_hash_size: int = 512
    temperature: float = 0.0
    stochastic_ratio: float = 0.30
    stochastic_temperature: float = 0.7
    stochastic_top_p: float = 0.95
    accuracy_probe_interval_sec: float = 60.0
    canary_prompt: str = DEFAULT_CANARY_PROMPT
    canary_expected_substring: str = DEFAULT_CANARY_EXPECTED_SUBSTRING
    canary_max_tokens: int = 64
    ttft_short_budget_ms: float = 500.0
    ttft_prefill_tok_per_ms: float = 6.0
    tpot_budget_ms: float = 20.0
    window_sec: float = 60.0
    metrics_interval_sec: float = 10.0
    gpu_telemetry: bool = False
    request_timeout_sec: float = 600.0
    max_in_flight: int = 128
    output_dir: str | None = None
    recovery_probe: bool = False
    recovery_prefill_tokens: int = 16384
    recovery_decode_tokens: int = 64
    recovery_settle_sec: float = 5.0
    recovery_max_drift_pct: float = 10.0
    recovery_max_idle_kv_pct: float = 1.0
    baseline_path: str | None = None
    max_regression_pct: float = 8.0
    fail_on_regression: bool = False
    max_preemptions: int = 0
    max_error_rate_pct: float = 0.0


def parse_persona_weights(spec: str) -> dict[str, float]:
    """Parse ``coding_agent=0.45,ultra_long=0.25,short_qa=0.20,cold_burst_abort=0.10``."""
    weights = dict(DEFAULT_PERSONA_WEIGHTS)
    if not spec.strip():
        return weights
    parsed: dict[str, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid persona weight entry (expected k=v): {item!r}")
        key, val_s = item.split("=", 1)
        key = key.strip()
        if key not in DEFAULT_PERSONA_WEIGHTS:
            raise ValueError(
                f"Unknown persona {key!r}; valid: {sorted(DEFAULT_PERSONA_WEIGHTS)}"
            )
        val = float(val_s.strip())
        if val < 0:
            raise ValueError(f"Persona weight must be non-negative: {key}={val}")
        parsed[key] = val
    for k in weights:
        weights[k] = parsed.get(k, 0.0)
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Sum of persona weights must be positive")
    return {k: v / total for k, v in weights.items()}


def compute_request_priority(turn: TurnPlan, priority_mode: str) -> int | None:
    """Compute optional vLLM request priority (lower integer = earlier)."""
    if priority_mode != "sjf":
        return None
    new_toks = turn.new_tokens
    if new_toks <= 2048:
        return 0
    if new_toks <= 8192:
        return 5
    if new_toks <= 32768:
        return 15
    if new_toks <= 65536:
        return 30
    return 60


def compute_ttft_budget_ms(
    new_tokens: int,
    short_budget_ms: float = 500.0,
    prefill_tok_per_ms: float = 6.0,
) -> float:
    """Compute kvbench-v1 style TTFT budget based on newly computed tokens."""
    if new_tokens <= 512:
        return short_budget_ms
    return short_budget_ms + (new_tokens / max(prefill_tok_per_ms, 1e-6))


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile for q in [0, 1]."""
    if not values:
        return None
    s = sorted(values)
    if q <= 0.0:
        return s[0]
    if q >= 1.0:
        return s[-1]
    idx = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return s[idx]


def _clamp_ctx(tokens: int, max_context: int, min_tokens: int = 64) -> int:
    return max(min_tokens, min(tokens, max_context))


def _sample_persona(rng: random.Random, weights: dict[str, float]) -> str:
    keys = list(DEFAULT_PERSONA_WEIGHTS.keys())
    probs = [weights.get(k, 0.0) for k in keys]
    return rng.choices(keys, weights=probs, k=1)[0]


def generate_synthetic_session(
    session_idx: int,
    persona: str,
    start_offset_sec: float,
    rng: random.Random,
    cfg: SimulatorConfig,
    *,
    warm_seed: bool = False,
) -> SessionPlan:
    """Generate one deterministic multi-turn session matching the 4-persona spec."""
    scale = max(0.01, cfg.context_scale)
    max_in = max(256, cfg.max_context_tokens - 1024)
    sid = f"u{session_idx:05d}_{persona}"
    turns: list[TurnPlan] = []
    shared_repo_id: str | None = None
    shared_prefix_tokens = 0
    is_stochastic = rng.random() < cfg.stochastic_ratio

    if persona == "coding_agent":
        num_turns = rng.randint(6, 20)
        init_lo = _clamp_ctx(int(16384 * scale), max_in)
        init_hi = _clamp_ctx(int(122880 * scale), max_in)
        if init_hi < init_lo:
            init_hi = init_lo
        cur_ctx = rng.randint(init_lo, init_hi)
        cap_ctx = _clamp_ctx(int(153600 * scale), max_in)
        if cap_ctx < cur_ctx:
            cap_ctx = cur_ctx

        if cfg.num_shared_repos > 0 and rng.random() < cfg.shared_repo_prob:
            repo_idx = rng.randrange(cfg.num_shared_repos)
            shared_repo_id = f"shared_repo_{repo_idx:02d}"
            shared_prefix_tokens = min(cur_ctx, _clamp_ctx(int(16384 * scale), max_in))

        prev_ctx = 0
        for t in range(num_turns):
            if t == 0:
                in_toks = cur_ctx
                pref_toks = 0
                pause_s = 0.0
            else:
                delta_lo = max(32, int(100 * min(1.0, scale)))
                delta_hi = max(delta_lo, int(2048 * min(1.0, scale)))
                delta = rng.randint(delta_lo, delta_hi)
                max_delta_for_reuse = max(delta_lo, int(prev_ctx * 0.15))
                delta = min(delta, max_delta_for_reuse)
                in_toks = min(cap_ctx, prev_ctx + delta)
                pref_toks = min(prev_ctx, in_toks)
                pause_s = round(rng.uniform(0.5, 5.0), 3)
            out_toks = rng.randint(128, 512)
            turns.append(
                TurnPlan(
                    turn_idx=t,
                    input_tokens=in_toks,
                    prefix_tokens=pref_toks,
                    output_tokens=out_toks,
                    pause_before_sec=pause_s,
                    stochastic=is_stochastic,
                )
            )
            prev_ctx = min(cap_ctx, in_toks + out_toks)

    elif persona == "ultra_long":
        num_turns = rng.randint(3, 8)
        lo = _clamp_ctx(int(153600 * scale), max_in)
        hi = _clamp_ctx(int(491520 * scale), max_in)
        if hi < lo:
            hi = lo
        cur_ctx = rng.randint(lo, hi)
        prev_ctx = 0
        for t in range(num_turns):
            if t == 0:
                in_toks = cur_ctx
                pref_toks = 0
                pause_s = 0.0
            else:
                delta = rng.randint(
                    max(64, int(256 * min(1.0, scale))),
                    max(128, int(2048 * min(1.0, scale))),
                )
                in_toks = min(max_in, prev_ctx + delta)
                pref_toks = min(prev_ctx, in_toks)
                pause_s = round(rng.uniform(15.0, 60.0), 3)
            out_toks = rng.randint(128, 384)
            turns.append(
                TurnPlan(
                    turn_idx=t,
                    input_tokens=in_toks,
                    prefix_tokens=pref_toks,
                    output_tokens=out_toks,
                    pause_before_sec=pause_s,
                    stochastic=is_stochastic,
                )
            )
            prev_ctx = min(max_in, in_toks + out_toks)

    elif persona == "short_qa":
        num_turns = rng.randint(1, 3)
        lo = _clamp_ctx(int(1024 * scale), max_in)
        hi = _clamp_ctx(int(8192 * scale), max_in)
        if hi < lo:
            hi = lo
        cur_ctx = rng.randint(lo, hi)
        prev_ctx = 0
        for t in range(num_turns):
            if t == 0:
                in_toks = cur_ctx
                pref_toks = 0
                pause_s = 0.0
            else:
                delta = rng.randint(64, 512)
                in_toks = min(max_in, prev_ctx + delta)
                pref_toks = min(prev_ctx, in_toks)
                pause_s = round(rng.uniform(3.0, 15.0), 3)
            out_toks = rng.randint(64, 256)
            turns.append(
                TurnPlan(
                    turn_idx=t,
                    input_tokens=in_toks,
                    prefix_tokens=pref_toks,
                    output_tokens=out_toks,
                    pause_before_sec=pause_s,
                    stochastic=is_stochastic,
                )
            )
            prev_ctx = min(max_in, in_toks + out_toks)

    elif persona == "cold_burst_abort":
        num_turns = 1 if rng.random() < 0.7 else 2
        lo = _clamp_ctx(int(32768 * scale), max_in)
        hi = _clamp_ctx(int(65536 * scale), max_in)
        if hi < lo:
            hi = lo
        will_abort = rng.random() < cfg.abort_prob
        prev_ctx = 0
        for t in range(num_turns):
            if t == 0:
                in_toks = rng.randint(lo, hi)
                pref_toks = 0
                pause_s = 0.0
            else:
                delta = rng.randint(256, 1536)
                in_toks = min(max_in, prev_ctx + delta)
                pref_toks = min(prev_ctx, in_toks)
                pause_s = round(rng.uniform(1.0, 4.0), 3)
            out_toks = rng.randint(128, 512)
            abort_toks = rng.randint(20, 50) if (will_abort and t == 0) else None
            turns.append(
                TurnPlan(
                    turn_idx=t,
                    input_tokens=in_toks,
                    prefix_tokens=pref_toks,
                    output_tokens=out_toks,
                    pause_before_sec=pause_s,
                    abort_after_tokens=abort_toks,
                    stochastic=is_stochastic,
                )
            )
            if abort_toks is not None:
                break
            prev_ctx = min(max_in, in_toks + out_toks)
    else:
        raise ValueError(f"Unsupported persona: {persona}")

    # Only multi-turn warmable personas participate in --warm-seed pre-warming
    eligible_warm = (
        warm_seed and persona in ("coding_agent", "ultra_long") and len(turns) >= 2
    )
    return SessionPlan(
        session_id=sid,
        persona=persona,
        start_offset_sec=round(start_offset_sec, 3),
        turns=tuple(turns),
        shared_prefix_id=shared_repo_id,
        shared_prefix_tokens=shared_prefix_tokens,
        warm_seed=eligible_warm,
    )


def generate_synthetic_plan(cfg: SimulatorConfig) -> list[SessionPlan]:
    """Build a deterministic initial population of sessions."""
    rng = random.Random(cfg.seed)
    sessions: list[SessionPlan] = []
    if cfg.mode == "open":
        total_sec = max(1.0, cfg.duration_sec)
        rate = max(1e-3, cfg.arrival_rate)
        t = 0.0
        idx = 0
        while t < total_sec:
            in_burst = cfg.burst_factor > 1.0 and (t % 60.0) >= 45.0
            eff_rate = rate * (cfg.burst_factor if in_burst else 1.0)
            t += rng.expovariate(eff_rate)
            if t >= total_sec:
                break
            persona = _sample_persona(rng, cfg.persona_weights)
            sessions.append(generate_synthetic_session(idx, persona, t, rng, cfg))
            idx += 1
        return sessions

    keys = list(DEFAULT_PERSONA_WEIGHTS.keys())
    raw_counts = {k: cfg.users * cfg.persona_weights.get(k, 0.0) for k in keys}
    counts = {k: int(math.floor(raw_counts[k])) for k in keys}
    remainder = cfg.users - sum(counts.values())
    for k in sorted(
        keys, key=lambda name: raw_counts[name] - counts[name], reverse=True
    ):
        if remainder <= 0:
            break
        counts[k] += 1
        remainder -= 1
    persona_pool: list[str] = []
    for k in keys:
        persona_pool.extend([k] * counts[k])
    rng.shuffle(persona_pool)

    # Mark --warm-seed-fraction of eligible sessions for pre-warming Turn 0
    for idx, persona in enumerate(persona_pool):
        start_s = rng.uniform(0.0, cfg.ramp_up_sec) if cfg.ramp_up_sec > 0 else 0.0
        do_seed = cfg.warm_seed and (rng.random() < cfg.warm_seed_fraction)
        sessions.append(
            generate_synthetic_session(
                idx, persona, start_s, rng, cfg, warm_seed=do_seed
            )
        )
    sessions.sort(key=lambda s: s.start_offset_sec)
    return sessions


def load_jsonl_sessions(cfg: SimulatorConfig) -> list[SessionPlan]:
    """Load sanitized multi-turn JSONL traces (TraceLab / online gateway export)."""
    if not cfg.trace_path:
        raise ValueError("--trace-path is required when --source=jsonl")
    path = Path(cfg.trace_path)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            sid = str(obj.get("session_id", f"s{line_no:06d}"))
            grouped[sid].append(obj)

    all_ts = [
        float(r.get("timestamp_ms", 0.0))
        for rows in grouped.values()
        for r in rows
        if r.get("timestamp_ms") is not None
    ]
    t0_ms = min(all_ts) if all_ts else 0.0
    max_in = max(256, cfg.max_context_tokens - 1024)

    sessions: list[SessionPlan] = []
    for sid, rows in sorted(grouped.items()):
        rows.sort(
            key=lambda r: (int(r.get("turn_idx", 0)), float(r.get("timestamp_ms", 0.0)))
        )
        first_ts = float(rows[0].get("timestamp_ms", t0_ms))
        start_offset = max(0.0, (first_ts - t0_ms) / 1000.0)
        persona = str(rows[0].get("persona", "trace_replay"))
        turns: list[TurnPlan] = []
        prev_ts = first_ts
        for idx, r in enumerate(rows):
            ts_ms = float(r.get("timestamp_ms", prev_ts))
            in_toks = _clamp_ctx(
                int(r.get("input_tokens", r.get("prompt_tokens", 1024))), max_in
            )
            pref_toks = min(
                in_toks,
                max(
                    0,
                    int(r.get("prefix_tokens", r.get("cached_prefix_tokens", 0))),
                ),
            )
            out_toks = max(1, int(r.get("output_tokens", r.get("max_tokens", 128))))
            pause_s = max(0.0, (ts_ms - prev_ts) / 1000.0) if idx > 0 else 0.0
            abort_after = r.get("abort_after_tokens")
            if abort_after is None and bool(r.get("aborted", False)):
                abort_after = max(1, min(32, out_toks))
            turns.append(
                TurnPlan(
                    turn_idx=idx,
                    input_tokens=in_toks,
                    prefix_tokens=pref_toks,
                    output_tokens=out_toks,
                    pause_before_sec=round(pause_s, 3),
                    abort_after_tokens=int(abort_after) if abort_after else None,
                    scheduled_offset_sec=round(
                        max(0.0, (ts_ms - first_ts) / 1000.0), 3
                    ),
                )
            )
            prev_ts = ts_ms
        sessions.append(
            SessionPlan(
                session_id=sid,
                persona=persona,
                start_offset_sec=round(start_offset, 3),
                turns=tuple(turns),
            )
        )
    sessions.sort(key=lambda s: s.start_offset_sec)
    return sessions


def load_mooncake_sessions(cfg: SimulatorConfig) -> list[SessionPlan]:
    """Load Mooncake-style JSONL trace (timestamp, input_length, output_length, hash_ids)."""
    if not cfg.trace_path:
        raise ValueError("--trace-path is required when --source=mooncake")
    path = Path(cfg.trace_path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if raw:
                records.append(json.loads(raw))
    if not records:
        return []
    t0_ms = min(float(r.get("timestamp", 0.0)) for r in records)
    max_in = max(256, cfg.max_context_tokens - 1024)
    seen_hashes: set[int] = set()
    sessions: list[SessionPlan] = []
    for idx, r in enumerate(records):
        ts_ms = float(r.get("timestamp", t0_ms))
        in_toks = _clamp_ctx(int(r.get("input_length", 1024)), max_in)
        out_toks = max(1, int(r.get("output_length", 128)))
        hids = tuple(int(h) for h in (r.get("hash_ids") or ()))
        hit_blocks = 0
        for h in hids:
            if h in seen_hashes:
                hit_blocks += 1
            else:
                break
        seen_hashes.update(hids)
        pref_toks = min(in_toks, hit_blocks * cfg.chunk_hash_size)
        sessions.append(
            SessionPlan(
                session_id=f"mc_{idx:06d}",
                persona="mooncake_trace",
                start_offset_sec=round(max(0.0, (ts_ms - t0_ms) / 1000.0), 3),
                turns=(
                    TurnPlan(
                        turn_idx=0,
                        input_tokens=in_toks,
                        prefix_tokens=pref_toks,
                        output_tokens=out_toks,
                        pause_before_sec=0.0,
                        scheduled_offset_sec=0.0,
                        hash_ids=hids,
                    ),
                ),
                chunk_hash_size=cfg.chunk_hash_size,
            )
        )
    sessions.sort(key=lambda s: s.start_offset_sec)
    return sessions


def load_corpus_text(corpus_dir: str | None, max_chars: int = 200_000) -> str:
    """Load real source files from ``corpus_dir`` or fall back to built-in code corpus."""
    if not corpus_dir:
        return BUILTIN_CODE_CORPUS
    root = Path(corpus_dir)
    if not root.is_dir():
        return BUILTIN_CODE_CORPUS
    exts = {".py", ".cu", ".cuh", ".cpp", ".h", ".ts", ".js", ".go", ".rs", ".md"}
    parts: list[str] = []
    total = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix not in exts:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not text.strip():
            continue
        take = text[: max_chars - total]
        parts.append(take)
        total += len(take)
        if total >= max_chars:
            break
    return "\n".join(parts) if parts else BUILTIN_CODE_CORPUS


def _deterministic_chunk_tokens(
    namespace: str,
    chunk_idx: int,
    length: int,
    vocab: tuple[int, ...],
    corpus_tokens: tuple[int, ...] | None = None,
) -> list[int]:
    """Generate a deterministic token chunk.

    When ``corpus_tokens`` is provided (``--corpus-mode code``), writes a
    4-token unique hash salt followed by a contiguous slice of real tokenized
    code — preventing accidental cross-session prefix hits while keeping local
    token transitions realistic for speculative decoding (MTP).
    """
    digest = hashlib.sha256(f"{namespace}:{chunk_idx}".encode()).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    rng = random.Random(seed_int)
    n_vocab = len(vocab)

    if corpus_tokens and len(corpus_tokens) >= 32:
        n_corp = len(corpus_tokens)
        salt_len = min(CHUNK_SALT_TOKENS, length)
        out = [vocab[rng.randrange(n_vocab)] for _ in range(salt_len)]
        rem = length - salt_len
        if rem > 0:
            start = rng.randrange(n_corp)
            while rem > 0:
                take = min(rem, n_corp - start)
                out.extend(corpus_tokens[start : start + take])
                rem -= take
                start = 0
        return out

    return [vocab[rng.randrange(n_vocab)] for _ in range(length)]


def materialize_prompt_token_ids(
    session: SessionPlan,
    turn: TurnPlan,
    vocab: tuple[int, ...],
    global_seed: int,
    corpus_tokens: tuple[int, ...] | None = None,
) -> list[int]:
    """Generate exact-length deterministic token IDs preserving cross-turn prefixes."""
    if turn.hash_ids:
        tokens: list[int] = []
        chunk_sz = max(1, session.chunk_hash_size)
        for h in turn.hash_ids:
            rem = turn.input_tokens - len(tokens)
            if rem <= 0:
                break
            take = min(chunk_sz, rem)
            tokens.extend(
                _deterministic_chunk_tokens(
                    f"mc:{global_seed}:{h}", 0, take, vocab, corpus_tokens
                )
            )
        if len(tokens) < turn.input_tokens:
            rem = turn.input_tokens - len(tokens)
            tokens.extend(
                _deterministic_chunk_tokens(
                    f"mc_tail:{global_seed}:{session.session_id}:{turn.turn_idx}",
                    0,
                    rem,
                    vocab,
                    corpus_tokens,
                )
            )
        return tokens[: turn.input_tokens]

    tokens = []
    shared_len = (
        min(turn.input_tokens, session.shared_prefix_tokens)
        if session.shared_prefix_id
        else 0
    )
    pos = 0
    while pos < shared_len:
        take = min(TOKEN_CHUNK_SIZE, shared_len - pos)
        tokens.extend(
            _deterministic_chunk_tokens(
                f"repo:{global_seed}:{session.shared_prefix_id}",
                pos // TOKEN_CHUNK_SIZE,
                take,
                vocab,
                corpus_tokens,
            )
        )
        pos += take

    while pos < turn.input_tokens:
        chunk_id = pos // TOKEN_CHUNK_SIZE
        chunk_off = pos % TOKEN_CHUNK_SIZE
        take = min(TOKEN_CHUNK_SIZE - chunk_off, turn.input_tokens - pos)
        chunk_toks = _deterministic_chunk_tokens(
            f"sess:{global_seed}:{session.session_id}",
            chunk_id,
            TOKEN_CHUNK_SIZE,
            vocab,
            corpus_tokens,
        )
        tokens.extend(chunk_toks[chunk_off : chunk_off + take])
        pos += take

    return tokens[: turn.input_tokens]


def materialize_prompt_text(
    session: SessionPlan,
    turn: TurnPlan,
    global_seed: int,
) -> str:
    """Fallback text payload when a server does not accept integer token IDs."""
    approx_chars = turn.input_tokens * 4
    parts: list[str] = []
    pos = 0
    block_chars = 512
    shared_chars = (
        min(approx_chars, session.shared_prefix_tokens * 4)
        if session.shared_prefix_id
        else 0
    )
    while pos < approx_chars:
        ns = (
            f"repo:{global_seed}:{session.shared_prefix_id}"
            if pos < shared_chars
            else f"sess:{global_seed}:{session.session_id}"
        )
        tag = hashlib.sha256(f"{ns}:{pos // block_chars}".encode()).hexdigest()[:12]
        snippet = (
            f"def step_{tag}(state, ctx): "
            f"return state.update(tag='{tag}', idx={pos // block_chars})\n"
        )
        take = min(len(snippet), approx_chars - pos)
        parts.append(snippet[:take])
        pos += take
    return "".join(parts)


def parse_prometheus_metrics(text: str, rel_sec: float) -> MetricsSnapshot:
    """Parse key vLLM Prometheus counters/gauges without regex dependencies."""
    snap = MetricsSnapshot(rel_sec=round(rel_sec, 2))
    targets = {
        "vllm:prefix_cache_hits_total": "prefix_cache_hits",
        "vllm:prefix_cache_queries_total": "prefix_cache_queries",
        "vllm:external_prefix_cache_hits_total": "ext_prefix_cache_hits",
        "vllm:external_prefix_cache_queries_total": "ext_prefix_cache_queries",
        "vllm:num_preemptions_total": "preemptions",
        "vllm:spec_decode_num_draft_tokens_total": "spec_draft_tokens",
        "vllm:spec_decode_num_accepted_tokens_total": "spec_accepted_tokens",
        "vllm:num_requests_running": "num_requests_running",
        "vllm:num_requests_waiting": "num_requests_waiting",
        "vllm:kv_cache_usage_perc": "kv_cache_usage_perc",
        "vllm:gpu_cache_usage_perc": "kv_cache_usage_perc",
    }
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        metric_key = parts[0].split("{", 1)[0]
        attr = targets.get(metric_key)
        if attr is None:
            continue
        try:
            val = float(parts[-1])
        except ValueError:
            continue
        prev = getattr(snap, attr)
        setattr(snap, attr, val if prev is None else prev + val)
    return snap


def parse_mx_smi_and_meminfo(
    mx_smi_text: str,
    meminfo_text: str,
    rel_sec: float,
) -> GpuTelemetrySnapshot:
    """Parse ``mx-smi`` output and Linux ``/proc/meminfo`` without regex."""
    snap = GpuTelemetrySnapshot(rel_sec=round(rel_sec, 2))
    mems: list[int] = []
    temps: list[int] = []
    utils: list[float] = []

    for line in mx_smi_text.splitlines():
        if "Not Available" in line:
            snap.any_gpu_unavailable = True
        if "MiB" in line and "/" in line and "Usage" not in line:
            # Example: | 91W / 450W | 32C P0 | 858/65536 MiB | Available |
            for seg in line.split("|"):
                s = seg.strip()
                if "MiB" in s and "/" in s:
                    left = s.split("/", 1)[0].strip()
                    if left.isdigit():
                        mems.append(int(left))
                elif s.endswith("C") or "C " in s:
                    tok = s.split()[0]
                    if tok.endswith("C") and tok[:-1].isdigit():
                        temps.append(int(tok[:-1]))
        elif "%" in line and ("Disabled" in line or "Enabled" in line):
            for seg in line.split("|"):
                s = seg.strip()
                if "%" in s:
                    tok = s.split()[0]
                    if tok.endswith("%") and tok[:-1].isdigit():
                        utils.append(float(tok[:-1]))

    snap.gpu_count = len(mems)
    if mems:
        snap.max_gpu_mem_mib = max(mems)
    if temps:
        snap.max_gpu_temp_c = max(temps)
    if utils:
        snap.avg_gpu_util_pct = round(sum(utils) / len(utils), 1)

    mem_total_kb: int | None = None
    mem_avail_kb: int | None = None
    for line in meminfo_text.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                mem_total_kb = int(parts[1])
        elif line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                mem_avail_kb = int(parts[1])
    if mem_total_kb is not None and mem_avail_kb is not None:
        snap.host_ram_total_gb = round(mem_total_kb / (1024.0 * 1024.0), 2)
        snap.host_ram_used_gb = round(
            max(0, mem_total_kb - mem_avail_kb) / (1024.0 * 1024.0), 2
        )
    return snap


def summarize_plan(sessions: list[SessionPlan], cfg: SimulatorConfig) -> dict[str, Any]:
    """Produce a dry-run summary of the generated multi-user workload."""
    by_persona: dict[str, list[SessionPlan]] = defaultdict(list)
    for s in sessions:
        by_persona[s.persona].append(s)

    persona_stats: dict[str, Any] = {}
    total_turns = 0
    total_in = 0
    total_prefix = 0
    total_out = 0
    peak_kv_tokens = 0
    planned_aborts = 0
    warm_seeded_sessions = 0
    warm_seed_tokens = 0

    for p, plist in sorted(by_persona.items()):
        p_turns = [t for s in plist for t in s.turns]
        p_in = sum(t.input_tokens for t in p_turns)
        p_pref = sum(t.prefix_tokens for t in p_turns)
        p_out = sum(t.output_tokens for t in p_turns)
        p_aborts = sum(1 for t in p_turns if t.abort_after_tokens is not None)
        p_peak = sum(max(t.input_tokens for t in s.turns) for s in plist)
        p_warm = sum(1 for s in plist if s.warm_seed)
        warm_seeded_sessions += p_warm
        warm_seed_tokens += sum(s.turns[0].input_tokens for s in plist if s.warm_seed)
        total_turns += len(p_turns)
        total_in += p_in
        total_prefix += p_pref
        total_out += p_out
        peak_kv_tokens += p_peak
        planned_aborts += p_aborts
        persona_stats[p] = {
            "sessions": len(plist),
            "share_pct": round(100.0 * len(plist) / max(1, len(sessions)), 1),
            "turns": len(p_turns),
            "avg_turns_per_session": round(len(p_turns) / max(1, len(plist)), 2),
            "min_input_tokens": min(t.input_tokens for t in p_turns),
            "max_input_tokens": max(t.input_tokens for t in p_turns),
            "expected_prefix_reuse_pct": round(100.0 * p_pref / max(1, p_in), 1),
            "planned_aborts": p_aborts,
            "shared_repo_sessions": sum(1 for s in plist if s.shared_prefix_id),
            "warm_seeded_sessions": p_warm,
        }

    plan_digest = hashlib.sha256(
        json.dumps([asdict(s) for s in sessions], sort_keys=True).encode()
    ).hexdigest()[:16]

    return {
        "plan_sha256_16": plan_digest,
        "source": cfg.source,
        "mode": cfg.mode,
        "corpus_mode": cfg.corpus_mode,
        "warm_seed": cfg.warm_seed,
        "warm_seeded_sessions": warm_seeded_sessions,
        "warm_seed_tokens": warm_seed_tokens,
        "stochastic_ratio": cfg.stochastic_ratio,
        "seed": cfg.seed,
        "sessions": len(sessions),
        "total_turns": total_turns,
        "total_input_tokens": total_in,
        "total_expected_prefix_tokens": total_prefix,
        "expected_overall_prefix_reuse_pct": round(
            100.0 * total_prefix / max(1, total_in), 1
        ),
        "total_output_tokens": total_out,
        "aggregate_peak_session_kv_tokens": peak_kv_tokens,
        "planned_aborts": planned_aborts,
        "personas": persona_stats,
    }


def _agg_group(records: list[TurnRecord]) -> dict[str, Any]:
    ok = [r for r in records if r.status == "ok"]
    aborted = [r for r in records if r.status == "aborted"]
    errors = [r for r in records if r.status == "error"]
    ttfts = [r.ttft_ms for r in ok if r.ttft_ms is not None]
    tpots = [r.tpot_ms for r in ok if r.tpot_ms is not None]
    stalls = [r.max_itl_ms for r in ok if r.max_itl_ms is not None]
    decs = [r.decode_tok_s for r in ok if r.decode_tok_s is not None]
    good = sum(1 for r in ok if r.goodput_pass)
    denom = max(1, len(ok) + len(errors))
    return {
        "total": len(records),
        "ok": len(ok),
        "aborted": len(aborted),
        "errors": len(errors),
        "goodput_ok": good,
        "goodput_pct": round(100.0 * good / denom, 2),
        "ttft_p50_ms": round(percentile(ttfts, 0.50), 2) if ttfts else None,
        "ttft_p95_ms": round(percentile(ttfts, 0.95), 2) if ttfts else None,
        "ttft_max_ms": round(max(ttfts), 2) if ttfts else None,
        "tpot_p50_ms": round(percentile(tpots, 0.50), 2) if tpots else None,
        "tpot_p95_ms": round(percentile(tpots, 0.95), 2) if tpots else None,
        "max_stall_itl_p95_ms": round(percentile(stalls, 0.95), 2) if stalls else None,
        "max_stall_itl_worst_ms": round(max(stalls), 2) if stalls else None,
        "decode_tok_s_p50": round(percentile(decs, 0.50), 2) if decs else None,
    }


def summarize_recovery_probe(
    pre: dict[str, Any] | None,
    post: dict[str, Any] | None,
    cfg: SimulatorConfig,
) -> dict[str, Any]:
    """Compare pre-load vs post-drain idle calibration probes for leaks & throttling."""
    if pre is None or post is None:
        return {"status": "disabled"}

    reasons: list[str] = []
    if pre.get("status") != "ok" or post.get("status") != "ok":
        reasons.append("probe_request_failed")

    pre_dec = pre.get("short_decode_tok_s")
    post_dec = post.get("short_decode_tok_s")
    dec_ratio = (
        round(post_dec / pre_dec, 4) if pre_dec and post_dec and pre_dec > 0 else None
    )
    pre_pf = pre.get("prefill_tok_s")
    post_pf = post.get("prefill_tok_s")
    pf_ratio = round(post_pf / pre_pf, 4) if pre_pf and post_pf and pre_pf > 0 else None

    min_ratio = 1.0 - max(0.0, cfg.recovery_max_drift_pct) / 100.0
    if dec_ratio is not None and dec_ratio < min_ratio:
        reasons.append(f"decode_recovery_drift:{dec_ratio:.3f}<{min_ratio:.3f}")
    if pf_ratio is not None and pf_ratio < min_ratio:
        reasons.append(f"prefill_recovery_drift:{pf_ratio:.3f}<{min_ratio:.3f}")

    post_kv = post.get("idle_kv_cache_usage_pct")
    kv_leaked = post_kv is not None and post_kv > cfg.recovery_max_idle_kv_pct
    if kv_leaked:
        reasons.append(
            f"kv_cache_not_drained:{post_kv:.2f}%>{cfg.recovery_max_idle_kv_pct:.2f}%"
        )
    if post.get("any_gpu_unavailable"):
        reasons.append("gpu_unavailable_post_load")

    if kv_leaked:
        status = "KV_LEAK_DETECTED"
    elif reasons:
        status = "RECOVERY_DEGRADED"
    else:
        status = "PASS"

    return {
        "status": status,
        "pre": pre,
        "post": post,
        "decode_post_over_pre": dec_ratio,
        "prefill_post_over_pre": pf_ratio,
        "kv_leaked": kv_leaked,
        "max_drift_pct": cfg.recovery_max_drift_pct,
        "max_idle_kv_pct": cfg.recovery_max_idle_kv_pct,
        "reasons": reasons,
    }


def compare_with_baseline(
    report: dict[str, Any],
    baseline: dict[str, Any],
    *,
    max_regression_pct: float = 8.0,
    baseline_path: str = "",
) -> dict[str, Any]:
    """Compare current simulation summary against a golden baseline summary.json."""

    def _get_nested(obj: dict[str, Any], path: tuple[str, ...]) -> float | None:
        cur: Any = obj
        for key in path:
            if not isinstance(cur, dict) or key not in cur:
                return None
            cur = cur[key]
        if isinstance(cur, (int, float)) and not isinstance(cur, bool):
            return float(cur)
        return None

    # (metric_name, path_tuple, direction: "higher" | "lower")
    checks: list[tuple[str, tuple[str, ...], str]] = [
        ("overall.scored_output_tok_s", ("overall", "scored_output_tok_s"), "higher"),
        ("overall.ttft_p95_ms", ("overall", "ttft_p95_ms"), "lower"),
        ("overall.tpot_p50_ms", ("overall", "tpot_p50_ms"), "lower"),
        (
            "recovery.pre.short_decode_tok_s",
            ("recovery_probe", "pre", "short_decode_tok_s"),
            "higher",
        ),
        (
            "recovery.pre.prefill_tok_s",
            ("recovery_probe", "pre", "prefill_tok_s"),
            "higher",
        ),
        (
            "prometheus.spec_decode_acceptance_rate_pct",
            ("prometheus", "spec_decode_acceptance_rate_pct"),
            "higher",
        ),
    ]
    for bucket in ("cold_prefill", "warm_incremental_le_2k", "long_ctx_ge_128k"):
        checks.append(
            (
                f"bucket.{bucket}.decode_tok_s_p50",
                ("by_bucket", bucket, "decode_tok_s_p50"),
                "higher",
            )
        )
        checks.append(
            (
                f"bucket.{bucket}.ttft_p95_ms",
                ("by_bucket", bucket, "ttft_p95_ms"),
                "lower",
            )
        )

    comparisons: list[dict[str, Any]] = []
    regressions: list[dict[str, Any]] = []
    for name, path, direction in checks:
        base_val = _get_nested(baseline, path)
        cur_val = _get_nested(report, path)
        if base_val is None or cur_val is None or base_val <= 0:
            continue
        delta_pct = round(((cur_val - base_val) / base_val) * 100.0, 2)
        regressed = (
            delta_pct < -max_regression_pct
            if direction == "higher"
            else delta_pct > max_regression_pct
        )
        entry = {
            "metric": name,
            "direction": direction,
            "baseline": round(base_val, 3),
            "current": round(cur_val, 3),
            "delta_pct": delta_pct,
            "regressed": regressed,
        }
        comparisons.append(entry)
        if regressed:
            regressions.append(entry)

    return {
        "status": "REGRESSION_DETECTED" if regressions else "PASS",
        "baseline_path": baseline_path,
        "max_regression_pct": max_regression_pct,
        "checked_metrics": len(comparisons),
        "regressions": regressions,
        "comparisons": comparisons,
    }


def evaluate_release_gate(
    report: dict[str, Any], cfg: SimulatorConfig
) -> dict[str, Any]:
    """Evaluate hard production/release pass-fail criteria on a simulation report."""
    failures: list[str] = []

    canary = report.get("accuracy_canary") or {}
    if canary.get("status") in ("DRIFT_DETECTED", "POST_MISMATCH"):
        failures.append(f"accuracy_canary={canary.get('status')}")

    gpu_tel = report.get("gpu_telemetry") or {}
    if gpu_tel.get("any_gpu_unavailable"):
        failures.append("gpu_unavailable_detected")

    prom = report.get("prometheus") or {}
    preempt = prom.get("preemptions_delta")
    if preempt is not None and int(preempt) > cfg.max_preemptions:
        failures.append(f"preemptions={preempt}>{cfg.max_preemptions}")

    ov = report.get("overall") or {}
    tot_non_abort = int(ov.get("ok", 0)) + int(ov.get("errors", 0))
    if tot_non_abort > 0:
        err_pct = 100.0 * int(ov.get("errors", 0)) / tot_non_abort
        if err_pct > cfg.max_error_rate_pct:
            failures.append(f"error_rate={err_pct:.2f}%>{cfg.max_error_rate_pct:.2f}%")

    rec = report.get("recovery_probe") or {}
    if rec.get("status") not in (None, "disabled", "PASS"):
        failures.append(f"recovery_probe={rec.get('status')}")

    bdiff = report.get("baseline_diff") or {}
    if bdiff.get("status") == "REGRESSION_DETECTED":
        names = [r["metric"] for r in bdiff.get("regressions", [])]
        failures.append(f"baseline_regressions={','.join(names)}")

    return {
        "status": "FAIL" if failures else "PASS",
        "failures": failures,
    }


def compute_report(
    records: list[TurnRecord],
    metrics: list[MetricsSnapshot],
    wall_sec: float,
    cfg: SimulatorConfig,
    *,
    warm_seed_stats: dict[str, Any] | None = None,
    canaries: list[CanaryProbeResult] | None = None,
    gpu_telemetry: list[GpuTelemetrySnapshot] | None = None,
    recovery_probe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute phase-separated Goodput, persona/bucket stats, windows, and health."""
    scored_records = [r for r in records if r.phase == "scored"]
    drain_records = [r for r in records if r.phase == "drain"]
    live_records = scored_records + drain_records

    scored_window_sec = (
        min(wall_sec, cfg.duration_sec) if cfg.duration_sec > 0 else wall_sec
    )
    drain_sec = max(0.0, wall_sec - scored_window_sec) if cfg.duration_sec > 0 else 0.0

    # Primary metrics focus on scored-window completions; drain is reported separately
    primary_pool = scored_records if scored_records else live_records
    overall = _agg_group(primary_pool)
    scored_out_toks = sum(r.actual_output_tokens for r in scored_records)
    total_live_out_toks = sum(r.actual_output_tokens for r in live_records)
    overall["scored_window_sec"] = round(scored_window_sec, 2)
    overall["drain_sec"] = round(drain_sec, 2)
    overall["wall_sec"] = round(wall_sec, 2)
    overall["drain_requests"] = len(drain_records)
    overall["goodput_req_per_sec"] = round(
        overall["goodput_ok"] / max(1e-6, scored_window_sec), 3
    )
    overall["scored_output_tok_s"] = round(
        scored_out_toks / max(1e-6, scored_window_sec), 2
    )
    overall["aggregate_output_tok_s"] = round(
        total_live_out_toks / max(1e-6, wall_sec), 2
    )
    overall["peak_active_streams"] = max(
        (r.active_streams_at_send for r in live_records), default=0
    )

    by_persona: dict[str, list[TurnRecord]] = defaultdict(list)
    by_bucket: dict[str, list[TurnRecord]] = defaultdict(list)
    for r in live_records:
        by_persona[r.persona].append(r)
        by_bucket[r.bucket].append(r)

    # Time-series stability windows strictly over the scored window
    win_sec = max(1.0, cfg.window_sec)
    win_map: dict[int, list[TurnRecord]] = defaultdict(list)
    for r in primary_pool:
        w_idx = int(max(0.0, r.end_rel_sec) // win_sec)
        win_map[w_idx].append(r)

    windows: list[dict[str, Any]] = []
    for w_idx in sorted(win_map):
        w_recs = win_map[w_idx]
        w_summary = _agg_group(w_recs)
        w_summary["window_idx"] = w_idx
        w_summary["start_sec"] = round(w_idx * win_sec, 1)
        w_summary["end_sec"] = round((w_idx + 1) * win_sec, 1)
        w_summary["output_tok_s"] = round(
            sum(r.actual_output_tokens for r in w_recs) / win_sec, 2
        )
        windows.append(w_summary)

    degradation: dict[str, Any] = {"status": "insufficient_windows"}
    valid_wins = [w for w in windows if w["tpot_p50_ms"] is not None]
    if len(valid_wins) >= 2:
        mid = len(valid_wins) // 2
        early_tpot = statistics.median(w["tpot_p50_ms"] for w in valid_wins[:mid])
        late_tpot = statistics.median(w["tpot_p50_ms"] for w in valid_wins[mid:])
        early_ttft95 = statistics.median(
            w["ttft_p95_ms"] for w in valid_wins[:mid] if w["ttft_p95_ms"] is not None
        )
        late_ttft95 = statistics.median(
            w["ttft_p95_ms"] for w in valid_wins[mid:] if w["ttft_p95_ms"] is not None
        )
        tpot_ratio = late_tpot / max(1e-6, early_tpot)
        ttft_ratio = late_ttft95 / max(1e-6, early_ttft95)
        degraded = tpot_ratio > 1.25 or ttft_ratio > 1.50
        degradation = {
            "status": "DEGRADED" if degraded else "STABLE",
            "early_tpot_p50_ms": round(early_tpot, 2),
            "late_tpot_p50_ms": round(late_tpot, 2),
            "tpot_late_over_early": round(tpot_ratio, 3),
            "early_ttft_p95_ms": round(early_ttft95, 2),
            "late_ttft_p95_ms": round(late_ttft95, 2),
            "ttft95_late_over_early": round(ttft_ratio, 3),
        }

    # Prometheus /metrics deltas (first sample is taken AFTER warm_seed!)
    prom_summary: dict[str, Any] = {}
    if len(metrics) >= 2:
        first, last = metrics[0], metrics[-1]

        def _delta(attr: str) -> float | None:
            a, b = getattr(first, attr), getattr(last, attr)
            if a is None or b is None:
                return None
            return max(0.0, b - a)

        d_hits = _delta("prefix_cache_hits")
        d_queries = _delta("prefix_cache_queries")
        d_ext_hits = _delta("ext_prefix_cache_hits")
        d_ext_queries = _delta("ext_prefix_cache_queries")
        d_preempt = _delta("preemptions")
        d_draft = _delta("spec_draft_tokens")
        d_acc = _delta("spec_accepted_tokens")
        prom_summary = {
            "samples": len(metrics),
            "prefix_cache_hit_rate_pct": (
                round(100.0 * d_hits / d_queries, 2)
                if d_hits is not None and d_queries and d_queries > 0
                else None
            ),
            "external_prefix_cache_hit_rate_pct": (
                round(100.0 * d_ext_hits / d_ext_queries, 2)
                if d_ext_hits is not None and d_ext_queries and d_ext_queries > 0
                else None
            ),
            "preemptions_delta": (
                int(round(d_preempt)) if d_preempt is not None else None
            ),
            "spec_decode_acceptance_rate_pct": (
                round(100.0 * d_acc / d_draft, 2)
                if d_acc is not None and d_draft and d_draft > 0
                else None
            ),
            "peak_running_requests": max(
                (
                    m.num_requests_running
                    for m in metrics
                    if m.num_requests_running is not None
                ),
                default=None,
            ),
            "peak_waiting_requests": max(
                (
                    m.num_requests_waiting
                    for m in metrics
                    if m.num_requests_waiting is not None
                ),
                default=None,
            ),
            "peak_kv_cache_usage_pct": (
                round(
                    100.0
                    * max(
                        m.kv_cache_usage_perc
                        for m in metrics
                        if m.kv_cache_usage_perc is not None
                    ),
                    2,
                )
                if any(m.kv_cache_usage_perc is not None for m in metrics)
                else None
            ),
        }

    canary_summary: dict[str, Any] = {"status": "disabled"}
    if canaries:
        baseline = next((c for c in canaries if c.phase == "baseline"), None)
        post = next((c for c in canaries if c.phase == "post"), None)
        checks = [c for c in canaries if c.phase != "baseline"]
        exact_matched = sum(
            1 for c in checks if c.status == "ok" and c.matched_baseline
        )
        answer_passed = sum(1 for c in checks if c.status == "ok" and c.answer_ok)
        answer_wrong = sum(1 for c in checks if c.status == "ok" and not c.answer_ok)
        probe_errors = sum(1 for c in checks if c.status != "ok")
        post_exact = bool(
            post is not None and post.status == "ok" and post.matched_baseline
        )
        if answer_wrong > 0:
            status = "DRIFT_DETECTED"
        elif post is not None and not post_exact:
            status = "POST_MISMATCH"
        elif probe_errors > 0:
            status = "TIMEOUT_UNDER_LOAD"
        else:
            status = "PASS"
        canary_summary = {
            "status": status,
            "baseline_sha256_12": baseline.sha256_12 if baseline else "",
            "checks": len(checks),
            "answer_passed": answer_passed,
            "answer_wrong": answer_wrong,
            "probe_errors": probe_errors,
            "exact_sha_matched": exact_matched,
            "post_bit_exact": post_exact if post is not None else None,
            "ttft_p95_ms": (
                round(
                    percentile(
                        [c.ttft_ms for c in checks if c.ttft_ms is not None], 0.95
                    )
                    or 0.0,
                    2,
                )
                if any(c.ttft_ms is not None for c in checks)
                else None
            ),
        }

    telemetry_summary: dict[str, Any] = {}
    if gpu_telemetry:
        mems = [
            g.max_gpu_mem_mib for g in gpu_telemetry if g.max_gpu_mem_mib is not None
        ]
        temps = [
            g.max_gpu_temp_c for g in gpu_telemetry if g.max_gpu_temp_c is not None
        ]
        rams = [
            g.host_ram_used_gb for g in gpu_telemetry if g.host_ram_used_gb is not None
        ]
        telemetry_summary = {
            "samples": len(gpu_telemetry),
            "peak_gpu_mem_mib": max(mems) if mems else None,
            "peak_gpu_temp_c": max(temps) if temps else None,
            "peak_host_ram_used_gb": max(rams) if rams else None,
            "any_gpu_unavailable": any(g.any_gpu_unavailable for g in gpu_telemetry),
        }

    return {
        "overall": overall,
        "warm_seed": warm_seed_stats or {},
        "by_persona": {k: _agg_group(v) for k, v in sorted(by_persona.items())},
        "by_bucket": {k: _agg_group(v) for k, v in sorted(by_bucket.items())},
        "windows": windows,
        "degradation": degradation,
        "accuracy_canary": canary_summary,
        "prometheus": prom_summary,
        "gpu_telemetry": telemetry_summary,
        "recovery_probe": recovery_probe or {"status": "disabled"},
    }


async def _fetch_tokenized_corpus(
    session: Any,
    cfg: SimulatorConfig,
    headers: dict[str, str],
) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
    """Query vLLM /tokenize once to collect a real code token stream & safe vocab."""
    corpus_text = load_corpus_text(cfg.corpus_dir)
    url = cfg.base_url.rstrip("/") + "/tokenize"
    payload = {"model": cfg.model, "prompt": corpus_text, "add_special_tokens": False}
    try:
        async with session.post(url, json=payload, headers=headers, timeout=30) as resp:
            if resp.status == 200:
                data = await resp.json()
                toks = tuple(int(t) for t in data.get("tokens", []) if int(t) >= 0)
                unique = tuple(sorted(set(toks)))
                if len(unique) >= 16:
                    corpus = toks if cfg.corpus_mode == "code" else None
                    return unique, corpus
    except Exception:
        pass
    return DEFAULT_SAFE_VOCAB, None


async def _detect_model_name(
    session: Any,
    cfg: SimulatorConfig,
    headers: dict[str, str],
) -> str:
    if cfg.model:
        return cfg.model
    url = cfg.base_url.rstrip("/") + "/v1/models"
    async with session.get(url, headers=headers, timeout=15) as resp:
        resp.raise_for_status()
        data = await resp.json()
        models = data.get("data") or []
        if not models:
            raise RuntimeError(f"No served models returned by {url}")
        return str(models[0]["id"])


async def _scrape_metrics_once(
    session: Any,
    cfg: SimulatorConfig,
    t0: float,
) -> MetricsSnapshot | None:
    url = cfg.base_url.rstrip("/") + "/metrics"
    try:
        async with session.get(url, timeout=10) as resp:
            if resp.status == 200:
                text = await resp.text()
                return parse_prometheus_metrics(text, time.perf_counter() - t0)
    except Exception:
        return None
    return None


async def _sample_gpu_telemetry_once(t0: float) -> GpuTelemetrySnapshot | None:
    mx_text = ""
    try:
        proc = await asyncio.create_subprocess_exec(
            "mx-smi",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        if proc.returncode == 0:
            mx_text = stdout.decode("utf-8", errors="replace")
    except Exception:
        pass

    mem_text = ""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            mem_text = meminfo.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            pass

    if not mx_text and not mem_text:
        return None
    return parse_mx_smi_and_meminfo(mx_text, mem_text, time.perf_counter() - t0)


class MultiUserSimulator:
    """Runs virtual user actors against an OpenAI-compatible vLLM endpoint."""

    def __init__(
        self, cfg: SimulatorConfig, initial_sessions: list[SessionPlan]
    ) -> None:
        self.cfg = cfg
        self.initial_sessions = initial_sessions
        self.records: list[TurnRecord] = []
        self.metrics: list[MetricsSnapshot] = []
        self.telemetry: list[GpuTelemetrySnapshot] = []
        self.canaries: list[CanaryProbeResult] = []
        self._active_streams: int = 0
        self._in_flight_sem = asyncio.Semaphore(max(1, cfg.max_in_flight))
        self._session_counter = len(initial_sessions)
        self._rng = random.Random(cfg.seed + 99991)

    async def _run_canary_probe(
        self,
        http: Any,
        headers: dict[str, str],
        model_name: str,
        phase: str,
        t0: float,
        baseline_sha: str,
    ) -> CanaryProbeResult:
        url = self.cfg.base_url.rstrip("/") + "/v1/completions"
        payload = {
            "model": model_name,
            "prompt": self.cfg.canary_prompt,
            "max_tokens": self.cfg.canary_max_tokens,
            "temperature": 0.0,
            "stream": True,
            "ignore_eos": False,
        }
        t_send = time.perf_counter()
        t_first: float | None = None
        parts: list[str] = []
        out_toks = 0
        status = "ok"
        err = ""
        try:
            async with http.post(
                url, json=payload, headers=headers, timeout=60.0
            ) as resp:
                if resp.status != 200:
                    status = "error"
                    err = f"HTTP {resp.status}"
                else:
                    async for raw_line in resp.content:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data: "):
                            continue
                        data_s = line[6:]
                        if data_s == "[DONE]":
                            break
                        obj = json.loads(data_s)
                        choices = obj.get("choices") or []
                        if choices:
                            txt = choices[0].get("text") or ""
                            if txt:
                                if t_first is None:
                                    t_first = time.perf_counter()
                                parts.append(txt)
                                out_toks += 1
        except Exception as exc:
            status = "error"
            err = f"{type(exc).__name__}: {exc}"

        full_text = "".join(parts)
        sha = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:12]
        matched = status == "ok" and (not baseline_sha or sha == baseline_sha)
        expected = self.cfg.canary_expected_substring
        answer_ok = status == "ok" and (not expected or expected in full_text)
        res = CanaryProbeResult(
            rel_sec=round(max(0.0, t_send - t0), 2),
            phase=phase,
            status=status,
            sha256_12=sha,
            matched_baseline=matched,
            answer_ok=answer_ok,
            ttft_ms=round((t_first - t_send) * 1000.0, 2)
            if t_first is not None
            else None,
            out_tokens=out_toks,
            preview=full_text[:80],
            error=err,
        )
        self.canaries.append(res)
        return res

    async def _run_idle_calibration_probe(
        self,
        http: Any,
        headers: dict[str, str],
        model_name: str,
        vocab: tuple[int, ...],
        corpus_tokens: tuple[int, ...] | None,
        phase: str,
        t0: float,
    ) -> dict[str, Any]:
        """Run isolated C=1 short-decode & prefill calibration probes while idle."""
        # Scrape idle KV cache BEFORE firing calibration requests so async
        # Mooncake saves from the calibration prefill do not look like a leak.
        m_snap = await _scrape_metrics_once(http, self.cfg, t0)
        g_snap = (
            await _sample_gpu_telemetry_once(t0) if self.cfg.gpu_telemetry else None
        )
        url = self.cfg.base_url.rstrip("/") + "/v1/completions"

        async def _call(
            prompt: Any, max_tokens: int
        ) -> tuple[str, float | None, float | None, int, str]:
            payload = {
                "model": model_name,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": True,
                "ignore_eos": True,
                "stream_options": {"include_usage": True},
            }
            t_send = time.perf_counter()
            t_first: float | None = None
            chunks = 0
            actual_out = 0
            try:
                async with http.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=min(180.0, self.cfg.request_timeout_sec),
                ) as resp:
                    if resp.status != 200:
                        return "error", None, None, 0, f"HTTP {resp.status}"
                    async for raw_line in resp.content:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data: "):
                            continue
                        data_s = line[6:]
                        if data_s == "[DONE]":
                            break
                        obj = json.loads(data_s)
                        usage = obj.get("usage")
                        if isinstance(usage, dict) and usage.get("completion_tokens"):
                            actual_out = int(usage["completion_tokens"])
                        choices = obj.get("choices") or []
                        if choices and (choices[0].get("text") or ""):
                            if t_first is None:
                                t_first = time.perf_counter()
                            chunks += 1
            except Exception as exc:
                return "error", None, None, 0, f"{type(exc).__name__}: {exc}"
            t_end = time.perf_counter()
            if t_first is None:
                return "error", None, None, 0, "no_tokens"
            out_n = actual_out or chunks
            ttft_ms = (t_first - t_send) * 1000.0
            dec_s = max(1e-6, t_end - t_first)
            dec_tok_s = (out_n - 1) / dec_s if out_n > 1 else None
            return "ok", ttft_ms, dec_tok_s, out_n, ""

        # Identical structured prompt for pre/post decode keeps MTP acceptance stable.
        dec_prompt = (
            "Write a clean Python implementation of iterative merge sort with "
            "type annotations and inline comments:\n\n"
            "def merge_sort(items: list[int]) -> list[int]:\n"
        )
        st_d, d_ttft, d_tok_s, d_out, d_err = await _call(
            dec_prompt, max(4, self.cfg.recovery_decode_tokens)
        )
        pf_len = max(
            256, min(self.cfg.recovery_prefill_tokens, self.cfg.max_context_tokens - 64)
        )
        pf_toks = _deterministic_chunk_tokens(
            f"calib:{self.cfg.seed}:{phase}:pf:{time.time_ns()}",
            0,
            pf_len,
            vocab,
            corpus_tokens,
        )
        st_p, p_ttft, _, _, p_err = await _call(pf_toks, 1)
        pf_tok_s = (
            round(pf_len / (p_ttft / 1000.0), 2)
            if st_p == "ok" and p_ttft and p_ttft > 0
            else None
        )
        ok = st_d == "ok" and st_p == "ok"
        return {
            "phase": phase,
            "status": "ok" if ok else "error",
            "short_decode_ttft_ms": round(d_ttft, 2) if d_ttft is not None else None,
            "short_decode_tok_s": round(d_tok_s, 2) if d_tok_s is not None else None,
            "short_decode_tokens": d_out,
            "prefill_tokens": pf_len,
            "prefill_ttft_ms": round(p_ttft, 2) if p_ttft is not None else None,
            "prefill_tok_s": pf_tok_s,
            "idle_kv_cache_usage_pct": (
                round(m_snap.kv_cache_usage_perc * 100.0, 3)
                if m_snap is not None and m_snap.kv_cache_usage_perc is not None
                else None
            ),
            "idle_gpu_mem_mib": g_snap.max_gpu_mem_mib if g_snap is not None else None,
            "idle_host_ram_used_gb": (
                g_snap.host_ram_used_gb if g_snap is not None else None
            ),
            "any_gpu_unavailable": (
                g_snap.any_gpu_unavailable if g_snap is not None else False
            ),
            "error": "; ".join(e for e in (d_err, p_err) if e),
        }

    async def _execute_turn(
        self,
        http: Any,
        headers: dict[str, str],
        model_name: str,
        vocab: tuple[int, ...],
        corpus_tokens: tuple[int, ...] | None,
        session_plan: SessionPlan,
        turn: TurnPlan,
        t0: float,
        *,
        override_phase: str | None = None,
        override_max_tokens: int | None = None,
    ) -> TurnRecord:
        if self.cfg.payload_mode == "token_ids":
            prompt: Any = materialize_prompt_token_ids(
                session_plan, turn, vocab, self.cfg.seed, corpus_tokens
            )
        else:
            prompt = materialize_prompt_text(session_plan, turn, self.cfg.seed)

        max_toks = (
            override_max_tokens
            if override_max_tokens is not None
            else turn.output_tokens
        )
        temp = (
            self.cfg.stochastic_temperature
            if turn.stochastic and override_phase != "warm_seed"
            else self.cfg.temperature
        )
        payload: dict[str, Any] = {
            "model": model_name,
            "prompt": prompt,
            "max_tokens": max_toks,
            "temperature": temp,
            "stream": True,
            "ignore_eos": True,
            "stream_options": {"include_usage": True},
        }
        if turn.stochastic and override_phase != "warm_seed":
            payload["top_p"] = self.cfg.stochastic_top_p

        req_priority = compute_request_priority(turn, self.cfg.priority_mode)
        if req_priority is not None and override_phase != "warm_seed":
            payload["priority"] = req_priority

        url = self.cfg.base_url.rstrip("/") + "/v1/completions"
        ttft_budget = compute_ttft_budget_ms(
            turn.new_tokens,
            self.cfg.ttft_short_budget_ms,
            self.cfg.ttft_prefill_tok_per_ms,
        )

        async with self._in_flight_sem:
            self._active_streams += 1
            active_at_send = self._active_streams
            t_send = time.perf_counter()
            t_first: float | None = None
            chunk_times: list[float] = []
            streamed_chunks = 0
            actual_in = turn.input_tokens
            actual_out = 0
            status = "ok"
            err_msg = ""

            try:
                async with http.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=self.cfg.request_timeout_sec,
                ) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        status = "error"
                        err_msg = f"HTTP {resp.status}: {body[:200]}"
                    else:
                        async for raw_line in resp.content:
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if not line.startswith("data: "):
                                continue
                            data_s = line[6:]
                            if data_s == "[DONE]":
                                break
                            obj = json.loads(data_s)
                            usage = obj.get("usage")
                            if usage:
                                if usage.get("prompt_tokens") is not None:
                                    actual_in = int(usage["prompt_tokens"])
                                if usage.get("completion_tokens") is not None:
                                    actual_out = int(usage["completion_tokens"])
                            choices = obj.get("choices") or []
                            if choices:
                                txt = choices[0].get("text") or ""
                                if txt:
                                    now = time.perf_counter()
                                    if t_first is None:
                                        t_first = now
                                    chunk_times.append(now)
                                    streamed_chunks += 1
                                    if (
                                        override_phase != "warm_seed"
                                        and turn.abort_after_tokens is not None
                                        and streamed_chunks >= turn.abort_after_tokens
                                    ):
                                        status = "aborted"
                                        actual_out = max(actual_out, streamed_chunks)
                                        resp.close()
                                        break
            except asyncio.CancelledError:
                status = "aborted"
                raise
            except Exception as exc:
                status = "error"
                err_msg = f"{type(exc).__name__}: {exc}"
            finally:
                t_end = time.perf_counter()
                self._active_streams -= 1

        if actual_out == 0 and streamed_chunks > 0:
            actual_out = streamed_chunks
        ttft_ms = (t_first - t_send) * 1000.0 if t_first is not None else None
        itls_ms = [
            (chunk_times[i] - chunk_times[i - 1]) * 1000.0
            for i in range(1, len(chunk_times))
        ]
        max_itl_ms = max(itls_ms) if itls_ms else None
        tpot_ms: float | None = None
        decode_tok_s: float | None = None
        if t_first is not None and actual_out > 1:
            dec_s = max(1e-6, t_end - t_first)
            tpot_ms = (dec_s * 1000.0) / (actual_out - 1)
            decode_tok_s = (actual_out - 1) / dec_s

        send_rel = round(t_send - t0, 3)
        end_rel = round(t_end - t0, 3)
        if override_phase is not None:
            phase = override_phase
        elif self.cfg.duration_sec > 0 and end_rel > self.cfg.duration_sec:
            phase = "drain"
        else:
            phase = "scored"

        goodput_pass = (
            status == "ok"
            and ttft_ms is not None
            and ttft_ms <= ttft_budget
            and (tpot_ms is None or tpot_ms <= self.cfg.tpot_budget_ms)
        )

        rec = TurnRecord(
            session_id=session_plan.session_id,
            persona=session_plan.persona,
            turn_idx=turn.turn_idx,
            bucket=turn.traffic_bucket,
            phase=phase,
            planned_input_tokens=turn.input_tokens,
            planned_prefix_tokens=turn.prefix_tokens,
            planned_new_tokens=turn.new_tokens,
            planned_output_tokens=max_toks,
            actual_input_tokens=actual_in,
            actual_output_tokens=actual_out,
            status=status,
            send_rel_sec=send_rel,
            end_rel_sec=end_rel,
            ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
            tpot_ms=round(tpot_ms, 2) if tpot_ms is not None else None,
            max_itl_ms=round(max_itl_ms, 2) if max_itl_ms is not None else None,
            decode_tok_s=round(decode_tok_s, 2) if decode_tok_s is not None else None,
            active_streams_at_send=active_at_send,
            goodput_pass=goodput_pass,
            ttft_budget_ms=round(ttft_budget, 2),
            tpot_budget_ms=self.cfg.tpot_budget_ms,
            stochastic=turn.stochastic,
            error=err_msg,
        )
        self.records.append(rec)
        return rec

    async def _run_warm_seed_phase(
        self,
        http: Any,
        headers: dict[str, str],
        model_name: str,
        vocab: tuple[int, ...],
        corpus_tokens: tuple[int, ...] | None,
    ) -> dict[str, Any]:
        seed_sessions = [s for s in self.initial_sessions if s.warm_seed]
        if not seed_sessions:
            return {"enabled": False, "seeded_sessions": 0}
        t_start = time.perf_counter()
        sem = asyncio.Semaphore(max(1, self.cfg.warm_seed_concurrency))

        async def _seed_one(s: SessionPlan) -> TurnRecord:
            async with sem:
                return await self._execute_turn(
                    http,
                    headers,
                    model_name,
                    vocab,
                    corpus_tokens,
                    s,
                    s.turns[0],
                    t_start,
                    override_phase="warm_seed",
                    override_max_tokens=1,
                )

        recs = await asyncio.gather(*(_seed_one(s) for s in seed_sessions))
        wall = time.perf_counter() - t_start
        return {
            "enabled": True,
            "seeded_sessions": len(seed_sessions),
            "ok": sum(1 for r in recs if r.status == "ok"),
            "errors": sum(1 for r in recs if r.status != "ok"),
            "seeded_tokens": sum(r.actual_input_tokens for r in recs),
            "wall_sec": round(wall, 2),
        }

    async def _run_session_ordered(
        self,
        http: Any,
        headers: dict[str, str],
        model_name: str,
        vocab: tuple[int, ...],
        corpus_tokens: tuple[int, ...] | None,
        session_plan: SessionPlan,
        t0: float,
        deadline: float | None,
        *,
        start_turn_idx: int = 0,
    ) -> None:
        scale = max(1e-3, self.cfg.time_scale)
        delay = session_plan.start_offset_sec / scale
        if delay > 0:
            await asyncio.sleep(delay)

        for turn in session_plan.turns[start_turn_idx:]:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            if turn.pause_before_sec > 0 and turn.turn_idx > start_turn_idx:
                pause = turn.pause_before_sec / scale
                if deadline is not None:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        break
                    pause = min(pause, rem)
                await asyncio.sleep(pause)
            if deadline is not None and time.perf_counter() >= deadline:
                break
            rec = await self._execute_turn(
                http, headers, model_name, vocab, corpus_tokens, session_plan, turn, t0
            )
            if rec.status == "aborted":
                break

    async def _run_closed_user_loop(
        self,
        http: Any,
        headers: dict[str, str],
        model_name: str,
        vocab: tuple[int, ...],
        corpus_tokens: tuple[int, ...] | None,
        first_plan: SessionPlan,
        t0: float,
        deadline: float | None,
    ) -> None:
        plan = first_plan
        first_start_turn = 1 if plan.warm_seed else 0
        while True:
            await self._run_session_ordered(
                http,
                headers,
                model_name,
                vocab,
                corpus_tokens,
                plan,
                t0,
                deadline,
                start_turn_idx=first_start_turn,
            )
            first_start_turn = 0
            if (
                self.cfg.source != "synthetic"
                or deadline is None
                or time.perf_counter() >= deadline
            ):
                break
            idle = self._rng.uniform(1.0, 5.0) / max(1e-3, self.cfg.time_scale)
            if time.perf_counter() + idle >= deadline:
                break
            await asyncio.sleep(idle)
            idx = self._session_counter
            self._session_counter += 1
            persona = _sample_persona(self._rng, self.cfg.persona_weights)
            plan = generate_synthetic_session(idx, persona, 0.0, self._rng, self.cfg)

    async def _run_session_open_loop(
        self,
        http: Any,
        headers: dict[str, str],
        model_name: str,
        vocab: tuple[int, ...],
        corpus_tokens: tuple[int, ...] | None,
        session_plan: SessionPlan,
        t0: float,
        deadline: float | None,
    ) -> None:
        # For synthetic multi-turn sessions (no explicit per-turn timestamps),
        # open-loop governs *session arrival* (Poisson + burst waves) while
        # turns within a single user session stay causal (Turn k+1 waits for
        # Turn k + user think pause). Trace sessions with explicit
        # ``scheduled_offset_sec`` fire strictly on their replay timestamps.
        if all(t.scheduled_offset_sec is None for t in session_plan.turns):
            await self._run_session_ordered(
                http,
                headers,
                model_name,
                vocab,
                corpus_tokens,
                session_plan,
                t0,
                deadline,
            )
            return

        scale = max(1e-3, self.cfg.time_scale)
        base_delay = session_plan.start_offset_sec / scale
        tasks: list[asyncio.Task[TurnRecord | None]] = []
        cum_pause = 0.0
        for turn in session_plan.turns:
            if turn.scheduled_offset_sec is not None:
                fire_at = base_delay + turn.scheduled_offset_sec / scale
            else:
                cum_pause += turn.pause_before_sec / scale
                fire_at = base_delay + cum_pause

            async def _delayed(
                t_plan: TurnPlan = turn, target_rel: float = fire_at
            ) -> TurnRecord | None:
                wait = (t0 + target_rel) - time.perf_counter()
                if wait > 0:
                    await asyncio.sleep(wait)
                if deadline is not None and time.perf_counter() >= deadline:
                    return None
                return await self._execute_turn(
                    http,
                    headers,
                    model_name,
                    vocab,
                    corpus_tokens,
                    session_plan,
                    t_plan,
                    t0,
                )

            tasks.append(asyncio.create_task(_delayed()))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def run(self) -> dict[str, Any]:
        if aiohttp is None:
            raise RuntimeError("aiohttp is required to run live traffic simulation")
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"

        connector = aiohttp.TCPConnector(limit=max(64, self.cfg.max_in_flight * 2))
        async with aiohttp.ClientSession(connector=connector) as http:
            model_name = await _detect_model_name(http, self.cfg, headers)
            vocab, corpus_tokens = (
                await _fetch_tokenized_corpus(http, self.cfg, headers)
                if self.cfg.payload_mode == "token_ids"
                else (DEFAULT_SAFE_VOCAB, None)
            )

            # 1. Optional pre-load idle calibration probe (before warm_seed/traffic)
            pre_calib: dict[str, Any] | None = None
            if self.cfg.recovery_probe:
                pre_calib = await self._run_idle_calibration_probe(
                    http,
                    headers,
                    model_name,
                    vocab,
                    corpus_tokens,
                    "pre",
                    time.perf_counter(),
                )

            # 2. Optional baseline accuracy canary probe BEFORE traffic starts
            baseline_sha = ""
            if self.cfg.accuracy_probe_interval_sec > 0:
                base_probe = await self._run_canary_probe(
                    http, headers, model_name, "baseline", time.perf_counter(), ""
                )
                baseline_sha = base_probe.sha256_12

            # 3. Optional unscored --warm-seed phase
            warm_stats = await self._run_warm_seed_phase(
                http, headers, model_name, vocab, corpus_tokens
            )

            # 3. Start timed steady-state window
            t0 = time.perf_counter()
            deadline = t0 + self.cfg.duration_sec if self.cfg.duration_sec > 0 else None

            first_snap = await _scrape_metrics_once(http, self.cfg, t0)
            if first_snap is not None:
                self.metrics.append(first_snap)
            if self.cfg.gpu_telemetry:
                g0 = await _sample_gpu_telemetry_once(t0)
                if g0 is not None:
                    self.telemetry.append(g0)

            stop_bg = asyncio.Event()

            async def _metrics_bg() -> None:
                while not stop_bg.is_set():
                    try:
                        await asyncio.wait_for(
                            stop_bg.wait(), timeout=self.cfg.metrics_interval_sec
                        )
                    except asyncio.TimeoutError:
                        snap = await _scrape_metrics_once(http, self.cfg, t0)
                        if snap is not None:
                            self.metrics.append(snap)
                        if self.cfg.gpu_telemetry:
                            gs = await _sample_gpu_telemetry_once(t0)
                            if gs is not None:
                                self.telemetry.append(gs)

            async def _canary_bg() -> None:
                if self.cfg.accuracy_probe_interval_sec <= 0:
                    return
                while not stop_bg.is_set():
                    try:
                        await asyncio.wait_for(
                            stop_bg.wait(), timeout=self.cfg.accuracy_probe_interval_sec
                        )
                    except asyncio.TimeoutError:
                        await self._run_canary_probe(
                            http, headers, model_name, "load", t0, baseline_sha
                        )

            bg_tasks = [
                asyncio.create_task(_metrics_bg()),
                asyncio.create_task(_canary_bg()),
            ]
            try:
                if self.cfg.mode == "open":
                    coros = [
                        self._run_session_open_loop(
                            http,
                            headers,
                            model_name,
                            vocab,
                            corpus_tokens,
                            s,
                            t0,
                            deadline,
                        )
                        for s in self.initial_sessions
                    ]
                else:
                    coros = [
                        self._run_closed_user_loop(
                            http,
                            headers,
                            model_name,
                            vocab,
                            corpus_tokens,
                            s,
                            t0,
                            deadline,
                        )
                        for s in self.initial_sessions
                    ]
                await asyncio.gather(*coros)
            finally:
                stop_bg.set()
                await asyncio.gather(*bg_tasks, return_exceptions=True)

            end_snap = await _scrape_metrics_once(http, self.cfg, t0)
            if end_snap is not None:
                self.metrics.append(end_snap)
            if self.cfg.gpu_telemetry:
                g_end = await _sample_gpu_telemetry_once(t0)
                if g_end is not None:
                    self.telemetry.append(g_end)
            if self.cfg.accuracy_probe_interval_sec > 0:
                await self._run_canary_probe(
                    http, headers, model_name, "post", t0, baseline_sha
                )
            wall_sec = time.perf_counter() - t0

            post_calib: dict[str, Any] | None = None
            if self.cfg.recovery_probe:
                if self.cfg.recovery_settle_sec > 0:
                    await asyncio.sleep(self.cfg.recovery_settle_sec)
                post_calib = await self._run_idle_calibration_probe(
                    http, headers, model_name, vocab, corpus_tokens, "post", t0
                )

        recovery_summary = summarize_recovery_probe(pre_calib, post_calib, self.cfg)
        report = compute_report(
            self.records,
            self.metrics,
            wall_sec,
            self.cfg,
            warm_seed_stats=warm_stats,
            canaries=self.canaries,
            gpu_telemetry=self.telemetry,
            recovery_probe=recovery_summary,
        )
        report["model"] = model_name
        report["vocab_size_used"] = len(vocab)
        report["corpus_tokens_used"] = len(corpus_tokens) if corpus_tokens else 0
        return report


def write_artifacts(
    output_dir: Path,
    sessions: list[SessionPlan],
    records: list[TurnRecord],
    metrics: list[MetricsSnapshot],
    report: dict[str, Any],
    *,
    canaries: list[CanaryProbeResult] | None = None,
    telemetry: list[GpuTelemetrySnapshot] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "plan.json").write_text(
        json.dumps([asdict(s) for s in sessions], indent=2), encoding="utf-8"
    )
    with (output_dir / "requests.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r)) + "\n")
    with (output_dir / "metrics.jsonl").open("w", encoding="utf-8") as f:
        for m in metrics:
            f.write(json.dumps(asdict(m)) + "\n")
    with (output_dir / "windows.jsonl").open("w", encoding="utf-8") as f:
        for w in report.get("windows", []):
            f.write(json.dumps(w) + "\n")
    if canaries:
        with (output_dir / "canaries.jsonl").open("w", encoding="utf-8") as f:
            for c in canaries:
                f.write(json.dumps(asdict(c)) + "\n")
    if telemetry:
        with (output_dir / "telemetry.jsonl").open("w", encoding="utf-8") as f:
            for g in telemetry:
                f.write(json.dumps(asdict(g)) + "\n")
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


def print_plan_summary(summary: dict[str, Any]) -> None:
    print("=== MULTI-USER TRAFFIC PLAN (DRY-RUN) ===")
    print(
        f"Source={summary['source']} | Mode={summary['mode']} | "
        f"Corpus={summary['corpus_mode']} | WarmSeed={summary['warm_seed']} "
        f"({summary['warm_seeded_sessions']} sess, {summary['warm_seed_tokens']:,} tok) | "
        f"Stochastic={summary['stochastic_ratio']:.0%} | Seed={summary['seed']} | "
        f"PlanSHA={summary['plan_sha256_16']}"
    )
    print(
        f"Sessions={summary['sessions']} | TotalTurns={summary['total_turns']} | "
        f"TotalIn={summary['total_input_tokens']:,} | "
        f"ExpectedPrefixReuse={summary['expected_overall_prefix_reuse_pct']:.1f}% | "
        f"TotalOut={summary['total_output_tokens']:,} | "
        f"PeakSessionKV={summary['aggregate_peak_session_kv_tokens']:,} | "
        f"PlannedAborts={summary['planned_aborts']}"
    )
    print(
        f"\n{'Persona':<18} {'Sess':>5} {'Share':>6} {'Turns':>6} "
        f"{'Ctx Range':>17} {'Prefix%':>8} {'Aborts':>6} {'Shared':>6} {'Warm':>5}"
    )
    print("-" * 90)
    for p, st in summary["personas"].items():
        ctx_rng = (
            f"{st['min_input_tokens'] // 1024}K..{st['max_input_tokens'] // 1024}K"
        )
        print(
            f"{p:<18} {st['sessions']:>5} {st['share_pct']:>5.1f}% "
            f"{st['turns']:>6} {ctx_rng:>17} {st['expected_prefix_reuse_pct']:>7.1f}% "
            f"{st['planned_aborts']:>6} {st['shared_repo_sessions']:>6} "
            f"{st['warm_seeded_sessions']:>5}"
        )


def print_live_report(report: dict[str, Any]) -> None:
    ov = report["overall"]
    print("\n=== REALISTIC MULTI-USER SIMULATION REPORT ===")
    print(
        f"Model={report.get('model')} | ScoredWin={ov['scored_window_sec']}s | "
        f"Drain={ov['drain_sec']}s ({ov['drain_requests']} reqs) | Wall={ov['wall_sec']}s | "
        f"PeakActive={ov['peak_active_streams']}"
    )
    print(
        f"ScoredReqs={ov['total']} (ok={ov['ok']}, aborted={ov['aborted']}, err={ov['errors']}) | "
        f"Goodput={ov['goodput_pct']}% ({ov['goodput_ok']}/{ov['ok'] + ov['errors']}, "
        f"{ov['goodput_req_per_sec']} req/s) | "
        f"ScoredOut={ov['scored_output_tok_s']} tok/s | "
        f"TTFT p50/p95={ov['ttft_p50_ms']}/{ov['ttft_p95_ms']} ms | "
        f"TPOT p50/p95={ov['tpot_p50_ms']}/{ov['tpot_p95_ms']} ms | "
        f"WorstStall={ov['max_stall_itl_worst_ms']} ms"
    )
    ws = report.get("warm_seed") or {}
    if ws.get("enabled"):
        print(
            f"WarmSeed: {ws['ok']}/{ws['seeded_sessions']} sessions "
            f"({ws['seeded_tokens']:,} tokens) in {ws['wall_sec']}s"
        )

    def _print_table(title: str, mapping: dict[str, Any]) -> None:
        print(f"\n--- {title} ---")
        print(
            f"{'Group':<24} {'OK/Tot':>8} {'Good%':>6} {'TTFT p50/p95':>16} "
            f"{'TPOT p50/p95':>15} {'Dec p50':>8} {'MaxStall':>9}"
        )
        for name, st in mapping.items():
            ok_tot = f"{st['ok']}/{st['total']}"
            ttft_s = f"{st['ttft_p50_ms']}/{st['ttft_p95_ms']}"
            tpot_s = f"{st['tpot_p50_ms']}/{st['tpot_p95_ms']}"
            print(
                f"{name:<24} {ok_tot:>8} {st['goodput_pct']:>5.1f}% "
                f"{ttft_s:>16} {tpot_s:>15} {str(st['decode_tok_s_p50']):>8} "
                f"{str(st['max_stall_itl_worst_ms']):>9}"
            )

    _print_table("By Persona (All Live Turns)", report["by_persona"])
    _print_table("By Traffic Bucket (All Live Turns)", report["by_bucket"])

    print(
        f"\n--- Stability & Degradation ({len(report.get('windows', []))} windows) ---"
    )
    print(json.dumps(report.get("degradation") or {}, indent=2))
    print("\n--- Accuracy Canary Probe ---")
    print(json.dumps(report.get("accuracy_canary") or {}, indent=2))
    if report.get("prometheus"):
        print("\n--- Prometheus /metrics Summary ---")
        print(json.dumps(report["prometheus"], indent=2))
    if report.get("gpu_telemetry"):
        print("\n--- Host / GPU Telemetry Summary ---")
        print(json.dumps(report["gpu_telemetry"], indent=2))
    rec = report.get("recovery_probe") or {}
    if rec.get("status") not in (None, "disabled"):
        print("\n--- Pre/Post Idle Recovery Probe ---")
        print(json.dumps(rec, indent=2))
    bdiff = report.get("baseline_diff")
    if bdiff:
        print("\n--- Golden Baseline Regression Diff ---")
        print(json.dumps(bdiff, indent=2))
    gate = report.get("release_gate")
    if gate:
        print("\n--- Release Gate ---")
        print(json.dumps(gate, indent=2))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Simulate realistic multi-user Agentic & Long-Context LLM serving traffic "
            "(4-persona virtual user state machine or sanitized JSONL/Mooncake trace replay)."
        )
    )
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument(
        "--model", default="", help="Auto-detected from /v1/models if omitted."
    )
    p.add_argument("--api-key", default="")
    p.add_argument(
        "--source",
        choices=("synthetic", "jsonl", "mooncake"),
        default="synthetic",
    )
    p.add_argument("--trace-path", default=None)
    p.add_argument("--mode", choices=("closed", "open"), default="closed")
    p.add_argument("--users", type=int, default=40)
    p.add_argument("--duration", type=float, default=300.0)
    p.add_argument("--ramp-up-sec", type=float, default=20.0)
    p.add_argument("--arrival-rate", type=float, default=0.5)
    p.add_argument("--burst-factor", type=float, default=1.0)
    p.add_argument("--time-scale", type=float, default=1.0)
    p.add_argument("--max-context", type=int, default=491520)
    p.add_argument("--context-scale", type=float, default=1.0)
    p.add_argument("--persona-weights", default="")
    p.add_argument("--abort-prob", type=float, default=0.60)
    p.add_argument("--shared-repo-prob", type=float, default=0.25)
    p.add_argument("--num-shared-repos", type=int, default=4)
    p.add_argument(
        "--warm-seed",
        action="store_true",
        help="Unscored pre-warm of existing multi-turn sessions before the scored window.",
    )
    p.add_argument("--warm-seed-fraction", type=float, default=0.75)
    p.add_argument("--warm-seed-concurrency", type=int, default=4)
    p.add_argument(
        "--corpus-mode",
        choices=("code", "random"),
        default="code",
        help="'code' slices real tokenized code for realistic MTP acceptance; 'random' uses uniform IDs.",
    )
    p.add_argument(
        "--corpus-dir",
        default=None,
        help="Optional local repo directory whose source files seed the code token corpus.",
    )
    p.add_argument("--payload-mode", choices=("token_ids", "text"), default="token_ids")
    p.add_argument("--priority-mode", choices=("none", "sjf"), default="none")
    p.add_argument("--chunk-hash-size", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument(
        "--stochastic-ratio",
        type=float,
        default=0.30,
        help="Fraction of sessions using stochastic sampling (temp=0.7, top_p=0.95).",
    )
    p.add_argument("--accuracy-probe-interval", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=20261215)
    p.add_argument("--ttft-short-budget-ms", type=float, default=500.0)
    p.add_argument("--tpot-budget-ms", type=float, default=20.0)
    p.add_argument("--window-sec", type=float, default=60.0)
    p.add_argument("--metrics-interval-sec", type=float, default=10.0)
    p.add_argument(
        "--gpu-telemetry",
        action="store_true",
        help="Sample mx-smi and /proc/meminfo alongside Prometheus /metrics.",
    )
    p.add_argument("--max-in-flight", type=int, default=128)
    p.add_argument("--output-dir", default=None)
    p.add_argument(
        "--recovery-probe",
        action="store_true",
        help="Run Pre/Post C=1 idle decode+prefill probes and check KV cache drain & speed recovery.",
    )
    p.add_argument("--recovery-prefill-tokens", type=int, default=16384)
    p.add_argument("--recovery-decode-tokens", type=int, default=64)
    p.add_argument("--recovery-settle-sec", type=float, default=5.0)
    p.add_argument("--recovery-max-drift-pct", type=float, default=10.0)
    p.add_argument("--recovery-max-idle-kv-pct", type=float, default=1.0)
    p.add_argument(
        "--baseline",
        default=None,
        help="Optional golden summary.json path for cross-release regression comparison.",
    )
    p.add_argument("--max-regression-pct", type=float, default=8.0)
    p.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit non-zero (code 2) if any release gate or baseline regression check fails.",
    )
    p.add_argument("--max-preemptions", type=int, default=0)
    p.add_argument("--max-error-rate-pct", type=float, default=0.0)
    p.add_argument("--dry-run", action="store_true")
    return p


def build_sessions(cfg: SimulatorConfig) -> list[SessionPlan]:
    if cfg.source == "synthetic":
        return generate_synthetic_plan(cfg)
    if cfg.source == "jsonl":
        return load_jsonl_sessions(cfg)
    if cfg.source == "mooncake":
        return load_mooncake_sessions(cfg)
    raise ValueError(f"Unsupported source: {cfg.source}")


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = SimulatorConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        source=args.source,
        trace_path=args.trace_path,
        mode=args.mode,
        users=args.users,
        duration_sec=args.duration,
        ramp_up_sec=args.ramp_up_sec,
        arrival_rate=args.arrival_rate,
        burst_factor=args.burst_factor,
        time_scale=args.time_scale,
        max_context_tokens=args.max_context,
        context_scale=args.context_scale,
        seed=args.seed,
        persona_weights=parse_persona_weights(args.persona_weights),
        abort_prob=args.abort_prob,
        shared_repo_prob=args.shared_repo_prob,
        num_shared_repos=args.num_shared_repos,
        warm_seed=args.warm_seed,
        warm_seed_fraction=args.warm_seed_fraction,
        warm_seed_concurrency=args.warm_seed_concurrency,
        corpus_mode=args.corpus_mode,
        corpus_dir=args.corpus_dir,
        payload_mode=args.payload_mode,
        priority_mode=args.priority_mode,
        chunk_hash_size=args.chunk_hash_size,
        temperature=args.temperature,
        stochastic_ratio=args.stochastic_ratio,
        accuracy_probe_interval_sec=args.accuracy_probe_interval,
        ttft_short_budget_ms=args.ttft_short_budget_ms,
        tpot_budget_ms=args.tpot_budget_ms,
        window_sec=args.window_sec,
        metrics_interval_sec=args.metrics_interval_sec,
        gpu_telemetry=args.gpu_telemetry,
        max_in_flight=args.max_in_flight,
        output_dir=args.output_dir,
        recovery_probe=args.recovery_probe,
        recovery_prefill_tokens=args.recovery_prefill_tokens,
        recovery_decode_tokens=args.recovery_decode_tokens,
        recovery_settle_sec=args.recovery_settle_sec,
        recovery_max_drift_pct=args.recovery_max_drift_pct,
        recovery_max_idle_kv_pct=args.recovery_max_idle_kv_pct,
        baseline_path=args.baseline,
        max_regression_pct=args.max_regression_pct,
        fail_on_regression=args.fail_on_regression,
        max_preemptions=args.max_preemptions,
        max_error_rate_pct=args.max_error_rate_pct,
    )

    sessions = build_sessions(cfg)
    plan_summary = summarize_plan(sessions, cfg)

    if args.dry_run:
        print_plan_summary(plan_summary)
        if cfg.output_dir:
            out = Path(cfg.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "plan_summary.json").write_text(
                json.dumps(plan_summary, indent=2), encoding="utf-8"
            )
            (out / "plan.json").write_text(
                json.dumps([asdict(s) for s in sessions], indent=2), encoding="utf-8"
            )
        return 0

    sim = MultiUserSimulator(cfg, sessions)
    report = asyncio.run(sim.run())
    report["plan_summary"] = plan_summary
    if cfg.baseline_path:
        baseline_obj = json.loads(Path(cfg.baseline_path).read_text(encoding="utf-8"))
        report["baseline_diff"] = compare_with_baseline(
            report,
            baseline_obj,
            max_regression_pct=cfg.max_regression_pct,
            baseline_path=cfg.baseline_path,
        )
    report["release_gate"] = evaluate_release_gate(report, cfg)
    print_live_report(report)
    if cfg.output_dir:
        write_artifacts(
            Path(cfg.output_dir),
            sessions,
            sim.records,
            sim.metrics,
            report,
            canaries=sim.canaries,
            telemetry=sim.telemetry,
        )
        print(f"\nArtifacts saved to {cfg.output_dir}")
    if cfg.fail_on_regression and report["release_gate"]["status"] != "PASS":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
