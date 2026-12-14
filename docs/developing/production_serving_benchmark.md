# Production serving benchmark

Use this runbook **before changing serving flags or generating load**. The
goal is to complete more useful requests within the latency budget, not
just to maximize decode tokens/s. Use the [kernel guide](metax_c550_optimization_guide.md)
for isolated operator work and the [deployment reference](model/glm5next.md)
for model-specific switches.

## Start a comparison

1. Identify the deployment owner, other jobs, running and queued requests,
   and rollback command. Use an authorized, isolated replica. Do not run the
   overload replay against live users or flush a shared cache. Follow the
   [hardware safety checks](metax_c550_kernel_safety.md) before and after.
2. Pin the control **A** and state the one change under test in **B**.
   Record revisions, weight and tokenizer identities, hardware/topology,
   client location, runtime, effective flags, captured graph sizes, KV block
   size and capacity. Check startup logs; requested values can be overridden.
3. Freeze input IDs, prefix relationships, output budgets, arrival offsets,
   warmups and scoring thresholds **before** testing B. Match initial cache
   state with fresh instances or isolated namespaces. Verify cold hits are
   zero. Keep first encounters separate from warmed repeats.
4. Start with the quick screen. If promising, run ordered sessions and real
   tools. Add open-loop stress for queueing changes and long inputs for KV,
   chunking or prefill changes. Compare the same workload on both builds.
5. Repeat affected cases in alternating A/B order. Keep outliers, report
   sample counts and flag changes smaller than run-to-run variation as
   inconclusive. Stop on device warnings. Reject incomplete, contaminated
   or failed runs; retain evidence and restore the prior service if changed.

## What to measure

- **Primary:** successful requests meeting both budgets per scored wall
  second (goodput). In `kvbench-v1`, let `n` be planned input tokens minus
  planned reused tokens. TTFT must be at most 500 ms for `n <= 512`, otherwise
  `500 + n / 6` ms. TPOT must be at most 20 ms when defined. These are
  screening thresholds, not a production SLA.
- **User latency:** time from send to first nonempty streamed text (TTFT),
  then `TPOT = (response end - first text) / (output tokens - 1)` for
  outputs longer than one token. Report P50, nearest-rank P95 and worst
  nonempty text gap. One speculative event can contain multiple tokens.
- **Rates:** report median per-request `1 / TPOT` in seconds separately from
  total actual output divided by summed wave durations. A wave starts at its
  scheduled origin and ends at its last completion, including queueing,
  first tokens and planned gaps. Exclude setup, seed and warmup waves.
- **Prefill:** for a single request, divide the change in
  `request_prefill_kv_computed_tokens_sum` by the change in
  `request_prefill_time_seconds_sum`. If the numerator is unavailable, label
  input minus measured cached tokens as an estimate. Prompt size divided by
  TTFT counts cache hits; concurrent service seconds overlap.
- **Attribution:** keep planned vs actual sends, peak in-flight requests,
  queue time, KV occupancy, hits, computed tokens, preemptions, draft
  acceptance and compilation events. Compare C1/C2 responsiveness and
  existing-stream stalls as well as aggregate throughput. Check real tool
  success before promoting a candidate; timing replay cannot measure quality.

## Workload recipe

Synthetic runs stream token IDs via `/v1/completions` with temperature 0,
seed `20261213`, `ignore_eos=true` and fixed output lengths. Prepare payloads
before timing. Copy each planned prefix from that session's previous input
and fill the remainder with deterministic synthetic code tokens. Check
reported usage against the plan. Here K means 1,024 tokens.

| Stage | Inputs and scheduling | Output tokens per request |
| --- | --- | ---: |
| Warmup (unscored) | Eight 1K requests together, then one 32K | 24, then 12 |
| Cold | Separate C1 requests at 2K, 8K, 32K | 64 |
| Seed (unscored) | Eight distinct 32K histories and one 128K, serially; warm one 32K + 96 | 2 per seed, then 48 |
| Warm | 32K + 128/512; 128K + 256/2,048 | 192 |
| Decode | C1, C2, C4, C8 simultaneous starts, distinct 32K histories + 96 | 256 |
| Mixed | Start 1, 4 or 7 such streams; insert warm +256 at 450 ms, cold 4K at 1,250 ms or cold 8K at 1,450 ms respectively | 512 per stream, 128 inserted |
| Long (separate) | C1 cold 256K then reuse +512; repeat at 480K | 48 |

The quick screen ends after mixed traffic (14 scored waves, 37 requests).
Do not delay insertions until a stream emits text. Count streams already
emitting at insertion and measure their longest gap separately.

### Session replay and real tools

Use the coding trace from [UW SyFI TraceLab v0.0.2](https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.2)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). This derived
subset preserves lengths, prefix counts, output budgets and timing, not
tool execution or original content. It is not a representative traffic mix.

1. Keep sessions with 4–22 consecutive turns starting at zero. First timing
   events must strictly increase in rounded milliseconds and span 20–60 s.
   Require more than one tool result in total, 1–1,024 output tokens per
   turn and at most 4,096 per session.
2. Require `0 <= prefix < input <= 131072`, prefix no longer than the previous
   input (zero initially), and `sum(prefix) / sum(input) > 0.5`.
   Sort by `SHA256("kvbench-v1:" + session_id)` ascending. Split the first
   15 into disjoint S1/S2/S4/S8 groups (135 requests total).
3. Offset turns from each session's first event. Stagger session starts by
   500 ms within each group. **Open loop** sends at those offsets, even when
   earlier turns are outstanding. **Ordered** sends at the later of the
   planned time and previous response end within that session. S counts
   sessions, not simultaneous requests. Never compare the two as builds.
4. Run a separate tool suite with native calls, natural stopping and a fixed
   step budget. Record completions, failures, retries and wall time including
   tools. Do not add those tokens or seconds to the synthetic scores.

## Reference A: 2026-12-13

[Kernvane f0e58fc5](https://github.com/ccf-ai-infra/kernvane/commit/f0e58fc5140f814fe23d2ef9fac6a3269fe0c742),
vLLM 0.33.0, Sage-S2.1-Flash-W8A8-NoLA, 8× C550, one TP8 instance
(not disaggregated). Prefix caching and async scheduling on, MTP K3,
`FULL_DECODE_ONLY` (max capture 512), 16,384 batched tokens, memory
utilization 0.85, model limit 524,288. Largest cold input tested: 491,520.

- `--kv-cache-dtype fp8_ds_mla` with `KERNVANE_SAGE21_INT8_KV_656=1`
  selected the 656-byte INT8 layout. Both `KERNVANE_C550_FAST_PREFILL_OPS`
  and `KERNVANE_C550_FAST_DECODE_OPS` were 1;
  `KERNVANE_PREFILL_MASKED_INT8_MAX_CTX=32768`.
- GPU KV capacity was 596,900 tokens. Page alignment changed the requested
  block size from 256 to 1,280. A 32,768-token history plus 96 hit 32,000
  tokens and computed 864, not 96.

### Single-wave observations, not rollout targets

| Cold input | TTFT (s) | Computed prefill (tok/s) | Subsequent +512 TTFT (s) |
| --- | ---: | ---: | ---: |
| 2K | 0.510 | 4,061.09 | — |
| 8K | 6.155 | 1,333.04 | — |
| 32K | 2.830 | 11,733.84 | — |
| 256K | 30.41 | 8,684.27 | 0.82 |
| 480K | 62.73 | 7,884.00 | 1.05 |

Three additional zero-hit 8K inputs had median TTFT 778.10 ms and median
prefill 10,706.72 tok/s. They do **not** replace the original 8K result.

| Warm decode | Median TTFT (ms) | Median per-stream decode (tok/s) | Whole wave output (tok/s) |
| --- | ---: | ---: | ---: |
| C1 | 301.07 | 197.62 | 160.86 |
| C2 | 452.28 | 176.57 | 263.85 |
| C4 | 6,124.02 | 144.21 | 127.05 |
| C8 | 1,319.76 | 128.63 | 603.42 |

Quick: 13/37 met both budgets (0.251 requests/s). Inserting a cold 4K
request into four streams produced 7,339.07 ms TTFT and a 6,291.97 ms
gap on an existing stream. Runtime compilation was observed, but these
samples do not establish the cause of either stall.

### Why distinguish sessions from concurrency?

The two S8 runs used the same 83 payloads before cache salting and produced
10,007 tokens each. Ordered replay ran later with a fresh cache namespace.
Arrival dependencies and cache conditions changed, not the engine.

| S8 mode | Peak in flight | Computed input | Hit rate | TTFT P50 / P95 (s) | Preemptions | Output (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Open loop | 78 | 2,736,319 | 23.94% | 95.25 / 285.34 | 2 | 28.32 |
| Ordered | 8 | 601,279 | 83.29% | 0.92 / 12.42 | 0 | 83.13 |

**Tool smoke test:** the first two public AutomationBench tasks at C2
(50-step cap) passed 2/2, with 41 model requests and 86 tool calls.
There were 23,591 output tokens in 318.17 s including network and tools
(74.15 tok/s). Two tasks do not establish general accuracy.

## Evidence to keep

Keep private run metadata (`run.json`), a frozen `plan.json`, content-free
per-request timing and usage (`requests.jsonl`), counter samples
(`metrics.jsonl`), wave summaries and checksums. Never publish prompts,
tool results, connection details or credentials. Reference A identifiers:

- Suite lock SHA-256: `9acbebad2b0c60068d4f917b5276108aa9c06e4e8e1b7efed2bc29845478b5ee`
- Replay plan SHA-256: `2bdf3b1ff5ba9158971dc4ad24f057ce833e66114f428661f1c681c5266c4feb`

This repository does not bundle the original runner or manifests. If the
client, plan, tokenizer or payload hashes cannot be matched, establish a
fresh paired control with the recipe above instead of claiming an exact
comparison with A.
