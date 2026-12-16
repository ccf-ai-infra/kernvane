# Kernvane Serve Profiles (`tools/kernvane.py serve --profile`)

Named serving presets bundle validated 8× MetaX C550 serving flags and required
environment variables so operators do not have to maintain long CLI invocations
manually. Explicit flags passed after `--` and explicit environment variables
always override profile defaults.

Inspect any resolved command before launching with `--dry-run`.

## Quick Start

### 1. Single-Node 8× C550 Interactive / Coding-Agent Serving (Pure HBM, `1.49M` KV)

Recommended when total active session context fits inside GPU HBM
(`1,493,426 tokens` / `2.85x` 512K sessions). Keeps mixed-batch Decode stream
stalls capped at `508 ms` with zero `>= 1 s` freezes:

```bash
python tools/kernvane.py serve \
  --model /path/to/Sage-S2.1-Flash-W8A8 \
  --port 8100 \
  --profile sage21-agent-tp8
```

### 1b. High-Speed Coding-Agent Serving (`Adaptive-K` `tiers=3,4,7`, `max_k=7`)

Recommended for code-editing, refactoring, diff generation, and structured
config workflows where MTP acceptance climbs above 90%. Dynamically ramps MTP
depth up to `k=7` (up to 8 tokens/step) on high-acceptance spans while locking
candidate tiers to `3,4,7` (`M = 4, 5, 8` per request) so every tier stays
inside `FULL_DECODE_ONLY` CUDAGraph buckets with zero eager fallback, and sets
`prior_p=0.60` so fresh novel-code requests start conservatively at `k=3/4`:

```bash
python tools/kernvane.py serve \
  --model /path/to/Sage-S2.1-Flash-W8A8 \
  --port 8100 \
  --profile sage21-agent-tp8-fast
```

### 2. Single-Node 8× C550 Multi-512K Rotation (+ Mooncake 256 GB Local DRAM)

Recommended when 4+ long-context sessions (`> 1.5M` total tokens) rotate on one
node. Adding `--mooncake-dram-gb 32` automatically lowers
`--gpu-memory-utilization` from `0.90` to `0.88` (leaving safe headroom during
463K+ prefills) and strips incompatible `expandable_segments` settings from
`PYTORCH_CUDA_ALLOC_CONF`:

```bash
python tools/kernvane.py serve \
  --model /path/to/Sage-S2.1-Flash-W8A8 \
  --port 8100 \
  --profile sage21-agent-tp8 \
  --mooncake-dram-gb 32
```

### 3. Disaggregated Prefill-Only or Offline Long-Context Batching

Uses `--max-num-batched-tokens 16384` and `--gpu-memory-utilization 0.85` for
maximum cold long-context prefill throughput when no interactive Decode shares
the node:

```bash
python tools/kernvane.py serve \
  --model /path/to/Sage-S2.1-Flash-W8A8 \
  --port 8100 \
  --profile sage21-prefill-tp8
```

## Profile Definitions

| Profile | `KERNVANE_SAGE21_INT8_KV_656` | `max-num-batched-tokens` | `gpu-memory-utilization` | `block-size` | Prefix Retention | Speculative / Admission |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`sage21-agent-tp8`** | `1` | `4096` | `0.90` (`0.88` with Mooncake) | `256` (enforced, aligned to `1280`) | `1280` | Dynamic MTP `[[1,4,4],[5,16,3]]`, `--max-num-active-seqs 16` |
| **`sage21-agent-tp8-fast`** | `1` | `4096` | `0.90` (`0.88` with Mooncake) | `256` (enforced, aligned to `1280`) | `1280` | Adaptive-K MTP (`max_k=7`, `tiers=3,4,7`, `max_bs=8`, `gamma=0.13`, `prior_p=0.60`), `--max-num-active-seqs 16` |
| **`sage21-prefill-tp8`** | `1` | `16384` | `0.85` | `256` (enforced) | default (`0`) | Off by default |

All profiles also set `--tensor-parallel-size 8`, `--trust-remote-code`,
`--max-model-len 524288`, `--kv-cache-dtype fp8_ds_mla`,
`--enable-prefix-caching`, `--async-scheduling`,
`--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`,
`--disable-log-requests`, and `--disable-uvicorn-access-log`.

## Empirical Verification Summary (8× MetaX C550, TP8)

Measured on `Sage-S2.1-Flash-W8A8-NoLA` with INT8 656B KV (`fp8_ds_mla` +
`KERNVANE_SAGE21_INT8_KV_656=1`) and default-ON C550 Decode + Prefill ops:

| Knob Tested | Measured Outcome | Decision in `sage21-agent-tp8` |
| :--- | :--- | :---: |
| `--max-num-batched-tokens 4096` (vs `16384`) | GPU KV `596.9K -> 1,112.6K` (`+86.4%`); mixed-batch `C=8` ITL P99 `1,670.4 -> 508.0 ms` (`-3.29x`), `>= 1 s` stalls `32 -> 0` | **Included** |
| `--gpu-memory-utilization 0.90` (with `4096` chunk) | GPU KV `1,112.6K -> 1,493.4K` (`2.85x` 512K, `+150%` vs `16384 @ 0.85`), `0` OOM across 334K cold + `C=32` burst; tight (`65.28/65.54 GiB`) under Mooncake 463K -> `0.88` when Mooncake enabled | **Included (`0.90` / `0.88`)** |
| Dynamic MTP `[[1,4,4],[5,16,3]]` | `C=1: 171.4 tok/s` (`ITL P99 21.7 ms`), `C=4: 123.3`, `C=8: 104.9`, `C=16: 71.9`, `0` errors | **Included** |
| Adaptive-K MTP (`max_k=7`, `tiers=3,4,7`, `gamma=0.13`, `prior_p=0.60`) | 6-category coding A/B vs `sage21-agent-tp8`: file edit `C=1` `298.4 -> 371.4 tok/s` (`+24.5%`), `C=8` `1,296.8 -> 1,625.7 tok/s` (`+25.4%`); JSON manifest `C=1` `302.1 -> 376.9 tok/s` (`+24.8%`), `C=4` `933.5 -> 1,140.1 tok/s` (`+22.1%`); mixed `3 edit + 1 novel` `C=4` `837.2 -> 1,026.5 tok/s` (`+22.6%`, `dec_req +28.6%`); novel code `C=4` `345.2 -> 432.5 tok/s` (`+25.3%`), 4-prompt novel `C=1` avg `147.6 -> 146.0 tok/s` (`-1.1%`, step `16.30 -> 15.79 ms`), code review `C=1` `157.3 -> 156.9 tok/s` (`-0.3%`); `C=12` fallback `958.5 -> 1,039.3 tok/s`; bit-for-bit identical greedy `sha256` and `0` errors | **`sage21-agent-tp8-fast`** |
| `--max-num-active-seqs 16` + disable access logs | `C=32` burst stays smooth (`53.8 tok/s/req`, `0` preemptions / `0` errors) | **Included** |
| Mooncake 256 GB DRAM (`--mooncake-dram-gb 32`) | 4 × 463K (`1.85M > 1.49M` HBM) cold `67.0–68.1 s` -> DRAM reload **`10.51–12.36 s` (`5.5x–6.4x`)**; adds `kv_both` flush tail latency under mixed storm (`ITL P99 942 ms`, `Max 5.4 s`) | **Opt-in flag** |
| `--prefix-cache-retention-interval 1280` (vs `0` / `5120` under `chunk=4096`) | Retains all chunk-end Mamba/KDA checkpoints (~every 4K tokens; GPU KV capacity unchanged at `1,332,107` tokens). Fixes #41 `64K` partial-prefix cliff: shared `58,880–61,440` jumps from **`0` hits (`6.27–6.42 s`)** -> `46,080` (`2.06–2.22 s` at `5120`) -> **`57,600` hits (`0.95–1.13 s`, `5.7x–6.6x` faster at `1280`)**; shared `16,384` jumps `0 -> 11,520`; `8K` shared `5,120` jumps `2,560 -> 3,840` (`1.02 -> 0.47 s`) | **Included (`1280`)** |
| `--long-prefill-token-threshold 2048 --long-prefill-token-threshold-adaptive` | Degraded 4-injection mixed storm vs plain `4096`: Decode `27.1 -> 20.1 tok/s` (`-26%`), ITL P99 `507.7 -> 866.7 ms` (`+71%`), `22K/44K` TTFT `1.6x–2.2x` slower | **Excluded** |
| `--block-size 64` | Hybrid KDA alignment still raises page size to `1,152` tokens and triggers `mcDeepGemm` assertion failure (`kv_cache.size(1) == block_kv`) | **Blocked by guardrail** |
| `--enable-mamba-shared-prefix-checkpoint` | No gain under `block-size 256` (aligned block equals Mamba block `1,280`); 4-sibling branch TTFT `1.280 s` vs `1.117 s` | **Excluded** |
