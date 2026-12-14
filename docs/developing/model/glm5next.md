# GLM-5 Next / Sage21 on MetaX C550

Consolidated deployment reference, verified 8× C550 TP8 baselines, Mooncake
512K prefix Store setup, and full environment switch table for
`Glm5NextForCausalLM` / `Sage-S2.1-Flash-Quarot-FlexSMQ-W8A8`.

For model architecture contracts (K-pool geometry, quantization mapping, and
sparse indexer layout), see
[vllm_metax/models/glm5next/SPEC.md](../../../vllm_metax/models/glm5next/SPEC.md).
For C550 kernel rooflines and negative proofs, see
[metax_c550_optimization_guide.md](../metax_c550_optimization_guide.md).
For production tuning, see the [serving benchmark runbook](../production_serving_benchmark.md).
Its cache-enabled NoLA measurements are not a direct comparison with the
Quarot results below.

## 1. Verified 8× C550 TP8 End-to-End Baseline

Hardware & stack: 8× MetaX C550, Driver `3.100.1`, MACA `3.10.1.11`, TP8, MTP
`k=3`, `FULL_DECODE_ONLY`, `--async-scheduling`, `--no-enable-prefix-caching`,
default MCCL (`FC8` + `FC8_LL`), apples-to-apples identical prompts.

### Decode Throughput & Step Latency (`C=1..16`)

| Concurrency | Baseline tok/s | Optimized tok/s | Throughput Δ | Baseline Step | Optimized Step | Step Latency Δ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 186.7 | **226.9** | **+21.5%** | 18.53 ms (r0 18.02) | **17.10 ms (r0 16.03)** | **-7.7% to -11.0%** |
| **C=2** | 374.1 (187.0/req) | **402.5 (201.2/req)** | **+7.6%** | 21.06 ms | **19.57 ms** | **-7.1%** |
| **C=4** | 409.4 (102.3/req) | **410.5 (102.6/req)** | **+0.3%** | 32.91 ms (r1 31.76) | **29.16–30.15 ms** | **-5.1% to -8.4%** |
| **C=8** | 783.7 (98.0/req) | **890.7 (111.3/req)** | **+13.7%** | 37.47 ms (r0 40.12) | **33.75–34.95 ms** | **-6.7% to -9.9%** |
| **C=16** | 1,280.3 (80.0/req) | **1,298.1 (81.1/req)** | **+1.4%** | 46.79 ms | **45.36 ms** | **-3.1%** |

### Cold Prefill Throughput (`2K..32K`)

| Input Length | Baseline | Optimized | Speedup |
| :--- | :---: | :---: | :---: |
| **2K** (2,457 tok) | 0.2344 s (10,481 tok/s) | **0.2201 s (11,164 tok/s)** | **+6.5%** |
| **8K** (9,825 tok) | 0.7611 s (12,909 tok/s) | **0.7283 s (13,490 tok/s)** | **+4.5%** |
| **16K** (19,665 tok) | 1.5959 s (12,322 tok/s) | **1.5129 s (12,998 tok/s)** | **+5.5%** |
| **32K** (39,321 tok) | 3.5077 s (11,210 tok/s) | **3.3705 s (11,666 tok/s)** | **+4.1%** |

### Accuracy (`mmlu_pro 100`, `C=16`)

| Run | Accuracy | Errors | Wall | TTFT p50 | TPOT p50 | E2E p50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | 71.0% (71/100) | 0 | 12.09 s | 470.6 ms | 51.24 ms | 747.8 ms |
| **Optimized** | **72.0% (72/100)** | **0** | **11.96 s** | **461.8 ms** | **48.14 ms (-6.1%)** | **719.0 ms (-3.9%)** |

## 2. Recommended Serving Flags (TP8)

- **Tensor parallelism**: `-tp 8`, `--dtype bfloat16`, `--async-scheduling`
- **CUDAGraph**: `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`
- **MTP speculative decoding**: `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` (or dynamic per-batch `[[1, 4, 4], [5, 16, 3]]` supported by `TAIL_RING_SIZE=8`)
- **Prefill chunking (`--max-num-batched-tokens`)**:
    - **`4096` (recommended for single-node interactive / coding-agent serving)**: maximizes GPU KV cache capacity (`1,112,573` vs `596,900` tokens, `+86.4%`), cuts mixed-batch Decode ITL P99 by `3.29x` (`1,670.4 ms -> 508.0 ms`), eliminates `>= 1 s` stream stalls, and speeds up 22K-class prefills.
    - **`8192` (balanced)**: `+63.1%` KV capacity (`973,501` tokens) and `905.4 ms` mixed-batch ITL P99 with only `-3.1%` cold 334K prefill throughput delta.
    - **`16384` (disaggregated Prefill-only workers / offline batch)**: maximizes cold long-context throughput when no interactive Decode shares the node.
- **MCCL**: leave default (`FC8` + `FC8_LL`); do not override `MCCL_FC_MAX_BLOCKS`

### Prefill Chunk Size Tuning for Single-Node Agent Serving (`4096` vs `8192` vs `16384`)

On a single-node TP8 deployment serving interactive coding agents (where active
streaming Decode shares GPUs with incoming long tool outputs and cold prompts),
lowering `--max-num-batched-tokens` from `16384` to `4096` delivers two major
benefits simultaneously:

1. **+86.4% larger GPU KV cache (`596,900 -> 1,112,573` tokens, `1.14x -> 2.12x`
   512K concurrency)**: during startup memory profiling, smaller prefill chunks
   sharply reduce peak dummy-prefill activation and indexer workspace memory,
   returning over 515K tokens directly to HBM KV cache for higher prefix-cache
   hit rates and fewer preemptions.
2. **3.3x lower mixed-batch Decode tail latency (`1,670.4 -> 508.0 ms` ITL P99,
   zero `>= 1 s` stalls)**: shorter prefill chunks bound per-step stalls for
   concurrent streaming agents while keeping cold long-context prefill loss
   modest (`-11.3%` at 334K) and warm prefix-hit turns nearly flat (`1.57 s ->
   1.75 s`).

Measured on 8× MetaX C550 (`Sage-S2.1-Flash-W8A8-NoLA`, TP8,
`--enable-prefix-caching`, `--async-scheduling`, `--max-model-len 524288`,
`--block-size 256`, `--kv-cache-dtype fp8_ds_mla`,
`KERNVANE_SAGE21_INT8_KV_656=1`, `--gpu-memory-utilization 0.85`, MTP `k=3`,
default-ON C550 Decode and Prefill ops). Mixed-batch storm runs 8 concurrent
streaming Decode agents (320 tokens each) while injecting 22K and 44K cold
prefills at `+0.4 s` and `+0.8 s`:

| Metric | `16384` | `8192` | **`4096` (Recommended)** | `4096` vs `16384` |
| :--- | :---: | :---: | :---: | :---: |
| **GPU KV cache capacity** | `596,900 tok` (`1.14x` 512K) | `973,501 tok` (`1.86x`) | **`1,112,573 tok` (`2.12x`)** | **+86.4%** |
| **Pure Decode `C=8` ITL P99** | `43.8 ms` (`102.6 tok/s/req`) | `30.1 ms` (`106.1 tok/s/req`) | **`31.5 ms` (`105.1 tok/s/req`)** | **-28.1%** |
| **Storm Decode `C=8` ITL P99** | `1,670.4 ms` | `905.4 ms` | **`508.0 ms`** | **-3.29x** |
| **Storm Decode `C=8` ITL Max** | `1,695.0 ms` | `1,424.2 ms` | **`512.6 ms`** | **-3.31x** |
| **Storm `>= 1 s` stream stalls** | `32` | `8` | **`0`** | **Eliminated** |
| **Storm injected `22K / 44K` TTFT** | `4.04 s / 7.01 s` | `4.10 s / 7.99 s` | **`3.42 s / 8.22 s`** | Faster at 22K |
| **Cold prefill `22K` (22,075 tok)** | `3.02 s` (`7,296 tok/s`) | `2.97 s` (`7,424 tok/s`) | **`2.14 s` (`10,334 tok/s`)** | **+41.6%** |
| **Cold prefill `88.6K` (88,601 tok)** | `9.72 s` (`9,119 tok/s`) | `10.20 s` (`8,685 tok/s`) | `11.20 s` (`7,911 tok/s`) | `-13.2%` (`+1.48 s`) |
| **Cold prefill `334K` (334,502 tok)** | `41.40 s` (`8,077 tok/s`) | `42.74 s` (`7,823 tok/s`) | `46.68 s` (`7,166 tok/s`) | `-11.3%` (`+5.28 s`) |
| **Warm `334K + 2K` HBM hit** | `1.57 s` | `1.62 s` | `1.75 s` | `+0.18 s` (flat) |
| **Errors / GPU health** | `0` / healthy | `0` / healthy | **`0` / healthy** | Clean |

Selection rule:

- Use **`--max-num-batched-tokens 4096`** for single-node interactive and
  multi-user coding-agent deployments (highest KV residency and zero `>= 1 s`
  stalls).
- Use **`8192`** if long cold prefills dominate and `~900 ms` mixed-batch ITL
  P99 is acceptable.
- Reserve **`16384`** for disaggregated Prefill-only workers or pure offline
  long-context batching.

### Optional allocator settings for mixed TP8 traffic

If requests complete but worker logs contain `memory allocation failed with OOM`,
check the allocator as well as the KV budget. The following example is for
Sage21 W8A8 NoLA with prefix caching **on**, not the cache-off baseline above.
Use the native PyTorch allocator and a matching [wheel pair](../kernvane_stack.md).

```bash
PYTORCH_ALLOC_CONF=garbage_collection_threshold:0.83,per_process_memory_fraction:0.99 \
KERNVANE_SAGE21_INT8_KV_656=1 \
python tools/kernvane.py serve --model "${MODEL_DIR:?set MODEL_DIR}" -- \
  --tensor-parallel-size 8 --enable-prefix-caching --async-scheduling \
  --max-model-len 524288 --max-num-batched-tokens 16384 --block-size 256 \
  --kv-cache-dtype fp8_ds_mla --gpu-memory-utilization 0.85 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

Only the first line is the allocator change. The `0.83` threshold triggers
earlier reclamation of unused blocks. The `0.99` fraction limits the allocator
per process; it does not reserve memory or replace the engine's `0.85` budget.
Check for existing
`PYTORCH_ALLOC_CONF` or `PYTORCH_CUDA_ALLOC_CONF` settings before using it.
To compare or roll back, restart with the original environment and the same
serving arguments. Do not set this globally.

In one paired preflight on PyTorch 2.13, the highest per-device memory sample
fell from 63,792 to 60,772 MiB. Both runs reported 596,900 KV tokens
and passed 4/4 key retrieval checks. Cold 480K TTFT was 62.78 vs 62.77 s.
Replay the same bursts (1–32 requests), cancellations, and cold 256K/480K
inputs with 512-token warm extensions. Check all ranks for allocation warnings
and compare tail latency. This is not a throughput or stability guarantee:
host memory continued growing in a longer run.

## 3. Environment Switch Reference

### Default-ON Native C550 Decode Ops

Disable globally with `KERNVANE_C550_FAST_DECODE_OPS=0`:

| Switch | Effect |
| :--- | :--- |
| `KERNVANE_C550_FAST_MOE_W8A8_W2` | Zero-padding `sdot4` W8A8 MoE `w2` (`K=256, num_valid <= 64`) |
| `KERNVANE_C550_FAST_MOE_W8A8_W13` | Zero-padding `sdot4` W8A8 MoE `w13` (`K % 2048 == 0, M <= 4`) |
| `KERNVANE_C550_FAST_RMSNORM_GATED` | HalfWave32 `mxcc` (`rows <= 2048`) + Triton (`rows > 2048`) `FusedRMSNormGated` |
| `KERNVANE_C550_FAST_KDA_RECURRENT` | Wave64 KDA recurrent decode v3 (`N <= 4` or `N >= 12`) |
| `KERNVANE_C550_FAST_KDA_BMM` | Batched `torch.bmm` fusion for `f_b_proj + g_b_proj` (`num_tokens <= 64`) |
| `KERNVANE_C550_MLA_INT8_DECODE` | Native `H=8/16` INT8 656B KV Sparse MLA decode (`T <= 65535`) |
| `KERNVANE_C550_FAST_MOE_ALIGN` | Single-CTA wave64 MoE align + sort |
| `KERNVANE_C550_FAST_MHC_DECODE` | Native SK=64 MMA mHC post + prenorm decode |
| `KERNVANE_MTP_LOCAL_ARGMAX` | Auto-enable vocab-parallel local argmax for TP > 1 greedy MTP/EAGLE drafting (`O(2*TP)` vs `O(vocab)`) |

### Default-ON C550 Prefill Ops

Disable globally with `KERNVANE_C550_FAST_PREFILL_OPS=0` (or disable any single
switch individually by setting it to `0`):

| Switch | Effect |
| :--- | :--- |
| `KERNVANE_SAGE21_FAST_KDA_KKT` | Balanced 10-pair Tensor-Core KDA intra-chunk KKT (`4.46x`) |
| `KERNVANE_SAGE21_FAST_SOLVE_TRIL` | Parallel 4-block `16x16` triangular inverse (`1.30x–1.42x`) |
| `KERNVANE_SAGE21_FAST_MHC` | Fused Triton mHC post + cached BF16 prenorm GEMM (`1.64x` on Prefill) |
| `KERNVANE_SAGE21_FAST_MOE_SUM` | Vectorized top-8 MoE reduction (`H=4096, T >= 256`) |
| `KERNVANE_PREFILL_MASKED_INT8_BITMAP` | INT8 656B KV Masked MHA prefill (single-shot capped at `ctx <= 32768` by default via `KERNVANE_PREFILL_MASKED_INT8_MAX_CTX`; `ctx > 32768` falls back cleanly to absorbed MQA) |

### Opt-In Specialized Switches (Default OFF)

| Switch | Effect |
| :--- | :--- |
| `KERNVANE_SAGE21_MASKED_MHA=1` | Block-skipping CTK64 Masked MHA (`D=256`) for BF16 sparse MLA Prefill (`3.8x` at 8K) |
| `KERNVANE_SAGE21_W4A8_A2=1` | Multi-row SwiGLU + INT8 activation quant for TP4 W4A8 MoE |
| `KERNVANE_SAGE21_DENSE_MLA_2K=1` | Dense causal FlashAttention prefix fast path for `<= 2K` sparse MLA |
| `VLLM_METAX_KPOOL_PAGED_DECODE=1` | Fused KPool4 paged decode slot mapping (pure decode, batch size 1 only) |
| `KERNVANE_SAGE21_INT8_KV_656=1` | INT8 656B KV cache mode for MLA |

## 4. Mooncake 512K Prefix Store (Single-Node TP8 & Disaggregated P+D)

Mooncake Store extends prefix retention into host DRAM without changing GPU
resident sequence capacity. Prerequisite: install the matching
`mooncake-transfer-engine` wheel for the Python / MACA runtime so both
`import mooncake` and `mooncake_master` are available.

### Mode A: Single-Node TP8 512K Local DRAM Prefix Store

Recommended when serving multiple rotating long-context sessions (for example,
3 × 480K coding-agent users = 1.44M tokens) on a single 8× C550 node with
large host DRAM:

- **Host DRAM budget**: `(per_worker_gb + buffer_gb) * TP`. For TP8 with
  `32GB` segment + `8GB` `local_buffer_size` per worker, budget **320 GB** of
  available host DRAM (`256 GB` Store + `64 GB` staging buffers).
- **One-command managed launch** via [tools/kernvane.py](../../../tools/kernvane.py)
  (automatically validates `mooncake` + RAM budget, manages `mooncake_master`
  lifecycle with clean `SIGTERM` teardown, writes `MOONCAKE_CONFIG_PATH`, and
  injects `--enable-prefix-caching` + `MooncakeStoreConnector`):

```bash
python tools/kernvane.py serve \
  --model /path/to/Sage-S2.1-Flash-Quarot-FlexSMQ-W8A8 \
  --port 8100 \
  --mooncake-dram-gb 32 \
  -- \
  --served-model-name sage21-w8a8 --trust-remote-code \
  --tensor-parallel-size 8 --max-model-len 524288 \
  --block-size 256 --kv-cache-dtype fp8_ds_mla \
  --gpu-memory-utilization 0.85 --max-num-batched-tokens 4096 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --async-scheduling
```

- **Standalone config generator** (for custom systemd / container launchers):

```bash
python -m tools.mooncake_pd_store \
  --mode standalone --master-port 50151 --per-worker-gb 32 \
  --out /tmp/mooncake_store.json --print-kv-transfer-config
```

- **512K multi-user rotation verification**:

```bash
python tools/batched_test/mooncake_512k_tp8_rotation.py \
  --url http://127.0.0.1:8100 --model sage21-w8a8 \
  --tokenizer /path/to/Sage-S2.1-Flash-Quarot-FlexSMQ-W8A8 \
  --users 3 --context-tokens 480000
```

### Mode B: Disaggregated P+D Prefiller Store

Keep the existing Mooncake P-to-D connector and add the Store only on the
prefiller (`decoder` stays a plain consumer):

- Start a dedicated `mooncake_master` on loopback (separate from the P-to-D
  bootstrap port).
- Use [tools/mooncake_pd_store.py](../../../tools/mooncake_pd_store.py):
  `prefill_connector(existing_producer)` for `--kv-transfer-config`, and
  `local_dram_store(master_port, per_worker_gb)` written to
  `MOONCAKE_CONFIG_PATH` (budget `per_worker_gb * num_p_workers` host DRAM plus
  staging overhead).
- Keep GPU prefix caching enabled.

Capacity verification command:

```bash
python tools/batched_test/mooncake_512k_capacity.py \
  --tokenizer /path/to/local/model \
  --out /path/to/new/evidence \
  --model sage21-w4a8 --proxy-port 18000 --p-port 18100 --d-port 18200
```

Reference observation (TP4 P + TP4 D, 512K context, 8,192 prefill token budget):
six rotating 523K-token sessions reused 520,704 tokens (99.51%) with 1.88 s GPU
hit and 7.35–9.17 s Store hits (vs 112.5–130.2 s cold TTFT), zero preemptions,
and 26/26 exact key retrieval.
