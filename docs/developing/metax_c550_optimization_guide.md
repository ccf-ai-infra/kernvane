# MetaX C550 Hardware Roofline and Kernel Optimization Guide

This guide consolidates measured hardware rooflines, verified kernel wins, and
**negative proofs (directions not worth re-attempting)** on 8× MetaX C550
(`xcore1000`, wave64, 104 APs, 64 GiB HBM, Driver `3.100.1`, MACA `3.10.1.11`).

Read [metax_c550_kernel_safety.md](metax_c550_kernel_safety.md) before writing
or launching any native `mxcc` kernel or multi-GPU benchmark.

## 1. Measured Hardware Rooflines (`mxcc` / Driver `3.100.1`)

| Subsystem | Workload / Shape | Measured Roofline | Notes |
| :--- | :--- | :--- | :--- |
| HBM Streaming | Large BF16 / INT8 GEMM (`LM_head 4096x19360`) | **1.57 TB/s** (`101 µs`) | `mcblas` ISA kernels with async DMA |
| W8A8 MoE (`mctlassEx`) | `M >= 32` (`K=4096, N=512` / `K=256, N=4096`) | **1.41–1.46 TB/s** | Already near HBM saturation |
| W8A8 MoE (`mctlassEx`) | Small `M <= 8` (`BM=16` padded) | **350–940 GB/s** | Padding waste; native zero-padding `sdot4` wins **1.9x–5.5x** (`M >= 16` stays on Tensor Core `mctlassEx` for skewed routing) |
| TileLang Elementwise/Fused | `mhc_pre` at 8K Prefill | **1.26 TB/s** (`266.8 µs`) | Decode already `10.04 µs` |
| MCCL AllReduce (8× C550) | C=1 decode (32 KB), C=8 (256 KB–1 MB), 64 MB | **14.7 µs** / **32–42 µs** / **237 GB/s** BusBW | Default `FC8` + `FC8_LL` is optimal |

## 2. Verified Kernel Portfolio and Dispatch Guards

Every native optimization in Kernvane has a strict eligibility guard so
out-of-regime shapes transparently fall back to the vendor library.

| Component | Module / Entry Point | Fast-Path Regime | Single-GPU Speedup | Default / Switch |
| :--- | :--- | :--- | :--- | :--- |
| W8A8 MoE `w2` (`sdot4` zero-padding) | `vllm_metax/ops/c550_moe_kda_ops.py` | `K=256, BM=16, topk=1, num_valid <= 64` (`M <= 8`) | **5.47x** (`M=1`), **2.68x** (`M=4`), **1.93x** (`M=8`); `M >= 16` (`num_valid >= 128`) falls back to `mctlassEx` | Default ON (`KERNVANE_C550_FAST_MOE_W8A8_W2`) |
| W8A8 MoE `w13` (`sdot4` zero-padding) | `vllm_metax/ops/c550_moe_kda_ops.py` | `K % 2048 == 0, BM=16, topk > 1, M <= 4`; only `M=1` at `(K,N)=(2048,1024)` | [Original measurements](https://github.com/ccf-ai-infra/kernvane/pull/19): **2.12x** (`M=1`), **1.42x** (`M=4`); shape-dependent | Default ON (`KERNVANE_C550_FAST_MOE_W8A8_W13`) |
| `FusedRMSNormGated` (HalfWave32 + Triton) | `vllm_metax/registry/custom_ops/layernorm.py` | `D=128, BF16`: `mxcc` for `rows <= 2048`, Triton for `rows > 2048` | **12.0x** vs PyTorch (`1.27x` vs Triton) on Decode; **7.76x** on 8K Prefill | Default ON (`KERNVANE_C550_FAST_RMSNORM_GATED`) |
| Wave64 KDA Recurrent Decode v3 | `vllm_metax/models/glm5next/metax/ops/third_party/kda/kernels.py` | `K=128, V=128, BF16`, `N <= 4` or `N >= 12` | **1.59x** (`C=1`), **1.11x** (`C=4`), **1.37x** (`C=16`) | Default ON (`KERNVANE_C550_FAST_KDA_RECURRENT`) |
| KDA 3-in-1 shared Q/K convolution branch | `packages/kernvane-kernels/csrc/linear_attn/kda_decode.cu` | BF16 or FP32 state, default 3-in-1 dispatch | **1.058x** median paired graph replay speedup vs `f2a6bed` across 116 configurations, 30 pairs each | Unchanged dispatch |
| KDA `f_b_proj + g_b_proj` `torch.bmm` | `vllm_metax/models/glm5next/common/kda.py` | `num_tokens <= 64`, matching BF16 bias-free weights | **1.20x–1.78x** (`M=4..32`) | Default ON (`KERNVANE_C550_FAST_KDA_BMM`) |
| Native H=8/16 INT8 656B Sparse MLA Decode | `vllm_metax/ops/c550_decode_ops.py` | `H in {8, 16}`, `T <= 65535`, INT8 656B KV | Eliminates 8->64 head zero-padding & mixed-batch OOM | Default ON (`KERNVANE_C550_MLA_INT8_DECODE`) |
| 1-CTA Wave64 MoE Align + Sort | `engine/vllm/_custom_ops.py` (`moe_align_block_size`) | `num_experts <= 512, elems <= 1024, BM <= 64` | Fuses align + count_and_sort into 1 launch | Default ON (`KERNVANE_C550_FAST_MOE_ALIGN`) |
| Native SK=64 MMA mHC Decode | `vllm_metax/ops/c550_decode_ops.py` | `M <= 64`, `hc_mult=4` | Replaces TileLang mHC post+prenorm on Decode | Default ON (`KERNVANE_C550_FAST_MHC_DECODE`) |
| Wave64 RMSNorm / SwiGLU+INT8 / Router MMA | `vllm_metax/ops/c550_decode_ops.py` | Small decode `M <= 32` (`gate_linear M <= 64`) | **1.39x–1.78x** over unfused paths | Default ON (`KERNVANE_C550_FAST_DECODE_OPS`) |
| Block-Skipping Masked MHA (`D=256`, CTK64, INT8 656B KV) | `vllm_metax/model_executor/layers/attention/_kernvane_prefill_int8_masked_serving.py` | Pure prefill `ctx <= 32768` (`ctx > 32768` falls back to absorbed MQA) | **+27.4%–46.9%** at 8K–32K; avoids 64K–480K bitmap regression | Default ON (`KERNVANE_PREFILL_MASKED_INT8_BITMAP`, cap `KERNVANE_PREFILL_MASKED_INT8_MAX_CTX=32768`) |
| Fast Prefill Kernels (KDA KKT, `solve_tril`, mHC, MoE Sum) | `vllm_metax/ops/c550_prefill_ops.py` | Prefill chunks (`BT=64`, `T >= 256`, `hc_mult=4`) | **+8.1%–23.6%** E2E prefill at 64K–480K (zero Decode regression) | Default ON (`KERNVANE_C550_FAST_PREFILL_OPS`) |
| Block-Skipping Masked MHA (`D=256`, CTK64, BF16 KV) | `vllm_metax/models/glm5next/metax/sage21_prefill_kernels.py` | BF16 Sparse MLA Prefill (`<= 48K` pure, `<= 64K` chunked) | **3.8x** vs padded sparse MQA at 8K | Opt-in (`KERNVANE_SAGE21_MASKED_MHA=1`) |

For W13, `M` counts input rows, not requests. A single K3 request can use
one row for drafting and four for verification. At `K=2048, N=1024` (Top-8),
C550 graph replay favored `sdot4` at one row (26 vs 34 µs), but not at four
(81 vs 61 µs with 32 active experts). Two rows depended on routing; three
favored the library. Use shape metadata only, never a device read to count
active experts. Setting `KERNVANE_C550_FAST_MOE_W8A8_W13=0` bypasses both
the default and shape-specific fast paths.

Set `KERNVANE_C550_FAST_DECODE_OPS=0` to disable all default-ON native C550
decode ops globally, and `KERNVANE_C550_FAST_PREFILL_OPS=0` to disable all
default-ON C550 prefill ops globally for clean A/B baseline runs.

## 3. Verified Negative Proofs (Do Not Re-Attempt)

The following directions were implemented, profiled under CUDAGraph on MetaX
C550 (`3.100.1` / MACA `3.10.1.11`), and explicitly **dropped** because vendor
libraries are already at hardware roofline or custom overrides are unsafe:

1. **Custom Finegrained P2P AllReduce and `MCCL_FC_MAX_BLOCKS` Tuning**
    - Hand-written finegrained P2P AllReduce was **1.23x–2.01x slower** than
      default MCCL `FC8`/`FC8_LL` and caused PCIe Uncorrectable Errors under
      8-GPU device polling.
    - `MCCL_FC_MAX_BLOCKS=64` hung during multi-GPU collectives;
      `MCCL_FC_MAX_BLOCKS=128` silently corrupted outputs.
    - **Decision**: Keep default MCCL settings on Driver `3.100.1+`.
2. **Hand-Written `mxcc` MMA for Dense BF16 / W8A8 Skinny Linear GEMMs**
    - `mcblas` (`3.10.1.11`) uses ISA-level async DMA (`1.57 TB/s` on `LM_head`,
      `3.08 µs` on `128x512`, `5.73 µs` on `512x4096`) and `mctlassEx` W8A8
      Shared Expert runs in `3.7–5.7 µs`. Hand-written `mxcc` MMA was **1.3x–3x
      slower**.
    - Padding `KDA_in_proj` (`N=1796 -> 2048`) regressed at `M=16/32`.
3. **Rewriting W8A8 `MacaGemmMoe` for `M >= 32` (or `w13` for `M > 4`)**
    - At `M >= 32`, `mctlassEx` already reaches **1.41–1.46 TB/s** (HBM
      roofline). Only the small-M padding-dominated regime benefits from
      zero-padding `sdot4`.
4. **Rewriting `mhc_pre_big_fuse_with_norm` in `mxcc`**
    - Existing TileLang kernel runs in `10.04 µs` on Decode and `1,256 GB/s` on
      8K Prefill; hand-written `mxcc` v3 measured `13.50 µs` (`0.74x`).
5. **Rewriting `single_group_topk`, `causal_conv1d_update`, or `local_logits_stats`**
    - `mcoplib` `single_group_topk` (`8.13 µs`) beat 8-round Wave64 `mxcc`
      (`15.4 µs`, `0.53x`).
    - Triton `causal_conv1d_update` (`5.75 µs`) beat `mxcc` (`6.84 µs`,
      `0.84x`).
    - Triton `local_logits_stats` already runs at `18–20 µs` (`~1.1 TB/s`),
      leaving `< 2 µs` headroom.
6. **Dual-Stream Overlapping Shared Expert with Small-M Routed MoE**
    - Verified no end-to-end gain inside CUDAGraph because launch/event sync
      overhead exceeds the tiny Shared Expert duration (`~0.46 ms/step` across
      all 92 calls).
7. **KDA Recurrent `mxcc` at Mid-Concurrency (`5 <= N <= 11`)**
    - At `C=8`, `HW4xR2_nt1` showed higher wave-occupancy variance than Triton.
      Restricting `mxcc` strictly to `N <= 4` and `N >= 12` eliminated the
      regression and yielded **+13.7%** end-to-end `C=8` throughput.
8. **CuTe-lite `Swizzle<4,1,4>` Shared-Memory Indexing in `int8_paged_mqa.cu` (PR #51)**
    - Replacing stride-33 shared-memory padding with XOR `Swizzle<4,1,4>`
      regressed CUDAGraph latency by **-4.0% to -8.1%** on large shapes
      (`H=32 B=4 L=122K`: `119.9 -> 124.8 µs`, `0.960x`; `H=64 B=4 L=122K`:
      `172.8 -> 188.0 µs`, `0.919x`) because extra VALU address-swizzle
      instructions sit inside the MMA inner loop.
    - **Decision**: Keep zero-instruction stride-33 padding in
      `int8_paged_mqa.cu`.
9. **DeepEP-LL (`mxshmem` IBGDA) on Non-InfiniBand Hosts**
    - On hosts without Mellanox `mlx5` InfiniBand HCAs (including RoCE-only
      or PCIe/MetaXLink-only nodes), `mxshmem` IBGDA initialization returns
      `-2`. Check `python tools/kernvane.py env-check` (`nic_class == "ib_mlx5"`)
      before attempting DeepEP-LL bring-up; otherwise use MCCL or DeepEP-HT
      MetaXLink IPC.

## 4. Team Experiment Ledger

Append sanitized A/B benchmark outcomes (both verified speedups and disproved
hypotheses) to [experiments.jsonl](experiments.jsonl) via:

```bash
python tools/kernvane.py env-check
python tools/kernvane.py record-exp \
  --model <ModelName> \
  --profile <serve-profile-or-microbench> \
  --topic <mla|moe|kda|eplb|comm|cudagraph|scheduling> \
  --change "<concise change or knob diff>" \
  --baseline "<before metric>" \
  --result "<after metric>" \
  --accuracy "<pass|fail|n/a>" \
  --verdict <keep|drop|blocked|wip> \
  --reason "<one-sentence takeaway>"
```

`record-exp` automatically attaches the sanitized runtime fingerprint and
rejects private IPv4 addresses or local filesystem paths. Promote stable
speedups and high-value negative proofs from `experiments.jsonl` into Sections
2 and 3 above.
