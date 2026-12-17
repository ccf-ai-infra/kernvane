# kernvane-kernels

Standalone, DeepGEMM-style MetaX C550 (`xcore1000`) / C600 (`xcore1500`) native GPU kernel library with zero vLLM dependency.

## Features

- **Zero framework lock-in**: depends only on PyTorch + `mxcc` (usable from Kernvane, SGLang, or standalone PyTorch scripts).
- **Recursive SHA-256 JIT & prebuilt verification**: hashes `.cu` plus all local `#include "..."` headers with `flock`-safe multi-rank builds.
- **CUDAGraph-safe host-metadata dispatch**: zero `.item()` / D2H sync; every operator encodes its Pure-CUDAGraph verified C550 win envelope and falls back cleanly outside it.
- **Layer-0 C550/C600 primitives (`csrc/common/`)**: `arch.cuh` (`sdot4`, `mma_16x16x16`, `pk_fma_f32`, BF16 pack/unpack), `mma_atom.cuh` (`MmaAtom_Wave64_16x16x16_{BF16,I8}`, forward-compatible `MmaAtom_Wave64_16x16x32_I8`, zero-overhead `PaddedTile`), `wave64_reduce.cuh`, `lds_swizzle.cuh`, `watchdog.cuh`.
- **Offline Pure-CUDAGraph autotuner (`kernvane-kernels tune`)**: sweeps `(arch, dtype, shape)` presets inside Pure-CUDAGraph replays and emits versioned `dispatch_<arch>.json` tables consumed automatically by `policy.py`.

## Operators

| Operator | Models Supported | C550 Pure-CUDAGraph Win Envelope |
| --- | --- | --- |
| `int8_paged_mqa` | DSA / Sparse-MLA models (`H in {32, 64}`, `D=128`) | `next_n=1..5` (varlen & 4D) |
| `wave64_radix_topk` | All DSA / Sparse-MLA models (`K in {512, 1024, 2048}`) | `rows <= 16`, `L >= 32K` (`1.14x-1.25x` vs `top_k_per_row_decode`) |
| `kda_decode_fused` | KDA / linear-attention models (`D=128, W=4`, any `H`) | `mk3in1` at `N*H >= 80` (`1.09x-1.26x`); `splitv` at `T=1` (`1.07x`) |

## Quick Start

```bash
pip install -e packages/kernvane-kernels
kernvane-kernels build --all --install
kernvane-kernels tune --model all --install
kernvane-kernels info
```

```python
import kernvane_kernels as kk

logits = kk.int8_paged_mqa_logits(
    q, kv_cache, weights, context_lens, block_tables, max_model_len=max_len
)
```

## Environment Controls

- `KERNVANE_KERNELS_ENABLE=0`: disable all operators globally.
- `KERNVANE_KERNELS_DISABLE=int8_paged_mqa,wave64_radix_topk`: disable specific operators.
- `KERNVANE_KERNELS_DEBUG=1`: log one-time rejection reasons per operator.
- `KERNVANE_KERNELS_CONFIG=/path/to/policy.json`: optional per-shape autotune overrides.
