# RFC: `kernvane-kernels` — Standalone DeepGEMM-Style MetaX GPU Kernel Library

> **Status**: Draft Proposal & Reference Scaffold
> **Reference Scaffold**: `packages/kernvane-kernels/`
> **Motivating Operators**: Native `mxcc` INT8 Paged MQA (`next_n=1..5`), Sparse MLA INT8 Decode, W8A8 `sdot4` MoE `w2`/`w13`, HalfWave32 `FusedRMSNormGated`, Wave64 KDA Recurrent Decode, Block-Skipping Masked INT8 MHA Prefill

---

## 1. Motivation & Problem Statement

Inside `ccf-ai-infra/kernvane`, `vllm_metax/ops/` has already accumulated a high-value suite of hand-tuned MetaX C550 (`xcore1000`, wave64) native `mxcc` kernels spanning MLA/DSA attention, linear attention (KDA), MoE GEMMs, and fused norms/activations. Today, however, these kernels are coupled to `vllm_metax`:

1. **Framework lock-in**: SGLang, standalone PyTorch inference/training scripts, offline accuracy harnesses, and external downstream users cannot `pip install` and call these kernels without pulling in `vllm` + `vllm_metax`.
2. **Duplicated plumbing**: Each module (`c550_decode_ops.py`, `c550_moe_kda_ops.py`, `c550_int8_paged_mqa.py`) repeats `mxcc` discovery, `fcntl.flock` build locking, `.so` loading, `ctypes` wiring, and arch detection.
3. **Multi-architecture evolution (`C550` → `C600`)**: Hardware-specific intrinsics (e.g., C550's `__builtin_mxc_mma_16x16x16i8` vs C600's `mma_16x16x32i8`) need a centralized `(arch, op, shape)` policy router — just like DeepGEMM / FlashInfer — so callers never branch on GPU generations.

**Goal**: Extract a **zero-vLLM-dependency**, `pip`-installable library **`kernvane-kernels`** with DeepGEMM-compatible Python/C++ APIs, CUDAGraph-safe shape routing, hash-verified JIT + prebuilt wheel packaging, and built-in C550 hardware safety contracts.

---

## 2. Four-Layer Architecture

```mermaid
flowchart TD
    A["Callers: kernvane (vllm_metax) / SGLang / PyTorch Scripts"] --> B["Layer 3: Stable Public API (kernvane_kernels.api)<br/>DeepGEMM-compatible signatures + can_use_* / try_*"]
    B --> C["Layer 2: Runtime, JIT & Policy Router (kernvane_kernels.runtime)<br/>ArchInfo (xcore1000/1500), recursive SHA-256 JIT/prebuilt loader, CUDAGraph-safe shape router"]
    C --> D["Layer 1: Domain Kernels (csrc/attention, linear_attn, moe, primitives)<br/>int8_paged_mqa, sparse_mla_int8, w8a8_moe_sdot4, kda_recurrent, rmsnorm_gated"]
    D --> E["Layer 0: Hardware Primitives & Safety Contracts (csrc/common)<br/>arch.cuh (xcore1000/1500 guards), wave64/mma/sdot4/pk_fma, watchdog.cuh"]
```

### Layer 0 — Hardware Primitives & Safety Contracts (`csrc/common/`)

- **`arch.cuh`**: Centralized `__MACA_ARCH__` capability macros (`KK_ARCH_XCORE1000`, `KK_ARCH_XCORE1500`), wave64 shuffle helpers, `mma_16x16x16i8` / `sdot4` / `pk_fma_f32` wrappers, and odd-stride (`STRIDE_I32 = 33`) LDS conflict-free helpers.
- **`watchdog.cuh`**: Mandatory bounded spin-wait / `clock64()` watchdog helpers so no device kernel can ever introduce an unbounded `while (...) {}` hang.

### Layer 1 — Domain Kernel Modules (`csrc/<domain>/`)

| Domain | Kernel File | Target Models / Workloads | Verified C550 Pure-CG Benefit |
| --- | --- | --- | --- |
| `attention` | `int8_paged_mqa.cu` | Sage-S2.1, GLM-5.1/5.2/5.3, DeepSeek-V3.2/V4 (`H=32/64`, MTP `next_n=1..5`) | `-6.04 ms` (`1.69×`) on 61L GLM-5.2; `-3.05 ms` (`1.24×`) on 61L DS-V3.2; `-0.90 ms` (`1.59×`) on 11L Sage21 480K |
| `attention` | `sparse_mla_int8_decode.cu` | Sparse MLA INT8 656B KV (`H=8/16`, `T<=65535`) | Lowers mixed-batch peak VRAM 3.75 GiB → 128 MB, accelerates decode |
| `attention` | `masked_mha_ctk64.cu` | Sparse prefill block-skipping INT8 MHA | Eliminates empty-block prefill work |
| `linear_attn` | `kda_recurrent.cu` | KDA / GDN hybrid decode (`K=128, V=128`) | Wave64 state-resident decode |
| `moe` | `w8a8_sdot4_gemm.cu` | Small-batch W8A8 MoE `w2` (`K=256`, `M<=64`) & `w13` (`M<=4`) | Eliminates zero-padding waste on C550 |
| `primitives` | `norm_act.cu` | `RMSNorm`, `SiluAndMul`, `HalfWave32 FusedRMSNormGated`, `mHC` | Model-agnostic decode primitives |

### Layer 2 — Runtime, Hash-Verified JIT & CUDAGraph-Safe Policy Router (`kernvane_kernels/runtime/`)

1. **`arch.py` (`ArchInfo`)**: Queries device architecture once per GPU index and caches `(family, num_sms, wave_size, lds_bytes)`. Never runs D2H syncs.
2. **`jit.py` (`KernelLibrary`)**:
    - Recursively follows `#include "..."` local headers to compute a deterministic SHA-256 content hash.
    - Checks prebuilt `.so` bundled in wheel against `.sha256` sidecar first (instant load, zero startup compile time).
    - Falls back to `fcntl.flock`-guarded atomic `mxcc` JIT into `~/.cache/kernvane-kernels/<arch>/<op>_<hash>.so` (8-rank TP safe).
3. **`policy.py` (`DispatchPolicy`)**:
    - **Hard Rule (CUDAGraph Safety)**: Routing decisions inspect **ONLY host tensor metadata** (`shape`, `dtype`, `stride`, `device`, `is_contiguous`, static flags) — **never** `.item()`, `aminmax()`, or D2H copies!
    - Supports per-op env toggles (`KERNVANE_KERNELS_DISABLE=int8_paged_mqa`), global kill switch (`KERNVANE_KERNELS_ENABLE=0`), debug reject logging (`KERNVANE_KERNELS_DEBUG=1`), and optional JSON autotune overrides (`KERNVANE_KERNELS_CONFIG=/path/to/tuned.json`).

### Layer 3 — DeepGEMM-Compatible Public API (`kernvane_kernels/api/`)

- Exposes **two layers of ergonomics**:
    - `can_use_<op>(...) -> bool` and `try_<op>(...) -> Tensor | None` for drop-in framework adapters (`vllm_metax`, SGLang) that want clean fallback to `deep_gemm` / Triton.
    - Direct strict entrypoints (`kernvane_kernels.int8_paged_mqa_logits(...)`) for standalone PyTorch callers.

---

## 3. Package Layout

```text
kernvane-kernels/
├── pyproject.toml                       # Zero vLLM deps (only torch>=2.4)
├── csrc/
│   ├── common/
│   │   ├── arch.cuh                     # xcore1000 / xcore1500 guards & MMA/sdot4 intrinsics
│   │   └── watchdog.cuh                 # Bounded spin-wait / clock64 watchdog helpers
│   ├── attention/
│   │   └── int8_paged_mqa.cu            # Flagship unified varlen + 4D MTP kernel
│   ├── linear_attn/
│   ├── moe/
│   └── primitives/
├── kernvane_kernels/
│   ├── __init__.py                      # Top-level exports
│   ├── runtime/
│   │   ├── arch.py                      # Cached ArchInfo (xcore1000 / xcore1500)
│   │   ├── jit.py                       # Recursive SHA-256 + flock + prebuilt sidecar loader
│   │   └── policy.py                    # CUDAGraph-safe (arch, op, shape) router + JSON override
│   ├── ops/
│   │   └── int8_paged_mqa.py            # First migrated op (can_use / try / direct API)
│   └── cli.py                           # `python -m kernvane_kernels.cli build --all`
└── tests/
    └── test_int8_paged_mqa.py           # Standalone CPU contract + GPU CUDAGraph parity tests
```

---

## 4. Integration Pattern (Thin Adapter in `vllm_metax` & SGLang)

Once `kernvane-kernels` is installed, `vllm_metax/utils/deep_gemm.py` (or SGLang's DSA indexer) becomes a 5-line thin adapter:

```python
try:
    from kernvane_kernels import try_int8_paged_mqa_logits
except ImportError:
    try_int8_paged_mqa_logits = None
```

No `vllm` logger assumptions, no `vllm_metax` patch hooks, no duplicated `mxcc` build code.

---

## 5. Three-Phase Zero-Breakage Migration Roadmap

1. **Phase 1 (Bootstrap & Pilot — Ready Now)**:
    - Publish `kernvane-kernels` v0.1 with Layer 0–3 runtime + `int8_paged_mqa` as the pilot operator.
    - Keep `vllm_metax/ops/c550_int8_paged_mqa.py` working out-of-the-box in `kernvane` (optionally delegating to `kernvane_kernels` if installed).
2. **Phase 2 (Full C550 Kernel Consolidation)**:
    - Move `c550_decode_ops.cu`, `c550_moe_kda_ops.cu`, and `masked_mha_ctk64.cu` into `csrc/{attention,linear_attn,moe,primitives}/` sharing `csrc/common/arch.cuh`.
    - Build precompiled `.so` + `.sha256` wheels in CI (matching `MACA` / `PyTorch` matrix) so production images have zero cold-start JIT.
3. **Phase 3 (Multi-Arch `C600` & Autotune Profiles)**:
    - Add `xcore1500` (`mma_16x16x32i8`) specializations under the same Layer 2 policy router.
    - Add offline pure-CUDAGraph autotuner CLI (`kernvane-kernels tune --model glm52|sage21|dsv32`) emitting versioned JSON dispatch tables.
