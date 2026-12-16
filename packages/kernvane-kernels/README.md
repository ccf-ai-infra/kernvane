# kernvane-kernels

Standalone, zero-vLLM-dependency MetaX C550/C600 (`xcore1000` / `xcore1500`) GPU kernel library inspired by DeepGEMM.

## Architecture

- **Layer 0 (`csrc/common/`)**: `__MACA_ARCH__` guards, wave64 MMA/sdot4/pk_fma intrinsics, bounded spin-wait watchdog (`watchdog.cuh`).
- **Layer 1 (`csrc/<domain>/`)**: Self-contained `.cu` kernels (`attention/`, `linear_attn/`, `moe/`, `primitives/`).
- **Layer 2 (`kernvane_kernels/runtime/`)**: Cached `ArchInfo`, recursive SHA-256 + `fcntl.flock` JIT/prebuilt loader, CUDAGraph-safe host-metadata dispatch policy.
- **Layer 3 (`kernvane_kernels/ops/`)**: DeepGEMM-compatible `can_use_*` / `try_*` / strict APIs reusable from `vllm_metax`, SGLang, or standalone PyTorch scripts.

## Quick Start

```bash
pip install -e ".[dev]"
kernvane-kernels build --all --install
pytest -v
```
