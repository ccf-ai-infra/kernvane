# Kernvane Agent & Engineering Guide

Kernvane is a MetaX C550/MACA inference performance engineering repository
bundling a pinned vLLM engine (`engine/`) and the MetaX backend (`vllm_metax/`).

## Required Reading by Task

Load only the documents relevant to your task before writing code or running
benchmarks:

- **Native `mxcc` kernels, P2P/IPC collectives, or multi-GPU debugging**:
  read [docs/developing/metax_c550_kernel_safety.md](docs/developing/metax_c550_kernel_safety.md) first.
- **Production serving performance tuning, online latency or throughput
  regressions, or rollout benchmarking**: before changing flags or sending
  traffic, follow the [serving benchmark runbook](docs/developing/production_serving_benchmark.md).
  Skip this runbook for isolated kernel microbenchmarks and unrelated work.
- **Performance optimization, profiling, or proposing new C550 kernels**:
  read [docs/developing/metax_c550_optimization_guide.md](docs/developing/metax_c550_optimization_guide.md) first
  (includes measured rooflines and verified negative proofs to avoid wasted work).
- **GLM-5 Next / Sage21 serving, flags, TP8 baselines, or Mooncake 512K**:
  read [docs/developing/model/glm5next.md](docs/developing/model/glm5next.md)
  and [vllm_metax/models/glm5next/SPEC.md](vllm_metax/models/glm5next/SPEC.md).
- **Building wheels or preparing a runtime environment**:
  read [docs/developing/kernvane_stack.md](docs/developing/kernvane_stack.md).

## Hard Hardware Safety Guardrails (MetaX C550 / MACA)

1. **No unbounded GPU spin-waits**: every device polling loop must include a
   bounded iteration or `clock64()` watchdog (~200–500 ms) that records an
   error flag and exits cleanly.
2. **Staged bring-up**: validate new memory flags, IPC modes, or collectives in
   order: 1-GPU alloc/free -> 2-GPU host-barrier read/write -> 2-GPU
   watchdog + CUDAGraph -> 4/8-GPU scale-out.
3. **Stop on driver queue warnings**: if logs show
   `[MXKW][E] ioctl create queue block timeout`, `mxc_queue_acquire failed`, or
   any GPU becoming `Not Available` in `mx-smi`, stop launching jobs immediately.
4. **Avoid `kill -9` on active GPU kernels**: prefer bounded exits and `SIGTERM`
   teardown; run `mx-smi` health checks before and after multi-GPU runs.
5. **Coherent P2P allocations**: cross-GPU signal buffers on C550 require
   `mcExtMallocWithFlags(..., mcDeviceMallocFinegrained)`.

## Pull Request & Code Quality Rules

- Check open PRs and recent commits before implementing to avoid duplicate work
  or merge conflicts.
- Keep `engine/` changes minimal; prefer `vllm_metax/` OOT registrations,
  `vllm_metax/ops/`, or targeted patches with strict shape/dtype guards and
  independent environment switches.
- Run `ruff check`, `ruff format`, `clang-format` (on `.cu`/`.cuh`/`.cpp`),
  `typos`, and unit/GPU parity tests on all changed files before pushing.
- Include apples-to-apples A/B benchmark numbers and accuracy checks in
  performance PR descriptions, without exposing internal IPs, private paths, or
  credentials.
- Do not delete `engine/README.md` (required by `engine/pyproject.toml`).
