# Kernvane Agent & Engineering Guide

Kernvane is a MetaX C550/MACA inference performance engineering repository
maintaining the vLLM engine in-tree (`engine/vllm/`) alongside the MetaX
backend (`vllm_metax/`).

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
  read [docs/developing/metax_c550_optimization_guide.md](docs/developing/metax_c550_optimization_guide.md)
  and scan [docs/developing/experiments.jsonl](docs/developing/experiments.jsonl) first
  (includes measured rooflines, prior A/B outcomes, and verified negative proofs
  to avoid wasted work).
- **Serving presets and validated launch parameters**:
  read [docs/developing/serve_profiles.md](docs/developing/serve_profiles.md)
  and inspect resolved flags with
  `python tools/kernvane.py serve --model <model> --profile <name> --dry-run`.
- **GLM-5 Next / Sage21 serving, flags, TP8 baselines, or Mooncake 512K**:
  read [docs/developing/model/glm5next.md](docs/developing/model/glm5next.md)
  and [vllm_metax/models/glm5next/SPEC.md](vllm_metax/models/glm5next/SPEC.md).
- **Building wheels or preparing a runtime environment**:
  read [docs/developing/kernvane_stack.md](docs/developing/kernvane_stack.md).

## Local Environment & Optimization Knowledge Loop

To carry host context consistently across sessions and accumulate team
optimization knowledge without leaking private infrastructure details:

1. **Load local host context first**: if a gitignored `AGENTS.local.md` exists
   at the repository root (copy from [AGENTS.local.example.md](AGENTS.local.example.md)),
   read it for SSH host aliases, venvs, model directories, NIC types, and safe
   port ranges. Never copy internal IPs, hostnames, private paths, or
   credentials into tracked files, commits, or PRs.
2. **Capture a sanitized environment fingerprint before benchmarking**: run
   `python tools/kernvane.py env-check` so every measurement is bound to GPU
   count/model, Driver/MACA version, RDMA NIC class, and package/git SHA.
3. **Reuse single-source serving flags**: when a preset exists in
   `tools/kernvane.py serve --profile`, start from `--dry-run` and override
   only the single knob under test instead of hand-assembling long flag lists.
4. **Record outcomes (wins and negative proofs alike)**: after any A/B
   experiment, append a sanitized line to
   [docs/developing/experiments.jsonl](docs/developing/experiments.jsonl) using
   `python tools/kernvane.py record-exp ...`. Promote merged wins and disproved
   hypotheses into
   [docs/developing/metax_c550_optimization_guide.md](docs/developing/metax_c550_optimization_guide.md)
   and `tools/kernvane.py` serve profiles.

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

## Code Placement & Architecture Policy

- **Edit `engine/vllm/` directly** for core engine, scheduler, KV-cache,
  attention, and model-level features or bugfixes — `engine/vllm/` is maintained
  in-tree in Kernvane.
- **No new monkey patches under `vllm_metax/patch/`**: runtime monkey patching
  of `engine/vllm/` is banned (ratchet-enforced by
  `tools/pre_commit/check_no_new_monkey_patches.py`). When migrating legacy
  patches into `engine/vllm/`, delete the patch file and shrink
  `LEGACY_PATCH_ALLOWLIST`.
- **Place reusable MetaX/C550 native kernels in `packages/kernvane-kernels/`**
  (with strict shape/dtype guards, `hasattr` stale-`.so` fallbacks, and
  independent environment switches). Legacy `vllm_metax/ops/csrc/`,
  `vllm_metax/ops/*.py`, root `csrc/`, `vllm_metax/models/`, and
  `engine/vllm/ -> vllm_metax` imports are shrink-only ratchets enforced by
  `tools/pre_commit/check_vllm_metax_boundaries.py`.

## Pull Request & Code Quality Rules

- Check open PRs and recent commits before implementing to avoid duplicate work
  or merge conflicts.
- Run `ruff check`, `ruff format`, `clang-format` (on `.cu`/`.cuh`/`.cpp`),
  `typos`, and unit/GPU parity tests on all changed files before pushing.
- Include apples-to-apples A/B benchmark numbers and accuracy checks in
  performance PR descriptions, without exposing internal IPs, private paths, or
  credentials.
- Do not delete `engine/README.md` (required by `engine/pyproject.toml`).
