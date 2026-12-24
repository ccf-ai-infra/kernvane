# Kernvane Documentation

This directory organizes user deployment guides and developer/performance
engineering documentation for Kernvane on the MetaX MACA stack.

## Getting Started (`docs/getting-started/`, 中文)

Step-by-step tutorials and operational guides for deploying models on MetaX
C550 GPUs:

- [开始使用 Kernvane](getting-started/README.md) — overview, verified hardware
  requirements and phase index
- [Tutorial · 在一张沐曦 C550 上部署 Qwen4-35B-A3B](getting-started/tutorial-qwen4-c550.md) —
  full walkthrough from container setup and wheel build to first chat completion
- [How-to Guide · Qwen4-35B-A3B/C550 部署进阶任务](getting-started/how-to-qwen4-c550.md) —
  advanced configuration and troubleshooting
- [Explanation · Kernvane 的技术创新与工程难点](getting-started/explanation-kernvane.md) —
  architecture and engineering rationale
- [模力方舟容器准备与登录](getting-started/moark-container-setup.md) —
  container setup reference

## Developer & Performance Engineering (`docs/developing/`)

Build system, serve presets, kernel safety, roofline analysis and model-specific
guides:

- [Stack & Build Guide](developing/kernvane_stack.md) — lockfile runtimes,
  dependencies and building `vllm` / `vllm-metax` / `kernvane-kernels`
- [Serve Profiles](developing/serve_profiles.md) — `tools/kernvane.py serve`
  profiles, Adaptive-K and Native / Mooncake KV offloading options
- [Production Serving Benchmark](developing/production_serving_benchmark.md) —
  multi-profile concurrent serving benchmarks
- [C550 Kernel & P2P Safety Guide](developing/metax_c550_kernel_safety.md) —
  bounded watchdogs, staged bring-up and GPU health checks
- [C550 Roofline & Kernel Optimization Guide](developing/metax_c550_optimization_guide.md) —
  hardware ceilings, active native kernel portfolio and negative proofs
- [`kernvane-kernels` RFC](developing/kernvane_kernels_rfc.md) — standalone
  MetaX GPU kernel package architecture
- [Wave64 Eager Gemma RMSNorm](developing/gemma_rmsnorm_wave64.md) — Wave64
  RMSNorm implementation notes
- [GLM-5 Next / Sage21 Guide](developing/model/glm5next.md) — 8× C550 TP8
  baselines, switches and 512K KV offloading
