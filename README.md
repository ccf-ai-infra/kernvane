# Kernvane

Kernvane is an inference performance engineering project on the MetaX MACA
stack. It carries a pinned vLLM engine and the MetaX backend in one repository,
and adds opt-in Prefill and Decode paths that are validated one at a time
against an unmodified baseline.

It builds on the [MetaX plugin](https://github.com/MetaX-MACA/vLLM-metax); it is
not an official MetaX release and not a fork of the vLLM core repository.

## Getting Started

New to Kernvane? Follow our [step-by-step guide](docs/getting-started/README.md)
(in Chinese) to deploy Qwen4-35B-A3B on a single MetaX C550, from environment
setup to your first inference request.

For advanced configurations and verified baselines, see:

- [Qwen4 single-GPU baseline (#72)](https://github.com/ccf-ai-infra/kernvane/issues/72) —
  single-C550 Qwen4-35B-A3B lossless long-context, Native CPU KV Offload and
  AutomationBench baseline
- [GLM-5 Next / Sage21 guide](docs/developing/model/glm5next.md) — 8× C550 TP8
  Decode/Prefill baselines, environment switches and Mooncake / Native KV
  offload

## Contents

- `engine/` — vLLM `v0.33.0` source, pinned at `4ba787e`
- `vllm_metax/` — the MetaX backend, based on `v0.33.0-dev` at `e99d9b5`
- `packages/kernvane-kernels/` — standalone MetaX native GPU kernel library
  (`kda_decode_fused`, `wave64_radix_topk`, `int8_paged_mqa`)
- `tools/kernvane.py` — `env` / `deps` / `plan` / `build` / `serve` launcher
  that prepares an environment over the installed image runtime, exports the
  tracked source and builds all three wheels (`vllm`, `vllm-metax`,
  `kernvane-kernels`) from one commit
- `tests/` — operator parity, dispatch-guard and contract tests
- `docs/` — [documentation index](docs/README.md) covering getting-started
  tutorials, build & serve guides, C550 kernel safety and model optimization

`kernvane.lock.json` records the upstream commits and the build runtimes: one
`validated` runtime, which is the default, and any number of `dev` runtimes.
The engine keeps its own license and checks; the repository hooks exclude
`engine/` so they do not rewrite imported source.

## Quick Start

All three wheels (`vllm`, `vllm-metax`, and `kernvane-kernels`) are built from
the same commit, against the validated runtime in the lock (Python 3.11 or 3.12,
MetaX Torch `2.13.0+metax3.10.1.3`, the MetaX SDK, `cmake_maca` on `PATH`, and
`requirements/build.txt`). The default build uses the precompiled provider; add
`--provider source` to both commands to build the backend kernels from source
instead. Keep the wheel directory outside the checkout and empty.

```sh
python tools/kernvane.py plan
python tools/kernvane.py build --output ../kernvane-wheels --jobs 2
python -m pip install --no-index --no-deps ../kernvane-wheels/*.whl
python -m pip check
```

A `dev` runtime from the lock is selected with `--runtime`. The
[stack guide](docs/developing/kernvane_stack.md) describes the environment,
dependency and provider setup it needs.

Smoke test on an allocated device, with a read-only checkpoint already on the
machine (the launcher binds to loopback by default):

```sh
python tools/kernvane.py serve --model "$MODEL_DIR" --port 18000 -- \
  --served-model-name local --dtype bfloat16 --language-model-only \
  --max-model-len 2048 --max-num-seqs 1 --block-size 1024
```

Check `/health`, then one small completion, and confirm the device is released
on exit. For preset launch profiles (e.g., `sage21-agent-tp8-fast` with
Adaptive-K and Native CPU/FS or Mooncake KV offload), see
[docs/developing/serve_profiles.md](docs/developing/serve_profiles.md).

## Documentation

Browse the full [Documentation Index](docs/README.md) or jump directly to a
section:

### Deployment and Serving

- [Getting Started with Kernvane (中文)](docs/getting-started/README.md) —
  end-to-end single-C550 Qwen4 deployment tutorial, how-to and architecture
  explanation
- [Stack & Build Guide](docs/developing/kernvane_stack.md) — runtime matrix,
  dependencies and three-wheel build workflow
- [Serve Profiles](docs/developing/serve_profiles.md) — ready-to-use
  `tools/kernvane.py serve --profile` presets and KV offloading flags
- [Production Serving Benchmark](docs/developing/production_serving_benchmark.md) —
  multi-profile workload simulation and serving regression guide

### Kernel Engineering and Safety

- [C550 Kernel & P2P Safety Guide](docs/developing/metax_c550_kernel_safety.md) —
  watchdog rules, staged bring-up and driver health checks
- [C550 Roofline & Kernel Optimization Guide](docs/developing/metax_c550_optimization_guide.md) —
  measured hardware limits, active kernel portfolio and verified negative proofs
- [`kernvane-kernels` RFC](docs/developing/kernvane_kernels_rfc.md) — standalone
  DeepGEMM-style MetaX GPU kernel library architecture
- [Wave64 Eager Gemma RMSNorm](docs/developing/gemma_rmsnorm_wave64.md) —
  exact Wave64 RMSNorm notes

### Model Guides

- [GLM-5 Next / Sage21 Guide](docs/developing/model/glm5next.md) — 8× C550 TP8
  Decode/Prefill baselines, environment switches and 512K prefix KV offloading

## Branches

- `baseline-v0.33.0-dev-20261204` pins the unmodified upstream baseline and does
  not move.
- `main` is the integration branch; optimization work arrives through pull
  requests against it.
- `perf/*` branches carry candidates under evaluation.

## Contributing

Read [AGENTS.md](AGENTS.md) before opening a change, and
[CONTRIBUTING.md](CONTRIBUTING.md) for the general workflow. In short:
`pre-commit run --all-files` must pass on the submitted tree, pull request
descriptions are written in English, and evidence must be reproducible without
internal paths, credentials or environment details.

```sh
python -m pytest -q tests/attention
```

## License

Apache-2.0, as found in the [LICENSE](./LICENSE) file. The repository contains
vLLM and vLLM-metax source under the same license; their upstream notices and
source identities are retained. The baseline is imported as a single root
commit; `kernvane.lock.json` pins the upstream commits and the expected build
runtime.
