# Kernvane

Kernvane is an inference performance engineering project on the MetaX MACA
stack. It carries a pinned vLLM engine and the MetaX backend in one repository,
and adds opt-in Prefill and Decode paths that are validated one at a time
against an unmodified baseline.

It builds on the [MetaX plugin](https://github.com/MetaX-MACA/vLLM-metax); it is
not an official MetaX release and not a fork of the vLLM core repository.

[Performance Dashboard](https://ccf-ai-infra.github.io/kernvane/) | [Publication guide](docs/performance/README.md)

## Contents

- `engine/` — vLLM `v0.33.0` source, pinned at `4ba787e`
- `vllm_metax/` — the MetaX backend, based on `v0.33.0-dev` at `e99d9b5`
- `tools/kernvane.py` — `env` / `deps` / `plan` / `build` / `serve` launcher
  that prepares an environment over the installed image runtime, exports the
  tracked source and builds both wheels from one commit
- `tests/` — operator parity, dispatch-guard and contract tests
- `docs/developing/` — build, overlay and per-optimization records

`kernvane.lock.json` records the upstream commits and the build runtimes: one
`validated` runtime, which is the default, and any number of `dev` runtimes.
The engine keeps its own license and checks; the repository hooks exclude
`engine/` so they do not rewrite imported source.

## Quick start

Both wheels are built from the same commit, against the validated runtime in
the lock (Python 3.11 or 3.12, MetaX Torch `2.13.0+metax3.10.1.3`, the MetaX
SDK, `cmake_maca` on `PATH`, and `requirements/build.txt`). The default build
uses the precompiled provider; add `--provider source` to both commands to
build the backend kernels from source instead. Keep the wheel directory
outside the checkout and empty.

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
on exit. The full procedure, including the provider and driver setup that must
come from the MetaX environment, is in
[docs/developing/kernvane_stack.md](docs/developing/kernvane_stack.md).

## Opt-in performance paths

Nothing below is enabled by default. Each entry has its own eligibility guard,
and an ineligible shape, dtype or architecture falls back to the baseline path.

| Switch | What it changes | Documented result |
| --- | --- | --- |
| `KERNVANE_SAGE21_MASKED_MHA` | Block-skipping Masked MHA (`D=256`) for sparse MLA Prefill | 216.9 → 57.3 ms per 11-layer 8K step (3.80x) |
| `KERNVANE_SAGE21_FAST_KDA_KKT` | Tensor-Core KDA intra-chunk KKT | 121.7 → 27.3 ms (4.46x) |
| `KERNVANE_SAGE21_FAST_MHC` | Fused mHC post + sqrsum with a cached BF16 prenorm GEMM | 124.7 → 76.0 ms (1.64x) |
| `KERNVANE_SAGE21_FAST_RMSNORM_GATED` | Fused `FusedRMSNormGated.forward_oot` | 36.2 → 4.2 ms (8.6x) |
| `KERNVANE_SAGE21_FAST_SOLVE_TRIL` | Parallel 4-block `16x16` triangular inverse | 13.8 → 10.6 ms (1.30x) |
| `KERNVANE_SAGE21_W4A8_A2` | Multi-row SwiGLU with INT8 activation quant for W4A8 MoE | about 7 ms saved per step together with the MoE top-8 sum |
| `KERNVANE_SAGE21_FAST_MOE_SUM` | Vectorized top-8 MoE sum | |
| `KERNVANE_SAGE21_DENSE_MLA_2K` | Dense causal FlashAttention for the sparse MQA prefix | enables long sparse requests rather than a speedup |
| `VLLM_METAX_KPOOL_PAGED_DECODE` | Fused KPool paged Decode at batch size one | +4.50% Decode tok/s (C1), -1.77% end-to-end (C32) |

The operator figures and the cold-Prefill serving measurements behind them, with
their guards and parity checks, are recorded per optimization under
[docs/developing/model/](docs/developing/model/). The KPool result is a single
ordered comparison at batch size one and is opt-in for that reason.

The H32 long-context Prefill overlay is experimental:
[its record](docs/developing/model/glm5next-h32-long-prefill.md) documents that
the 768K retrieval probe did not find its key with the fixed scorer, so it is
not a production preset.

## Branches

- `baseline-v0.33.0-dev-20261204` pins the unmodified upstream baseline and does
  not move.
- `main` is the integration branch; optimization work arrives through pull
  requests against it.
- `perf/*` branches carry candidates that are not merged or enabled by default.

[C500-FORK.md](C500-FORK.md) explains the baseline, the contribution rules for
performance changes, and what a performance report has to pin down.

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
