# Build the bundled Kernvane stack

Kernvane carries the complete engine source in `engine/`, the MetaX
backend in the repository root, and the standalone C550 kernel package in
`packages/kernvane-kernels/`. There is no Git submodule or separately
installed upstream engine wheel. All three wheels (`vllm`, `vllm-metax`, and
`kernvane-kernels`) are built from the same Kernvane commit. The provided
service launcher uses the Python frontend;
it does not require the optional Rust frontend at runtime.

[kernvane.lock.json](../../kernvane.lock.json) records the upstream source
commits and the build runtimes. The engine was imported from v0.33.0
at `4ba787e`; the backend starts at `e99d9b5`. Their upstream licenses and
source identities are kept. The root repository hooks exclude `engine/` so
they do not rewrite the imported source; the engine retains its own checks.

## Build on Linux

Prepare a dedicated Linux virtual environment with Python 3.11 or 3.12,
the MetaX Torch build of the validated runtime in the lock, the MetaX SDK,
`cmake_maca` on `PATH`, and the trusted build dependencies in
[requirements/build.txt](../../requirements/build.txt). The default build uses
the precompiled provider. Install the matching provider, runtime dependencies,
and driver separately according to the MetaX environment setup. Do not install the upstream GPU wheel or
use the engine's standalone CUDA build requirements in this environment.

From a clean checkout, using the selected virtual environment:

```sh
python tools/kernvane.py plan
python tools/kernvane.py build --output ../kernvane-wheels --jobs 2
python -m pip install --no-index --no-deps ../kernvane-wheels/*.whl
python -m pip check
```

The build command exports tracked source into a temporary directory, reuses
the selected runtime, and does not resolve or download a release engine
wheel. The wheel directory must be outside the checkout and empty. It
contains all three wheels (`vllm`, `vllm-metax`, and `kernvane-kernels` with
bundled `.cu`/`.cuh` sources) and a manifest with their SHA-256 digests. All
package versions carry the Kernvane commit identifier. The application
launches with matching packages installed, rather than falling back
to another engine installed in the environment. The launcher checks all three
versions before starting the isolated server, even when fast paths are disabled.
Disabling an optimization does not remove the engine's kernel API dependency.

For source development, the MetaX bridge resolves the checkout's kernel package
before the first import. Restart Python after switching checkouts: do not mix a
previously imported wheel and new source modules in one interpreter. The native
Qwen4 kernels can be imported without vLLM. Their graph registrations, W9
context checks and weight preparation remain in the MetaX adapter.

For native backend changes, add `--provider source` to both the build and
serve commands. This makes the backend build its own source kernels instead
of using the precompiled provider. The two profiles are versioned separately
and cannot be accidentally mixed by the launcher.

## Build against a dev runtime

The lock lists exactly one `validated` runtime, which is the default, and any
number of `dev` runtimes. A `dev` entry records one further MetaX Torch build
that the sources are known to build against. `python tools/kernvane.py plan`
shows the selected entry, and `--runtime <id>` selects a `dev` entry for
`plan` and `build`. A build records its runtime and the SDK version, offload
arch and job count it used in `build.json`. Measurements from a `dev` build
are not benchmark evidence. A `dev` build also drops the private-wheel pins
from the exported copy of `requirements/`, so its wheels carry no metadata for
wheels that only the image provides. Install them with `--no-deps` into the
environment they were built in.

Give each runtime its own environment over the image Python, so the private
wheels of the image are reused instead of resolved:

```sh
python tools/kernvane.py env --output ../kernvane-env
../kernvane-env/bin/python tools/kernvane.py deps --provider source
../kernvane-env/bin/python tools/kernvane.py build --provider source \
  --runtime metax3.10.2.6-torch2.10 --output ../kernvane-wheels
```

`env` creates a `venv` with `--system-site-packages` and writes the installed
private wheels to `kernvane-constraints.txt` inside it. `deps` installs the
public runtime and build requirements with those wheels pinned and leaves
`requirements/` untouched. It reports the private wheels the image does not
provide as validation gaps. The precompiled provider needs the `mcoplib`
package of the image; `--provider source` builds the backend kernels instead.

The build passes the arch reported by the SDK's `__metaxgpu_arch` to cu-bridge
through `CUCC_TARGETS`, and an exported `CUCC_TARGETS` takes precedence.
Without an arch, `mxcc` targets the generic family arch rather than the
installed device. `--jobs` defaults to `MAX_JOBS` or the cgroup CPU quota and
never exceeds that quota; the host core count is not used.

`metax3.10.2.6-torch2.10` was exercised on a MetaX C550 (`xcore1002`) with the
3.10.2.6 SDK and the source provider. Both wheels built, and the UVA ownership
bridge passed the `get_cuda_view_from_cpu_tensor` cases of
`tests/kernels/core/test_tensor_views.py`.

## Smoke test on an allocated C500

Use an isolated environment and a read-only checkpoint already present on
the machine. Defaults bind the service to loopback.

```sh
python tools/kernvane.py serve --model "$QWEN_DIR" --port 18000 -- \
  --served-model-name qwen27b --dtype bfloat16 --language-model-only \
  --max-model-len 2048 --max-num-seqs 1 --block-size 1024
```

Check `/health`, then one small completion. Confirm the MetaX platform
is selected and the device is released on exit. The source import does
not imply the paired wheels have passed runtime validation. Keep the
unmodified baseline separate from later Wave64, quantization, and draft
decoding changes; do not carry over benchmark numbers from the older
Lab runtime as results for this stack.
