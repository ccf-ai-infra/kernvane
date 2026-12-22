# Resident kernel feedback (experimental, offline only)

Keep the model loaded across native kernel edits. Compile a candidate once,
validate it on **every** TP rank, run a fixed short model probe, then restore
and verify the original decode graphs. No service or plugin is registered.
A change is never promoted automatically.

**Use only your own isolated, idle allocation and trusted local source.**
A digest pins bytes, not behavior. This tool builds and loads native code,
overwrites all non-null KV pages with sentinels between trials, and changes
the graph pool. Never attach it to a serving engine or an in-flight request.
Allow memory for a full weight mirror, two graph bundles during the swap,
and at least 4 GiB of free headroom per rank.

## Supported sites

Single-host TP4 or TP8 with BF16 weights and KV. The worker replaces **one
instance method in layer 0** at a time, not a class, global backend or
collective. It uses the V2 runner, eager prefill and full decode graphs at
widths 1, 2, 4 and 8. No speculative decoding, prefix caching, EP, PD, DBO,
LoRA, async scheduling or online traffic.

| Site | Checkpoint | Scope |
| --- | --- | --- |
| `rms` | Qwen3-8B | First no-residual input RMSNorm, H=4096. Bit-exact only. |
| `gemm` | Qwen3-8B | Local BF16 output projection, K=1024/512, N=4096. The original row-parallel layer still performs its reduction. |
| `attn` | Qwen3-8B | Single-query causal GQA, 8/4 query heads, 2/1 KV heads, D=128, 16-token pages, up to 256 tokens. The engine still writes KV. |
| `moe_sum` | Qwen3-30B-A3B | Local sum of 8 already-weighted expert outputs, H=2048. Not the router, expert GEMMs or a cross-rank reduction. |

These are editable probe kernels, not production implementations. The
hardware target and SDK are checked by `native_artifacts.py`. Use a matching
installed checkout of this branch, including the V2 capture-stream option,
the native compiler and the project runtime. The restricted shape and ABI
checks are intentional. Do not remove them to run another checkpoint.

## Reproduce

From the repository root, check the allocation before and after each run.
Use one private writable directory visible to all ranks. Set `MODEL` to a
local checkpoint, not a repository ID. For TP8 select all eight devices
and change the positional TP argument. Use a fresh directory and tag for
each command.

```sh
python3 -B -m unittest discover -s tools/devmode -p 'test_*.py'

umask 077
export LAB="$(mktemp -d)"
export MODEL=/absolute/path/to/Qwen3-8B
export KERNVANE_DEV_REUSE_CAPTURE_STREAM=1 KERNVANE_DEV_FIXED_WORKSPACE=1
export KERNVANE_DEV_KEEP_STATIC_GC=0 VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_HOST_IP=127.0.0.1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=120
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_TRITON_USE_TD=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR="$LAB/jit" VLLM_CACHE_ROOT="$LAB/cache"
export MACA_VISIBLE_DEVICES=0,1,2,3
export CUDA_VISIBLE_DEVICES="$MACA_VISIBLE_DEVICES"
tag=smoke
mkdir "$LAB/$tag.work"
cp tools/devmode/*.py tools/devmode/*.cu "$LAB/$tag.work/"
export PYTHONPATH="$LAB/$tag.work:${PYTHONPATH:-}"
mx-smi
# Stop here unless the devices are idle, healthy and assigned to you.
python3 -B -u "$LAB/$tag.work/tp_session.py" "$tag" 4 \
    --native --retain-stock --smoke --allow-rounded --sites gemm attn
mx-smi
```

- For the expert sum, use the MoE checkpoint and `--sites moe_sum` alone.
  For RMSNorm use `--sites rms` and omit `--allow-rounded`.
- `--smoke` runs a one-rank veto and two trials per site. For a timing
  study replace it with `--repeat 10`: trial 1 uses the veto's build, 2–20
  are fresh builds, and 21–30 reuse the most recent eight artifacts.
  Synthetic variants change wave counts or unrolling and work assignment.
  Do not use the first trial in either timing bucket.
- For manual edits replace `--smoke` with `--stdin`, select exactly one
  site and wait for `READY`. Atomically replace the corresponding
  `native_<site>.cu` in the private copy and send its SHA-256 hex digest
  on stdin. Wait for the complete `round` or `rejected` record before the
  next edit. Send `stop` to close. Keep the exported C ABI, stream,
  shape limits, write bounds and device revision markers unchanged.
- Optional standalone probes use two idle devices without a process group.
  Use a separate fresh `$LAB/smoke` copy of the same files for each of
  `probe_native.py` (RMSNorm) and `probe_sites.py` (the other sites).
  Follow the repository's [hardware safety rules](../../docs/developing/metax_c550_kernel_safety.md).

## Interpreting the results

`$LAB/results/$tag.jsonl` is a **local** diagnostic, not a publication
artifact. Each scripted trial starts before the atomic source write.
`feedback` stops when candidate TPS and all device witnesses are available.
`ready` includes rollback, the same model probe on stock, byte checks and
cleanup. Startup, one-time precompiled headers and separately sampled
host memory are outside both timers. In stdin mode the timer begins after
digest receipt. Do not report cache hits as new builds.

The probe uses 128 input tokens, a first token, then eight greedy decode
steps. It measures C1 and C8 every trial, adding C2 and C4 every fifth
trial and on the last scripted trial. Compare `candidate.rows` with
`rollback.rows` at the same width. Repeated short, fixed prompts detect
some state errors but do not establish quality or serving throughput.

## Safety and rollback

1. Only the controller compiles. Every rank verifies the source, artifact,
   device, revision and guarded outputs before any rank installs a binding.
   Rejecting one vote leaves all ranks on stock. The process keeps at most
   64 distinct shared objects alive and never unloads a live kernel.
2. Capture four fresh candidate graphs on a dedicated rank-local stream.
   Preserve the original graphs, pool and output buffer; check that inputs,
   weights, KV addresses, workspace and output canaries remain valid.
   Original and candidate execution are strictly serialized.
3. Distinguish a stale implicit-capture status from a failed launch:
   log a pre-existing 906 only after verifying active capture on the
   dedicated stream and a clean second status read. Any error from the
   candidate launch is fatal. Invalid physical pages are masked before
   loads and reported as faults; the negative tests include null,
   negative and out-of-pool IDs.
4. Release the candidate, restore the original graph objects without
   recapture and re-run the model. Verify identical stock tokens, byte
   equality of all weights and clearing of non-null KV. A failed switch,
   stale generation, invalid storage or unexpected device fault ends
   the isolated session. Do not reuse a suspect worker group.

By default preflight requires exact results. `--allow-rounded` permits
candidate differences only within the numerical guard (relative L2 at
most 0.008, maximum absolute error at most 2% of reference peak plus 1e-6).
Candidate token mismatches are then **reported**, not interpreted as a
quality pass. Rollback output must always match stock exactly.
