# Isolated MoE alignment

Small routed batches can use the existing single-block wave64 alignment kernel
without installing the rest of the native decode extension. The plugin calls
the shared `vllm._custom_ops.moe_align_block_size` patch. Models should keep using
this entry point rather than installing a second replacement or copying a
function reference under a different name.

## Build and select

In a configured C550 development checkout with the matching PyTorch and MACA
toolchain, build **before** starting the worker:

```bash
python tools/build_moe_align.py --install
python -m pytest -q tests/patch/test_fast_moe_align.py
```

Without `--install`, the command builds and verifies the module in the extension
cache only. With it, the module is installed into this checkout as
`vllm_metax/ops/_moe_align.so`. This does not update a separately installed wheel.
The translation unit is shared with the full extension, but only alignment
is exposed. This module does not disable other extensions already installed.

The plugin prefers the standalone binding, then checks the existing full
extension. Rebuild older unguarded binaries to enable the fast path. The
original operator remains available when no checked binding is found.
Both `KERNVANE_C550_FAST_DECODE_OPS` and `KERNVANE_C550_FAST_MOE_ALIGN` default
to enabled. Set the latter to `0` before startup to disable alignment only.
Restart workers and recapture graphs after changing binaries or switches.

## Buffer contract

- One device, int32 or int64 routes, 1–1024 **routing entries** (not requests),
  1–512 experts, block size 1–64, no expert map or scatter index. Other routes
  retain the original implementation.
- Use contiguous, disjoint int32 output views. For N entries, E experts and
  block size B, reserve at least `L = min(N * B, N + E * (B - 1))` token slots,
  `ceil(L / B)` expert slots and one count. The token view needs a 16-byte
  aligned start. The kernel initializes padding throughout both supplied
  views, so slice shared allocations to the region owned by this operation.
- Malformed workspaces on the native path raise before launch. Tests cover
  nonzero offsets, guard regions, aliases and graph replay with changing routes.
  Do not use a failed workspace check as a reason to retry with unchecked buffers.
