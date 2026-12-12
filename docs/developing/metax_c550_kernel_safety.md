# Native Kernel and Multi-GPU P2P Safety Guide (MACA / C5xx)

This guide documents operational and kernel-design guardrails for developing
and benchmarking custom native `.cu` kernels, cross-CTA synchronization, and
multi-GPU MetaXLink P2P/IPC collectives on MACA (C5xx) devices—especially
inside containerized environments where `/sys` is mounted read-only and
`mx-smi -r` warm resets cannot be executed from within the container.

## 1. Failure Modes to Prevent

Two patterns commonly combine to wedge a GPU hardware queue into the
`Not Available` state (`[MXKW][E] ioctl create queue block failed`):

1. **Unbounded device spin-waits + `SIGKILL`**: Raw `while (...) {}` polling
   loops inside a P2P barrier or cross-CTA atomic wait cannot be preempted
   cleanly when a host timeout sends `SIGKILL` (`kill -9`). Repeatedly killing
   processes with hung spin-loops exhausts or wedges hardware queue blocks.
2. **Jumping directly to 4/8-GPU + CUDAGraph with unverified driver flags**:
   Memory allocation flags, IPC handle modes, or memory-ordering primitives
   that have not been validated on a minimal 1-GPU / 2-GPU probe can hang
   across all ranks simultaneously.

## 2. Mandatory Kernel Safety Rules

### 2.1 Never Write Unbounded GPU Spin-Waits

Every device-side polling loop (P2P barriers, cross-CTA flags, persistent
queues) must enforce a bounded iteration or `clock64()` watchdog (~200–500 ms)
that records an error flag and exits cleanly:

```cpp
constexpr uint64_t MAX_SPIN_ITERS = 50000000ULL;  // ~200-500 ms watchdog

__device__ __forceinline__ bool wait_flag_bounded(
    uint32_t* ptr, uint32_t target, int* err_flag
) {
    uint64_t spins = 0;
    while (atomicAdd_system(ptr, 0u) < target) {
        if (++spins > MAX_SPIN_ITERS) {
            atomicExch(err_flag, 1);
            return false;
        }
    }
    return true;
}
```

Host test harnesses must check `err_flag == 0` after synchronization so
synchronization bugs surface immediately as test assertion failures rather
than wedging hardware queues.

### 2.2 MACA Memory Allocation Flags for P2P / IPC

Standard `cudaMalloc` (`mcDeviceMallocDefault`) allocates L2-cached
coarse-grained memory. Cross-GPU MetaXLink polling against coarse-grained
memory can observe stale L2 values indefinitely and deadlock.

Reference flags from `mcr/mc_runtime_types.h` (for `mcExtMallocWithFlags`):

| Flag | Value | Coherency / Cache Behavior | P2P IPC Guidance |
| :--- | :---: | :--- | :--- |
| `mcDeviceMallocDefault` | `0x0` | Coarse-grained L2 write-back (same as `cudaMalloc`) | Do not use for cross-GPU polling signals |
| `mcDeviceMallocFinegrained` | `0x1` | Fine-grained system-coherent (`hipDeviceMallocFinegrained`) | **Verified** for cross-GPU P2P signal and staging buffers |
| `mcMallocSignalMemory` | `0x2` | Hardware signal memory (`hipMallocSignalMemory`) | Probe on 2 GPUs before scaling |
| `mcDeviceMallocWriteCoherence` | `0x3` | MACA write-coherence extension | Probe on 2 GPUs with IPC before multi-GPU/CUDAGraph use |

### 2.3 Staged Multi-GPU Bring-Up Protocol

Whenever introducing a new allocation flag, IPC handle mode, or cross-GPU
collective kernel, validate strictly in four stages:

1. **Stage 0 (1 GPU)**: Verify `mcExtMallocWithFlags` ->
   `cudaIpcGetMemHandle` -> `cudaFree` return codes with zero warnings.
2. **Stage 1 (2 GPUs, zero device spin)**: Exchange IPC handles, perform a
   single cross-GPU write and read separated by a host `dist.barrier()`, and
   verify exact numeric parity.
3. **Stage 2 (2 GPUs, bounded watchdog + CUDAGraph)**: Enable the bounded
   device barrier, verify multiple consecutive calls with distinct inputs
   (catches L2 stale-cache bugs), and verify CUDAGraph capture and replay.
4. **Stage 3 (4 / 8 GPUs)**: Scale to full TP world size and benchmark against
   MCCL.

## 3. Process Teardown and Health-Check Discipline

- **Pre-flight check**: Run `mx-smi` before multi-GPU runs to confirm all
  target GPUs are `Available` with no stray worker processes.
- **Wave-wide fence before cross-GPU signal**: Every wave that writes to a P2P
  staging buffer must execute `__threadfence_system()` prior to `__syncthreads()`
  and signaling peers. Calling `__threadfence_system()` only on `threadIdx.x == 0`
  leaves other waves' stores unflushed on Wave64 architectures.
- **Strict two-phase IPC teardown**: Never call `cudaFree()` on an IPC-exported
  buffer while any peer rank still holds an open mapping or in-flight stream
  work. Always tear down in strict order:
  `cudaDeviceSynchronize()` -> `dist.barrier()` -> `cudaIpcCloseMemHandle()` on
  all peer pointers -> `dist.barrier()` -> `cudaFree()` on local buffers ->
  `dist.destroy_process_group()`. Premature `cudaFree()` on fine-grained IPC
  buffers can trigger a cross-GPU page fault that leaves the device queue
  unrecoverable (`Not Available`) until a host reset.
- **Clean distributed shutdown**: Call `dist.barrier()` before
  `dist.destroy_process_group()` in multi-process benchmarks so ranks do not
  tear down asynchronously and stall collective cleanup.
- **Avoid `SIGKILL` on active GPU kernels**: Rely on bounded kernel watchdogs
  and `SIGTERM` teardown. Do not casually `kill -9` processes executing active
  GPU kernels.
- **Stop immediately on driver queue errors**: If logs report
  `[MXKW][E] ioctl create queue block timeout`, `mxc_queue_acquire failed`, or
  any GPU transitions to `Not Available`, stop launching new jobs immediately.
  In containers with read-only `/sys`, GPU warm reset (`mx-smi -r -i <id>`)
  must be performed on the host node or via Pod/node recovery.
