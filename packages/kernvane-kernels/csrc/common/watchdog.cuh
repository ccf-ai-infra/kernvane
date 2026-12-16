// SPDX-License-Identifier: Apache-2.0
// Mandatory bounded spin-wait watchdog helper for MetaX device kernels.
#pragma once

#include <cstdint>

namespace kernvane_kernels {

struct BoundedWatchdog {
  uint64_t start_cycles;
  uint64_t max_cycles;
  int max_iters;
  int iter;

  __device__ __forceinline__ BoundedWatchdog(uint64_t max_cycles_ = 500000000ULL,
                                             int max_iters_ = 1 << 24)
      : start_cycles(clock64()),
        max_cycles(max_cycles_),
        max_iters(max_iters_),
        iter(0) {}

  __device__ __forceinline__ bool expired() {
    ++iter;
    if (iter >= max_iters) return true;
    if ((iter & 255) == 0) {
      return (clock64() - start_cycles) >= max_cycles;
    }
    return false;
  }
};

}  // namespace kernvane_kernels
