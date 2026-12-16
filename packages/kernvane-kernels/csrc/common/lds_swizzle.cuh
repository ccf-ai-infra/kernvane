// SPDX-License-Identifier: Apache-2.0
// Bank-conflict-free 32-bank LDS addressing helpers for MetaX C550/C600.
// Prefer layout.cuh (Layout2D / Swizzle<B,M,S> / LdsTile) for new kernels.
#pragma once

#include <cstdint>

#include "layout.cuh"

namespace kernvane_kernels {

constexpr int KK_LDS_NUM_BANKS = 32;

__device__ __forceinline__ int lds_odd_stride_offset(int row, int col,
                                                     int stride_odd) {
  return row * stride_odd + col;
}

// XOR swizzle for 16-byte (uint4) tiles across 32 LDS banks (4 banks per u4).
__device__ __forceinline__ int lds_swizzle_u4_col(int row, int col_u4) {
  return col_u4 ^ (row & 7);
}

}  // namespace kernvane_kernels
