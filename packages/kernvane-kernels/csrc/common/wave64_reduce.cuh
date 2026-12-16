// SPDX-License-Identifier: Apache-2.0
// Wave64 collective reductions and IEEE-754 ordered key helpers for C550/C600.
#pragma once

#include "arch.cuh"

namespace kernvane_kernels {

__device__ __forceinline__ int qwave16_sum_i32(int v) {
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 8);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 4);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 2);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 1);
  return v;
}

__device__ __forceinline__ float halfwave32_sum_f32(float v) {
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 16);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 8);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 4);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 2);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 1);
  return v;
}

__device__ __forceinline__ int wave64_sum_i32(int v) {
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 32);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 16);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 8);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 4);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 2);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 1);
  return v;
}

__device__ __forceinline__ float wave64_sum_f32(float v) {
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 32);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 16);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 8);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 4);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 2);
  v += __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 1);
  return v;
}

__device__ __forceinline__ float wave64_max_f32(float v) {
  v = fmaxf(v, __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 32));
  v = fmaxf(v, __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 16));
  v = fmaxf(v, __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 8));
  v = fmaxf(v, __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 4));
  v = fmaxf(v, __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 2));
  v = fmaxf(v, __shfl_xor_sync(KK_FULL_WAVE_MASK, v, 1));
  return v;
}

struct ValIdxF32 {
  float val;
  int32_t idx;
};

__device__ __forceinline__ ValIdxF32 argmax_pair(ValIdxF32 a, ValIdxF32 b) {
  // Deterministic tie-breaking: lowest index wins on equal value.
  if (b.val > a.val || (b.val == a.val && b.idx < a.idx)) {
    return b;
  }
  return a;
}

__device__ __forceinline__ ValIdxF32 wave64_argmax_f32(float val, int32_t idx) {
  ValIdxF32 cur{val, idx};
#pragma unroll
  for (int offset = 32; offset >= 1; offset >>= 1) {
    ValIdxF32 other;
    other.val = __shfl_xor_sync(KK_FULL_WAVE_MASK, cur.val, offset);
    other.idx = __shfl_xor_sync(KK_FULL_WAVE_MASK, cur.idx, offset);
    cur = argmax_pair(cur, other);
  }
  return cur;
}

// Total-order bijection from IEEE-754 float to uint32_t for exact radix TopK.
// Larger floats map to strictly larger uint32_t keys; NaN maps to 0 (lowest).
__device__ __forceinline__ uint32_t fp32_to_ordered_u32(float x) {
  if (isnan(x)) return 0u;
  uint32_t u = __float_as_uint(x);
  uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
  return u ^ mask;
}

}  // namespace kernvane_kernels
