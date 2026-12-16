// SPDX-License-Identifier: Apache-2.0
// Architecture capability guards and wave64 intrinsics for kernvane-kernels.
#pragma once

#include <cstdint>

#if defined(__MACA_ARCH__) && __MACA_ARCH__ < 1500
  #define KK_ARCH_XCORE1000 1
  #define KK_ARCH_XCORE1500 0
#elif defined(__MACA_ARCH__) && __MACA_ARCH__ >= 1500
  #define KK_ARCH_XCORE1000 0
  #define KK_ARCH_XCORE1500 1
#else
  #define KK_ARCH_XCORE1000 0
  #define KK_ARCH_XCORE1500 0
#endif

namespace kernvane_kernels {

using i32x4 = __NATIVE_VECTOR__(4, int32_t);
using f32x2 = __NATIVE_VECTOR__(2, float);

constexpr int KK_WAVE_SIZE = 64;
constexpr int KK_LDS_STRIDE_I32 =
    33;  // Odd stride eliminates 32-bank conflicts

__device__ __forceinline__ i32x4 mma_16x16x16_i8(int32_t a, int32_t b,
                                                 i32x4 acc) {
#if KK_ARCH_XCORE1000
  return __builtin_mxc_mma_16x16x16i8(a, b, acc);
#else
  (void)a;
  (void)b;
  return acc;
#endif
}

__device__ __forceinline__ f32x2 pk_fma_f32(f32x2 a, f32x2 b, f32x2 c) {
#if defined(__MACA_ARCH__)
  return __builtin_mxc_pk_fma_f32(a, b, c);
#else
  return f32x2{a[0] * b[0] + c[0], a[1] * b[1] + c[1]};
#endif
}

}  // namespace kernvane_kernels
