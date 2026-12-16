// SPDX-License-Identifier: Apache-2.0
// Architecture capability guards and wave64 intrinsics for kernvane-kernels.
#pragma once

#include <mcr/mc_runtime.h>
#include <maca_bfloat16.h>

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
using f32x4 = __NATIVE_VECTOR__(4, float);
using bf16x4 = __attribute__((__vector_size__(4 * sizeof(short)))) short;

constexpr int KK_WAVE_SIZE = 64;
constexpr uint64_t KK_FULL_WAVE_MASK = 0xffffffffffffffffULL;
constexpr int KK_LDS_STRIDE_I32 =
    33;  // Odd stride eliminates 32-bank conflicts

__device__ __forceinline__ int sdot4_i32(uint32_t a, uint32_t b, int c) {
#if defined(__MACA_ARCH__)
  char4 ca = *reinterpret_cast<const char4*>(&a);
  char4 cb = *reinterpret_cast<const char4*>(&b);
  return MC_KERN_FUNC(sdot4)(ca, cb, c, false);
#else
  const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
  const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
  return c + pa[0] * pb[0] + pa[1] * pb[1] + pa[2] * pb[2] + pa[3] * pb[3];
#endif
}

__device__ __forceinline__ int sdot16_u4(uint4 a, uint4 b, int c) {
  c = sdot4_i32(a.x, b.x, c);
  c = sdot4_i32(a.y, b.y, c);
  c = sdot4_i32(a.z, b.z, c);
  c = sdot4_i32(a.w, b.w, c);
  return c;
}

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

__device__ __forceinline__ f32x4 mma_16x16x16_bf16(bf16x4 a, bf16x4 b,
                                                   f32x4 acc) {
#if KK_ARCH_XCORE1000
  return __builtin_mxc_mma_16x16x16bf16(a, b, acc);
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

__device__ __forceinline__ float4 load_bf16_as_f4(const __maca_bfloat16* p) {
  uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __maca_bfloat16* b = reinterpret_cast<const __maca_bfloat16*>(&raw);
  return make_float4(__bfloat162float(b[0]), __bfloat162float(b[1]),
                     __bfloat162float(b[2]), __bfloat162float(b[3]));
}

__device__ __forceinline__ void store_f4_as_bf16(__maca_bfloat16* p, float4 v) {
  uint2 raw;
  __maca_bfloat16* b = reinterpret_cast<__maca_bfloat16*>(&raw);
  b[0] = __float2bfloat16(v.x);
  b[1] = __float2bfloat16(v.y);
  b[2] = __float2bfloat16(v.z);
  b[3] = __float2bfloat16(v.w);
  *reinterpret_cast<uint2*>(p) = raw;
}

__device__ __forceinline__ void unpack_bf16x8_to_f32(uint4 raw, float out[8]) {
  const __maca_bfloat16* b = reinterpret_cast<const __maca_bfloat16*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    out[i] = __bfloat162float(b[i]);
  }
}

// Zero-LDS 4x4 wave64 butterfly transpose converting 16-byte uint4 loads
// (lane=(g,r) holding bytes [g*16..g*16+15] of row r) into 4 consecutive
// mma_16x16x16_i8 K=16 fragments (frag[ks] = bytes [ks*16+g*4..ks*16+g*4+3]).
__device__ __forceinline__ void transpose_u4_to_mma_k4(uint4 u, int g,
                                                       int32_t frag[4]) {
  const int32_t u0 = static_cast<int32_t>(u.x);
  const int32_t u1 = static_cast<int32_t>(u.y);
  const int32_t u2 = static_cast<int32_t>(u.z);
  const int32_t u3 = static_cast<int32_t>(u.w);

  const int32_t send0 = (g & 1) ? u0 : u1;
  const int32_t recv0 = __shfl_xor_sync(KK_FULL_WAVE_MASK, send0, 16);
  const int32_t a0 = (g & 1) ? recv0 : u0;
  const int32_t a1 = (g & 1) ? u1 : recv0;

  const int32_t send1 = (g & 1) ? u2 : u3;
  const int32_t recv1 = __shfl_xor_sync(KK_FULL_WAVE_MASK, send1, 16);
  const int32_t b0 = (g & 1) ? recv1 : u2;
  const int32_t b1 = (g & 1) ? u3 : recv1;

  const int32_t s2_0 = (g & 2) ? a0 : b0;
  const int32_t r2_0 = __shfl_xor_sync(KK_FULL_WAVE_MASK, s2_0, 32);
  const int32_t s2_1 = (g & 2) ? a1 : b1;
  const int32_t r2_1 = __shfl_xor_sync(KK_FULL_WAVE_MASK, s2_1, 32);

  frag[0] = (g & 2) ? r2_0 : a0;
  frag[1] = (g & 2) ? r2_1 : a1;
  frag[2] = (g & 2) ? b0 : r2_0;
  frag[3] = (g & 2) ? b1 : r2_1;
}

}  // namespace kernvane_kernels
