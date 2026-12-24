// SPDX-License-Identifier: Apache-2.0
// 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights
// Reserved. Layer-0 register pack/unpack primitives for MetaX-native low-bit
// KV Cache formats (MX-KV: INT4 + BF16 scale, FP4 E2M1 + lightweight scale).
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__MACACC__) || defined(__CUDACC__)
  #include "arch.cuh"
  #define KK_GPU_BUILD 1
#else
  #define KK_GPU_BUILD 0
#endif

namespace kernvane_kernels {

// ---------------------------------------------------------------------------
// 1. Canonical MX-MLA-INT4 Layout ABI (NoPE-only D=512, e.g. Sage-S2.1-Flash)
//    - GROUP_SIZE == 32 -> MX-MLA-288:
//        Bytes [0..256)   : 512 symmetric INT4 values (2/byte, low=even,
//        hi=odd) Bytes [256..288) : 16 BF16 per-group scales (amax / 7.0)
//    - GROUP_SIZE == 16 -> MX-MLA-320:
//        Bytes [0..256)   : 512 symmetric INT4 values (2/byte, low=even,
//        hi=odd) Bytes [256..320) : 32 BF16 per-group scales (amax / 7.0)
// ---------------------------------------------------------------------------
template <int GROUP_SIZE>
struct MxMlaInt4Layout {
  static_assert(GROUP_SIZE == 16 || GROUP_SIZE == 32,
                "MX-MLA-INT4 supports GROUP_SIZE 16 or 32");
  static constexpr int kDim = 512;
  static constexpr int kGroupSize = GROUP_SIZE;
  static constexpr int kNumGroups = kDim / kGroupSize;
  static constexpr int kDataBytes = kDim / 2;         // 256 B
  static constexpr int kScaleBytes = kNumGroups * 2;  // 32 B (g32) / 64 B (g16)
  static constexpr int kRowBytes = kDataBytes + kScaleBytes;  // 288 B / 320 B
};

// ---------------------------------------------------------------------------
// 1b. Canonical MX-GQA-K8V4 Layout ABI (General GQA D=128 / D=256, G=32)
//     Single-slot packed layout per (block, slot, kv_head), 16-byte aligned:
//     - HEAD_DIM == 128 -> 208 B/head/tok (2.46x HBM capacity vs 512 B BF16):
//         Bytes [0..128)   : 128 signed INT8 Key values (4 groups of 32)
//         Bytes [128..192) : 128 packed symmetric INT4 Value nibbles (4 groups
//         of 32) Bytes [192..200) : 4 BF16 Key per-group scales (amax / 127.0)
//         Bytes [200..208) : 4 BF16 Value per-group scales (amax / 7.0)
//     - HEAD_DIM == 256 -> 416 B/head/tok (2.46x HBM capacity vs 1024 B BF16):
//         Bytes [0..256)   : 256 signed INT8 Key values (8 groups of 32)
//         Bytes [256..384) : 256 packed symmetric INT4 Value nibbles (8 groups
//         of 32) Bytes [384..400) : 8 BF16 Key per-group scales Bytes
//         [400..416) : 8 BF16 Value per-group scales
// ---------------------------------------------------------------------------
template <int HEAD_DIM>
struct MxGqaK8V4Layout {
  static_assert(HEAD_DIM == 128 || HEAD_DIM == 256,
                "MX-GQA-K8V4 supports HEAD_DIM 128 or 256");
  static constexpr int kHeadDim = HEAD_DIM;
  static constexpr int kGroupSize = 32;
  static constexpr int kNumGroups = kHeadDim / kGroupSize;
  static constexpr int kKeyBytes = kHeadDim;
  static constexpr int kValBytes = kHeadDim / 2;
  static constexpr int kKeyScaleBytes = kNumGroups * 2;
  static constexpr int kValScaleBytes = kNumGroups * 2;
  static constexpr int kKeyOffset = 0;
  static constexpr int kValOffset = kKeyBytes;
  static constexpr int kKeyScaleOffset = kValOffset + kValBytes;
  static constexpr int kValScaleOffset = kKeyScaleOffset + kKeyScaleBytes;
  static constexpr int kSlotBytes = kValScaleOffset + kValScaleBytes;
};

// ---------------------------------------------------------------------------
// 2. Host + Device BF16 bit conversion helpers (zero memcpy / strict-aliasing
// safe)
// ---------------------------------------------------------------------------
#if KK_GPU_BUILD
__device__ __forceinline__ short float_to_bf16_bits(float x) {
  const uint32_t u = __float_as_uint(x);
  const uint32_t lsb = (u >> 16) & 1u;
  return static_cast<short>((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float bf16_bits_to_float(short raw) {
  return __uint_as_float(static_cast<uint32_t>(static_cast<uint16_t>(raw))
                         << 16);
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2_u32(float a, float b) {
  const uint32_t ua = __float_as_uint(a);
  const uint32_t ub = __float_as_uint(b);
  const uint32_t ba = (ua + 0x7FFFu + ((ua >> 16) & 1u)) >> 16;
  const uint32_t bb = (ub + 0x7FFFu + ((ub >> 16) & 1u)) & 0xFFFF0000u;
  return ba | bb;
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2_fast(float a,
                                                              float b) {
  const uint32_t ua = __float_as_uint(a) + 0x8000u;
  const uint32_t ub = __float_as_uint(b) + 0x8000u;
  #if defined(__MACA_ARCH__)
  return __builtin_mxc_byte_perm(ub, ua, 0x07060302);
  #else
  return (ua >> 16) | (ub & 0xFFFF0000u);
  #endif
}
#else
inline short float_to_bf16_bits(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  uint32_t lsb = (u >> 16) & 1u;
  uint32_t rounding_bias = 0x7FFFu + lsb;
  return static_cast<short>((u + rounding_bias) >> 16);
}

inline float bf16_bits_to_float(short raw) {
  uint32_t u = static_cast<uint32_t>(static_cast<uint16_t>(raw)) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}
#endif

// ---------------------------------------------------------------------------
// 3. Symmetric INT4 [-7..7] two's-complement nibble pack / unpack primitives
//    Low nibble = even element, high nibble = odd element.
// ---------------------------------------------------------------------------
#if KK_GPU_BUILD
__host__ __device__ __forceinline__
#else
inline
#endif
    uint8_t pack_int4x2_sym(int8_t lo, int8_t hi) {
  return static_cast<uint8_t>((static_cast<uint8_t>(lo) & 0x0Fu) |
                              ((static_cast<uint8_t>(hi) & 0x0Fu) << 4));
}

#if KK_GPU_BUILD
__host__ __device__ __forceinline__
#else
inline
#endif
    int32_t sign_extend_nibble(uint32_t word, int bit_offset) {
  // Arithmetic right shift after left-aligning the 4-bit field to MSB;
  // compiles cleanly to single signed bitfield extract (sbfe) on xcore1000+.
  return static_cast<int32_t>(word << (28 - bit_offset)) >> 28;
}

#if KK_GPU_BUILD
__host__ __device__ __forceinline__
#else
inline
#endif
    int32_t unpack_int4x4_to_i8x4(uint16_t packed4) {
  // SWAR 4-bit two's-complement -> packed int8x4 in 4 integer ops (zero
  // borrow):
  //   spread nibbles into byte low-halves, then OR sign mask (bit3 * 0x1E =
  //   0xF0).
  const uint32_t w = static_cast<uint32_t>(packed4);
  const uint32_t t = (w & 0x000Fu) | ((w & 0x00F0u) << 4) |
                     ((w & 0x0F00u) << 8) | ((w & 0xF000u) << 12);
  return static_cast<int32_t>(t | ((t & 0x08080808u) * 0x1Eu));
}

#if KK_GPU_BUILD
__device__ __forceinline__ uint2 unpack_int4x8_to_i8x8_u2(uint32_t packed8) {
  #if defined(__MACA_ARCH__)
  // Fast 11-op byte_perm SWAR INT4x8 -> signed INT8x8 (bit-exact vs scalar
  // nibble spread; 2.36x fewer VALU instructions on MetaX xcore1000+).
  uint32_t ev = packed8 & 0x0F0F0F0Fu;
  uint32_t od = (packed8 >> 4) & 0x0F0F0F0Fu;
  ev |= (ev & 0x08080808u) * 0x1Eu;
  od |= (od & 0x08080808u) * 0x1Eu;
  return make_uint2(__builtin_mxc_byte_perm(od, ev, 0x05010400),
                    __builtin_mxc_byte_perm(od, ev, 0x07030602));
  #else
  return make_uint2(static_cast<uint32_t>(unpack_int4x4_to_i8x4(
                        static_cast<uint16_t>(packed8 & 0xFFFFu))),
                    static_cast<uint32_t>(unpack_int4x4_to_i8x4(
                        static_cast<uint16_t>(packed8 >> 16))));
  #endif
}

__device__ __forceinline__ uint32_t i8x2_to_bf16x2_exact(int8_t a, int8_t b) {
  // Every int8 in [-128, 127] (and especially int4 in [-7, 7]) has <= 7
  // mantissa bits, so the top 16 bits of IEEE-754 fp32 are exact in BF16.
  const uint32_t ua = __float_as_uint(static_cast<float>(a));
  const uint32_t ub = __float_as_uint(static_cast<float>(b));
  #if defined(__MACA_ARCH__)
  return __builtin_mxc_byte_perm(ub, ua, 0x07060302);
  #else
  return (ua >> 16) | (ub & 0xFFFF0000u);
  #endif
}

__device__ __forceinline__ int8_t f32_to_i8_sat(float v) {
  const int x = __float2int_rn(v);
  return static_cast<int8_t>(max(-127, min(127, x)));
}

__device__ __forceinline__ int32_t pack_i8x4(int8_t a, int8_t b, int8_t c,
                                             int8_t d) {
  return static_cast<int32_t>(
      static_cast<uint32_t>(static_cast<uint8_t>(a)) |
      (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
      (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
      (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24));
}
__device__ __forceinline__ bf16x4 unpack_int4x4_to_bf16x4(uint16_t packed4,
                                                          float scale) {
  const uint32_t w = static_cast<uint32_t>(packed4);
  const float q0 = static_cast<float>(sign_extend_nibble(w, 0));
  const float q1 = static_cast<float>(sign_extend_nibble(w, 4));
  const float q2 = static_cast<float>(sign_extend_nibble(w, 8));
  const float q3 = static_cast<float>(sign_extend_nibble(w, 12));
  bf16x4 out;
  out[0] = float_to_bf16_bits(q0 * scale);
  out[1] = float_to_bf16_bits(q1 * scale);
  out[2] = float_to_bf16_bits(q2 * scale);
  out[3] = float_to_bf16_bits(q3 * scale);
  return out;
}

__device__ __forceinline__ uint4 unpack_int4x8_to_bf16x8_u4(uint32_t packed8,
                                                            float scale) {
  const float q0 = static_cast<float>(sign_extend_nibble(packed8, 0)) * scale;
  const float q1 = static_cast<float>(sign_extend_nibble(packed8, 4)) * scale;
  const float q2 = static_cast<float>(sign_extend_nibble(packed8, 8)) * scale;
  const float q3 = static_cast<float>(sign_extend_nibble(packed8, 12)) * scale;
  const float q4 = static_cast<float>(sign_extend_nibble(packed8, 16)) * scale;
  const float q5 = static_cast<float>(sign_extend_nibble(packed8, 20)) * scale;
  const float q6 = static_cast<float>(sign_extend_nibble(packed8, 24)) * scale;
  const float q7 = static_cast<float>(sign_extend_nibble(packed8, 28)) * scale;
  return make_uint4(
      pack_f32x2_to_bf16x2_u32(q0, q1), pack_f32x2_to_bf16x2_u32(q2, q3),
      pack_f32x2_to_bf16x2_u32(q4, q5), pack_f32x2_to_bf16x2_u32(q6, q7));
}

__device__ __forceinline__ int8_t quant_float_to_int4_sym(float x,
                                                          float inv_scale) {
  float v = x * inv_scale;
  float r = (v >= 0.0f) ? floorf(v + 0.5f) : ceilf(v - 0.5f);
  if (r > 7.0f) r = 7.0f;
  if (r < -7.0f) r = -7.0f;
  return static_cast<int8_t>(static_cast<int32_t>(r));
}
#endif

}  // namespace kernvane_kernels
