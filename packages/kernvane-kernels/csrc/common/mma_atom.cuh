// SPDX-License-Identifier: Apache-2.0
// 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights
// Reserved. Minimal Layer-0 Wave64 MMA atoms and PaddedTile LDS primitives for
// MetaX C550 (xcore1000) and C600 (xcore1500).
//
// Design note (empirically verified on MetaX C550):
//   MetaX C550 issues LDS transactions per 16-lane group across 32 4-byte
//   banks. Constant-stride PaddedTile achieves strict 1-way (0 bank conflict)
//   access with zero dynamic XOR/VALU address overhead (whereas generic XOR
//   swizzle regressed -4%..-8% on C550). Keep this header lightweight,
//   mxcc-friendly, and free of deep template metaprogramming.
#pragma once

#include "arch.cuh"

#include <cstddef>
#include <cstdint>

#if KK_ARCH_XCORE1500
  #define KK_HAS_NATIVE_MMA_16X16X32_I8 1
#else
  #define KK_HAS_NATIVE_MMA_16X16X32_I8 0
#endif

namespace kernvane_kernels {

// ---------------------------------------------------------------------------
// 1. Minimal compile-time Wave64 MMA atoms
//    Standard MetaX wave64 16x16 layout:
//      lane_r = lane & 15  (0..15)
//      lane_g = lane >> 4  (0..3)
//      A[m, k]: lane holds A[lane_r, lane_g * K_per_lane .. +K_per_lane - 1]
//      B[n, k]: lane holds B[lane_r, lane_g * K_per_lane .. +K_per_lane - 1]
//      C[m, n]: lane holds C[lane_g * 4 + i, lane_r] for i in [0, 4)
// ---------------------------------------------------------------------------

struct MmaAtom_Wave64_16x16x16_BF16 {
  static constexpr int M = 16;
  static constexpr int N = 16;
  static constexpr int K = 16;
  static constexpr int kWaveSize = KK_WAVE_SIZE;
  static constexpr int kKPerLane = 4;
  static constexpr int kAccElems = 4;

  static_assert(M * (K / kKPerLane) == kWaveSize,
                "A fragment must partition across 64 lanes");
  static_assert(N * (K / kKPerLane) == kWaveSize,
                "B fragment must partition across 64 lanes");
  static_assert((M * N) / kAccElems == kWaveSize,
                "C accumulator must partition across 64 lanes");

  using FragA = bf16x4;
  using FragB = bf16x4;
  using FragC = f32x4;

  __host__ __device__ static constexpr int a_row(int lane) { return lane & 15; }
  __host__ __device__ static constexpr int a_k_base(int lane) {
    return (lane >> 4) * kKPerLane;
  }
  __host__ __device__ static constexpr int b_col(int lane) { return lane & 15; }
  __host__ __device__ static constexpr int b_k_base(int lane) {
    return (lane >> 4) * kKPerLane;
  }
  __host__ __device__ static constexpr int c_row(int lane, int i) {
    return (lane >> 4) * kAccElems + i;
  }
  __host__ __device__ static constexpr int c_col(int lane) { return lane & 15; }

  __device__ __forceinline__ static FragC mma(FragA a, FragB b, FragC acc) {
    return mma_16x16x16_bf16(a, b, acc);
  }
};

struct MmaAtom_Wave64_16x16x16_I8 {
  static constexpr int M = 16;
  static constexpr int N = 16;
  static constexpr int K = 16;
  static constexpr int kWaveSize = KK_WAVE_SIZE;
  static constexpr int kKPerLane = 4;
  static constexpr int kAccElems = 4;

  static_assert(M * (K / kKPerLane) == kWaveSize,
                "A fragment must partition across 64 lanes");
  static_assert(N * (K / kKPerLane) == kWaveSize,
                "B fragment must partition across 64 lanes");
  static_assert((M * N) / kAccElems == kWaveSize,
                "C accumulator must partition across 64 lanes");

  using FragA = int32_t;
  using FragB = int32_t;
  using FragC = i32x4;

  __host__ __device__ static constexpr int a_row(int lane) { return lane & 15; }
  __host__ __device__ static constexpr int a_k_base(int lane) {
    return (lane >> 4) * kKPerLane;
  }
  __host__ __device__ static constexpr int b_col(int lane) { return lane & 15; }
  __host__ __device__ static constexpr int b_k_base(int lane) {
    return (lane >> 4) * kKPerLane;
  }
  __host__ __device__ static constexpr int c_row(int lane, int i) {
    return (lane >> 4) * kAccElems + i;
  }
  __host__ __device__ static constexpr int c_col(int lane) { return lane & 15; }

  __device__ __forceinline__ static FragC mma(FragA a, FragB b, FragC acc) {
    return mma_16x16x16_i8(a, b, acc);
  }
};

// Forward-compatible K=32 INT8 atom:
//   - On C550 (xcore1000): lowers cleanly to two 16x16x16_i8 instructions.
//     Each lane loads 8 contiguous bytes at a_k_base(lane) = (lane>>4)*8 into
//     int2{a.x, a.y}. Call 1 multiplies all even 4-byte K-chunks {0..3, 8..11,
//     16..19, 24..27} and Call 2 multiplies all odd 4-byte K-chunks {4..7,
//     12..15, 20..23, 28..31}; by K-commutativity of dot product, their sum is
//     identical to the full K=32 inner product with zero lane shuffles.
//   - On C600 (xcore1500): lowers to native single-instruction 16x16x32i8 MMA.
struct MmaAtom_Wave64_16x16x32_I8 {
  static constexpr int M = 16;
  static constexpr int N = 16;
  static constexpr int K = 32;
  static constexpr int kWaveSize = KK_WAVE_SIZE;
  static constexpr int kKPerLane = 8;
  static constexpr int kAccElems = 4;

  static_assert(M * (K / kKPerLane) == kWaveSize,
                "A fragment must partition across 64 lanes");
  static_assert(N * (K / kKPerLane) == kWaveSize,
                "B fragment must partition across 64 lanes");
  static_assert((M * N) / kAccElems == kWaveSize,
                "C accumulator must partition across 64 lanes");

  using FragA = int2;
  using FragB = int2;
  using FragC = i32x4;

  __host__ __device__ static constexpr int a_row(int lane) { return lane & 15; }
  __host__ __device__ static constexpr int a_k_base(int lane) {
    return (lane >> 4) * kKPerLane;
  }
  __host__ __device__ static constexpr int b_col(int lane) { return lane & 15; }
  __host__ __device__ static constexpr int b_k_base(int lane) {
    return (lane >> 4) * kKPerLane;
  }
  __host__ __device__ static constexpr int c_row(int lane, int i) {
    return (lane >> 4) * kAccElems + i;
  }
  __host__ __device__ static constexpr int c_col(int lane) { return lane & 15; }

  __device__ __forceinline__ static FragC mma(FragA a, FragB b, FragC acc) {
#if KK_HAS_NATIVE_MMA_16X16X32_I8
    using i32x2 = __NATIVE_VECTOR__(2, int32_t);
    return __builtin_mxc_mma_16x16x32i8(i32x2{a.x, a.y}, i32x2{b.x, b.y}, acc);
#else
    acc = mma_16x16x16_i8(a.x, b.x, acc);
    acc = mma_16x16x16_i8(a.y, b.y, acc);
    return acc;
#endif
  }
};

// ---------------------------------------------------------------------------
// 2. Zero-overhead constant-stride PaddedTile for 32-bank MetaX LDS
// ---------------------------------------------------------------------------

// Minimal padding in elements so row byte-stride preserves VecBytes alignment
// AND satisfies gcd(row_banks, 32) == VecBytes / 4 (strict 1-way bank-free
// column/strided access for 4B/8B across 16-lane MetaX LDS transactions, and
// theoretical-optimum 2-way for 16B vectors).
template <typename T, int Cols, int VecBytes = 4>
constexpr int default_lds_pad_elems() {
  static_assert(Cols > 0, "Cols must be positive");
  static_assert(VecBytes == 4 || VecBytes == 8 || VecBytes == 16,
                "VecBytes must be 4, 8, or 16");
  static_assert(VecBytes % static_cast<int>(sizeof(T)) == 0,
                "VecBytes must be a multiple of sizeof(T)");
  constexpr int kElemAlign = VecBytes / static_cast<int>(sizeof(T));
  constexpr int kAlignedCols =
      ((Cols + kElemAlign - 1) / kElemAlign) * kElemAlign;
  constexpr int kRowBytes = kAlignedCols * static_cast<int>(sizeof(T));
  constexpr int kVecBanks = VecBytes / 4;
  constexpr int kBankStep = (kRowBytes / 4) & 31;
  constexpr bool kOptimal = (((kBankStep / kVecBanks) & 1) == 1);
  return kOptimal ? (kAlignedCols - Cols) : (kAlignedCols + kElemAlign - Cols);
}

template <typename T, int Rows, int Cols,
          int PadElems = default_lds_pad_elems<T, Cols>()>
struct PaddedTile {
  static_assert(Rows > 0 && Cols > 0, "Tile dimensions must be positive");
  static_assert(PadElems >= 0, "PadElems must be non-negative");

  static constexpr int kRows = Rows;
  static constexpr int kCols = Cols;
  static constexpr int kPadElems = PadElems;
  static constexpr int kStride = Cols + PadElems;
  static constexpr int kTotalElems = Rows * kStride;
  static constexpr int kRowBytes = kStride * static_cast<int>(sizeof(T));
  static constexpr size_t kTotalBytes =
      static_cast<size_t>(kTotalElems) * sizeof(T);

  T* ptr;

  __device__ __forceinline__ explicit PaddedTile(T* base) : ptr(base) {}

  __host__ __device__ static constexpr int offset(int row, int col) {
    return row * kStride + col;
  }

  __device__ __forceinline__ T& at(int row, int col) const {
    return ptr[offset(row, col)];
  }

  __device__ __forceinline__ T* row_ptr(int row) const {
    return ptr + row * kStride;
  }

  template <typename VecT>
  __device__ __forceinline__ VecT load_vec(int row, int col) const {
    static_assert(sizeof(VecT) >= sizeof(T) && (sizeof(VecT) % sizeof(T)) == 0,
                  "VecT size must be a positive multiple of sizeof(T)");
    static_assert((kRowBytes % static_cast<int>(alignof(VecT))) == 0,
                  "PaddedTile row stride must preserve VecT alignment");
    return *reinterpret_cast<const VecT*>(ptr + offset(row, col));
  }

  template <typename VecT>
  __device__ __forceinline__ void store_vec(int row, int col, VecT val) const {
    static_assert(sizeof(VecT) >= sizeof(T) && (sizeof(VecT) % sizeof(T)) == 0,
                  "VecT size must be a positive multiple of sizeof(T)");
    static_assert((kRowBytes % static_cast<int>(alignof(VecT))) == 0,
                  "PaddedTile row stride must preserve VecT alignment");
    *reinterpret_cast<VecT*>(ptr + offset(row, col)) = val;
  }
};

}  // namespace kernvane_kernels
