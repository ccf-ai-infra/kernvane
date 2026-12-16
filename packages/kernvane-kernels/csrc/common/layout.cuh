// SPDX-License-Identifier: Apache-2.0
// 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights
// Reserved.
//
// CuTe-lite Layout, Swizzle, LdsTile, and Wave64 MMA Atom abstractions for
// MetaX C550 (xcore1000) and C600 (xcore1500) kernels.
//
// Design goals:
//   - Zero runtime overhead: every offset, swizzle, and thread-coordinate
//     mapping is C++17 constexpr and folds to immediate/bit-XOR instructions.
//   - Zero NVIDIA PTX / CUTLASS dependency: compiles cleanly under mxcc and
//     plain host C++17 (clang++/g++) for offline bijection & bank-conflict
//     tests.
//   - Explicit separation of logical (Shape, Stride), physical Swizzle<B,M,S>,
//     and hardware Wave64 MMA lane mappings so kernels migrate cleanly across
//     dtypes (BF16 <-> INT8) and instructions (16x16x16 <-> 16x16x32).
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__MACACC__)
  #define KK_HD __host__ __device__ __forceinline__
#else
  #define KK_HD inline
#endif

namespace kernvane_kernels {

// ---------------------------------------------------------------------------
// 1. Coordinates & 2D (Shape, Stride) Layout
// ---------------------------------------------------------------------------

struct Coord2D {
  int row;
  int col;
};

template <int ROWS_, int COLS_, int STRIDE0_ = COLS_, int STRIDE1_ = 1>
struct Layout2D {
  static constexpr int ROWS = ROWS_;
  static constexpr int COLS = COLS_;
  static constexpr int STRIDE0 = STRIDE0_;
  static constexpr int STRIDE1 = STRIDE1_;

  static_assert(ROWS > 0 && COLS > 0, "Layout2D shape must be positive");
  static_assert(STRIDE0 >= 0 && STRIDE1 >= 0,
                "Layout2D strides must be non-negative");

  KK_HD static constexpr int size() { return ROWS * COLS; }

  KK_HD static constexpr int cosize() {
    return (ROWS - 1) * STRIDE0 + (COLS - 1) * STRIDE1 + 1;
  }

  KK_HD static constexpr int offset(int row, int col) {
    return row * STRIDE0 + col * STRIDE1;
  }

  KK_HD static constexpr int offset(Coord2D c) { return offset(c.row, c.col); }
};

// Compute the minimal row stride (in elements of size ELEM_BYTES) that is
// aligned to ALIGN_BYTES and avoids 32-bank (128-byte) LDS stride aliasing.
// Examples on 32-bank (4B/bank) LDS:
//   - PaddedStride<4, 32, 4>::VALUE   == 33  (int32_t 128B row + 4B pad)
//   - PaddedStride<2, 128, 16>::VALUE == 136 (bf16 256B row + 16B pad)
//   - PaddedStride<1, 512, 8>::VALUE  == 520 (int8 512B row + 8B pad)
template <int ELEM_BYTES, int COLS, int ALIGN_BYTES = 16>
struct PaddedStride {
  static_assert(ELEM_BYTES > 0 && COLS > 0 && ALIGN_BYTES >= ELEM_BYTES,
                "Invalid PaddedStride parameters");
  static_assert(ALIGN_BYTES % ELEM_BYTES == 0,
                "ALIGN_BYTES must be a multiple of ELEM_BYTES");

  static constexpr int ALIGN_ELEMS = ALIGN_BYTES / ELEM_BYTES;
  static constexpr int BASE_ELEMS =
      ((COLS + ALIGN_ELEMS - 1) / ALIGN_ELEMS) * ALIGN_ELEMS;
  static constexpr int BASE_BYTES = BASE_ELEMS * ELEM_BYTES;
  static constexpr int PAD_ELEMS = (BASE_BYTES % 128 == 0) ? ALIGN_ELEMS : 0;
  static constexpr int VALUE = BASE_ELEMS + PAD_ELEMS;
};

// ---------------------------------------------------------------------------
// 2. CuTe-Compatible Bit-XOR Swizzle<B, M, S>
// ---------------------------------------------------------------------------
// Maps linear element offset `off` by XORing B bits starting at bit (M + S)
// down into bit M:
//
//   swizzle(off) = off ^ ((off & (((1 << B) - 1) << (M + S))) >> S)
//
// Invariants:
//   - Bits [M-1 : 0] are untouched, preserving contiguous vectorization up to
//     (1 << M) elements (e.g., M=1 on int32_t preserves 8-byte uint2 loads).
//   - B <= S guarantees source and destination bitfields are disjoint, making
//     every Swizzle<B, M, S> an exact involution (bijective and self-inverse).
template <int B_, int M_, int S_>
struct Swizzle {
  static constexpr int B = B_;
  static constexpr int M = M_;
  static constexpr int S = S_;

  static_assert(B >= 0 && M >= 0 && S >= 0,
                "Swizzle parameters must be non-negative");
  static_assert(B == 0 || B <= S,
                "Swizzle requires B <= S for disjoint XOR bitfields");

  static constexpr int MASK = (B == 0) ? 0 : (((1 << B) - 1) << (M + S));
  static constexpr int VEC_ELEMS = 1 << M;

  KK_HD static constexpr int apply(int off) {
    if constexpr (B == 0) {
      return off;
    } else {
      return off ^ ((off & MASK) >> S);
    }
  }
};

// Identity (no swizzle).
using SwizzleNone = Swizzle<0, 0, 0>;

// MetaX C550/C600 Wave64 32-bank (128B) LDS presets (in element coordinates):
//
// 1. Swizzle128B_I32_Wave64: 32 int32_t/row (128B), 8B (uint2) granule.
//    XORs 4 row bits [8:5] into col bits [4:1], giving strict 1-way (0 bank
//    conflict) on BOTH 16-lane and 32-lane Wave64 MMA reads (r=0..15, g=0..3)
//    AND 1-way on 16-lane uint2 writes with ZERO padding bytes.
using Swizzle128B_I32_Wave64 = Swizzle<4, 1, 4>;

// 2. Swizzle128B_BF16_8B: 64 bf16/row (128B), 8B (bf16x4 / uint2) granule.
//    XORs 4 row bits [9:6] into col bits [5:2], giving strict 1-way on BOTH
//    16-lane and 32-lane Wave64 BF16 16x16x16 MMA reads with ZERO padding.
using Swizzle128B_BF16_8B = Swizzle<4, 2, 4>;

// 3. Swizzle128B_16B_Byte: byte-addressed 128B row, 16B (uint4) granule.
//    XORs 3 row bits [9:7] into byte-col bits [6:4].
using Swizzle128B_16B_Byte = Swizzle<3, 4, 3>;

// ---------------------------------------------------------------------------
// 3. Composed 2D LDS Tile Tensor View: Tensor = (BasePtr, Layout o Swizzle)
// ---------------------------------------------------------------------------
template <typename T, int ROWS_, int COLS_, typename SwizzleT_ = SwizzleNone,
          int STRIDE0_ = COLS_>
struct LdsTile {
  using Element = T;
  using SwizzleT = SwizzleT_;
  using BaseLayout = Layout2D<ROWS_, COLS_, STRIDE0_, 1>;

  static constexpr int ROWS = ROWS_;
  static constexpr int COLS = COLS_;
  static constexpr int STRIDE0 = STRIDE0_;
  static constexpr int STORAGE_ELEMS = ROWS * STRIDE0;
  static constexpr int STORAGE_BYTES =
      STORAGE_ELEMS * static_cast<int>(sizeof(T));

  static_assert(STRIDE0 >= COLS, "LdsTile STRIDE0 must be >= COLS");
  static_assert(SwizzleT::B == 0 ||
                    ((STRIDE0 & (STRIDE0 - 1)) == 0 &&
                     STRIDE0 == (1 << (SwizzleT::M + SwizzleT::S))),
                "Swizzled LdsTile requires power-of-2 STRIDE0 == 2^(M+S)");

  T* base;

  KK_HD explicit LdsTile(T* ptr) : base(ptr) {}

  KK_HD static constexpr int elem_offset(int row, int col) {
    return SwizzleT::apply(BaseLayout::offset(row, col));
  }

  KK_HD static constexpr int elem_offset(Coord2D c) {
    return elem_offset(c.row, c.col);
  }

  KK_HD static constexpr int byte_offset(int row, int col) {
    return elem_offset(row, col) * static_cast<int>(sizeof(T));
  }

  KK_HD T* ptr(int row, int col) const { return base + elem_offset(row, col); }

  KK_HD T* ptr(Coord2D c) const { return base + elem_offset(c); }

  KK_HD T& operator()(int row, int col) const { return *ptr(row, col); }

  KK_HD T& operator()(Coord2D c) const { return *ptr(c); }

  template <typename VecT>
  KK_HD VecT load_vec(int row, int col) const {
    static_assert(sizeof(VecT) % sizeof(T) == 0,
                  "VecT size must be a multiple of element size");
    static_assert(
        SwizzleT::B == 0 ||
            static_cast<int>(sizeof(VecT) / sizeof(T)) <= SwizzleT::VEC_ELEMS,
        "VecT crosses Swizzle granule boundary");
    return *reinterpret_cast<const VecT*>(ptr(row, col));
  }

  template <typename VecT>
  KK_HD void store_vec(int row, int col, const VecT& val) const {
    static_assert(sizeof(VecT) % sizeof(T) == 0,
                  "VecT size must be a multiple of element size");
    static_assert(
        SwizzleT::B == 0 ||
            static_cast<int>(sizeof(VecT) / sizeof(T)) <= SwizzleT::VEC_ELEMS,
        "VecT crosses Swizzle granule boundary");
    *reinterpret_cast<VecT*>(ptr(row, col)) = val;
  }
};

// ---------------------------------------------------------------------------
// 4. MetaX Wave64 MMA Thread-to-Coordinate Atoms
// ---------------------------------------------------------------------------
// All Wave64 16x16xK MMA instructions on MetaX C550/C600 decompose
// lane in [0..63] via Layout<(16, 4), (1, 16)>:
//   r = lane & 15  (0..15)
//   g = lane >> 4  (0..3)
//
// For D[16, 16] = A[16, K] @ B[16, K]^T + C[16, 16]:
//   - Operand A / B: lane (r, g) holds row r, K-slice [g * K_PER_LANE ..
//   +K_PER_LANE)
//   - Accumulator C / D: lane (r, g) holds 4 elements D[g * 4 + e, r], e in
//   0..3.

struct Wave64MmaBase {
  static constexpr int M = 16;
  static constexpr int N = 16;
  static constexpr int WAVE_SIZE = 64;
  static constexpr int C_VALS_PER_LANE = 4;

  KK_HD static constexpr int lane_r(int lane) { return lane & 15; }
  KK_HD static constexpr int lane_g(int lane) { return lane >> 4; }

  KK_HD static constexpr Coord2D c_coord(int lane, int e) {
    return Coord2D{lane_g(lane) * 4 + e, lane_r(lane)};
  }
};

// __builtin_mxc_mma_16x16x16i8 (MetaX C550 xcore1000):
// 4 int8 (= 1 int32_t) per lane per K=16 tile.
struct MmaAtom_Wave64_16x16x16_I8 : Wave64MmaBase {
  static constexpr int K = 16;
  static constexpr int K_PER_LANE = 4;
  static constexpr int K_I32_PER_TILE = 4;

  KK_HD static constexpr Coord2D a_coord_i8(int lane, int k_tile = 0) {
    return Coord2D{lane_r(lane), k_tile * K + lane_g(lane) * K_PER_LANE};
  }

  KK_HD static constexpr Coord2D a_coord_i32(int lane, int k_tile = 0) {
    return Coord2D{lane_r(lane), k_tile * K_I32_PER_TILE + lane_g(lane)};
  }
};

// __builtin_mxc_mma_16x16x32i8 (MetaX C550/C600):
// 8 int8 (= 2 int32_t = uint2) per lane per K=32 tile.
struct MmaAtom_Wave64_16x16x32_I8 : Wave64MmaBase {
  static constexpr int K = 32;
  static constexpr int K_PER_LANE = 8;
  static constexpr int K_I32_PER_TILE = 8;

  KK_HD static constexpr Coord2D a_coord_i8(int lane, int k_tile = 0) {
    return Coord2D{lane_r(lane), k_tile * K + lane_g(lane) * K_PER_LANE};
  }

  KK_HD static constexpr Coord2D a_coord_i32(int lane, int k_tile = 0) {
    return Coord2D{lane_r(lane), k_tile * K_I32_PER_TILE + lane_g(lane) * 2};
  }
};

// __builtin_mxc_mma_16x16x16bf16 / 16x16x16f16 (MetaX C550/C600):
// 4 bf16/fp16 (= 8 bytes = uint2) per lane per K=16 tile.
struct MmaAtom_Wave64_16x16x16_BF16 : Wave64MmaBase {
  static constexpr int K = 16;
  static constexpr int K_PER_LANE = 4;

  KK_HD static constexpr Coord2D a_coord(int lane, int k_tile = 0) {
    return Coord2D{lane_r(lane), k_tile * K + lane_g(lane) * K_PER_LANE};
  }
};

}  // namespace kernvane_kernels
