// SPDX-License-Identifier: Apache-2.0
// 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights
// Reserved.
//
// Native MetaX C550 (xcore1000 / wave64) single-GPU Prefill kernels:
//   1. Fused mHC Post + Sqrsum + BF16 MMA Prenorm GEMM (hc=4, H=4096, N=24)
//      Eliminates the 128 MB residual_cur HBM re-read per 4K chunk via Split-K
//      wave64 __builtin_mxc_mma_16x16x16bf16 and L2-resident pre-packed
//      weights.
//   2. Native Wave64 Bitmap Compact + Coalesced INT8-656B Gather +
//   Online-Softmax
//      LSE Segment Merge for Segmented Masked MHA Prefill (32K-512K contexts).

#include <maca_bfloat16.h>
#include <math.h>
#include <mcr/mc_runtime.h>
#include <stdint.h>

namespace {

using bfloat16x4_vec =
    __attribute__((__vector_size__(4 * sizeof(short)))) short;
using float32x4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;
using int32x4_vec =
    __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float val) {
  uint32_t u = __float_as_uint(val);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
  return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ int8_t f32_to_i8_sat(float v) {
  int x = __float2int_rn(v);
  return static_cast<int8_t>(max(-127, min(127, x)));
}

__device__ __forceinline__ uint32_t pack_i8x4(int8_t a, int8_t b, int8_t c,
                                              int8_t d) {
  return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ uint32_t i8x2_to_bf16x2_exact(int8_t a, int8_t b) {
  uint32_t ua = __float_as_uint(static_cast<float>(a));
  uint32_t ub = __float_as_uint(static_cast<float>(b));
  return __builtin_mxc_byte_perm(ub, ua, 0x07060302);
}

__device__ __forceinline__ int32_t wave64_inc_scan(int32_t val, int lane) {
#pragma unroll
  for (int off = 1; off < 64; off <<= 1) {
    int32_t n = __shfl_up_sync(~0ULL, val, off);
    if (lane >= off) val += n;
  }
  return val;
}

// ============================================================================
// Kernel 1: Fused mHC Post + Sqrsum + BF16 MMA Prenorm
//           (hc=4, H in {4096, 5120}, N=24)
// ============================================================================
template <int H, int SK>
__global__ void mhc_prefill_fused_h128_sk_kernel(
    const float* __restrict__ comb_res_mix,
    const __maca_bfloat16* __restrict__ residual_in,
    const float* __restrict__ post_layer_mix,
    const __maca_bfloat16* __restrict__ x_in,
    const uint2* __restrict__ fn_packed,
    __maca_bfloat16* __restrict__ residual_out, float* __restrict__ mixes_out,
    float* __restrict__ sqrsum_out, int M) {
  constexpr int H_SLICE = 128;
  static_assert(H % H_SLICE == 0, "H must be a multiple of 128");
  constexpr int TOTAL_ITERS = H / H_SLICE;  // 32 for H=4096, 40 for H=5120
  static_assert(TOTAL_ITERS % SK == 0, "TOTAL_ITERS must be divisible by SK");
  constexpr int ITERS_PER_SK = TOTAL_ITERS / SK;
  constexpr int SX_STRIDE = 132;  // 33 uint2s (odd -> 0 bank conflicts)

  const int m_base = blockIdx.x * 16;
  const int sk_id = (SK > 1) ? blockIdx.y : 0;
  const int m_cnt = (M - m_base < 16) ? (M - m_base) : 16;

  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;
  const int grp = lane >> 4;
  const int row = lane & 15;

  const int mr = tid >> 4;  // 0..15 token row
  const int c8 = tid & 15;  // 0..15 vector-8 col

  alignas(16) __shared__ uint16_t sX[4][16][SX_STRIDE];
  alignas(16) __shared__ float sRed[2][16][24];
  __shared__ float s_pm[16][4];
  __shared__ float s_cm[16][16];

  if (tid < m_cnt * 4) {
    s_pm[tid >> 2][tid & 3] = post_layer_mix[m_base * 4 + tid];
  }
  if (tid < m_cnt * 16) {
    s_cm[tid >> 4][tid & 15] = comb_res_mix[m_base * 16 + tid];
  }
  __syncthreads();

  const __maca_bfloat16* x_row = nullptr;
  const __maca_bfloat16* res_row = nullptr;
  __maca_bfloat16* rout_row = nullptr;
  if (mr < m_cnt) {
    const int m = m_base + mr;
    x_row = x_in + static_cast<size_t>(m) * H;
    res_row = residual_in + static_cast<size_t>(m) * (4 * H);
    rout_row = residual_out + static_cast<size_t>(m) * (4 * H);
  }

  const int n_half = wid & 1;
  const int k_half = wid >> 1;
  const int s_base = k_half * 2;
  float32x4 acc = {0.f, 0.f, 0.f, 0.f};
  float sq = 0.f;

  // fn_packed layout: [TOTAL_ITERS, 2_kh, 2_nh, 16_kt, 64_lane] of uint2 (4
  // bf16)
  const uint2* fn_warp = fn_packed + ((k_half * 2 + n_half) * 16) * 64 + lane;
  constexpr int FN_ITER_STRIDE = 2 * 2 * 16 * 64;

  const int it_start = sk_id * ITERS_PER_SK;
  const int it_end = it_start + ITERS_PER_SK;

  for (int it = it_start; it < it_end; ++it) {
    const int h8 = it * 16 + c8;
    if (mr < m_cnt) {
      uint4 ux = reinterpret_cast<const uint4*>(x_row)[h8];
      uint4 u0 = reinterpret_cast<const uint4*>(res_row + 0 * H)[h8];
      uint4 u1 = reinterpret_cast<const uint4*>(res_row + 1 * H)[h8];
      uint4 u2 = reinterpret_cast<const uint4*>(res_row + 2 * H)[h8];
      uint4 u3 = reinterpret_cast<const uint4*>(res_row + 3 * H)[h8];

      const __maca_bfloat16* bx = reinterpret_cast<const __maca_bfloat16*>(&ux);
      const __maca_bfloat16* b0 = reinterpret_cast<const __maca_bfloat16*>(&u0);
      const __maca_bfloat16* b1 = reinterpret_cast<const __maca_bfloat16*>(&u1);
      const __maca_bfloat16* b2 = reinterpret_cast<const __maca_bfloat16*>(&u2);
      const __maca_bfloat16* b3 = reinterpret_cast<const __maca_bfloat16*>(&u3);

      const float p0 = s_pm[mr][0], p1 = s_pm[mr][1], p2 = s_pm[mr][2],
                  p3 = s_pm[mr][3];
      const float c00 = s_cm[mr][0], c01 = s_cm[mr][1], c02 = s_cm[mr][2],
                  c03 = s_cm[mr][3];
      const float c10 = s_cm[mr][4], c11 = s_cm[mr][5], c12 = s_cm[mr][6],
                  c13 = s_cm[mr][7];
      const float c20 = s_cm[mr][8], c21 = s_cm[mr][9], c22 = s_cm[mr][10],
                  c23 = s_cm[mr][11];
      const float c30 = s_cm[mr][12], c31 = s_cm[mr][13], c32 = s_cm[mr][14],
                  c33 = s_cm[mr][15];

      uint16_t o0[8], o1[8], o2[8], o3[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float xv = __bfloat162float(bx[i]);
        float r0 = __bfloat162float(b0[i]);
        float r1 = __bfloat162float(b1[i]);
        float r2 = __bfloat162float(b2[i]);
        float r3 = __bfloat162float(b3[i]);
        float v0 =
            fmaf(c30, r3, fmaf(c20, r2, fmaf(c10, r1, fmaf(c00, r0, p0 * xv))));
        float v1 =
            fmaf(c31, r3, fmaf(c21, r2, fmaf(c11, r1, fmaf(c01, r0, p1 * xv))));
        float v2 =
            fmaf(c32, r3, fmaf(c22, r2, fmaf(c12, r1, fmaf(c02, r0, p2 * xv))));
        float v3 =
            fmaf(c33, r3, fmaf(c23, r2, fmaf(c13, r1, fmaf(c03, r0, p3 * xv))));
        o0[i] = f32_to_bf16_rn(v0);
        o1[i] = f32_to_bf16_rn(v1);
        o2[i] = f32_to_bf16_rn(v2);
        o3[i] = f32_to_bf16_rn(v3);
        float f0 = bf16_to_f32(o0[i]);
        float f1 = bf16_to_f32(o1[i]);
        float f2 = bf16_to_f32(o2[i]);
        float f3 = bf16_to_f32(o3[i]);
        sq = fmaf(f0, f0, sq);
        sq = fmaf(f1, f1, sq);
        sq = fmaf(f2, f2, sq);
        sq = fmaf(f3, f3, sq);
      }
      uint4 w0 = *reinterpret_cast<const uint4*>(o0);
      uint4 w1 = *reinterpret_cast<const uint4*>(o1);
      uint4 w2 = *reinterpret_cast<const uint4*>(o2);
      uint4 w3 = *reinterpret_cast<const uint4*>(o3);

      reinterpret_cast<uint4*>(rout_row + 0 * H)[h8] = w0;
      reinterpret_cast<uint4*>(rout_row + 1 * H)[h8] = w1;
      reinterpret_cast<uint4*>(rout_row + 2 * H)[h8] = w2;
      reinterpret_cast<uint4*>(rout_row + 3 * H)[h8] = w3;

      *reinterpret_cast<uint2*>(&sX[0][mr][c8 * 8 + 0]) =
          make_uint2(w0.x, w0.y);
      *reinterpret_cast<uint2*>(&sX[0][mr][c8 * 8 + 4]) =
          make_uint2(w0.z, w0.w);
      *reinterpret_cast<uint2*>(&sX[1][mr][c8 * 8 + 0]) =
          make_uint2(w1.x, w1.y);
      *reinterpret_cast<uint2*>(&sX[1][mr][c8 * 8 + 4]) =
          make_uint2(w1.z, w1.w);
      *reinterpret_cast<uint2*>(&sX[2][mr][c8 * 8 + 0]) =
          make_uint2(w2.x, w2.y);
      *reinterpret_cast<uint2*>(&sX[2][mr][c8 * 8 + 4]) =
          make_uint2(w2.z, w2.w);
      *reinterpret_cast<uint2*>(&sX[3][mr][c8 * 8 + 0]) =
          make_uint2(w3.x, w3.y);
      *reinterpret_cast<uint2*>(&sX[3][mr][c8 * 8 + 4]) =
          make_uint2(w3.z, w3.w);
    } else {
      uint2 z = make_uint2(0, 0);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        *reinterpret_cast<uint2*>(&sX[s][mr][c8 * 8 + 0]) = z;
        *reinterpret_cast<uint2*>(&sX[s][mr][c8 * 8 + 4]) = z;
      }
    }
    __syncthreads();

    const uint2* fn_it = fn_warp + it * FN_ITER_STRIDE;
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      const int s = s_base + sl;
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        uint2 a_v =
            *reinterpret_cast<const uint2*>(&sX[s][row][kt * 16 + grp * 4]);
        uint2 b_v = fn_it[(sl * 8 + kt) * 64];
        acc = __builtin_mxc_mma_16x16x16bf16(
            *reinterpret_cast<bfloat16x4_vec*>(&b_v),
            *reinterpret_cast<bfloat16x4_vec*>(&a_v), acc);
      }
    }
    __syncthreads();
  }

  sq += __shfl_xor_sync(~0ULL, sq, 8);
  sq += __shfl_xor_sync(~0ULL, sq, 4);
  sq += __shfl_xor_sync(~0ULL, sq, 2);
  sq += __shfl_xor_sync(~0ULL, sq, 1);
  if (c8 == 0 && mr < m_cnt) {
    if constexpr (SK == 1) {
      sqrsum_out[m_base + mr] = sq;
    } else {
      atomicAdd(&sqrsum_out[m_base + mr], sq);
    }
  }

  const int n_off = n_half * 16;
  if (row < m_cnt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int nc = n_off + grp * 4 + j;
      if (nc < 24) sRed[k_half][row][nc] = acc[j];
    }
  }
  __syncthreads();

  for (int idx = tid; idx < m_cnt * 24; idx += 256) {
    int mr_o = idx / 24;
    int nc = idx - mr_o * 24;
    float val = sRed[0][mr_o][nc] + sRed[1][mr_o][nc];
    if constexpr (SK == 1) {
      mixes_out[static_cast<size_t>(m_base + mr_o) * 24 + nc] = val;
    } else {
      atomicAdd(&mixes_out[static_cast<size_t>(m_base + mr_o) * 24 + nc], val);
    }
  }
}

// ============================================================================
// Kernel 1b: Universal Wave64 Split-K BF16 MMA HC Prenorm GEMM + Sqrsum
//            Supports ANY M >= 1, ANY K % 128 == 0, ANY 1 <= N <= 32,
//            ANY n_splits >= 1 (zero memset, zero atomicAdd).
// ============================================================================
template <int M_TILES>
__global__ void c550_hc_prenorm_gemm_bf16_kernel(
    const __maca_bfloat16* __restrict__ x_in,
    const uint2* __restrict__ fn_packed, float* __restrict__ mixes_out,
    float* __restrict__ sqrsum_out, int M, int N, int K, int n_splits) {
  constexpr int BM = M_TILES * 16;
  constexpr int SX_STRIDE = 132;  // 33 uint2s (odd -> 0 bank conflicts)
  constexpr int FN_ITER_STRIDE = 2 * 2 * 4 * 64;  // 1024 uint2s per K=128 tile

  const int m_base = blockIdx.x * BM;
  const int sk_id = blockIdx.y;
  const int m_cnt = (M - m_base < BM) ? (M - m_base) : BM;
  if (m_cnt <= 0) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;
  const int grp = lane >> 4;
  const int row = lane & 15;

  const int mr = tid >> 4;  // 0..15
  const int c8 = tid & 15;  // 0..15

  alignas(16) __shared__ uint16_t sX[BM][SX_STRIDE];
  alignas(16) __shared__ float sRed[2][BM][33];

  const int total_k128 = K >> 7;
  const int it_start = (sk_id * total_k128) / n_splits;
  const int it_end = ((sk_id + 1) * total_k128) / n_splits;

  const int n_half = wid & 1;
  const int k_half = wid >> 1;
  const uint2* fn_warp = fn_packed + ((k_half * 2 + n_half) * 4) * 64 + lane;

  float32x4 acc[M_TILES];
  float sq[M_TILES];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    acc[mt] = {0.f, 0.f, 0.f, 0.f};
    sq[mt] = 0.f;
  }

  for (int it = it_start; it < it_end; ++it) {
    const int k8 = it * 16 + c8;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      const int r = mt * 16 + mr;
      if (r < m_cnt) {
        const __maca_bfloat16* x_row =
            x_in + static_cast<size_t>(m_base + r) * K;
        uint4 ux = reinterpret_cast<const uint4*>(x_row)[k8];
        const __maca_bfloat16* bx =
            reinterpret_cast<const __maca_bfloat16*>(&ux);
        float s_loc = sq[mt];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float fv = __bfloat162float(bx[i]);
          s_loc = fmaf(fv, fv, s_loc);
        }
        sq[mt] = s_loc;
        *reinterpret_cast<uint2*>(&sX[r][c8 * 8 + 0]) = make_uint2(ux.x, ux.y);
        *reinterpret_cast<uint2*>(&sX[r][c8 * 8 + 4]) = make_uint2(ux.z, ux.w);
      } else {
        uint2 z = make_uint2(0, 0);
        *reinterpret_cast<uint2*>(&sX[r][c8 * 8 + 0]) = z;
        *reinterpret_cast<uint2*>(&sX[r][c8 * 8 + 4]) = z;
      }
    }
    __syncthreads();

    const uint2* fn_it = fn_warp + static_cast<size_t>(it) * FN_ITER_STRIDE;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      uint2 b_v = fn_it[kt * 64];
      bfloat16x4_vec b_vec = *reinterpret_cast<bfloat16x4_vec*>(&b_v);
      const int k_off = k_half * 64 + kt * 16 + grp * 4;
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        uint2 a_v = *reinterpret_cast<const uint2*>(&sX[mt * 16 + row][k_off]);
        acc[mt] = __builtin_mxc_mma_16x16x16bf16(
            b_vec, *reinterpret_cast<bfloat16x4_vec*>(&a_v), acc[mt]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    float s = sq[mt];
    s += __shfl_xor_sync(~0ULL, s, 8);
    s += __shfl_xor_sync(~0ULL, s, 4);
    s += __shfl_xor_sync(~0ULL, s, 2);
    s += __shfl_xor_sync(~0ULL, s, 1);
    const int r = mt * 16 + mr;
    if (c8 == 0 && r < m_cnt) {
      sqrsum_out[static_cast<size_t>(sk_id) * M + (m_base + r)] = s;
    }
  }

  const int n_off = n_half * 16;
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    const int r = mt * 16 + row;
    if (r < m_cnt) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int nc = n_off + grp * 4 + j;
        if (nc < N) sRed[k_half][r][nc] = acc[mt][j];
      }
    }
  }
  __syncthreads();

  float* mix_slice = mixes_out + static_cast<size_t>(sk_id) * M * N;
  for (int idx = tid; idx < m_cnt * 32; idx += 256) {
    const int r = idx >> 5;
    const int nc = idx & 31;
    if (nc < N) {
      mix_slice[static_cast<size_t>(m_base + r) * N + nc] =
          sRed[0][r][nc] + sRed[1][r][nc];
    }
  }
}

// ============================================================================
// Kernel 2: Native Wave64 Bitmap Compact + INT8-656B Gather + LSE Merge
// ============================================================================
__global__ void c550_bitmap_mark_kernel(const int32_t* __restrict__ refs,
                                        uint32_t* __restrict__ bitmap,
                                        int64_t n_refs, int32_t n_slots) {
  const int64_t idx4 =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t base = idx4 * 4;
  if (base + 3 < n_refs) {
    int4 v = reinterpret_cast<const int4*>(refs)[idx4];
    uint32_t u0 = static_cast<uint32_t>(v.x);
    if (v.y == v.x + 1 && v.z == v.x + 2 && v.w == v.x + 3 &&
        u0 < static_cast<uint32_t>(n_slots) &&
        static_cast<uint32_t>(v.w) < static_cast<uint32_t>(n_slots) &&
        (u0 & 31u) <= 28u) {
      atomicOr(&bitmap[u0 >> 5], 0xFu << (u0 & 31u));
      return;
    }
    if (u0 < static_cast<uint32_t>(n_slots)) {
      atomicOr(&bitmap[u0 >> 5], 1u << (u0 & 31u));
    }
    uint32_t u1 = static_cast<uint32_t>(v.y);
    if (u1 < static_cast<uint32_t>(n_slots)) {
      atomicOr(&bitmap[u1 >> 5], 1u << (u1 & 31u));
    }
    uint32_t u2 = static_cast<uint32_t>(v.z);
    if (u2 < static_cast<uint32_t>(n_slots)) {
      atomicOr(&bitmap[u2 >> 5], 1u << (u2 & 31u));
    }
    uint32_t u3 = static_cast<uint32_t>(v.w);
    if (u3 < static_cast<uint32_t>(n_slots)) {
      atomicOr(&bitmap[u3 >> 5], 1u << (u3 & 31u));
    }
  } else {
    for (int64_t i = base; i < n_refs; ++i) {
      uint32_t u = static_cast<uint32_t>(refs[i]);
      if (u < static_cast<uint32_t>(n_slots)) {
        atomicOr(&bitmap[u >> 5], 1u << (u & 31u));
      }
    }
  }
}

__global__ void c550_bitmap_block_popc_kernel(
    const uint32_t* __restrict__ bitmap, int32_t* __restrict__ block_sums,
    int32_t num_words, int32_t words_per_blk) {
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;
  const int start = blockIdx.x * words_per_blk;
  const int end = min(start + words_per_blk, num_words);

  int32_t sum = 0;
  for (int w = start + tid; w < end; w += 256) {
    sum += __popc(bitmap[w]);
  }
  int32_t wsum = wave64_inc_scan(sum, lane);
  __shared__ int32_t s_w[4];
  if (lane == 63) s_w[wid] = wsum;
  __syncthreads();
  if (tid == 0) {
    block_sums[blockIdx.x] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
  }
}

__global__ void c550_bitmap_scan_blocks_kernel(
    const int32_t* __restrict__ block_sums, int32_t* __restrict__ block_offsets,
    int32_t* __restrict__ total_count, int32_t n_blks) {
  const int lane = threadIdx.x;
  int32_t v = (lane < n_blks) ? block_sums[lane] : 0;
  int32_t inc = wave64_inc_scan(v, lane);
  if (lane < n_blks) block_offsets[lane] = inc - v;
  if (lane == 63) total_count[0] = inc;
}

__global__ void c550_bitmap_pack_kernel(
    const uint32_t* __restrict__ bitmap,
    const int32_t* __restrict__ block_offsets,
    int32_t* __restrict__ word_offsets, int32_t* __restrict__ selected,
    int32_t num_words, int32_t words_per_blk) {
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;
  const int start = blockIdx.x * words_per_blk;
  const int end = min(start + words_per_blk, num_words);

  __shared__ int32_t s_w[4];
  int32_t running = block_offsets[blockIdx.x];

  for (int base = start; base < end; base += 256) {
    int w = base + tid;
    uint32_t bits = (w < end) ? bitmap[w] : 0u;
    int32_t cnt = __popc(bits);
    int32_t w_inc = wave64_inc_scan(cnt, lane);
    if (lane == 63) s_w[wid] = w_inc;
    __syncthreads();
    int32_t w_pref = (wid == 0)   ? 0
                     : (wid == 1) ? s_w[0]
                     : (wid == 2) ? (s_w[0] + s_w[1])
                                  : (s_w[0] + s_w[1] + s_w[2]);
    int32_t off = running + w_pref + w_inc - cnt;
    if (w < end) {
      word_offsets[w] = off;
      int32_t slot_base = w << 5;
      int32_t pos = off;
      uint32_t b = bits;
      // Bounded by at most 32 bits per uint32 word.
      for (int iter = 0; iter < 32 && b != 0u; ++iter) {
        int bit = __ffs(b) - 1;
        selected[pos++] = slot_base + bit;
        b &= (b - 1u);
      }
    }
    running += s_w[0] + s_w[1] + s_w[2] + s_w[3];
    __syncthreads();
  }
}

__global__ void c550_bitmap_remap_kernel(
    const int32_t* __restrict__ refs, const uint32_t* __restrict__ bitmap,
    const int32_t* __restrict__ word_offsets, int32_t* __restrict__ local_out,
    int64_t n_refs, int32_t n_slots, int32_t seg_start, int32_t seg_end) {
  const int64_t idx4 =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t base = idx4 * 4;
  auto map_one = [&](int32_t slot) -> int32_t {
    if (static_cast<uint32_t>(slot) >= static_cast<uint32_t>(n_slots)) {
      return -1;
    }
    uint32_t wi = static_cast<uint32_t>(slot) >> 5;
    uint32_t bit = static_cast<uint32_t>(slot) & 31u;
    uint32_t w = bitmap[wi];
    if (((w >> bit) & 1u) == 0u) return -1;
    uint32_t mask = (1u << bit) - 1u;
    int32_t loc = word_offsets[wi] + __popc(w & mask);
    if (seg_end > 0) {
      if (loc < seg_start || loc >= seg_end) return -1;
      return loc - seg_start;
    }
    return loc;
  };
  if (base + 3 < n_refs) {
    int4 v = reinterpret_cast<const int4*>(refs)[idx4];
    reinterpret_cast<int4*>(local_out)[idx4] =
        make_int4(map_one(v.x), map_one(v.y), map_one(v.z), map_one(v.w));
  } else {
    for (int64_t i = base; i < n_refs; ++i) local_out[i] = map_one(refs[i]);
  }
}

__global__ void c550_gather_int8_656_bf16_kernel(
    const uint8_t* __restrict__ kv_pages,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ selected, __maca_bfloat16* __restrict__ out,
    int32_t N, int32_t logical_block_size, int32_t row_stride_blk,
    int32_t cache_page_rows, int64_t block_stride_bytes,
    int64_t row_stride_bytes, int64_t total_cache_rows) {
  const int wid = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;
  const int row = blockIdx.x * 4 + wid;
  if (row >= N) return;

  int64_t flat_slot = 0;
  if (block_table != nullptr) {
    const int32_t log_idx = selected[row];
    const int32_t blk = log_idx / logical_block_size;
    const int32_t off = log_idx - blk * logical_block_size;
    flat_slot = static_cast<int64_t>(block_table[blk]) * row_stride_blk + off;
  } else {
    flat_slot = static_cast<int64_t>(selected[row]);
  }

  uint16_t bf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (flat_slot >= 0 && flat_slot < total_cache_rows) {
    const int64_t p_idx = flat_slot / cache_page_rows;
    const int64_t p_off = flat_slot - p_idx * cache_page_rows;
    const uint8_t* src =
        kv_pages + p_idx * block_stride_bytes + p_off * row_stride_bytes;
    const int group = lane >> 4;
    const float scale = *reinterpret_cast<const float*>(src + 512 + group * 4);
    const uint2 raw = reinterpret_cast<const uint2*>(src)[lane];
    const int8_t* ib = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      bf[i] = f32_to_bf16_rn(static_cast<float>(ib[i]) * scale);
    }
  }
  reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * 512)[lane] =
      *reinterpret_cast<const uint4*>(bf);
}

__global__ void c550_merge_mha_segments_kernel(
    const __maca_bfloat16* __restrict__ out0, const float* __restrict__ lse0,
    const __maca_bfloat16* __restrict__ out1, const float* __restrict__ lse1,
    __maca_bfloat16* __restrict__ out_dst, float* __restrict__ lse_dst,
    int32_t T, int32_t H) {
  const int th = blockIdx.x;
  const int t = th / H;
  const int h = th - t * H;
  const int lane = threadIdx.x;

  const float a = lse0[static_cast<size_t>(h) * T + t];
  const float b = lse1[static_cast<size_t>(h) * T + t];
  const float m = fmaxf(a, b);

  float wa = 0.f, wb = 0.f, new_lse = -INFINITY;
  if (m > -1e30f) {
    float ea = (a > -1e30f) ? expf(a - m) : 0.f;
    float eb = (b > -1e30f) ? expf(b - m) : 0.f;
    float denom = ea + eb;
    float inv = (denom > 0.f) ? (1.f / denom) : 0.f;
    wa = ea * inv;
    wb = eb * inv;
    new_lse = m + logf(denom);
  }
  if (lane == 0 && lse_dst != nullptr) {
    lse_dst[static_cast<size_t>(h) * T + t] = new_lse;
  }

  const size_t base = static_cast<size_t>(th) * 256;
  uint2 r0 = reinterpret_cast<const uint2*>(out0 + base)[lane];
  uint2 r1 = reinterpret_cast<const uint2*>(out1 + base)[lane];
  const __maca_bfloat16* b0 = reinterpret_cast<const __maca_bfloat16*>(&r0);
  const __maca_bfloat16* b1 = reinterpret_cast<const __maca_bfloat16*>(&r1);
  uint16_t dst4[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float v = wa * __bfloat162float(b0[i]) + wb * __bfloat162float(b1[i]);
    dst4[i] = f32_to_bf16_rn(v);
  }
  reinterpret_cast<uint2*>(out_dst + base)[lane] =
      *reinterpret_cast<const uint2*>(dst4);
}

inline void compute_bitmap_blocks(int32_t num_words, int32_t& n_blks,
                                  int32_t& words_per_blk) {
  int32_t target = 32;
  words_per_blk = (num_words + target - 1) / target;
  words_per_blk = ((words_per_blk + 255) >> 8) << 8;
  if (words_per_blk < 256) words_per_blk = 256;
  n_blks = (num_words + words_per_blk - 1) / words_per_blk;
  while (n_blks > 64) {
    words_per_blk <<= 1;
    n_blks = (num_words + words_per_blk - 1) / words_per_blk;
  }
}

// ============================================================================
// Kernel 3: Dedicated Prefill (num_splits=1, NoPE, NO_LSE) Absorbed Sparse MLA
// Bit-exact vs sparse_mla_int8_656_decode_kernel<H, true, false, true> while
// eliminating split-KV dispatch/LSE overhead (~1.10x faster on scattered 485K).
// ============================================================================
template <int H>
__global__ void sparse_mla_int8_656_prefill_nope_kernel(
    const uint16_t* __restrict__ Q, const uint8_t* __restrict__ KV,
    const int32_t* __restrict__ Indices, uint16_t* __restrict__ Out,
    int64_t total_slots, int topk, float sm_scale_log2) {
  constexpr int BN = 16;
  constexpr int KV_STRIDE = 520;

  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;
  const int grp = lane >> 4;
  const int row = lane & 15;

  alignas(16) __shared__ int8_t kv_i8_s[BN][KV_STRIDE];
  alignas(16) __shared__ float sc_s[BN][4];
  alignas(16) __shared__ float red_s[4][H][BN];
  alignas(16) __shared__ int32_t idx_s[BN];

  int32_t q_i8[8];
  float q_scale = 0.0f;
  const uint16_t* q_tok = Q + static_cast<size_t>(t) * H * 512;
  const int q_d_base = wid * 128 + grp * 4;
  if (row < H) {
    const uint16_t* q_h = q_tok + static_cast<size_t>(row) * 512;
    float qmax = 0.0f;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      uint2 v = *reinterpret_cast<const uint2*>(q_h + q_d_base + kt * 16);
      qmax = fmaxf(qmax, fabsf(bf16_to_f32(v.x & 0xffffu)));
      qmax = fmaxf(qmax, fabsf(bf16_to_f32(v.x >> 16)));
      qmax = fmaxf(qmax, fabsf(bf16_to_f32(v.y & 0xffffu)));
      qmax = fmaxf(qmax, fabsf(bf16_to_f32(v.y >> 16)));
    }
    qmax = fmaxf(qmax, __shfl_xor_sync(~0ULL, qmax, 16));
    qmax = fmaxf(qmax, __shfl_xor_sync(~0ULL, qmax, 32));
    q_scale = qmax * (1.0f / 127.0f);
    float q_inv = (qmax > 0.0f) ? (127.0f / qmax) : 0.0f;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      uint2 v = *reinterpret_cast<const uint2*>(q_h + q_d_base + kt * 16);
      q_i8[kt] = static_cast<int32_t>(
          pack_i8x4(f32_to_i8_sat(bf16_to_f32(v.x & 0xffffu) * q_inv),
                    f32_to_i8_sat(bf16_to_f32(v.x >> 16) * q_inv),
                    f32_to_i8_sat(bf16_to_f32(v.y & 0xffffu) * q_inv),
                    f32_to_i8_sat(bf16_to_f32(v.y >> 16) * q_inv)));
    }
  } else {
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) q_i8[kt] = 0;
  }

  float32x4 acc_o[8];
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) acc_o[dt] = {0.f, 0.f, 0.f, 0.f};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  const int32_t* idx_row = Indices + static_cast<size_t>(t) * topk;
  const int r_ld = tid >> 4;
  const int c_ld = tid & 15;
  const int d_ld_base = c_ld * 16;

  auto fetch_tile = [&](int k0, int32_t& slot_o, uint4& r0_o, uint4& r1_o,
                        float& sc_o) {
    int ki = k0 + r_ld;
    int32_t s = (ki < topk) ? idx_row[ki] : -1;
    if (s < 0 || static_cast<int64_t>(s) >= total_slots) s = -1;
    slot_o = s;
    if (s >= 0) {
      const uint8_t* kv_ptr = KV + static_cast<size_t>(s) * 656;
      const uint4* src_i8 = reinterpret_cast<const uint4*>(kv_ptr);
      r0_o = src_i8[c_ld];
      r1_o = src_i8[c_ld + 16];
      if (c_ld < 4) {
        sc_o = *reinterpret_cast<const float*>(kv_ptr + 512 + c_ld * 4);
      }
    } else {
      r0_o = make_uint4(0, 0, 0, 0);
      r1_o = make_uint4(0, 0, 0, 0);
      sc_o = 0.0f;
    }
  };

  int32_t cur_slot = -1;
  uint4 cur_r0 = make_uint4(0, 0, 0, 0);
  uint4 cur_r1 = make_uint4(0, 0, 0, 0);
  float cur_sc = 0.0f;
  if (0 < topk) fetch_tile(0, cur_slot, cur_r0, cur_r1, cur_sc);
  const int n0 = grp * 4;

  for (int k0 = 0; k0 < topk; k0 += BN) {
    if (c_ld == 0) idx_s[r_ld] = cur_slot;
    if (c_ld < 4) sc_s[r_ld][c_ld] = cur_sc;
    int8_t* dst = &kv_i8_s[r_ld][d_ld_base];
    *reinterpret_cast<uint2*>(dst + 0) = make_uint2(cur_r0.x, cur_r0.y);
    *reinterpret_cast<uint2*>(dst + 8) = make_uint2(cur_r0.z, cur_r0.w);
    *reinterpret_cast<uint2*>(dst + 256) = make_uint2(cur_r1.x, cur_r1.y);
    *reinterpret_cast<uint2*>(dst + 264) = make_uint2(cur_r1.z, cur_r1.w);
    __syncthreads();

    int32_t nxt_slot = -1;
    uint4 nxt_r0 = make_uint4(0, 0, 0, 0);
    uint4 nxt_r1 = make_uint4(0, 0, 0, 0);
    float nxt_sc = 0.0f;
    if (k0 + BN < topk) fetch_tile(k0 + BN, nxt_slot, nxt_r0, nxt_r1, nxt_sc);

    int32x4_vec s_i32 = {0, 0, 0, 0};
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      int32_t kb =
          *reinterpret_cast<const int32_t*>(&kv_i8_s[row][q_d_base + kt * 16]);
      s_i32 = __builtin_mxc_mma_16x16x16i8(kb, q_i8[kt], s_i32);
    }
    if (row < H) {
      *reinterpret_cast<float4*>(&red_s[wid][row][n0]) = make_float4(
          static_cast<float>(s_i32[0]) * q_scale * sc_s[n0 + 0][wid],
          static_cast<float>(s_i32[1]) * q_scale * sc_s[n0 + 1][wid],
          static_cast<float>(s_i32[2]) * q_scale * sc_s[n0 + 2][wid],
          static_cast<float>(s_i32[3]) * q_scale * sc_s[n0 + 3][wid]);
    }
    __syncthreads();

    float sc[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    if (row < H) {
      float4 p0 = *reinterpret_cast<const float4*>(&red_s[0][row][n0]);
      float4 p1 = *reinterpret_cast<const float4*>(&red_s[1][row][n0]);
      float4 p2 = *reinterpret_cast<const float4*>(&red_s[2][row][n0]);
      float4 p3 = *reinterpret_cast<const float4*>(&red_s[3][row][n0]);
      sc[0] = (idx_s[n0 + 0] >= 0) ? (p0.x + p1.x + p2.x + p3.x) * sm_scale_log2
                                   : -1e30f;
      sc[1] = (idx_s[n0 + 1] >= 0) ? (p0.y + p1.y + p2.y + p3.y) * sm_scale_log2
                                   : -1e30f;
      sc[2] = (idx_s[n0 + 2] >= 0) ? (p0.z + p1.z + p2.z + p3.z) * sm_scale_log2
                                   : -1e30f;
      sc[3] = (idx_s[n0 + 3] >= 0) ? (p0.w + p1.w + p2.w + p3.w) * sm_scale_log2
                                   : -1e30f;
    }
    float tile_max = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
    tile_max = fmaxf(tile_max, __shfl_xor_sync(~0ULL, tile_max, 16));
    tile_max = fmaxf(tile_max, __shfl_xor_sync(~0ULL, tile_max, 32));
    float new_m = fmaxf(m_max, tile_max);
    float alpha = (m_max > -1e20f) ? exp2f(m_max - new_m) : 0.0f;

    uint16_t p_bf0[4];
    float tile_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float e0 = (sc[j] > -1e20f) ? exp2f(sc[j] - new_m) : 0.0f;
      tile_sum += e0;
      p_bf0[j] = f32_to_bf16_rn(e0 * sc_s[n0 + j][wid]);
    }
    tile_sum += __shfl_xor_sync(~0ULL, tile_sum, 16);
    tile_sum += __shfl_xor_sync(~0ULL, tile_sum, 32);
    l_sum = fmaf(l_sum, alpha, tile_sum);

    if (new_m > m_max) {
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        acc_o[dt][0] *= alpha;
        acc_o[dt][1] *= alpha;
        acc_o[dt][2] *= alpha;
        acc_o[dt][3] *= alpha;
      }
    }
    m_max = new_m;

    bfloat16x4_vec pa0;
    memcpy(&pa0, p_bf0, sizeof(pa0));
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      int d_col = wid * 128 + dt * 16 + row;
      uint2 v2 = make_uint2(
          i8x2_to_bf16x2_exact(kv_i8_s[n0 + 0][d_col], kv_i8_s[n0 + 1][d_col]),
          i8x2_to_bf16x2_exact(kv_i8_s[n0 + 2][d_col], kv_i8_s[n0 + 3][d_col]));
      bfloat16x4_vec vb;
      memcpy(&vb, &v2, sizeof(vb));
      acc_o[dt] = __builtin_mxc_mma_16x16x16bf16(vb, pa0, acc_o[dt]);
    }
    __syncthreads();
    cur_slot = nxt_slot;
    cur_r0 = nxt_r0;
    cur_r1 = nxt_r1;
    cur_sc = nxt_sc;
  }

  if (row < H) {
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint16_t* o_h = Out + (static_cast<size_t>(t) * H + row) * 512 + wid * 128;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
      uint16_t out4[4] = {f32_to_bf16_rn(acc_o[dt][0] * inv_l),
                          f32_to_bf16_rn(acc_o[dt][1] * inv_l),
                          f32_to_bf16_rn(acc_o[dt][2] * inv_l),
                          f32_to_bf16_rn(acc_o[dt][3] * inv_l)};
      *reinterpret_cast<uint2*>(o_h + dt * 16 + grp * 4) =
          *reinterpret_cast<const uint2*>(out4);
    }
  }
}

}  // namespace

extern "C" int launch_c550_mhc_prefill_fused_h(
    const void* comb, const void* res_in, const void* post, const void* x,
    const void* fn_packed, void* res_out, void* mixes, void* sqr, int M, int H,
    int sk, void* stream) {
  if (M <= 0) return 0;
  const bool valid_h4096 =
      (H == 4096) && (sk == 1 || sk == 2 || sk == 4 || sk == 8 || sk == 16);
  const bool valid_h5120 =
      (H == 5120) && (sk == 1 || sk == 2 || sk == 4 || sk == 8 || sk == 20);
  if (H != 4096 && H != 5120) return -2;
  if (!valid_h4096 && !valid_h5120) return -1;

  int gx = (M + 15) / 16;
  mcStream_t st = reinterpret_cast<mcStream_t>(stream);
  if (sk > 1) {
    mcMemsetAsync(mixes, 0, static_cast<size_t>(M) * 24 * sizeof(float), st);
    mcMemsetAsync(sqr, 0, static_cast<size_t>(M) * sizeof(float), st);
  }
  dim3 grid(gx, sk);
  const auto* c = reinterpret_cast<const float*>(comb);
  const auto* ri = reinterpret_cast<const __maca_bfloat16*>(res_in);
  const auto* p = reinterpret_cast<const float*>(post);
  const auto* xi = reinterpret_cast<const __maca_bfloat16*>(x);
  const auto* fp = reinterpret_cast<const uint2*>(fn_packed);
  auto* ro = reinterpret_cast<__maca_bfloat16*>(res_out);
  auto* mo = reinterpret_cast<float*>(mixes);
  auto* so = reinterpret_cast<float*>(sqr);
  if (H == 4096) {
    if (sk == 1) {
      mhc_prefill_fused_h128_sk_kernel<4096, 1>
          <<<grid, 256, 0, st>>>(c, ri, p, xi, fp, ro, mo, so, M);
    } else if (sk == 2) {
      mhc_prefill_fused_h128_sk_kernel<4096, 2>
          <<<grid, 256, 0, st>>>(c, ri, p, xi, fp, ro, mo, so, M);
    } else if (sk == 4) {
      mhc_prefill_fused_h128_sk_kernel<4096, 4>
          <<<grid, 256, 0, st>>>(c, ri, p, xi, fp, ro, mo, so, M);
    } else if (sk == 8) {
      mhc_prefill_fused_h128_sk_kernel<4096, 8>
          <<<grid, 256, 0, st>>>(c, ri, p, xi, fp, ro, mo, so, M);
    } else {
      mhc_prefill_fused_h128_sk_kernel<4096, 16>
          <<<grid, 256, 0, st>>>(c, ri, p, xi, fp, ro, mo, so, M);
    }
  } else {
    if (sk == 1) {
      mhc_prefill_fused_h128_sk_kernel<5120, 1>
          <<<grid, 256, 0, st>>>(c, ri, p, xi, fp, ro, mo, so, M);
    } else if (sk == 2) {
      mhc_prefill_fused_h128_sk_kernel<5120, 2>
          <<<grid, 256, 0, st>>>(c, ri, p, xi, fp, ro, mo, so, M);
    } else if (sk == 4) {
      mhc_prefill_fused_h128_sk_kernel<5120, 4>
          <<<grid, 256, 0, st>>>(c, ri, p, xi, fp, ro, mo, so, M);
    } else if (sk == 8) {
      mhc_prefill_fused_h128_sk_kernel<5120, 8>
          <<<grid, 256, 0, st>>>(c, ri, p, xi, fp, ro, mo, so, M);
    } else {
      mhc_prefill_fused_h128_sk_kernel<5120, 20>
          <<<grid, 256, 0, st>>>(c, ri, p, xi, fp, ro, mo, so, M);
    }
  }
  return (mcGetLastError() == mcSuccess) ? 0 : -3;
}

extern "C" int launch_c550_mhc_prefill_fused(
    const void* comb, const void* res_in, const void* post, const void* x,
    const void* fn_packed, void* res_out, void* mixes, void* sqr, int M, int sk,
    void* stream) {
  return launch_c550_mhc_prefill_fused_h(comb, res_in, post, x, fn_packed,
                                         res_out, mixes, sqr, M, 4096, sk,
                                         stream);
}

extern "C" int launch_c550_bitmap_plan(const void* refs, void* bitmap,
                                       void* block_sums, void* block_offsets,
                                       void* total_count, int64_t n_refs,
                                       int32_t n_slots, void* stream) {
  if (n_refs <= 0 || n_slots <= 0) return -1;
  mcStream_t st = reinterpret_cast<mcStream_t>(stream);
  int32_t num_words = (n_slots + 31) >> 5;
  mcMemsetAsync(bitmap, 0, static_cast<size_t>(num_words) * sizeof(uint32_t),
                st);
  int64_t n4 = (n_refs + 3) >> 2;
  int grid_m = static_cast<int>((n4 + 255) >> 8);
  c550_bitmap_mark_kernel<<<grid_m, 256, 0, st>>>(
      reinterpret_cast<const int32_t*>(refs),
      reinterpret_cast<uint32_t*>(bitmap), n_refs, n_slots);

  int32_t n_blks = 0, words_per_blk = 0;
  compute_bitmap_blocks(num_words, n_blks, words_per_blk);
  c550_bitmap_block_popc_kernel<<<n_blks, 256, 0, st>>>(
      reinterpret_cast<const uint32_t*>(bitmap),
      reinterpret_cast<int32_t*>(block_sums), num_words, words_per_blk);
  c550_bitmap_scan_blocks_kernel<<<1, 64, 0, st>>>(
      reinterpret_cast<const int32_t*>(block_sums),
      reinterpret_cast<int32_t*>(block_offsets),
      reinterpret_cast<int32_t*>(total_count), n_blks);
  return 0;
}

extern "C" int launch_c550_bitmap_pack_and_remap(
    const void* refs, const void* bitmap, const void* block_offsets,
    void* word_offsets, void* selected, void* local_out, int64_t n_refs,
    int32_t n_slots, int32_t seg_start, int32_t seg_end, int32_t do_pack,
    void* stream) {
  if (n_refs <= 0 || n_slots <= 0) return -1;
  mcStream_t st = reinterpret_cast<mcStream_t>(stream);
  int32_t num_words = (n_slots + 31) >> 5;
  if (do_pack) {
    int32_t n_blks = 0, words_per_blk = 0;
    compute_bitmap_blocks(num_words, n_blks, words_per_blk);
    c550_bitmap_pack_kernel<<<n_blks, 256, 0, st>>>(
        reinterpret_cast<const uint32_t*>(bitmap),
        reinterpret_cast<const int32_t*>(block_offsets),
        reinterpret_cast<int32_t*>(word_offsets),
        reinterpret_cast<int32_t*>(selected), num_words, words_per_blk);
  }
  int64_t n4 = (n_refs + 3) >> 2;
  int grid_r = static_cast<int>((n4 + 255) >> 8);
  c550_bitmap_remap_kernel<<<grid_r, 256, 0, st>>>(
      reinterpret_cast<const int32_t*>(refs),
      reinterpret_cast<const uint32_t*>(bitmap),
      reinterpret_cast<const int32_t*>(word_offsets),
      reinterpret_cast<int32_t*>(local_out), n_refs, n_slots, seg_start,
      seg_end);
  return 0;
}

extern "C" int launch_c550_gather_int8_656_bf16(
    const void* kv_pages, const void* block_table, const void* selected,
    void* out_bf16, int32_t N, int32_t logical_block_size,
    int32_t row_stride_blk, int32_t cache_page_rows, int64_t block_stride_bytes,
    int64_t row_stride_bytes, int64_t total_cache_rows, void* stream) {
  if (N <= 0) return 0;
  mcStream_t st = reinterpret_cast<mcStream_t>(stream);
  int grid = (N + 3) >> 2;
  c550_gather_int8_656_bf16_kernel<<<grid, 256, 0, st>>>(
      reinterpret_cast<const uint8_t*>(kv_pages),
      reinterpret_cast<const int32_t*>(block_table),
      reinterpret_cast<const int32_t*>(selected),
      reinterpret_cast<__maca_bfloat16*>(out_bf16), N, logical_block_size,
      row_stride_blk, cache_page_rows, block_stride_bytes, row_stride_bytes,
      total_cache_rows);
  return 0;
}

extern "C" int launch_c550_merge_mha_segments(
    const void* out0, const void* lse0, const void* out1, const void* lse1,
    void* out_dst, void* lse_dst, int32_t T, int32_t H, void* stream) {
  if (T <= 0 || H <= 0) return 0;
  mcStream_t st = reinterpret_cast<mcStream_t>(stream);
  c550_merge_mha_segments_kernel<<<T * H, 64, 0, st>>>(
      reinterpret_cast<const __maca_bfloat16*>(out0),
      reinterpret_cast<const float*>(lse0),
      reinterpret_cast<const __maca_bfloat16*>(out1),
      reinterpret_cast<const float*>(lse1),
      reinterpret_cast<__maca_bfloat16*>(out_dst),
      reinterpret_cast<float*>(lse_dst), T, H);
  return 0;
}

extern "C" int launch_c550_sparse_mla_prefill_int8_nope(
    const void* Q, const void* KV, const void* Indices, void* Out, int32_t T,
    int32_t H, int64_t total_slots, int32_t topk, float sm_scale,
    void* stream) {
  if (T <= 0) return 0;
  mcStream_t st = reinterpret_cast<mcStream_t>(stream);
  float sm_log2 = sm_scale * 1.4426950408889634f;
  const auto* q = reinterpret_cast<const uint16_t*>(Q);
  const auto* kv = reinterpret_cast<const uint8_t*>(KV);
  const auto* idx = reinterpret_cast<const int32_t*>(Indices);
  auto* o = reinterpret_cast<uint16_t*>(Out);
  if (H == 8) {
    sparse_mla_int8_656_prefill_nope_kernel<8>
        <<<T, 256, 0, st>>>(q, kv, idx, o, total_slots, topk, sm_log2);
  } else if (H == 16) {
    sparse_mla_int8_656_prefill_nope_kernel<16>
        <<<T, 256, 0, st>>>(q, kv, idx, o, total_slots, topk, sm_log2);
  } else {
    return -1;
  }
  return 0;
}

// ============================================================================
// Kernel 5: Native C550 Per-Token Symmetric INT8 Quant + 16B-Aligned Pack /
// Unpack for Sequence-Parallel AllGather (row stride = H + 16 bytes)
// ============================================================================

__device__ __forceinline__ float warp64_max_f32(float v) {
#pragma unroll
  for (int off = 32; off > 0; off >>= 1) {
    float other = __shfl_xor_sync(0xffffffffffffffffULL, v, off);
    v = fmaxf(v, other);
  }
  return v;
}

__global__ void c550_quant_pack_int8_scale_h4096_kernel(
    const __maca_bfloat16* __restrict__ x_in, int8_t* __restrict__ packed_out,
    int32_t rows) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;

  constexpr int H = 4096;
  constexpr int PACKED_STRIDE = H + 16;

  const __maca_bfloat16* src = x_in + static_cast<size_t>(row) * H;
  int8_t* dst = packed_out + static_cast<size_t>(row) * PACKED_STRIDE;

  // Each of 256 threads loads 16 BF16 values (2 x uint4) into registers.
  const int base = tid * 16;
  uint4 u0 = *reinterpret_cast<const uint4*>(src + base);
  uint4 u1 = *reinterpret_cast<const uint4*>(src + base + 8);
  const __maca_bfloat16* b0 = reinterpret_cast<const __maca_bfloat16*>(&u0);
  const __maca_bfloat16* b1 = reinterpret_cast<const __maca_bfloat16*>(&u1);

  float vals[16];
  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = __bfloat162float(b0[i]);
    vals[i] = v;
    local_max = fmaxf(local_max, fabsf(v));
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = __bfloat162float(b1[i]);
    vals[8 + i] = v;
    local_max = fmaxf(local_max, fabsf(v));
  }

  float wmax = warp64_max_f32(local_max);
  __shared__ float s_max[4];
  if (lane == 0) s_max[wid] = wmax;
  __syncthreads();

  float row_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
  float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-10f);
  float inv_scale = 1.0f / scale;

  uint4 q16;
  q16.x = pack_i8x4(
      f32_to_i8_sat(vals[0] * inv_scale), f32_to_i8_sat(vals[1] * inv_scale),
      f32_to_i8_sat(vals[2] * inv_scale), f32_to_i8_sat(vals[3] * inv_scale));
  q16.y = pack_i8x4(
      f32_to_i8_sat(vals[4] * inv_scale), f32_to_i8_sat(vals[5] * inv_scale),
      f32_to_i8_sat(vals[6] * inv_scale), f32_to_i8_sat(vals[7] * inv_scale));
  q16.z = pack_i8x4(
      f32_to_i8_sat(vals[8] * inv_scale), f32_to_i8_sat(vals[9] * inv_scale),
      f32_to_i8_sat(vals[10] * inv_scale), f32_to_i8_sat(vals[11] * inv_scale));
  q16.w = pack_i8x4(
      f32_to_i8_sat(vals[12] * inv_scale), f32_to_i8_sat(vals[13] * inv_scale),
      f32_to_i8_sat(vals[14] * inv_scale), f32_to_i8_sat(vals[15] * inv_scale));
  *reinterpret_cast<uint4*>(dst + base) = q16;

  if (tid == 0) {
    *reinterpret_cast<float*>(dst + H) = scale;
  }
}

__global__ void c550_quant_pack_int8_scale_generic_kernel(
    const __maca_bfloat16* __restrict__ x_in, int8_t* __restrict__ packed_out,
    int32_t rows, int32_t H) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;
  const int packed_stride = H + 16;

  const __maca_bfloat16* src = x_in + static_cast<size_t>(row) * H;
  int8_t* dst = packed_out + static_cast<size_t>(row) * packed_stride;

  float local_max = 0.0f;
  for (int col = tid * 16; col < H; col += 256 * 16) {
    uint4 u0 = *reinterpret_cast<const uint4*>(src + col);
    uint4 u1 = *reinterpret_cast<const uint4*>(src + col + 8);
    const __maca_bfloat16* b0 = reinterpret_cast<const __maca_bfloat16*>(&u0);
    const __maca_bfloat16* b1 = reinterpret_cast<const __maca_bfloat16*>(&u1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      local_max = fmaxf(local_max, fabsf(__bfloat162float(b0[i])));
      local_max = fmaxf(local_max, fabsf(__bfloat162float(b1[i])));
    }
  }

  float wmax = warp64_max_f32(local_max);
  __shared__ float s_max[4];
  if (lane == 0) s_max[wid] = wmax;
  __syncthreads();

  float row_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
  float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-10f);
  float inv_scale = 1.0f / scale;

  for (int col = tid * 16; col < H; col += 256 * 16) {
    uint4 u0 = *reinterpret_cast<const uint4*>(src + col);
    uint4 u1 = *reinterpret_cast<const uint4*>(src + col + 8);
    const __maca_bfloat16* b0 = reinterpret_cast<const __maca_bfloat16*>(&u0);
    const __maca_bfloat16* b1 = reinterpret_cast<const __maca_bfloat16*>(&u1);
    uint4 q16;
    q16.x = pack_i8x4(f32_to_i8_sat(__bfloat162float(b0[0]) * inv_scale),
                      f32_to_i8_sat(__bfloat162float(b0[1]) * inv_scale),
                      f32_to_i8_sat(__bfloat162float(b0[2]) * inv_scale),
                      f32_to_i8_sat(__bfloat162float(b0[3]) * inv_scale));
    q16.y = pack_i8x4(f32_to_i8_sat(__bfloat162float(b0[4]) * inv_scale),
                      f32_to_i8_sat(__bfloat162float(b0[5]) * inv_scale),
                      f32_to_i8_sat(__bfloat162float(b0[6]) * inv_scale),
                      f32_to_i8_sat(__bfloat162float(b0[7]) * inv_scale));
    q16.z = pack_i8x4(f32_to_i8_sat(__bfloat162float(b1[0]) * inv_scale),
                      f32_to_i8_sat(__bfloat162float(b1[1]) * inv_scale),
                      f32_to_i8_sat(__bfloat162float(b1[2]) * inv_scale),
                      f32_to_i8_sat(__bfloat162float(b1[3]) * inv_scale));
    q16.w = pack_i8x4(f32_to_i8_sat(__bfloat162float(b1[4]) * inv_scale),
                      f32_to_i8_sat(__bfloat162float(b1[5]) * inv_scale),
                      f32_to_i8_sat(__bfloat162float(b1[6]) * inv_scale),
                      f32_to_i8_sat(__bfloat162float(b1[7]) * inv_scale));
    *reinterpret_cast<uint4*>(dst + col) = q16;
  }

  if (tid == 0) {
    *reinterpret_cast<float*>(dst + H) = scale;
  }
}

__global__ void c550_unpack_int8_scale_kernel(
    const int8_t* __restrict__ packed_in, int8_t* __restrict__ q_out,
    float* __restrict__ scale_out, int32_t rows, int32_t H) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int packed_stride = H + 16;

  const int8_t* src = packed_in + static_cast<size_t>(row) * packed_stride;
  int8_t* dst = q_out + static_cast<size_t>(row) * H;
  for (int col = tid * 16; col < H; col += 256 * 16) {
    *reinterpret_cast<uint4*>(dst + col) =
        *reinterpret_cast<const uint4*>(src + col);
  }
  if (tid == 0) {
    scale_out[row] = *reinterpret_cast<const float*>(src + H);
  }
}

extern "C" int launch_c550_quant_pack_int8_scale(const void* x_in,
                                                 void* packed_out, int32_t rows,
                                                 int32_t H, void* stream) {
  if (rows <= 0 || H <= 0 || (H & 15) != 0) return -1;
  mcStream_t st = reinterpret_cast<mcStream_t>(stream);
  if (H == 4096) {
    c550_quant_pack_int8_scale_h4096_kernel<<<rows, 256, 0, st>>>(
        reinterpret_cast<const __maca_bfloat16*>(x_in),
        reinterpret_cast<int8_t*>(packed_out), rows);
  } else {
    c550_quant_pack_int8_scale_generic_kernel<<<rows, 256, 0, st>>>(
        reinterpret_cast<const __maca_bfloat16*>(x_in),
        reinterpret_cast<int8_t*>(packed_out), rows, H);
  }
  return 0;
}

extern "C" int launch_c550_unpack_int8_scale(const void* packed_in, void* q_out,
                                             void* scale_out, int32_t rows,
                                             int32_t H, void* stream) {
  if (rows <= 0 || H <= 0 || (H & 15) != 0) return -1;
  mcStream_t st = reinterpret_cast<mcStream_t>(stream);
  c550_unpack_int8_scale_kernel<<<rows, 256, 0, st>>>(
      reinterpret_cast<const int8_t*>(packed_in),
      reinterpret_cast<int8_t*>(q_out), reinterpret_cast<float*>(scale_out),
      rows, H);
  return 0;
}

__global__ void c550_quant_pack_int8_moe_h4096_kernel(
    const __maca_bfloat16* __restrict__ x_in,
    const float* __restrict__ topk_weights_in,
    const int32_t* __restrict__ topk_ids_in, int8_t* __restrict__ packed_out,
    int32_t rows, int32_t topk) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;

  constexpr int H = 4096;
  const int packed_stride = H + 16 + topk * 8;

  const __maca_bfloat16* src = x_in + static_cast<size_t>(row) * H;
  int8_t* dst = packed_out + static_cast<size_t>(row) * packed_stride;

  const int base = tid * 16;
  uint4 u0 = *reinterpret_cast<const uint4*>(src + base);
  uint4 u1 = *reinterpret_cast<const uint4*>(src + base + 8);
  const __maca_bfloat16* b0 = reinterpret_cast<const __maca_bfloat16*>(&u0);
  const __maca_bfloat16* b1 = reinterpret_cast<const __maca_bfloat16*>(&u1);

  float vals[16];
  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = __bfloat162float(b0[i]);
    vals[i] = v;
    local_max = fmaxf(local_max, fabsf(v));
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = __bfloat162float(b1[i]);
    vals[8 + i] = v;
    local_max = fmaxf(local_max, fabsf(v));
  }

  float wmax = warp64_max_f32(local_max);
  __shared__ float s_max[4];
  if (lane == 0) s_max[wid] = wmax;
  __syncthreads();

  float row_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
  float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-10f);
  float inv_scale = 1.0f / scale;

  uint4 q16;
  q16.x = pack_i8x4(
      f32_to_i8_sat(vals[0] * inv_scale), f32_to_i8_sat(vals[1] * inv_scale),
      f32_to_i8_sat(vals[2] * inv_scale), f32_to_i8_sat(vals[3] * inv_scale));
  q16.y = pack_i8x4(
      f32_to_i8_sat(vals[4] * inv_scale), f32_to_i8_sat(vals[5] * inv_scale),
      f32_to_i8_sat(vals[6] * inv_scale), f32_to_i8_sat(vals[7] * inv_scale));
  q16.z = pack_i8x4(
      f32_to_i8_sat(vals[8] * inv_scale), f32_to_i8_sat(vals[9] * inv_scale),
      f32_to_i8_sat(vals[10] * inv_scale), f32_to_i8_sat(vals[11] * inv_scale));
  q16.w = pack_i8x4(
      f32_to_i8_sat(vals[12] * inv_scale), f32_to_i8_sat(vals[13] * inv_scale),
      f32_to_i8_sat(vals[14] * inv_scale), f32_to_i8_sat(vals[15] * inv_scale));
  *reinterpret_cast<uint4*>(dst + base) = q16;

  if (tid == 0) {
    *reinterpret_cast<float*>(dst + H) = scale;
  }
  if (tid < topk) {
    float* dst_w = reinterpret_cast<float*>(dst + H + 16);
    int32_t* dst_id = reinterpret_cast<int32_t*>(dst + H + 16 + topk * 4);
    dst_w[tid] = topk_weights_in[static_cast<size_t>(row) * topk + tid];
    dst_id[tid] = topk_ids_in[static_cast<size_t>(row) * topk + tid];
  }
}

__global__ void c550_unpack_int8_moe_kernel(
    const int8_t* __restrict__ packed_in, int8_t* __restrict__ q_out,
    float* __restrict__ scale_out, float* __restrict__ topk_weights_out,
    int32_t* __restrict__ topk_ids_out, int32_t rows, int32_t H, int32_t topk) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int packed_stride = H + 16 + topk * 8;

  const int8_t* src = packed_in + static_cast<size_t>(row) * packed_stride;
  int8_t* dst = q_out + static_cast<size_t>(row) * H;
  for (int col = tid * 16; col < H; col += 256 * 16) {
    *reinterpret_cast<uint4*>(dst + col) =
        *reinterpret_cast<const uint4*>(src + col);
  }
  if (tid == 0) {
    scale_out[row] = *reinterpret_cast<const float*>(src + H);
  }
  if (tid < topk) {
    const float* src_w = reinterpret_cast<const float*>(src + H + 16);
    const int32_t* src_id =
        reinterpret_cast<const int32_t*>(src + H + 16 + topk * 4);
    topk_weights_out[static_cast<size_t>(row) * topk + tid] = src_w[tid];
    topk_ids_out[static_cast<size_t>(row) * topk + tid] = src_id[tid];
  }
}

extern "C" int launch_c550_quant_pack_int8_moe(
    const void* x_in, const void* topk_weights_in, const void* topk_ids_in,
    void* packed_out, int32_t rows, int32_t H, int32_t topk, void* stream) {
  if (rows <= 0 || H != 4096 || topk <= 0 || (topk & 1) != 0 || topk > 64) {
    return -1;
  }
  mcStream_t st = reinterpret_cast<mcStream_t>(stream);
  c550_quant_pack_int8_moe_h4096_kernel<<<rows, 256, 0, st>>>(
      reinterpret_cast<const __maca_bfloat16*>(x_in),
      reinterpret_cast<const float*>(topk_weights_in),
      reinterpret_cast<const int32_t*>(topk_ids_in),
      reinterpret_cast<int8_t*>(packed_out), rows, topk);
  return 0;
}

extern "C" int launch_c550_unpack_int8_moe(
    const void* packed_in, void* q_out, void* scale_out, void* topk_weights_out,
    void* topk_ids_out, int32_t rows, int32_t H, int32_t topk, void* stream) {
  if (rows <= 0 || H <= 0 || (H & 15) != 0 || topk <= 0 || (topk & 1) != 0 ||
      topk > 64) {
    return -1;
  }
  mcStream_t st = reinterpret_cast<mcStream_t>(stream);
  c550_unpack_int8_moe_kernel<<<rows, 256, 0, st>>>(
      reinterpret_cast<const int8_t*>(packed_in),
      reinterpret_cast<int8_t*>(q_out), reinterpret_cast<float*>(scale_out),
      reinterpret_cast<float*>(topk_weights_out),
      reinterpret_cast<int32_t*>(topk_ids_out), rows, H, topk);
  return 0;
}

// ---------------------------------------------------------------------------
// Native Wave64 576B INT8 KV Dequantize + Gather for DeepSeek-V4(.1) Prefill
// Block layout: [block_size * 512 int8 values] + [block_size * 16 fp32 scales]
// One Wave64 per token: 64 lanes x 8 int8 (uint2 load) -> 8 bf16 (uint4 store).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) c550_gather_int8_576_bf16_kernel(
    __maca_bfloat16* __restrict__ out, const int8_t* __restrict__ k_cache,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ gather_lens,
    const int32_t* __restrict__ block_table, int64_t out_stride0,
    int64_t out_stride1, int64_t block_stride_bytes, int64_t bt_stride0,
    int32_t bt_cols, int32_t cache_block_size, int32_t offset,
    int32_t num_reqs) {
  const int batch_idx = blockIdx.y;
  if (batch_idx >= num_reqs) return;

  const int wave_id = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;
  const int worker_id = blockIdx.x * 4 + wave_id;
  const int num_workers = gridDim.x * 4;

  const int seq_len = seq_lens[batch_idx];
  const int gather_len =
      (gather_lens != nullptr) ? gather_lens[batch_idx] : seq_len;
  if (gather_len <= 0) return;
  const int start_pos = seq_len - gather_len;

  const int32_t* bt_row = block_table + batch_idx * bt_stride0;
  __maca_bfloat16* out_batch = out + batch_idx * out_stride0;
  const int64_t scale_region_off = static_cast<int64_t>(cache_block_size) * 512;
  const int qblock_idx = lane >> 2;  // 0..15 (32 dims / group)

  for (int i = worker_id; i < gather_len; i += num_workers) {
    const int pos = start_pos + i;
    const int block_in_seq = pos / cache_block_size;
    const int pos_in_block = pos - block_in_seq * cache_block_size;
    if (block_in_seq < 0 || block_in_seq >= bt_cols) continue;

    const int64_t phys_blk = static_cast<int64_t>(bt_row[block_in_seq]);
    if (phys_blk < 0) continue;

    const int8_t* blk_ptr = k_cache + phys_blk * block_stride_bytes;
    const int8_t* tok_data = blk_ptr + static_cast<int64_t>(pos_in_block) * 512;
    const float* tok_scales = reinterpret_cast<const float*>(
        blk_ptr + scale_region_off + static_cast<int64_t>(pos_in_block) * 64);

    const float sc = tok_scales[qblock_idx];
    const uint2 raw = *reinterpret_cast<const uint2*>(
        tok_data + static_cast<int64_t>(lane) * 8);
    const int8_t* i8 = reinterpret_cast<const int8_t*>(&raw);

    uint4 out_u;
    __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&out_u);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ob[k] = __float2bfloat16(static_cast<float>(i8[k]) * sc);
    }

    __maca_bfloat16* dst =
        out_batch + static_cast<int64_t>(offset + i) * out_stride1 + lane * 8;
    *reinterpret_cast<uint4*>(dst) = out_u;
  }
}

extern "C" int launch_c550_gather_int8_576_bf16(
    void* out, const void* k_cache, const void* seq_lens,
    const void* gather_lens, const void* block_table, int64_t out_stride0,
    int64_t out_stride1, int64_t block_stride_bytes, int64_t bt_stride0,
    int32_t bt_cols, int32_t cache_block_size, int32_t offset, int32_t num_reqs,
    void* stream) {
  if (num_reqs <= 0 || cache_block_size <= 0 || bt_cols <= 0 ||
      (block_stride_bytes & 7) != 0 || (out_stride1 & 7) != 0) {
    return -1;
  }
  mcStream_t st = reinterpret_cast<mcStream_t>(stream);
  const int ctas_per_req = (num_reqs <= 2) ? 208 : ((num_reqs <= 4) ? 104 : 64);
  dim3 grid(ctas_per_req, num_reqs);
  c550_gather_int8_576_bf16_kernel<<<grid, 256, 0, st>>>(
      reinterpret_cast<__maca_bfloat16*>(out),
      reinterpret_cast<const int8_t*>(k_cache),
      reinterpret_cast<const int32_t*>(seq_lens),
      reinterpret_cast<const int32_t*>(gather_lens),
      reinterpret_cast<const int32_t*>(block_table), out_stride0, out_stride1,
      block_stride_bytes, bt_stride0, bt_cols, cache_block_size, offset,
      num_reqs);
  return (mcGetLastError() == mcSuccess) ? 0 : -2;
}

// ============================================================================
// Reusable Wave64 Composite Hadamard Transform: D * (H_K \otimes H_P) / sqrt(N)
// Register-only Wave64 FWHT for H_P (P in {64, 128, 256, 512}, 0 LDS/sync),
// followed by bank-conflict-free LDS H_K mix (1 <= K <= 64, broadcast s_hk).
// ============================================================================
namespace {

template <int ELEMS>
__device__ __forceinline__ void fwht_wave64_inplace(float v[ELEMS], int lane) {
  if constexpr (ELEMS >= 2) {
#pragma unroll
    for (int i = 0; i < ELEMS; i += 2) {
      float a = v[i] + v[i + 1];
      float b = v[i] - v[i + 1];
      v[i] = a;
      v[i + 1] = b;
    }
  }
  if constexpr (ELEMS >= 4) {
#pragma unroll
    for (int i = 0; i < ELEMS; i += 4) {
      float a0 = v[i + 0] + v[i + 2];
      float b0 = v[i + 0] - v[i + 2];
      float a1 = v[i + 1] + v[i + 3];
      float b1 = v[i + 1] - v[i + 3];
      v[i + 0] = a0;
      v[i + 1] = a1;
      v[i + 2] = b0;
      v[i + 3] = b1;
    }
  }
  if constexpr (ELEMS >= 8) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float a = v[i] + v[i + 4];
      float b = v[i] - v[i + 4];
      v[i] = a;
      v[i + 4] = b;
    }
  }
#pragma unroll
  for (int d = 1; d < 64; d <<= 1) {
    const bool hi = (lane & d) != 0;
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
      float o = __shfl_xor_sync(~0ULL, v[i], d);
      v[i] = hi ? (o - v[i]) : (v[i] + o);
    }
  }
}

template <int P, bool INVERSE>
__global__ void __launch_bounds__(64)
    c550_hadamard_k1_bf16_kernel(const __maca_bfloat16* __restrict__ x,
                                 const int8_t* __restrict__ sign,
                                 __maca_bfloat16* __restrict__ out,
                                 int64_t num_rows) {
  constexpr int ELEMS = P / 64;
  const int64_t row = blockIdx.x;
  if (row >= num_rows) return;
  const int lane = threadIdx.x;
  const float scale = rsqrtf(static_cast<float>(P));
  const __maca_bfloat16* x_row = x + row * P;
  __maca_bfloat16* out_row = out + row * P;

  float v[ELEMS];
  const int base = lane * ELEMS;
#pragma unroll
  for (int i = 0; i < ELEMS; ++i) {
    float val = __bfloat162float(x_row[base + i]);
    if constexpr (!INVERSE) {
      val *= static_cast<float>(sign[base + i]);
    }
    v[i] = val;
  }
  fwht_wave64_inplace<ELEMS>(v, lane);
#pragma unroll
  for (int i = 0; i < ELEMS; ++i) {
    float r = v[i] * scale;
    if constexpr (INVERSE) {
      r *= static_cast<float>(sign[base + i]);
    }
    out_row[base + i] = __float2bfloat16(r);
  }
}

template <int P, bool INVERSE>
__global__ void __launch_bounds__(256)
    c550_composite_hadamard_bf16_kernel(const __maca_bfloat16* __restrict__ x,
                                        const int8_t* __restrict__ sign,
                                        const float* __restrict__ hk,
                                        __maca_bfloat16* __restrict__ out,
                                        int64_t num_rows, int32_t K,
                                        int32_t rows_per_cta) {
  constexpr int ELEMS = P / 64;
  const int64_t row_start = static_cast<int64_t>(blockIdx.x) * rows_per_cta;
  if (row_start >= num_rows) return;
  const int64_t row_end = (row_start + rows_per_cta < num_rows)
                              ? (row_start + rows_per_cta)
                              : num_rows;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;
  const int H = K * P;
  const float scale = rsqrtf(static_cast<float>(H));
  const int k_pad = ((K + 15) / 16) * 16;
  const int k_stride = k_pad + 4;  // 8-byte aligned, odd uint2 stride

  extern __shared__ uint16_t smem_u16[];
  uint16_t* sX_t = smem_u16;
  uint16_t* sHK = smem_u16 + static_cast<size_t>(P) * k_stride;

  // Cooperatively stage H_K once per CTA (reused across rows_per_cta rows).
  const int hk_total = k_pad * k_stride;
  for (int i = tid; i < hk_total; i += 256) {
    int ob = i / k_stride;
    int ib = i - ob * k_stride;
    uint16_t v = 0u;
    if (ob < K && ib < K) {
      v = f32_to_bf16_rn(INVERSE ? hk[ob * K + ib] : hk[ib * K + ob]);
    }
    sHK[i] = v;
  }

  // Zero-pad trailing K..k_pad columns of sX_t once per CTA.
  const int pad_cols = k_pad - K;
  if (pad_cols > 0) {
    const int pad_total = P * pad_cols;
    for (int i = tid; i < pad_total; i += 256) {
      int pos = i / pad_cols;
      int ib = K + (i - pos * pad_cols);
      sX_t[pos * k_stride + ib] = 0u;
    }
  }

  const int grp = lane >> 4;
  const int m_row = lane & 15;
  const int n_ob_tiles = k_pad >> 4;
  constexpr int n_p_tiles = P >> 4;
  const int k_tiles = k_pad >> 4;
  const int total_tiles = n_ob_tiles * n_p_tiles;

  for (int64_t row = row_start; row < row_end; ++row) {
    if (row > row_start) {
      __syncthreads();
    }
    // Phase 1: Wave64 register-only H_P across all K blocks -> transpose BF16.
    const __maca_bfloat16* x_row = x + row * H;
    for (int b = wid; b < K; b += 4) {
      float v[ELEMS];
      const int block_base = b * P + lane * ELEMS;
      if constexpr (ELEMS == 2) {
        uint32_t raw = *reinterpret_cast<const uint32_t*>(x_row + block_base);
        const __maca_bfloat16* xb =
            reinterpret_cast<const __maca_bfloat16*>(&raw);
        v[0] = __bfloat162float(xb[0]);
        v[1] = __bfloat162float(xb[1]);
      } else if constexpr (ELEMS == 4) {
        uint2 raw = *reinterpret_cast<const uint2*>(x_row + block_base);
        const __maca_bfloat16* xb =
            reinterpret_cast<const __maca_bfloat16*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(xb[i]);
      } else if constexpr (ELEMS == 8) {
        uint4 raw = *reinterpret_cast<const uint4*>(x_row + block_base);
        const __maca_bfloat16* xb =
            reinterpret_cast<const __maca_bfloat16*>(&raw);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(xb[i]);
      } else {
        v[0] = __bfloat162float(x_row[block_base]);
      }
      if constexpr (!INVERSE) {
#pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
          v[i] *= static_cast<float>(sign[block_base + i]);
        }
      }
      fwht_wave64_inplace<ELEMS>(v, lane);
      const int pos0 = lane * ELEMS;
#pragma unroll
      for (int i = 0; i < ELEMS; ++i) {
        sX_t[(pos0 + i) * k_stride + b] = f32_to_bf16_rn(v[i]);
      }
    }
    __syncthreads();

    // Phase 2: Wave64 BF16 MMA C[ob, pos] = sum_ib sHK[ob, ib] * sX_t[pos, ib].
    uint16_t* out_row = reinterpret_cast<uint16_t*>(out + row * H);
    for (int t = wid; t < total_tiles; t += 4) {
      const int ob_tile = t / n_p_tiles;
      const int p_tile = t - ob_tile * n_p_tiles;
      const int ob_base = ob_tile * 16;
      const int p_base = p_tile * 16;

      float32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int kt = 0; kt < k_tiles; ++kt) {
        const int koff = kt * 16 + grp * 4;
        uint2 a_u = *reinterpret_cast<const uint2*>(
            &sX_t[(p_base + m_row) * k_stride + koff]);
        uint2 b_u = *reinterpret_cast<const uint2*>(
            &sHK[(ob_base + m_row) * k_stride + koff]);
        bfloat16x4_vec a_vec = *reinterpret_cast<bfloat16x4_vec*>(&a_u);
        bfloat16x4_vec b_vec = *reinterpret_cast<bfloat16x4_vec*>(&b_u);
        acc = __builtin_mxc_mma_16x16x16bf16(a_vec, b_vec, acc);
      }

      const int ob = ob_base + m_row;
      if (ob < K) {
        const int pos0 = p_base + grp * 4;
        uint2 out_u;
        uint16_t* op = reinterpret_cast<uint16_t*>(&out_u);
        if constexpr (INVERSE) {
          const uint32_t s_pack =
              *reinterpret_cast<const uint32_t*>(sign + ob * P + pos0);
          const int8_t* sp = reinterpret_cast<const int8_t*>(&s_pack);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            op[j] = f32_to_bf16_rn(acc[j] * scale * static_cast<float>(sp[j]));
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            op[j] = f32_to_bf16_rn(acc[j] * scale);
          }
        }
        *reinterpret_cast<uint2*>(out_row + ob * P + pos0) = out_u;
      }
    }
  }
}

// ============================================================================
// Reusable Wave64 GPT-J RoPE + Per-32-Dim Symmetric INT8 Quant + Paged Insert
// for 576B block-segregated int8_ds_mla caches (512 values + 16 fp32 scales).
// ============================================================================
template <bool CS_BF16, bool POS_I32, bool SLOT_I32>
__global__ void __launch_bounds__(64) c550_kv_rope_quant_insert_int8_kernel(
    const __maca_bfloat16* __restrict__ kv, int64_t kv_stride0,
    const void* __restrict__ positions, const void* __restrict__ cos_sin_cache,
    int64_t cs_stride0, int8_t* __restrict__ k_cache,
    const void* __restrict__ slot_mapping, int64_t kv_block_stride,
    int32_t block_size, int32_t compress_ratio, int32_t num_tokens) {
  const int token_idx = blockIdx.x;
  if (token_idx >= num_tokens) return;
  const int64_t slot_id =
      SLOT_I32 ? static_cast<int64_t>(
                     reinterpret_cast<const int32_t*>(slot_mapping)[token_idx])
               : reinterpret_cast<const int64_t*>(slot_mapping)[token_idx];
  if (slot_id < 0) return;

  const int lane = threadIdx.x;  // 0..63, 8 dims per lane -> 512 dims total
  const int64_t block_idx = slot_id / block_size;
  const int32_t pos_in_block =
      static_cast<int32_t>(slot_id - block_idx * block_size);

  const uint4 raw = *reinterpret_cast<const uint4*>(
      kv + static_cast<int64_t>(token_idx) * kv_stride0 + lane * 8);
  const __maca_bfloat16* kb = reinterpret_cast<const __maca_bfloat16*>(&raw);
  float x[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    x[i] = __bfloat162float(kb[i]);
  }

  // Last 64 dims (lanes 56..63, 4 GPT-J pairs per lane) receive RoPE.
  if (lane >= 56) {
    int64_t pos =
        POS_I32 ? static_cast<int64_t>(
                      reinterpret_cast<const int32_t*>(positions)[token_idx])
                : reinterpret_cast<const int64_t*>(positions)[token_idx];
    if (compress_ratio > 1) {
      pos = (pos / compress_ratio) * compress_ratio;
    }
    const int cs_pair_base = (lane - 56) * 4;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      float c, s;
      if constexpr (CS_BF16) {
        const __maca_bfloat16* cs_row =
            reinterpret_cast<const __maca_bfloat16*>(cos_sin_cache) +
            pos * cs_stride0;
        c = __bfloat162float(cs_row[cs_pair_base + p]);
        s = __bfloat162float(cs_row[32 + cs_pair_base + p]);
      } else {
        const float* cs_row =
            reinterpret_cast<const float*>(cos_sin_cache) + pos * cs_stride0;
        c = cs_row[cs_pair_base + p];
        s = cs_row[32 + cs_pair_base + p];
      }
      const float ev = x[2 * p];
      const float od = x[2 * p + 1];
      x[2 * p] = ev * c - od * s;
      x[2 * p + 1] = od * c + ev * s;
    }
  }

  // Symmetric per-32-dim INT8 quantization (4 consecutive lanes = 32 dims).
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    amax = fmaxf(amax, fabsf(x[i]));
  }
  amax = fmaxf(amax, __shfl_xor_sync(~0ULL, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(~0ULL, amax, 2));

  constexpr float MIN_SCALE = 1.0f / 1073741824.0f;  // 1 / 2^30
  const float scale = fmaxf(amax / 127.0f, MIN_SCALE);

  uint2 q_pack;
  int8_t* qb = reinterpret_cast<int8_t*>(&q_pack);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = x[i] / scale;
    const float r = v + ((v >= 0.0f) ? 0.5f : -0.5f);
    const float cl = fminf(fmaxf(r, -127.0f), 127.0f);
    qb[i] = static_cast<int8_t>(static_cast<int32_t>(cl));
  }

  int8_t* page_ptr = k_cache + block_idx * kv_block_stride;
  int8_t* val_ptr = page_ptr + static_cast<int64_t>(pos_in_block) * 512;
  *reinterpret_cast<uint2*>(val_ptr + lane * 8) = q_pack;
  if ((lane & 3) == 0) {
    float* scale_ptr = reinterpret_cast<float*>(
        page_ptr + static_cast<int64_t>(block_size) * 512 +
        static_cast<int64_t>(pos_in_block) * 64);
    scale_ptr[lane >> 2] = scale;
  }
}

}  // namespace

extern "C" int launch_c550_composite_hadamard_bf16(
    const void* x, const void* sign, const void* hk, void* out,
    int64_t num_rows, int32_t K, int32_t P, int32_t inverse, void* stream) {
  if (num_rows <= 0 || K <= 0 || K > 64) return -1;
  if (P != 64 && P != 128 && P != 256 && P != 512) return -1;
  mcStream_t st = reinterpret_cast<mcStream_t>(stream);
  const auto* xp = reinterpret_cast<const __maca_bfloat16*>(x);
  const auto* sp = reinterpret_cast<const int8_t*>(sign);
  const auto* hkp = reinterpret_cast<const float*>(hk);
  auto* op = reinterpret_cast<__maca_bfloat16*>(out);
  const uint32_t grid = static_cast<uint32_t>(num_rows);

  if (K == 1) {
    if (inverse) {
      if (P == 64)
        c550_hadamard_k1_bf16_kernel<64, true>
            <<<grid, 64, 0, st>>>(xp, sp, op, num_rows);
      else if (P == 128)
        c550_hadamard_k1_bf16_kernel<128, true>
            <<<grid, 64, 0, st>>>(xp, sp, op, num_rows);
      else if (P == 256)
        c550_hadamard_k1_bf16_kernel<256, true>
            <<<grid, 64, 0, st>>>(xp, sp, op, num_rows);
      else
        c550_hadamard_k1_bf16_kernel<512, true>
            <<<grid, 64, 0, st>>>(xp, sp, op, num_rows);
    } else {
      if (P == 64)
        c550_hadamard_k1_bf16_kernel<64, false>
            <<<grid, 64, 0, st>>>(xp, sp, op, num_rows);
      else if (P == 128)
        c550_hadamard_k1_bf16_kernel<128, false>
            <<<grid, 64, 0, st>>>(xp, sp, op, num_rows);
      else if (P == 256)
        c550_hadamard_k1_bf16_kernel<256, false>
            <<<grid, 64, 0, st>>>(xp, sp, op, num_rows);
      else
        c550_hadamard_k1_bf16_kernel<512, false>
            <<<grid, 64, 0, st>>>(xp, sp, op, num_rows);
    }
    return (mcGetLastError() == mcSuccess) ? 0 : -2;
  }

  const int k_pad = ((K + 15) / 16) * 16;
  const int k_stride = k_pad + 4;
  const size_t smem_bytes =
      static_cast<size_t>(P + k_pad) * k_stride * sizeof(uint16_t);
  if (smem_bytes > 48 * 1024) return -1;

  const int32_t rows_per_cta =
      (num_rows >= 2048) ? 8 : ((num_rows >= 512) ? 4 : 1);
  const uint32_t grid_k =
      static_cast<uint32_t>((num_rows + rows_per_cta - 1) / rows_per_cta);
  if (inverse) {
    if (P == 64)
      c550_composite_hadamard_bf16_kernel<64, true>
          <<<grid_k, 256, smem_bytes, st>>>(xp, sp, hkp, op, num_rows, K,
                                            rows_per_cta);
    else if (P == 128)
      c550_composite_hadamard_bf16_kernel<128, true>
          <<<grid_k, 256, smem_bytes, st>>>(xp, sp, hkp, op, num_rows, K,
                                            rows_per_cta);
    else if (P == 256)
      c550_composite_hadamard_bf16_kernel<256, true>
          <<<grid_k, 256, smem_bytes, st>>>(xp, sp, hkp, op, num_rows, K,
                                            rows_per_cta);
    else
      c550_composite_hadamard_bf16_kernel<512, true>
          <<<grid_k, 256, smem_bytes, st>>>(xp, sp, hkp, op, num_rows, K,
                                            rows_per_cta);
  } else {
    if (P == 64)
      c550_composite_hadamard_bf16_kernel<64, false>
          <<<grid_k, 256, smem_bytes, st>>>(xp, sp, hkp, op, num_rows, K,
                                            rows_per_cta);
    else if (P == 128)
      c550_composite_hadamard_bf16_kernel<128, false>
          <<<grid_k, 256, smem_bytes, st>>>(xp, sp, hkp, op, num_rows, K,
                                            rows_per_cta);
    else if (P == 256)
      c550_composite_hadamard_bf16_kernel<256, false>
          <<<grid_k, 256, smem_bytes, st>>>(xp, sp, hkp, op, num_rows, K,
                                            rows_per_cta);
    else
      c550_composite_hadamard_bf16_kernel<512, false>
          <<<grid_k, 256, smem_bytes, st>>>(xp, sp, hkp, op, num_rows, K,
                                            rows_per_cta);
  }
  return (mcGetLastError() == mcSuccess) ? 0 : -2;
}

extern "C" int launch_c550_kv_rope_quant_insert_int8(
    const void* kv, int64_t kv_stride0, const void* positions,
    const void* cos_sin_cache, int64_t cs_stride0, void* k_cache,
    const void* slot_mapping, int64_t kv_block_stride, int32_t block_size,
    int32_t compress_ratio, int32_t num_tokens, int32_t cs_is_bf16,
    int32_t pos_is_i32, int32_t slot_is_i32, void* stream) {
  if (num_tokens <= 0 || block_size <= 0 || compress_ratio <= 0 ||
      (kv_stride0 & 7) != 0 || (kv_block_stride & 7) != 0) {
    return -1;
  }
  mcStream_t st = reinterpret_cast<mcStream_t>(stream);
  const auto* kvp = reinterpret_cast<const __maca_bfloat16*>(kv);
  auto* kcp = reinterpret_cast<int8_t*>(k_cache);
  const int mode =
      (cs_is_bf16 ? 4 : 0) | (pos_is_i32 ? 2 : 0) | (slot_is_i32 ? 1 : 0);
  switch (mode) {
    case 0:
      c550_kv_rope_quant_insert_int8_kernel<false, false, false>
          <<<num_tokens, 64, 0, st>>>(kvp, kv_stride0, positions, cos_sin_cache,
                                      cs_stride0, kcp, slot_mapping,
                                      kv_block_stride, block_size,
                                      compress_ratio, num_tokens);
      break;
    case 1:
      c550_kv_rope_quant_insert_int8_kernel<false, false, true>
          <<<num_tokens, 64, 0, st>>>(kvp, kv_stride0, positions, cos_sin_cache,
                                      cs_stride0, kcp, slot_mapping,
                                      kv_block_stride, block_size,
                                      compress_ratio, num_tokens);
      break;
    case 2:
      c550_kv_rope_quant_insert_int8_kernel<false, true, false>
          <<<num_tokens, 64, 0, st>>>(kvp, kv_stride0, positions, cos_sin_cache,
                                      cs_stride0, kcp, slot_mapping,
                                      kv_block_stride, block_size,
                                      compress_ratio, num_tokens);
      break;
    case 3:
      c550_kv_rope_quant_insert_int8_kernel<false, true, true>
          <<<num_tokens, 64, 0, st>>>(kvp, kv_stride0, positions, cos_sin_cache,
                                      cs_stride0, kcp, slot_mapping,
                                      kv_block_stride, block_size,
                                      compress_ratio, num_tokens);
      break;
    case 4:
      c550_kv_rope_quant_insert_int8_kernel<true, false, false>
          <<<num_tokens, 64, 0, st>>>(kvp, kv_stride0, positions, cos_sin_cache,
                                      cs_stride0, kcp, slot_mapping,
                                      kv_block_stride, block_size,
                                      compress_ratio, num_tokens);
      break;
    case 5:
      c550_kv_rope_quant_insert_int8_kernel<true, false, true>
          <<<num_tokens, 64, 0, st>>>(kvp, kv_stride0, positions, cos_sin_cache,
                                      cs_stride0, kcp, slot_mapping,
                                      kv_block_stride, block_size,
                                      compress_ratio, num_tokens);
      break;
    case 6:
      c550_kv_rope_quant_insert_int8_kernel<true, true, false>
          <<<num_tokens, 64, 0, st>>>(kvp, kv_stride0, positions, cos_sin_cache,
                                      cs_stride0, kcp, slot_mapping,
                                      kv_block_stride, block_size,
                                      compress_ratio, num_tokens);
      break;
    case 7:
      c550_kv_rope_quant_insert_int8_kernel<true, true, true>
          <<<num_tokens, 64, 0, st>>>(kvp, kv_stride0, positions, cos_sin_cache,
                                      cs_stride0, kcp, slot_mapping,
                                      kv_block_stride, block_size,
                                      compress_ratio, num_tokens);
      break;
    default:
      return -1;
  }
  return (mcGetLastError() == mcSuccess) ? 0 : -2;
}

extern "C" int launch_c550_hc_prenorm_gemm_bf16(
    const void* x_in, const void* fn_packed, void* mixes_out, void* sqrsum_out,
    int32_t M, int32_t N, int32_t K, int32_t n_splits, void* stream) {
  if (M <= 0 || N <= 0 || N > 32 || K <= 0 || (K & 127) != 0 || n_splits <= 0) {
    return -1;
  }
  mcStream_t st = reinterpret_cast<mcStream_t>(stream);
  const auto* xp = reinterpret_cast<const __maca_bfloat16*>(x_in);
  const auto* fp = reinterpret_cast<const uint2*>(fn_packed);
  auto* mp = reinterpret_cast<float*>(mixes_out);
  auto* sp = reinterpret_cast<float*>(sqrsum_out);
  if (M <= 32) {
    dim3 grid((M + 15) / 16, n_splits);
    c550_hc_prenorm_gemm_bf16_kernel<1>
        <<<grid, 256, 0, st>>>(xp, fp, mp, sp, M, N, K, n_splits);
  } else {
    dim3 grid((M + 31) / 32, n_splits);
    c550_hc_prenorm_gemm_bf16_kernel<2>
        <<<grid, 256, 0, st>>>(xp, fp, mp, sp, M, N, K, n_splits);
  }
  return (mcGetLastError() == mcSuccess) ? 0 : -2;
}
