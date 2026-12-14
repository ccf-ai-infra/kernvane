// SPDX-License-Identifier: Apache-2.0
// Reusable wave64 / 128-bit vectorized primitives for MetaX xcore1000 (C550)
// small-batch Decode fusion kernels.
#pragma once

#include <maca_bfloat16.h>
#include <math.h>
#include <stdint.h>

namespace kernvane {
namespace c550 {

constexpr int WARP_SIZE = 64;

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 32; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(~0ULL, val, offset);
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
  for (int offset = 32; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(~0ULL, val, offset));
  }
  return val;
}

template <int N_WARPS>
__device__ __forceinline__ float block_reduce_sum(float val,
                                                  float* __restrict__ smem,
                                                  int warp_id, int lane_id) {
  float ws = warp_reduce_sum(val);
  if (lane_id == 0) {
    smem[warp_id] = ws;
  }
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < N_WARPS; ++w) {
    total += smem[w];
  }
  return total;
}

template <int N_WARPS>
__device__ __forceinline__ float block_reduce_max(float val,
                                                  float* __restrict__ smem,
                                                  int warp_id, int lane_id) {
  float wm = warp_reduce_max(val);
  if (lane_id == 0) {
    smem[warp_id] = wm;
  }
  __syncthreads();
  float m = smem[0];
#pragma unroll
  for (int w = 1; w < N_WARPS; ++w) {
    m = fmaxf(m, smem[w]);
  }
  return m;
}

__device__ __forceinline__ void load_bf16x8(const uint4* ptr, float out[8]) {
  uint4 v = *ptr;
  const __maca_bfloat16* b = reinterpret_cast<const __maca_bfloat16*>(&v);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    out[j] = __bfloat162float(b[j]);
  }
}

__device__ __forceinline__ void store_bf16x8(uint4* dst, const float vals[8]) {
  uint4 v;
  __maca_bfloat16* b = reinterpret_cast<__maca_bfloat16*>(&v);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    b[j] = __float2bfloat16(vals[j]);
  }
  *dst = v;
}

__device__ __forceinline__ void store_int8x8(int8_t* dst, const float vals[8],
                                             float inv_scale) {
  int8_t tmp[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float qf = fmaxf(-127.0f, fminf(127.0f, vals[j] * inv_scale));
    tmp[j] = static_cast<int8_t>(__float2int_rn(qf));
  }
  *reinterpret_cast<uint64_t*>(dst) = *reinterpret_cast<uint64_t*>(tmp);
}

// ---------------------------------------------------------------------------
// Generic Small-M BF16 x BF16 -> FP32 GEMV Skeleton
// Reads each weight row ONCE across M_TILE tokens via 128-bit uint4 loads.
// Grid: (N, cdiv(M, M_TILE)), Block: (BLOCK_THREADS,)
// ---------------------------------------------------------------------------
template <int M_TILE, int BLOCK_THREADS>
__global__ void small_m_bf16_gemv_fp32_kernel(
    const __maca_bfloat16* __restrict__ x,       // [M, K]
    const __maca_bfloat16* __restrict__ weight,  // [N, K]
    float* __restrict__ out,                     // [M, N]
    int M, int N, int K) {
  constexpr int N_WARPS = BLOCK_THREADS / WARP_SIZE;
  const int n = blockIdx.x;
  const int m_base = blockIdx.y * M_TILE;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 6;
  const int lane_id = tid & 63;

  const int K8 = K >> 3;
  const uint4* w_row = reinterpret_cast<const uint4*>(weight + (size_t)n * K);

  float acc[M_TILE];
#pragma unroll
  for (int i = 0; i < M_TILE; ++i) {
    acc[i] = 0.0f;
  }

  const int m_rem = M - m_base;
  const int m_cnt = m_rem < M_TILE ? m_rem : M_TILE;

  for (int k8 = tid; k8 < K8; k8 += BLOCK_THREADS) {
    float wf[8];
    load_bf16x8(w_row + k8, wf);

#pragma unroll
    for (int i = 0; i < M_TILE; ++i) {
      if (i < m_cnt) {
        const uint4* x_row =
            reinterpret_cast<const uint4*>(x + (size_t)(m_base + i) * K);
        float xf[8];
        load_bf16x8(x_row + k8, xf);
        float s = acc[i];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          s = fmaf(xf[j], wf[j], s);
        }
        acc[i] = s;
      }
    }
  }

  __shared__ float smem[N_WARPS][M_TILE];
#pragma unroll
  for (int i = 0; i < M_TILE; ++i) {
    if (i < m_cnt) {
      float ws = warp_reduce_sum(acc[i]);
      if (lane_id == 0) {
        smem[warp_id][i] = ws;
      }
    }
  }
  __syncthreads();

  if (warp_id == 0 && lane_id < m_cnt) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < N_WARPS; ++w) {
      total += smem[w][lane_id];
    }
    out[(size_t)(m_base + lane_id) * N + n] = total;
  }
}

}  // namespace c550
}  // namespace kernvane
