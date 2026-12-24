// SPDX-License-Identifier: Apache-2.0
// Native MetaX (mxcc/cu-bridge) fused Decode kernels for GLM-5 Next.
// Built on top of reusable c550_primitives.cuh with tunable BLOCK_THREADS.

#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__

#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "common/c550_primitives.cuh"

using namespace kernvane::c550;

namespace {

__device__ __forceinline__ float warp_allreduce_max_u(float val) {
#pragma unroll
  for (int offset = 32; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(~0ULL, val, offset));
  }
  return val;
}

__device__ __forceinline__ float warp_allreduce_sum_u(float val) {
#pragma unroll
  for (int offset = 32; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(~0ULL, val, offset);
  }
  return val;
}

__device__ __forceinline__ float halfwarp_allreduce_max_u(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(~0ULL, val, offset));
  }
  return val;
}

__device__ __forceinline__ int32_t warp_reduce_sum_i32(int32_t val) {
#pragma unroll
  for (int offset = 32; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(~0ULL, val, offset);
  }
  return val;
}

__device__ __forceinline__ int8_t quant_i8_rne(float v, float inv_scale) {
  float q = rintf(v * inv_scale);
  q = fminf(fmaxf(q, -127.0f), 127.0f);
  return static_cast<int8_t>(static_cast<int>(q));
}

__device__ __forceinline__ uint32_t pack4_i8(int8_t a, int8_t b, int8_t c,
                                             int8_t d) {
  return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ int32_t dp4a_i8(int32_t a, int32_t b, int32_t c) {
  char4 ca = *reinterpret_cast<const char4*>(&a);
  char4 cb = *reinterpret_cast<const char4*>(&b);
  return ::__mckl_sdot4(ca, cb, c, false);
}

// ---------------------------------------------------------------------------
// Fused SiluAndMul (+ optional Clamp) + Dynamic Symmetric INT8 Quant
// Input:  gate_up [M, 2*D] bf16 (contiguous)
// Output: q_out [M, D] int8, scale_out [M, 1] fp32
// Multi-row vectorized fast paths (zero LDS, zero __syncthreads()) for D % 8 ==
// 0 plus general fallback for non-multiple-of-8 D <= 4096.
// ---------------------------------------------------------------------------
template <bool HAS_CLAMP>
__global__ void silu_mul_int8_quant_d256_kernel(
    const __maca_bfloat16* __restrict__ gate_up, int8_t* __restrict__ q_out,
    float* __restrict__ scale_out, int M, float limit) {
  const int sub_id = threadIdx.x >> 5;  // 0..7 (8 rows per 256-thread CTA)
  const int slane = threadIdx.x & 31;   // 0..31 (32 lanes = half Wave64)
  const int m = blockIdx.x * 8 + sub_id;
  if (m >= M) return;

  const uint4* gate_ptr =
      reinterpret_cast<const uint4*>(gate_up + (size_t)m * 512);
  const uint4* up_ptr = gate_ptr + 32;

  uint4 gv = gate_ptr[slane];
  uint4 uv = up_ptr[slane];
  const __maca_bfloat16* gb = reinterpret_cast<const __maca_bfloat16*>(&gv);
  const __maca_bfloat16* ub = reinterpret_cast<const __maca_bfloat16*>(&uv);

  float y[8];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float g = __bfloat162float(gb[j]);
    float u = __bfloat162float(ub[j]);
    if constexpr (HAS_CLAMP) {
      g = fminf(g, limit);
      u = fmaxf(fminf(u, limit), -limit);
    }
    float val = (g / (1.0f + __expf(-g))) * u;
    y[j] = val;
    amax = fmaxf(amax, fabsf(val));
  }

  float row_max = halfwarp_allreduce_max_u(amax);
  float scale = fmaxf(row_max / 127.0f, 1e-12f);
  float inv_scale = 1.0f / scale;

  uint2 packed;
  packed.x =
      pack4_i8(quant_i8_rne(y[0], inv_scale), quant_i8_rne(y[1], inv_scale),
               quant_i8_rne(y[2], inv_scale), quant_i8_rne(y[3], inv_scale));
  packed.y =
      pack4_i8(quant_i8_rne(y[4], inv_scale), quant_i8_rne(y[5], inv_scale),
               quant_i8_rne(y[6], inv_scale), quant_i8_rne(y[7], inv_scale));
  reinterpret_cast<uint2*>(q_out + (size_t)m * 256)[slane] = packed;
  if (slane == 0) {
    scale_out[m] = scale;
  }
}

template <bool HAS_CLAMP, int VEC_ITERS, bool HAS_TAIL = false>
__global__ void silu_mul_int8_quant_w64_vec8_kernel(
    const __maca_bfloat16* __restrict__ gate_up, int8_t* __restrict__ q_out,
    float* __restrict__ scale_out, int M, int D, float limit) {
  const int warp_id = threadIdx.x >> 6;  // 0..3 (4 rows per 256-thread CTA)
  const int lane = threadIdx.x & 63;
  const int m = blockIdx.x * 4 + warp_id;
  if (m >= M) return;

  const int D8 = D >> 3;
  const uint4* gate_ptr =
      reinterpret_cast<const uint4*>(gate_up + (size_t)m * (2 * D));
  const uint4* up_ptr = gate_ptr + D8;
  uint2* q_ptr = reinterpret_cast<uint2*>(q_out + (size_t)m * D);

  float y[VEC_ITERS][8];
  float amax = 0.0f;

#pragma unroll
  for (int it = 0; it < VEC_ITERS; ++it) {
    int idx = it * 64 + lane;
    if (!HAS_TAIL || it < VEC_ITERS - 1 || idx < D8) {
      uint4 gv = gate_ptr[idx];
      uint4 uv = up_ptr[idx];
      const __maca_bfloat16* gb = reinterpret_cast<const __maca_bfloat16*>(&gv);
      const __maca_bfloat16* ub = reinterpret_cast<const __maca_bfloat16*>(&uv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float g = __bfloat162float(gb[j]);
        float u = __bfloat162float(ub[j]);
        if constexpr (HAS_CLAMP) {
          g = fminf(g, limit);
          u = fmaxf(fminf(u, limit), -limit);
        }
        float val = (g / (1.0f + __expf(-g))) * u;
        y[it][j] = val;
        amax = fmaxf(amax, fabsf(val));
      }
    }
  }

  float row_max = warp_allreduce_max_u(amax);
  float scale = fmaxf(row_max / 127.0f, 1e-12f);
  float inv_scale = 1.0f / scale;

#pragma unroll
  for (int it = 0; it < VEC_ITERS; ++it) {
    int idx = it * 64 + lane;
    if (!HAS_TAIL || it < VEC_ITERS - 1 || idx < D8) {
      uint2 packed;
      packed.x = pack4_i8(
          quant_i8_rne(y[it][0], inv_scale), quant_i8_rne(y[it][1], inv_scale),
          quant_i8_rne(y[it][2], inv_scale), quant_i8_rne(y[it][3], inv_scale));
      packed.y = pack4_i8(
          quant_i8_rne(y[it][4], inv_scale), quant_i8_rne(y[it][5], inv_scale),
          quant_i8_rne(y[it][6], inv_scale), quant_i8_rne(y[it][7], inv_scale));
      q_ptr[idx] = packed;
    }
  }
  if (lane == 0) {
    scale_out[m] = scale;
  }
}

template <bool HAS_CLAMP>
__global__ void silu_mul_int8_quant_general_vec8_kernel(
    const __maca_bfloat16* __restrict__ gate_up, int8_t* __restrict__ q_out,
    float* __restrict__ scale_out, int D, float limit) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;

  const int D8 = D >> 3;
  const uint4* gate_ptr =
      reinterpret_cast<const uint4*>(gate_up + (size_t)m * (2 * D));
  const uint4* up_ptr = gate_ptr + D8;
  uint2* q_ptr = reinterpret_cast<uint2*>(q_out + (size_t)m * D);

  __shared__ float s_max[4];

  if (D <= 8192) {
    float y[4][8];
    float amax = 0.0f;
    int it = 0;
    for (int idx = tid; idx < D8; idx += 256, ++it) {
      uint4 gv = gate_ptr[idx];
      uint4 uv = up_ptr[idx];
      const __maca_bfloat16* gb = reinterpret_cast<const __maca_bfloat16*>(&gv);
      const __maca_bfloat16* ub = reinterpret_cast<const __maca_bfloat16*>(&uv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float g = __bfloat162float(gb[j]);
        float u = __bfloat162float(ub[j]);
        if constexpr (HAS_CLAMP) {
          g = fminf(g, limit);
          u = fmaxf(fminf(u, limit), -limit);
        }
        float val = (g / (1.0f + __expf(-g))) * u;
        y[it][j] = val;
        amax = fmaxf(amax, fabsf(val));
      }
    }
    float wmax = warp_allreduce_max_u(amax);
    if (lane == 0) s_max[wid] = wmax;
    __syncthreads();
    float row_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float scale = fmaxf(row_max / 127.0f, 1e-12f);
    float inv_scale = 1.0f / scale;

    it = 0;
    for (int idx = tid; idx < D8; idx += 256, ++it) {
      uint2 packed;
      packed.x = pack4_i8(
          quant_i8_rne(y[it][0], inv_scale), quant_i8_rne(y[it][1], inv_scale),
          quant_i8_rne(y[it][2], inv_scale), quant_i8_rne(y[it][3], inv_scale));
      packed.y = pack4_i8(
          quant_i8_rne(y[it][4], inv_scale), quant_i8_rne(y[it][5], inv_scale),
          quant_i8_rne(y[it][6], inv_scale), quant_i8_rne(y[it][7], inv_scale));
      q_ptr[idx] = packed;
    }
    if (tid == 0) scale_out[m] = scale;
  } else {
    float amax = 0.0f;
    for (int idx = tid; idx < D8; idx += 256) {
      uint4 gv = gate_ptr[idx];
      uint4 uv = up_ptr[idx];
      const __maca_bfloat16* gb = reinterpret_cast<const __maca_bfloat16*>(&gv);
      const __maca_bfloat16* ub = reinterpret_cast<const __maca_bfloat16*>(&uv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float g = __bfloat162float(gb[j]);
        float u = __bfloat162float(ub[j]);
        if constexpr (HAS_CLAMP) {
          g = fminf(g, limit);
          u = fmaxf(fminf(u, limit), -limit);
        }
        amax = fmaxf(amax, fabsf((g / (1.0f + __expf(-g))) * u));
      }
    }
    float wmax = warp_allreduce_max_u(amax);
    if (lane == 0) s_max[wid] = wmax;
    __syncthreads();
    float row_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float scale = fmaxf(row_max / 127.0f, 1e-12f);
    float inv_scale = 1.0f / scale;

    for (int idx = tid; idx < D8; idx += 256) {
      uint4 gv = gate_ptr[idx];
      uint4 uv = up_ptr[idx];
      const __maca_bfloat16* gb = reinterpret_cast<const __maca_bfloat16*>(&gv);
      const __maca_bfloat16* ub = reinterpret_cast<const __maca_bfloat16*>(&uv);
      int8_t qs[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float g = __bfloat162float(gb[j]);
        float u = __bfloat162float(ub[j]);
        if constexpr (HAS_CLAMP) {
          g = fminf(g, limit);
          u = fmaxf(fminf(u, limit), -limit);
        }
        qs[j] = quant_i8_rne((g / (1.0f + __expf(-g))) * u, inv_scale);
      }
      uint2 packed;
      packed.x = pack4_i8(qs[0], qs[1], qs[2], qs[3]);
      packed.y = pack4_i8(qs[4], qs[5], qs[6], qs[7]);
      q_ptr[idx] = packed;
    }
    if (tid == 0) scale_out[m] = scale;
  }
}

template <int BLOCK_THREADS>
__global__ void fused_silu_mul_clamp_int8_quant_kernel(
    const __maca_bfloat16* __restrict__ gate_up, int8_t* __restrict__ q_out,
    float* __restrict__ scale_out, int D, float limit) {
  constexpr int N_WARPS = BLOCK_THREADS / WARP_SIZE;
  constexpr int MAX_REG = 4096 / BLOCK_THREADS;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 6;
  const int lane_id = tid & 63;

  const __maca_bfloat16* gate_row = gate_up + (size_t)m * (2 * D);
  const __maca_bfloat16* up_row = gate_row + D;
  int8_t* q_row = q_out + (size_t)m * D;

  float y_reg[MAX_REG];
  float local_max = 0.0f;
  int n_elem = 0;
  const bool has_clamp = (limit > 0.0f);

  for (int d = tid; d < D; d += BLOCK_THREADS) {
    float g = __bfloat162float(gate_row[d]);
    float u = __bfloat162float(up_row[d]);
    if (has_clamp) {
      g = fminf(g, limit);
      u = fmaxf(fminf(u, limit), -limit);
    }
    float y = (g / (1.0f + expf(-g))) * u;
    y_reg[n_elem++] = y;
    local_max = fmaxf(local_max, fabsf(y));
  }

  __shared__ float smem_max[N_WARPS];
  float row_max =
      block_reduce_max<N_WARPS>(local_max, smem_max, warp_id, lane_id);
  float scale = fmaxf(row_max / 127.0f, 1e-12f);
  float inv_scale = 1.0f / scale;
  if (tid == 0) {
    scale_out[m] = scale;
  }

  int idx = 0;
  for (int d = tid; d < D; d += BLOCK_THREADS) {
    float qf = fmaxf(-127.0f, fminf(127.0f, y_reg[idx++] * inv_scale));
    q_row[d] = static_cast<int8_t>(__float2int_rn(qf));
  }
}

// ---------------------------------------------------------------------------
// Universal Wave64 128-bit Fused [ResidualAdd +] RMSNorm + Dynamic INT8 Quant
// Supports H <= 8192 (H % 8 == 0) single-pass in registers without duplicating
// weight in VGPRs (reads weight from L2 cache on the second pass).
// ---------------------------------------------------------------------------
template <bool ADD_RES, int MAX_VEC_ITERS>
__global__ void wave64_rmsnorm_int8_mega_kernel(
    const __maca_bfloat16* __restrict__ x,
    __maca_bfloat16* __restrict__ residual,
    const __maca_bfloat16* __restrict__ weight, int8_t* __restrict__ q_out,
    float* __restrict__ scale_out, int H, float eps) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;
  const int H8 = H >> 3;

  const uint4* x_ptr = reinterpret_cast<const uint4*>(x + (size_t)m * H);
  uint4* r_ptr =
      ADD_RES ? reinterpret_cast<uint4*>(residual + (size_t)m * H) : nullptr;
  const uint4* w_ptr = reinterpret_cast<const uint4*>(weight);

  float h_reg[MAX_VEC_ITERS][8];
  float sum_sq = 0.0f;

  int it = 0;
  for (int idx = tid; idx < H8; idx += 256, ++it) {
    uint4 xv = x_ptr[idx];
    const __maca_bfloat16* xb = reinterpret_cast<const __maca_bfloat16*>(&xv);
    if constexpr (ADD_RES) {
      uint4 rv = r_ptr[idx];
      __maca_bfloat16* rb = reinterpret_cast<__maca_bfloat16*>(&rv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float hv = __bfloat162float(xb[j]) + __bfloat162float(rb[j]);
        h_reg[it][j] = hv;
        rb[j] = __float2bfloat16(hv);
        sum_sq = fmaf(hv, hv, sum_sq);
      }
      r_ptr[idx] = rv;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float hv = __bfloat162float(xb[j]);
        h_reg[it][j] = hv;
        sum_sq = fmaf(hv, hv, sum_sq);
      }
    }
  }

  __shared__ float s_sum[4];
  __shared__ float s_max[4];
  float wsum = warp_allreduce_sum_u(sum_sq);
  if (lane == 0) s_sum[wid] = wsum;
  __syncthreads();

  float total_sq = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
  float inv_rms = rsqrtf(total_sq / static_cast<float>(H) + eps);

  float amax = 0.0f;
  it = 0;
  for (int idx = tid; idx < H8; idx += 256, ++it) {
    uint4 wv = w_ptr[idx];
    const __maca_bfloat16* wb = reinterpret_cast<const __maca_bfloat16*>(&wv);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float yv = h_reg[it][j] * inv_rms * __bfloat162float(wb[j]);
      h_reg[it][j] = yv;
      amax = fmaxf(amax, fabsf(yv));
    }
  }
  float wmax = warp_allreduce_max_u(amax);
  if (lane == 0) s_max[wid] = wmax;
  __syncthreads();

  float row_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
  float scale = fmaxf(row_max / 127.0f, 1e-12f);
  float inv_scale = 1.0f / scale;

  uint2* q_ptr = reinterpret_cast<uint2*>(q_out + (size_t)m * H);
  it = 0;
  for (int idx = tid; idx < H8; idx += 256, ++it) {
    uint2 packed;
    packed.x = pack4_i8(quant_i8_rne(h_reg[it][0], inv_scale),
                        quant_i8_rne(h_reg[it][1], inv_scale),
                        quant_i8_rne(h_reg[it][2], inv_scale),
                        quant_i8_rne(h_reg[it][3], inv_scale));
    packed.y = pack4_i8(quant_i8_rne(h_reg[it][4], inv_scale),
                        quant_i8_rne(h_reg[it][5], inv_scale),
                        quant_i8_rne(h_reg[it][6], inv_scale),
                        quant_i8_rne(h_reg[it][7], inv_scale));
    q_ptr[idx] = packed;
  }
  if (tid == 0) scale_out[m] = scale;
}

// ---------------------------------------------------------------------------
// Skinny Wave64 K-Coalesced BF16 & W8A8 GEMV (M = 1..4) + Fused Bias + Residual
// Zero LDS, zero __syncthreads(), RN rows/warp to amortize X loads and maximize
// HBM memory-level parallelism on small-N projections.
// ---------------------------------------------------------------------------
template <int M_FIXED, int RN>
__global__ void skinny_bf16_gemv_w64_kernel(
    const __maca_bfloat16* __restrict__ X,
    const __maca_bfloat16* __restrict__ W,
    const __maca_bfloat16* __restrict__ bias,
    const __maca_bfloat16* __restrict__ res_in, __maca_bfloat16* __restrict__ Y,
    int N, int K) {
  const int wid = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;
  const int n0 = (blockIdx.x * 4 + wid) * RN;
  if (n0 >= N) return;

  const int K8 = K >> 3;
  float acc[RN][M_FIXED];
#pragma unroll
  for (int r = 0; r < RN; ++r)
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[r][m] = 0.0f;

  const uint4* w_ptrs[RN];
#pragma unroll
  for (int r = 0; r < RN; ++r) {
    int nr = (n0 + r < N) ? (n0 + r) : (N - 1);
    w_ptrs[r] = reinterpret_cast<const uint4*>(W + (size_t)nr * K);
  }
  const uint4* x_ptrs[M_FIXED];
#pragma unroll
  for (int m = 0; m < M_FIXED; ++m) {
    x_ptrs[m] = reinterpret_cast<const uint4*>(X + (size_t)m * K);
  }

  for (int k8 = lane; k8 < K8; k8 += 64) {
    uint4 xv_raw[M_FIXED];
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) xv_raw[m] = x_ptrs[m][k8];
    uint4 wv_raw[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) wv_raw[r] = w_ptrs[r][k8];
    float xf[M_FIXED][8];
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      const __maca_bfloat16* xb =
          reinterpret_cast<const __maca_bfloat16*>(&xv_raw[m]);
#pragma unroll
      for (int j = 0; j < 8; ++j) xf[m][j] = __bfloat162float(xb[j]);
    }
#pragma unroll
    for (int r = 0; r < RN; ++r) {
      const __maca_bfloat16* wb =
          reinterpret_cast<const __maca_bfloat16*>(&wv_raw[r]);
      float wf[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) wf[j] = __bfloat162float(wb[j]);
#pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        float s = acc[r][m];
#pragma unroll
        for (int j = 0; j < 8; ++j) s = fmaf(xf[m][j], wf[j], s);
        acc[r][m] = s;
      }
    }
  }

#pragma unroll
  for (int r = 0; r < RN; ++r) {
    int nr = n0 + r;
    if (nr < N) {
      float bv = bias ? __bfloat162float(bias[nr]) : 0.0f;
#pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        float s = warp_reduce_sum(acc[r][m]);
        if (lane == 0) {
          s += bv;
          if (res_in) s += __bfloat162float(res_in[(size_t)m * N + nr]);
          Y[(size_t)m * N + nr] = __float2bfloat16(s);
        }
      }
    }
  }
}

template <int M_FIXED, int RN>
__global__ void skinny_w8a8_gemv_w64_kernel(
    const int8_t* __restrict__ X, const int8_t* __restrict__ W,
    const float* __restrict__ x_scale, const float* __restrict__ w_scale,
    const __maca_bfloat16* __restrict__ bias,
    const __maca_bfloat16* __restrict__ res_in, __maca_bfloat16* __restrict__ Y,
    int N, int K) {
  const int wid = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;
  const int n0 = (blockIdx.x * 4 + wid) * RN;
  if (n0 >= N) return;

  const int K16 = K >> 4;
  int32_t acc[RN][M_FIXED];
#pragma unroll
  for (int r = 0; r < RN; ++r)
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[r][m] = 0;

  const int4* w_ptrs[RN];
#pragma unroll
  for (int r = 0; r < RN; ++r) {
    int nr = (n0 + r < N) ? (n0 + r) : (N - 1);
    w_ptrs[r] = reinterpret_cast<const int4*>(W + (size_t)nr * K);
  }
  const int4* x_ptrs[M_FIXED];
#pragma unroll
  for (int m = 0; m < M_FIXED; ++m) {
    x_ptrs[m] = reinterpret_cast<const int4*>(X + (size_t)m * K);
  }

  for (int k16 = lane; k16 < K16; k16 += 64) {
    int4 xv[M_FIXED];
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) xv[m] = x_ptrs[m][k16];
    int4 wv[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) wv[r] = w_ptrs[r][k16];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        int32_t s = acc[r][m];
        s = dp4a_i8(xv[m].x, wv[r].x, s);
        s = dp4a_i8(xv[m].y, wv[r].y, s);
        s = dp4a_i8(xv[m].z, wv[r].z, s);
        s = dp4a_i8(xv[m].w, wv[r].w, s);
        acc[r][m] = s;
      }
    }
  }

#pragma unroll
  for (int r = 0; r < RN; ++r) {
    int nr = n0 + r;
    if (nr < N) {
      float ws = w_scale[nr];
      float bv = bias ? __bfloat162float(bias[nr]) : 0.0f;
#pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        int32_t s = warp_reduce_sum_i32(acc[r][m]);
        if (lane == 0) {
          float yv = static_cast<float>(s) * (x_scale[m] * ws) + bv;
          if (res_in) yv += __bfloat162float(res_in[(size_t)m * N + nr]);
          Y[(size_t)m * N + nr] = __float2bfloat16(yv);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Generic C550 Wave64 RMSNorm (BF16 -> BF16) for all models (H <= 8192)
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void rmsnorm_bf16_kernel(const __maca_bfloat16* __restrict__ x,
                                    const __maca_bfloat16* __restrict__ weight,
                                    __maca_bfloat16* __restrict__ out, int H,
                                    float eps) {
  constexpr int N_WARPS = BLOCK_THREADS / WARP_SIZE;
  constexpr int MAX_VECS = (8192 / 8) / BLOCK_THREADS;
  constexpr int MAX_ELEMS = MAX_VECS * 8;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 6;
  const int lane_id = tid & 63;

  const int H8 = H >> 3;
  const uint4* x_row = reinterpret_cast<const uint4*>(x + (size_t)m * H);
  const uint4* w_ptr = reinterpret_cast<const uint4*>(weight);
  uint4* o_row = reinterpret_cast<uint4*>(out + (size_t)m * H);

  float x_reg[MAX_ELEMS];
  float w_reg[MAX_ELEMS];
  float sum_sq = 0.0f;
  int n_vec = 0;

  for (int h8 = tid; h8 < H8; h8 += BLOCK_THREADS) {
    float xf[8];
    float wf[8];
    load_bf16x8(x_row + h8, xf);
    load_bf16x8(w_ptr + h8, wf);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x_reg[n_vec * 8 + j] = xf[j];
      w_reg[n_vec * 8 + j] = wf[j];
      sum_sq = fmaf(xf[j], xf[j], sum_sq);
    }
    n_vec++;
  }

  __shared__ float smem[N_WARPS];
  float total_sq = block_reduce_sum<N_WARPS>(sum_sq, smem, warp_id, lane_id);
  float inv_rms = rsqrtf(total_sq / static_cast<float>(H) + eps);

  int v_idx = 0;
  for (int h8 = tid; h8 < H8; h8 += BLOCK_THREADS) {
    float y[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      y[j] = x_reg[v_idx * 8 + j] * inv_rms * w_reg[v_idx * 8 + j];
    }
    store_bf16x8(o_row + h8, y);
    v_idx++;
  }
}

// ---------------------------------------------------------------------------
// Generic C550 Wave64 Fused Add + RMSNorm (in-place residual & x, H <= 8192)
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void fused_add_rmsnorm_bf16_kernel(
    __maca_bfloat16* __restrict__ x, __maca_bfloat16* __restrict__ residual,
    const __maca_bfloat16* __restrict__ weight, int H, float eps) {
  constexpr int N_WARPS = BLOCK_THREADS / WARP_SIZE;
  constexpr int MAX_VECS = (8192 / 8) / BLOCK_THREADS;
  constexpr int MAX_ELEMS = MAX_VECS * 8;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 6;
  const int lane_id = tid & 63;

  const int H8 = H >> 3;
  uint4* x_row = reinterpret_cast<uint4*>(x + (size_t)m * H);
  uint4* r_row = reinterpret_cast<uint4*>(residual + (size_t)m * H);
  const uint4* w_ptr = reinterpret_cast<const uint4*>(weight);

  float h_reg[MAX_ELEMS];
  float w_reg[MAX_ELEMS];
  float sum_sq = 0.0f;
  int n_vec = 0;

  for (int h8 = tid; h8 < H8; h8 += BLOCK_THREADS) {
    float xf[8];
    float rf[8];
    float wf[8];
    load_bf16x8(x_row + h8, xf);
    load_bf16x8(r_row + h8, rf);
    load_bf16x8(w_ptr + h8, wf);
    float hf[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float h = xf[j] + rf[j];
      hf[j] = h;
      h_reg[n_vec * 8 + j] = h;
      w_reg[n_vec * 8 + j] = wf[j];
      sum_sq = fmaf(h, h, sum_sq);
    }
    store_bf16x8(r_row + h8, hf);
    n_vec++;
  }

  __shared__ float smem[N_WARPS];
  float total_sq = block_reduce_sum<N_WARPS>(sum_sq, smem, warp_id, lane_id);
  float inv_rms = rsqrtf(total_sq / static_cast<float>(H) + eps);

  int v_idx = 0;
  for (int h8 = tid; h8 < H8; h8 += BLOCK_THREADS) {
    float y[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      y[j] = h_reg[v_idx * 8 + j] * inv_rms * w_reg[v_idx * 8 + j];
    }
    store_bf16x8(x_row + h8, y);
    v_idx++;
  }
}

// ---------------------------------------------------------------------------
// Generic C550 Wave64 SiluAndMul (BF16 -> BF16) for all SwiGLU models
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void silu_and_mul_bf16_kernel(
    const __maca_bfloat16* __restrict__ gate_up,
    __maca_bfloat16* __restrict__ out, int D) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int D8 = D >> 3;

  const uint4* gate_row =
      reinterpret_cast<const uint4*>(gate_up + (size_t)m * (2 * D));
  const uint4* up_row = gate_row + D8;
  uint4* o_row = reinterpret_cast<uint4*>(out + (size_t)m * D);

  for (int d8 = tid; d8 < D8; d8 += BLOCK_THREADS) {
    float g[8];
    float u[8];
    float y[8];
    load_bf16x8(gate_row + d8, g);
    load_bf16x8(up_row + d8, u);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      y[j] = (g[j] / (1.0f + expf(-g[j]))) * u[j];
    }
    store_bf16x8(o_row + d8, y);
  }
}

template <int BLOCK_THREADS>
void launch_gate_linear(const __maca_bfloat16* xp, const __maca_bfloat16* wp,
                        float* op, int M, int N, int K, cudaStream_t stream) {
  if (M <= 1) {
    small_m_bf16_gemv_fp32_kernel<1, BLOCK_THREADS>
        <<<dim3(N, 1), BLOCK_THREADS, 0, stream>>>(xp, wp, op, M, N, K);
  } else if (M <= 3) {
    small_m_bf16_gemv_fp32_kernel<3, BLOCK_THREADS>
        <<<dim3(N, 1), BLOCK_THREADS, 0, stream>>>(xp, wp, op, M, N, K);
  } else if (M <= 4) {
    small_m_bf16_gemv_fp32_kernel<4, BLOCK_THREADS>
        <<<dim3(N, 1), BLOCK_THREADS, 0, stream>>>(xp, wp, op, M, N, K);
  } else {
    int m_blocks = (M + 7) / 8;
    small_m_bf16_gemv_fp32_kernel<8, BLOCK_THREADS>
        <<<dim3(N, m_blocks), BLOCK_THREADS, 0, stream>>>(xp, wp, op, M, N, K);
  }
}

typedef short bfloat16x4_vec __attribute__((ext_vector_type(4)));
typedef float float32x4 __attribute__((ext_vector_type(4)));

// Deterministic BF16xBF16 -> FP32 Tensor Core Router GEMM (BM in {16, 32},
// BK=256, SPLIT_K=8) for general MoE routers (M >= 8, K % 256 == 0, any N).
// Coalesced 128-bit LDS staging, zero mcMemset, zero atomicAdd, FP32 accum.
template <int BM, int SPLIT_K>
__global__ void fused_gate_linear_fp32_mma_v3_kernel(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
    float* __restrict__ Partial, int M, int N, int K) {
  constexpr int BK = 256;
  constexpr int LDS_STRIDE = BK + 8;
  constexpr int M_TILES = BM / 16;
  const int n_base = blockIdx.x * 16;
  const int m_base = blockIdx.y * BM;
  const int sk = blockIdx.z;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;
  const int grp = lane >> 4;
  const int row = lane & 15;

  const int ld_r = tid >> 4;
  const int ld_c = (tid & 15) << 3;

  const int total_kb = K / BK;
  const int kb_begin = (total_kb * sk) / SPLIT_K;
  const int kb_end = (total_kb * (sk + 1)) / SPLIT_K;

  __shared__ uint16_t sW[16][LDS_STRIDE];
  __shared__ uint16_t sX[BM][LDS_STRIDE];

  float32x4 acc[M_TILES];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
  }

  const bool w_row_valid = (n_base + ld_r < N);
  const uint16_t* w_base_ptr =
      W + (size_t)(w_row_valid ? (n_base + ld_r) : 0) * K + ld_c;
  const int k_warp_off = wid * 64 + grp * 4;

  for (int kb = kb_begin; kb < kb_end; ++kb) {
    const int k_g = kb * BK;
    if (w_row_valid) {
      *reinterpret_cast<uint4*>(&sW[ld_r][ld_c]) =
          *reinterpret_cast<const uint4*>(w_base_ptr + k_g);
      *reinterpret_cast<uint4*>(&sW[ld_r][ld_c + 128]) =
          *reinterpret_cast<const uint4*>(w_base_ptr + k_g + 128);
    } else {
      *reinterpret_cast<uint4*>(&sW[ld_r][ld_c]) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sW[ld_r][ld_c + 128]) = make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      int mr = m_base + mt * 16 + ld_r;
      if (mr < M) {
        const uint16_t* xp = X + (size_t)mr * K + k_g + ld_c;
        *reinterpret_cast<uint4*>(&sX[mt * 16 + ld_r][ld_c]) =
            *reinterpret_cast<const uint4*>(xp);
        *reinterpret_cast<uint4*>(&sX[mt * 16 + ld_r][ld_c + 128]) =
            *reinterpret_cast<const uint4*>(xp + 128);
      } else {
        *reinterpret_cast<uint4*>(&sX[mt * 16 + ld_r][ld_c]) =
            make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sX[mt * 16 + ld_r][ld_c + 128]) =
            make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int koff = k_warp_off + ks * 16;
      uint2 wa = *reinterpret_cast<const uint2*>(&sW[row][koff]);
      bfloat16x4_vec a_vec = *reinterpret_cast<bfloat16x4_vec*>(&wa);
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        uint2 xb = *reinterpret_cast<const uint2*>(&sX[mt * 16 + row][koff]);
        bfloat16x4_vec b_vec = *reinterpret_cast<bfloat16x4_vec*>(&xb);
        acc[mt] = __builtin_mxc_mma_16x16x16bf16(a_vec, b_vec, acc[mt]);
      }
    }
    __syncthreads();
  }

  float* sRed = reinterpret_cast<float*>(sX);
  const int col_off = grp * 4;
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    int r = mt * 16 + row;
    *reinterpret_cast<float4*>(sRed + (wid * BM + r) * 16 + col_off) =
        make_float4(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
  }
  __syncthreads();

  if (wid == 0) {
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      int r = mt * 16 + row;
      int m_idx = m_base + r;
      if (m_idx < M) {
        float4 v0 = *reinterpret_cast<const float4*>(sRed + (0 * BM + r) * 16 +
                                                     col_off);
        float4 v1 = *reinterpret_cast<const float4*>(sRed + (1 * BM + r) * 16 +
                                                     col_off);
        float4 v2 = *reinterpret_cast<const float4*>(sRed + (2 * BM + r) * 16 +
                                                     col_off);
        float4 v3 = *reinterpret_cast<const float4*>(sRed + (3 * BM + r) * 16 +
                                                     col_off);
        float4 res =
            make_float4(v0.x + v1.x + v2.x + v3.x, v0.y + v1.y + v2.y + v3.y,
                        v0.z + v1.z + v2.z + v3.z, v0.w + v1.w + v2.w + v3.w);
        float* out_ptr =
            Partial + (size_t)(sk * M + m_idx) * N + n_base + col_off;
        if (n_base + col_off + 3 < N) {
          *reinterpret_cast<float4*>(out_ptr) = res;
        } else {
          if (n_base + col_off + 0 < N) out_ptr[0] = res.x;
          if (n_base + col_off + 1 < N) out_ptr[1] = res.y;
          if (n_base + col_off + 2 < N) out_ptr[2] = res.z;
        }
      }
    }
  }
}

template <int SK>
__global__ void fused_gate_reduce_sk_kernel(const float* __restrict__ partial,
                                            float* __restrict__ out,
                                            int total) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i + 3 < total) {
    float4 s = *reinterpret_cast<const float4*>(partial + i);
#pragma unroll
    for (int k = 1; k < SK; ++k) {
      float4 v =
          *reinterpret_cast<const float4*>(partial + (size_t)k * total + i);
      s.x += v.x;
      s.y += v.y;
      s.z += v.z;
      s.w += v.w;
    }
    *reinterpret_cast<float4*>(out + i) = s;
  } else {
    for (int j = i; j < total && j < i + 4; ++j) {
      float s = partial[j];
      for (int k = 1; k < SK; ++k) {
        s += partial[(size_t)k * total + j];
      }
      out[j] = s;
    }
  }
}

}  // namespace

torch::Tensor fused_gate_linear_fp32(torch::Tensor x, torch::Tensor weight,
                                     int block_threads) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "inputs must be CUDA");
  TORCH_CHECK(
      x.dtype() == torch::kBFloat16 && weight.dtype() == torch::kBFloat16,
      "bf16 required");
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(),
              "contiguous required");
  int M = x.size(0);
  int K = x.size(1);
  int N = weight.size(0);
  TORCH_CHECK(weight.size(1) == K && (K % 8 == 0), "shape mismatch");

  auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* xp = reinterpret_cast<const __maca_bfloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const __maca_bfloat16*>(weight.data_ptr());
  auto* op = out.data_ptr<float>();

  if (M >= 4 && (K % 256 == 0) && (K >= 2048)) {
    constexpr int SK = 8;
    auto partial = torch::empty({SK, M, N}, x.options().dtype(torch::kFloat32));
    auto* pp = partial.data_ptr<float>();
    const auto* xu = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const auto* wu = reinterpret_cast<const uint16_t*>(weight.data_ptr());
    int n_tiles = (N + 15) / 16;
    if (M <= 16) {
      fused_gate_linear_fp32_mma_v3_kernel<16, SK>
          <<<dim3(n_tiles, 1, SK), 256, 0, stream>>>(xu, wu, pp, M, N, K);
    } else {
      int m_tiles = (M + 31) / 32;
      fused_gate_linear_fp32_mma_v3_kernel<32, SK>
          <<<dim3(n_tiles, m_tiles, SK), 256, 0, stream>>>(xu, wu, pp, M, N, K);
    }
    int tot = M * N;
    int rb = ((tot + 3) / 4 + 255) / 256;
    fused_gate_reduce_sk_kernel<SK><<<rb, 256, 0, stream>>>(pp, op, tot);
    return out;
  }

  if (block_threads == 128) {
    launch_gate_linear<128>(xp, wp, op, M, N, K, stream);
  } else if (block_threads == 512) {
    launch_gate_linear<512>(xp, wp, op, M, N, K, stream);
  } else {
    launch_gate_linear<256>(xp, wp, op, M, N, K, stream);
  }
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> fused_silu_mul_clamp_int8_quant(
    torch::Tensor gate_up, double limit, int block_threads) {
  TORCH_CHECK(gate_up.is_cuda() && gate_up.dtype() == torch::kBFloat16 &&
              gate_up.is_contiguous());
  int M = gate_up.size(0);
  int D = gate_up.size(1) / 2;

  auto q_out = torch::empty({M, D}, gate_up.options().dtype(torch::kInt8));
  auto scale_out =
      torch::empty({M, 1}, gate_up.options().dtype(torch::kFloat32));
  if (M == 0) return {q_out, scale_out};
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* gup =
      reinterpret_cast<const __maca_bfloat16*>(gate_up.data_ptr());
  auto* qp = q_out.data_ptr<int8_t>();
  auto* sp = scale_out.data_ptr<float>();
  float lim = static_cast<float>(limit);

  if ((D % 8) == 0) {
    auto launch_vec = [&](auto clamp_tag) {
      constexpr bool CL = decltype(clamp_tag)::value;
      if (D == 256) {
        silu_mul_int8_quant_d256_kernel<CL>
            <<<(M + 7) / 8, 256, 0, stream>>>(gup, qp, sp, M, lim);
      } else if (D > 0 && D <= 4096) {
        const int D8 = D >> 3;
        const int vec_iters = (D8 + 63) >> 6;
        const bool has_tail = (D8 & 63) != 0;
        const int grid = (M + 3) / 4;
        auto launch_w64 = [&](auto tail_tag) {
          constexpr bool TL = decltype(tail_tag)::value;
          switch (vec_iters) {
            case 1:
              silu_mul_int8_quant_w64_vec8_kernel<CL, 1, TL>
                  <<<grid, 256, 0, stream>>>(gup, qp, sp, M, D, lim);
              break;
            case 2:
              silu_mul_int8_quant_w64_vec8_kernel<CL, 2, TL>
                  <<<grid, 256, 0, stream>>>(gup, qp, sp, M, D, lim);
              break;
            case 3:
              silu_mul_int8_quant_w64_vec8_kernel<CL, 3, TL>
                  <<<grid, 256, 0, stream>>>(gup, qp, sp, M, D, lim);
              break;
            case 4:
              silu_mul_int8_quant_w64_vec8_kernel<CL, 4, TL>
                  <<<grid, 256, 0, stream>>>(gup, qp, sp, M, D, lim);
              break;
            case 5:
              silu_mul_int8_quant_w64_vec8_kernel<CL, 5, TL>
                  <<<grid, 256, 0, stream>>>(gup, qp, sp, M, D, lim);
              break;
            case 6:
              silu_mul_int8_quant_w64_vec8_kernel<CL, 6, TL>
                  <<<grid, 256, 0, stream>>>(gup, qp, sp, M, D, lim);
              break;
            case 7:
              silu_mul_int8_quant_w64_vec8_kernel<CL, 7, TL>
                  <<<grid, 256, 0, stream>>>(gup, qp, sp, M, D, lim);
              break;
            default:
              silu_mul_int8_quant_w64_vec8_kernel<CL, 8, TL>
                  <<<grid, 256, 0, stream>>>(gup, qp, sp, M, D, lim);
              break;
          }
        };
        if (has_tail) {
          launch_w64(std::true_type{});
        } else {
          launch_w64(std::false_type{});
        }
      } else {
        silu_mul_int8_quant_general_vec8_kernel<CL>
            <<<M, 256, 0, stream>>>(gup, qp, sp, D, lim);
      }
    };
    if (limit > 0.0) {
      launch_vec(std::true_type{});
    } else {
      launch_vec(std::false_type{});
    }
    return {q_out, scale_out};
  }

  TORCH_CHECK(D <= 4096, "D <= 4096 required for non-multiple-of-8 widths");
  if (block_threads == 128) {
    fused_silu_mul_clamp_int8_quant_kernel<128>
        <<<M, 128, 0, stream>>>(gup, qp, sp, D, lim);
  } else if (block_threads == 512) {
    fused_silu_mul_clamp_int8_quant_kernel<512>
        <<<M, 512, 0, stream>>>(gup, qp, sp, D, lim);
  } else {
    fused_silu_mul_clamp_int8_quant_kernel<256>
        <<<M, 256, 0, stream>>>(gup, qp, sp, D, lim);
  }
  return {q_out, scale_out};
}

std::tuple<torch::Tensor, torch::Tensor> fused_rmsnorm_int8_quant(
    torch::Tensor x, torch::Tensor weight, double eps, int block_threads) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() &&
              x.dtype() == torch::kBFloat16 &&
              weight.dtype() == torch::kBFloat16);
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous());
  int M = x.size(0);
  int H = x.size(1);
  TORCH_CHECK(H <= 8192 && (H % 8 == 0), "H <= 8192 and H % 8 == 0 required");

  auto q_out = torch::empty({M, H}, x.options().dtype(torch::kInt8));
  auto scale_out = torch::empty({M, 1}, x.options().dtype(torch::kFloat32));
  if (M == 0) return {q_out, scale_out};
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* xp = reinterpret_cast<const __maca_bfloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const __maca_bfloat16*>(weight.data_ptr());
  auto* qp = q_out.data_ptr<int8_t>();
  auto* sp = scale_out.data_ptr<float>();
  float eps_f = static_cast<float>(eps);
  (void)block_threads;

  if (H <= 2048) {
    wave64_rmsnorm_int8_mega_kernel<false, 1>
        <<<M, 256, 0, stream>>>(xp, nullptr, wp, qp, sp, H, eps_f);
  } else if (H <= 4096) {
    wave64_rmsnorm_int8_mega_kernel<false, 2>
        <<<M, 256, 0, stream>>>(xp, nullptr, wp, qp, sp, H, eps_f);
  } else {
    wave64_rmsnorm_int8_mega_kernel<false, 4>
        <<<M, 256, 0, stream>>>(xp, nullptr, wp, qp, sp, H, eps_f);
  }
  return {q_out, scale_out};
}

std::tuple<torch::Tensor, torch::Tensor> fused_add_rmsnorm_int8_quant(
    torch::Tensor x, torch::Tensor residual, torch::Tensor weight, double eps) {
  TORCH_CHECK(x.is_cuda() && residual.is_cuda() && weight.is_cuda() &&
              x.dtype() == torch::kBFloat16 &&
              residual.dtype() == torch::kBFloat16 &&
              weight.dtype() == torch::kBFloat16);
  TORCH_CHECK(x.is_contiguous() && residual.is_contiguous() &&
              weight.is_contiguous());
  int M = x.size(0);
  int H = x.size(1);
  TORCH_CHECK(H <= 8192 && (H % 8 == 0), "H <= 8192 and H % 8 == 0 required");

  auto q_out = torch::empty({M, H}, x.options().dtype(torch::kInt8));
  auto scale_out = torch::empty({M, 1}, x.options().dtype(torch::kFloat32));
  if (M == 0) return {q_out, scale_out};
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* xp = reinterpret_cast<const __maca_bfloat16*>(x.data_ptr());
  auto* rp = reinterpret_cast<__maca_bfloat16*>(residual.data_ptr());
  const auto* wp = reinterpret_cast<const __maca_bfloat16*>(weight.data_ptr());
  auto* qp = q_out.data_ptr<int8_t>();
  auto* sp = scale_out.data_ptr<float>();
  float eps_f = static_cast<float>(eps);

  if (H <= 2048) {
    wave64_rmsnorm_int8_mega_kernel<true, 1>
        <<<M, 256, 0, stream>>>(xp, rp, wp, qp, sp, H, eps_f);
  } else if (H <= 4096) {
    wave64_rmsnorm_int8_mega_kernel<true, 2>
        <<<M, 256, 0, stream>>>(xp, rp, wp, qp, sp, H, eps_f);
  } else {
    wave64_rmsnorm_int8_mega_kernel<true, 4>
        <<<M, 256, 0, stream>>>(xp, rp, wp, qp, sp, H, eps_f);
  }
  return {q_out, scale_out};
}

torch::Tensor skinny_bf16_gemm(torch::Tensor x, torch::Tensor weight,
                               c10::optional<torch::Tensor> bias_opt,
                               c10::optional<torch::Tensor> residual_opt) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() &&
              x.dtype() == torch::kBFloat16 &&
              weight.dtype() == torch::kBFloat16);
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous());
  int M = x.size(0);
  int K = x.size(1);
  int N = weight.size(0);
  TORCH_CHECK(M >= 1 && M <= 4 && (K % 8) == 0);

  auto y = torch::empty({M, N}, x.options().dtype(torch::kBFloat16));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* xp = reinterpret_cast<const __maca_bfloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const __maca_bfloat16*>(weight.data_ptr());
  const auto* bp =
      (bias_opt.has_value() && bias_opt->defined())
          ? reinterpret_cast<const __maca_bfloat16*>(bias_opt->data_ptr())
          : nullptr;
  const auto* rp =
      (residual_opt.has_value() && residual_opt->defined())
          ? reinterpret_cast<const __maca_bfloat16*>(residual_opt->data_ptr())
          : nullptr;
  auto* yp = reinterpret_cast<__maca_bfloat16*>(y.data_ptr());

  int rn = (N <= 1024) ? 2 : 4;
  int grid = (N + 4 * rn - 1) / (4 * rn);
  if (rn == 2) {
    if (M == 1)
      skinny_bf16_gemv_w64_kernel<1, 2>
          <<<grid, 256, 0, stream>>>(xp, wp, bp, rp, yp, N, K);
    else if (M == 2)
      skinny_bf16_gemv_w64_kernel<2, 2>
          <<<grid, 256, 0, stream>>>(xp, wp, bp, rp, yp, N, K);
    else if (M == 3)
      skinny_bf16_gemv_w64_kernel<3, 2>
          <<<grid, 256, 0, stream>>>(xp, wp, bp, rp, yp, N, K);
    else
      skinny_bf16_gemv_w64_kernel<4, 2>
          <<<grid, 256, 0, stream>>>(xp, wp, bp, rp, yp, N, K);
  } else {
    if (M == 1)
      skinny_bf16_gemv_w64_kernel<1, 4>
          <<<grid, 256, 0, stream>>>(xp, wp, bp, rp, yp, N, K);
    else if (M == 2)
      skinny_bf16_gemv_w64_kernel<2, 4>
          <<<grid, 256, 0, stream>>>(xp, wp, bp, rp, yp, N, K);
    else if (M == 3)
      skinny_bf16_gemv_w64_kernel<3, 4>
          <<<grid, 256, 0, stream>>>(xp, wp, bp, rp, yp, N, K);
    else
      skinny_bf16_gemv_w64_kernel<4, 4>
          <<<grid, 256, 0, stream>>>(xp, wp, bp, rp, yp, N, K);
  }
  return y;
}

torch::Tensor skinny_w8a8_gemm(torch::Tensor x_i8, torch::Tensor w_i8,
                               torch::Tensor x_scale, torch::Tensor w_scale,
                               c10::optional<torch::Tensor> bias_opt,
                               c10::optional<torch::Tensor> residual_opt) {
  TORCH_CHECK(x_i8.is_cuda() && w_i8.is_cuda() && x_scale.is_cuda() &&
              w_scale.is_cuda());
  TORCH_CHECK(x_i8.dtype() == torch::kInt8 && w_i8.dtype() == torch::kInt8);
  TORCH_CHECK(x_scale.dtype() == torch::kFloat32 &&
              w_scale.dtype() == torch::kFloat32);
  TORCH_CHECK(x_i8.is_contiguous() && w_i8.is_contiguous() &&
              x_scale.is_contiguous() && w_scale.is_contiguous());
  int M = x_i8.size(0);
  int K = x_i8.size(1);
  int N = w_i8.size(0);
  TORCH_CHECK(M >= 1 && M <= 4 && (K % 16) == 0);

  auto y = torch::empty({M, N}, x_i8.options().dtype(torch::kBFloat16));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const int8_t* xp = x_i8.data_ptr<int8_t>();
  const int8_t* wp = w_i8.data_ptr<int8_t>();
  const float* xsp = x_scale.data_ptr<float>();
  const float* wsp = w_scale.data_ptr<float>();
  const auto* bp =
      (bias_opt.has_value() && bias_opt->defined())
          ? reinterpret_cast<const __maca_bfloat16*>(bias_opt->data_ptr())
          : nullptr;
  const auto* rp =
      (residual_opt.has_value() && residual_opt->defined())
          ? reinterpret_cast<const __maca_bfloat16*>(residual_opt->data_ptr())
          : nullptr;
  auto* yp = reinterpret_cast<__maca_bfloat16*>(y.data_ptr());

  int rn = (N <= 1024) ? 2 : 4;
  int grid = (N + 4 * rn - 1) / (4 * rn);
  if (rn == 2) {
    if (M == 1)
      skinny_w8a8_gemv_w64_kernel<1, 2>
          <<<grid, 256, 0, stream>>>(xp, wp, xsp, wsp, bp, rp, yp, N, K);
    else if (M == 2)
      skinny_w8a8_gemv_w64_kernel<2, 2>
          <<<grid, 256, 0, stream>>>(xp, wp, xsp, wsp, bp, rp, yp, N, K);
    else if (M == 3)
      skinny_w8a8_gemv_w64_kernel<3, 2>
          <<<grid, 256, 0, stream>>>(xp, wp, xsp, wsp, bp, rp, yp, N, K);
    else
      skinny_w8a8_gemv_w64_kernel<4, 2>
          <<<grid, 256, 0, stream>>>(xp, wp, xsp, wsp, bp, rp, yp, N, K);
  } else {
    if (M == 1)
      skinny_w8a8_gemv_w64_kernel<1, 4>
          <<<grid, 256, 0, stream>>>(xp, wp, xsp, wsp, bp, rp, yp, N, K);
    else if (M == 2)
      skinny_w8a8_gemv_w64_kernel<2, 4>
          <<<grid, 256, 0, stream>>>(xp, wp, xsp, wsp, bp, rp, yp, N, K);
    else if (M == 3)
      skinny_w8a8_gemv_w64_kernel<3, 4>
          <<<grid, 256, 0, stream>>>(xp, wp, xsp, wsp, bp, rp, yp, N, K);
    else
      skinny_w8a8_gemv_w64_kernel<4, 4>
          <<<grid, 256, 0, stream>>>(xp, wp, xsp, wsp, bp, rp, yp, N, K);
  }
  return y;
}

torch::Tensor rmsnorm_bf16(torch::Tensor x, torch::Tensor weight, double eps,
                           int block_threads) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() &&
              x.dtype() == torch::kBFloat16 &&
              weight.dtype() == torch::kBFloat16);
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous());
  int M = x.size(0);
  int H = x.size(1);
  TORCH_CHECK(H <= 8192 && (H % 8 == 0), "H <= 8192 and H % 8 == 0 required");

  auto out = torch::empty_like(x);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* xp = reinterpret_cast<const __maca_bfloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const __maca_bfloat16*>(weight.data_ptr());
  auto* op = reinterpret_cast<__maca_bfloat16*>(out.data_ptr());
  float eps_f = static_cast<float>(eps);

  if (block_threads == 128) {
    rmsnorm_bf16_kernel<128><<<M, 128, 0, stream>>>(xp, wp, op, H, eps_f);
  } else if (block_threads == 512) {
    rmsnorm_bf16_kernel<512><<<M, 512, 0, stream>>>(xp, wp, op, H, eps_f);
  } else {
    rmsnorm_bf16_kernel<256><<<M, 256, 0, stream>>>(xp, wp, op, H, eps_f);
  }
  return out;
}

void fused_add_rmsnorm_bf16(torch::Tensor x, torch::Tensor residual,
                            torch::Tensor weight, double eps,
                            int block_threads) {
  TORCH_CHECK(x.is_cuda() && residual.is_cuda() && weight.is_cuda() &&
              x.dtype() == torch::kBFloat16 &&
              residual.dtype() == torch::kBFloat16 &&
              weight.dtype() == torch::kBFloat16);
  TORCH_CHECK(x.is_contiguous() && residual.is_contiguous() &&
              weight.is_contiguous());
  int M = x.size(0);
  int H = x.size(1);
  TORCH_CHECK(H <= 8192 && (H % 8 == 0), "H <= 8192 and H % 8 == 0 required");

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  auto* xp = reinterpret_cast<__maca_bfloat16*>(x.data_ptr());
  auto* rp = reinterpret_cast<__maca_bfloat16*>(residual.data_ptr());
  const auto* wp = reinterpret_cast<const __maca_bfloat16*>(weight.data_ptr());
  float eps_f = static_cast<float>(eps);

  if (block_threads == 128) {
    fused_add_rmsnorm_bf16_kernel<128>
        <<<M, 128, 0, stream>>>(xp, rp, wp, H, eps_f);
  } else if (block_threads == 512) {
    fused_add_rmsnorm_bf16_kernel<512>
        <<<M, 512, 0, stream>>>(xp, rp, wp, H, eps_f);
  } else {
    fused_add_rmsnorm_bf16_kernel<256>
        <<<M, 256, 0, stream>>>(xp, rp, wp, H, eps_f);
  }
}

torch::Tensor silu_and_mul_bf16(torch::Tensor gate_up, int block_threads) {
  TORCH_CHECK(gate_up.is_cuda() && gate_up.dtype() == torch::kBFloat16 &&
              gate_up.is_contiguous());
  int M = gate_up.size(0);
  int D = gate_up.size(1) / 2;
  TORCH_CHECK(D % 8 == 0, "D % 8 == 0 required");

  auto out = torch::empty({M, D}, gate_up.options());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const auto* gup =
      reinterpret_cast<const __maca_bfloat16*>(gate_up.data_ptr());
  auto* op = reinterpret_cast<__maca_bfloat16*>(out.data_ptr());

  if (block_threads == 128) {
    silu_and_mul_bf16_kernel<128><<<M, 128, 0, stream>>>(gup, op, D);
  } else if (block_threads == 512) {
    silu_and_mul_bf16_kernel<512><<<M, 512, 0, stream>>>(gup, op, D);
  } else {
    silu_and_mul_bf16_kernel<256><<<M, 256, 0, stream>>>(gup, op, D);
  }
  return out;
}

// ===========================================================================
// Kernel 4 (#2): Native H=8 / 16 INT8 656B KV Sparse MLA Decode (BN=16 MMA)
// Eliminates 8->64 / 16->64 head padding in
// flash_fwd_splitkv_sparse_mla_kernel.
// ===========================================================================
namespace {

__device__ __forceinline__ uint16_t c550_f32_to_bf16_rn(float val) {
  uint32_t u = __float_as_uint(val);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

using int32x4_vec =
    __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;

__device__ __forceinline__ float c550_bf16_to_f32(uint16_t u) {
  return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ int8_t c550_f32_to_i8_sat(float v) {
  int x = __float2int_rn(v);
  return static_cast<int8_t>(max(-127, min(127, x)));
}

__device__ __forceinline__ uint32_t c550_pack_i8x4(int8_t a, int8_t b, int8_t c,
                                                   int8_t d) {
  return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ uint32_t c550_i8x2_to_bf16x2_exact(int8_t a,
                                                              int8_t b) {
  // Every int8 in [-128, 127] has <= 7 significant mantissa bits, so the top
  // 16 bits of its IEEE-754 fp32 representation are exact in BF16.
  uint32_t ua = __float_as_uint(static_cast<float>(a));
  uint32_t ub = __float_as_uint(static_cast<float>(b));
  return __builtin_mxc_byte_perm(ub, ua, 0x07060302);
}

__device__ __forceinline__ uint4 c550_unpack_u32x2_to_bf16x8(uint32_t w0,
                                                             uint32_t w1) {
  uint4 out;
  out.x = c550_i8x2_to_bf16x2_exact(static_cast<int8_t>(w0),
                                    static_cast<int8_t>(w0 >> 8));
  out.y = c550_i8x2_to_bf16x2_exact(static_cast<int8_t>(w0 >> 16),
                                    static_cast<int8_t>(w0 >> 24));
  out.z = c550_i8x2_to_bf16x2_exact(static_cast<int8_t>(w1),
                                    static_cast<int8_t>(w1 >> 8));
  out.w = c550_i8x2_to_bf16x2_exact(static_cast<int8_t>(w1 >> 16),
                                    static_cast<int8_t>(w1 >> 24));
  return out;
}

template <int H, bool DIRECT_OUT, bool HAS_ROPE, bool I8_QKT, int Q_PACK = 1>
__global__ void sparse_mla_int8_656_decode_kernel(
    const uint16_t* __restrict__ Q, const uint8_t* __restrict__ KV,
    const int32_t* __restrict__ Indices, float* __restrict__ PartialO,
    float* __restrict__ PartialLSE, uint16_t* __restrict__ Out,
    float* __restrict__ OutLSE, int B, int S, int q_head_stride,
    int64_t total_slots, int topk, int num_splits, float sm_scale_log2,
    int idx_stride_req) {
  static_assert(Q_PACK == 1 || (Q_PACK == 2 && H == 8 && I8_QKT),
                "Q_PACK=2 requires H=8 and I8_QKT=true");
  // Unified high-occupancy BN=16 Sparse MLA kernel (RoPE & NoPE):
  //   - Each wave wid in 0..3 owns NoPE dims [wid*128, (wid+1)*128), aligning
  //     1:1 with the 4 per-128 INT8 quantization groups.
  //   - When I8_QKT=true (Hybrid INT8-QKt + BF16-PV):
  //       * Q_nope is dynamically quantized per-head per-128-dim group in
  //         registers once before the loop, matching KV's 128-dim group scale.
  //       * KV NoPE stays raw int8 in bank-conflict-free LDS (stride 520,
  //         10.7 KiB NoPE / 12.9 KiB RoPE -> 3 CTAs/AP) with zero load unpack.
  //       * Q_nope @ K_nope^T runs on C550's 568-TOPS
  //       __builtin_mxc_mma_16x16x16i8
  //         (2x hardware throughput vs BF16 MMA), while Q_rope @ K_rope^T (if
  //         HAS_ROPE) and P @ V stay exact BF16 MMA directly into FP32 acc_o.
  //   - When Q_PACK=2 (H=8 with shared indices across S>=2 tokens):
  //       * Packs 2 shared-index queries x 8 heads = 16 rows into one M=16
  //         MMA tile, halving HBM KV reads with zero extra MMA instructions.
  //   - Software-pipelined register prefetch overlaps next-tile global KV
  //     loads with current-tile Q@K^T + Softmax + P@V at zero extra LDS cost.
  constexpr int BN = 16;
  constexpr int KV_STRIDE = 520;  // 512 + 8 pad (2 banks/row -> zero conflicts)
  constexpr int H_ROWS = H * Q_PACK;  // 8 or 16

  const int sp = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;
  const int grp = lane >> 4;
  const int row = lane & 15;

  int my_t = 0;
  int my_h = 0;
  bool valid_h = false;
  const int32_t* idx_row = nullptr;
  if constexpr (Q_PACK == 1) {
    const int t = blockIdx.x;
    my_t = t;
    my_h = row;
    valid_h = (row < H);
    if (S > 1 && idx_stride_req != S * topk) {
      idx_row = Indices + static_cast<size_t>(t / S) * idx_stride_req;
    } else {
      idx_row = Indices + static_cast<size_t>(t) * topk;
    }
  } else {
    const int pairs_per_req = (S + 1) >> 1;
    const int req_id = blockIdx.x / pairs_per_req;
    const int pair_in_req = blockIdx.x - req_id * pairs_per_req;
    const int s0 = pair_in_req * 2;
    const int my_s = s0 + (row >> 3);
    my_t = req_id * S + my_s;
    my_h = row & 7;
    valid_h = (req_id < B) && (my_s < S);
    if (req_id >= B || s0 >= S) return;
    idx_row = Indices + static_cast<size_t>(req_id) * idx_stride_req;
  }

  __shared__ uint16_t kv_s[I8_QKT ? 1 : BN][I8_QKT ? 1 : KV_STRIDE];
  __shared__ int8_t kv_i8_s[I8_QKT ? BN : 1][I8_QKT ? KV_STRIDE : 1];
  __shared__ uint16_t kpe_s[HAS_ROPE ? BN : 1][HAS_ROPE ? 68 : 1];
  __shared__ float sc_s[4][BN + 4];
  __shared__ float red_s[4][H_ROWS][BN];
  __shared__ int32_t idx_s[BN];

  bfloat16x4_vec q_nope[8];
  int32_t q_i8[8];
  float q_scale = 0.0f;
  bfloat16x4_vec q_rope = {0, 0, 0, 0};
  const int q_d_base = wid * 128 + grp * 4;
  if (valid_h) {
    const uint16_t* q_h =
        Q + (static_cast<size_t>(my_t) * H + my_h) * q_head_stride;
    if constexpr (I8_QKT) {
      float qmax = 0.0f;
      for (int kt = 0; kt < 8; ++kt) {
        uint2 v = *reinterpret_cast<const uint2*>(q_h + q_d_base + kt * 16);
        qmax = fmaxf(qmax, fabsf(c550_bf16_to_f32(v.x & 0xffffu)));
        qmax = fmaxf(qmax, fabsf(c550_bf16_to_f32(v.x >> 16)));
        qmax = fmaxf(qmax, fabsf(c550_bf16_to_f32(v.y & 0xffffu)));
        qmax = fmaxf(qmax, fabsf(c550_bf16_to_f32(v.y >> 16)));
      }
      qmax = fmaxf(qmax, __shfl_xor_sync(~0ULL, qmax, 16));
      qmax = fmaxf(qmax, __shfl_xor_sync(~0ULL, qmax, 32));
      q_scale = qmax * (1.0f / 127.0f);
      float q_inv = (qmax > 0.0f) ? (127.0f / qmax) : 0.0f;
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        uint2 v = *reinterpret_cast<const uint2*>(q_h + q_d_base + kt * 16);
        q_i8[kt] = static_cast<int32_t>(c550_pack_i8x4(
            c550_f32_to_i8_sat(c550_bf16_to_f32(v.x & 0xffffu) * q_inv),
            c550_f32_to_i8_sat(c550_bf16_to_f32(v.x >> 16) * q_inv),
            c550_f32_to_i8_sat(c550_bf16_to_f32(v.y & 0xffffu) * q_inv),
            c550_f32_to_i8_sat(c550_bf16_to_f32(v.y >> 16) * q_inv)));
      }
    } else {
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        uint2 v = *reinterpret_cast<const uint2*>(q_h + q_d_base + kt * 16);
        memcpy(&q_nope[kt], &v, sizeof(v));
      }
    }
    if constexpr (HAS_ROPE) {
      // 4-wave balanced RoPE: each wave wid owns 16 dims [wid*16, wid*16+16).
      uint2 v = *reinterpret_cast<const uint2*>(q_h + 512 + wid * 16 + grp * 4);
      memcpy(&q_rope, &v, sizeof(v));
    }
  } else {
    if constexpr (I8_QKT) {
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) q_i8[kt] = 0;
    } else {
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) q_nope[kt] = {0, 0, 0, 0};
    }
  }

  float32x4 acc_o[8];
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) acc_o[dt] = {0.0f, 0.0f, 0.0f, 0.0f};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  const int r_ld = tid >> 4;
  const int c_ld = tid & 15;
  const int d_ld_base = c_ld * 16;

  auto fetch_tile = [&](int k0, int32_t& slot_o, uint4& r0_o, uint4& r1_o,
                        float& sc_o, uint4& rope_o) {
    int ki = k0 + r_ld;
    int32_t s = (ki < topk) ? idx_row[ki] : -1;
    if (s < 0 || static_cast<int64_t>(s) >= total_slots) s = -1;
    slot_o = s;
    if (s >= 0) {
      const uint8_t* kv_ptr = KV + static_cast<size_t>(s) * 656;
      const uint4* src_i8 = reinterpret_cast<const uint4*>(kv_ptr);
      // 128B-coalesced contiguous fetch: lanes 0..15 read [0..255] then
      // [256..511].
      r0_o = src_i8[c_ld];
      r1_o = src_i8[c_ld + 16];
      if (c_ld < 4) {
        sc_o = *reinterpret_cast<const float*>(kv_ptr + 512 + c_ld * 4);
      }
      if constexpr (HAS_ROPE) {
        if (c_ld < 8) {
          rope_o = *reinterpret_cast<const uint4*>(kv_ptr + 528 + c_ld * 16);
        }
      }
    } else {
      r0_o = make_uint4(0, 0, 0, 0);
      r1_o = make_uint4(0, 0, 0, 0);
      sc_o = 0.0f;
      rope_o = make_uint4(0, 0, 0, 0);
    }
  };

  const int k_stride = num_splits * BN;
  int32_t cur_slot = -1;
  uint4 cur_raw0 = make_uint4(0, 0, 0, 0);
  uint4 cur_raw1 = make_uint4(0, 0, 0, 0);
  uint4 cur_rope = make_uint4(0, 0, 0, 0);
  float cur_sc = 0.0f;
  if (sp * BN < topk) {
    fetch_tile(sp * BN, cur_slot, cur_raw0, cur_raw1, cur_sc, cur_rope);
  }

  for (int k0 = sp * BN; k0 < topk; k0 += k_stride) {
    if (c_ld == 0) idx_s[r_ld] = cur_slot;
    if (c_ld < 4) sc_s[c_ld][r_ld] = cur_sc;
    if constexpr (I8_QKT) {
      int8_t* dst = &kv_i8_s[r_ld][d_ld_base];
      *reinterpret_cast<uint4*>(dst + 0) = cur_raw0;
      *reinterpret_cast<uint4*>(dst + 256) = cur_raw1;
    } else {
      uint16_t* dst = &kv_s[r_ld][d_ld_base];
      *reinterpret_cast<uint4*>(dst + 0) =
          c550_unpack_u32x2_to_bf16x8(cur_raw0.x, cur_raw0.y);
      *reinterpret_cast<uint4*>(dst + 8) =
          c550_unpack_u32x2_to_bf16x8(cur_raw0.z, cur_raw0.w);
      *reinterpret_cast<uint4*>(dst + 256) =
          c550_unpack_u32x2_to_bf16x8(cur_raw1.x, cur_raw1.y);
      *reinterpret_cast<uint4*>(dst + 264) =
          c550_unpack_u32x2_to_bf16x8(cur_raw1.z, cur_raw1.w);
    }
    if constexpr (HAS_ROPE) {
      if (c_ld < 8) {
        *reinterpret_cast<uint2*>(&kpe_s[r_ld][c_ld * 8 + 0]) =
            make_uint2(cur_rope.x, cur_rope.y);
        *reinterpret_cast<uint2*>(&kpe_s[r_ld][c_ld * 8 + 4]) =
            make_uint2(cur_rope.z, cur_rope.w);
      }
    }
    __syncthreads();

    // Prefetch next tile into registers while current tile runs MMA + Softmax.
    int32_t next_slot = -1;
    uint4 next_raw0 = make_uint4(0, 0, 0, 0);
    uint4 next_raw1 = make_uint4(0, 0, 0, 0);
    uint4 next_rope = make_uint4(0, 0, 0, 0);
    float next_sc = 0.0f;
    if (k0 + k_stride < topk) {
      fetch_tile(k0 + k_stride, next_slot, next_raw0, next_raw1, next_sc,
                 next_rope);
    }

    const int n0 = grp * 4;
    // Zero-barrier all-(-1) tile skip: saves ~30-40% on partial-topk batches.
    const int4 iv = *reinterpret_cast<const int4*>(&idx_s[n0]);
    int all_neg = iv.x & iv.y & iv.z & iv.w;
    all_neg &= __shfl_xor_sync(~0ULL, all_neg, 16);
    all_neg &= __shfl_xor_sync(~0ULL, all_neg, 32);
    if (all_neg < 0) {
      __syncthreads();
      cur_slot = next_slot;
      cur_raw0 = next_raw0;
      cur_raw1 = next_raw1;
      cur_sc = next_sc;
      cur_rope = next_rope;
      continue;
    }

    const float4 scv = *reinterpret_cast<const float4*>(&sc_s[wid][n0]);
    float32x4 s0 = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (I8_QKT) {
      int32x4_vec s_i32 = {0, 0, 0, 0};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        int32_t kb = *reinterpret_cast<const int32_t*>(
            &kv_i8_s[row][q_d_base + kt * 16]);
        s_i32 = __builtin_mxc_mma_16x16x16i8(kb, q_i8[kt], s_i32);
      }
      if (valid_h) {
        s0[0] = static_cast<float>(s_i32[0]) * q_scale * scv.x;
        s0[1] = static_cast<float>(s_i32[1]) * q_scale * scv.y;
        s0[2] = static_cast<float>(s_i32[2]) * q_scale * scv.z;
        s0[3] = static_cast<float>(s_i32[3]) * q_scale * scv.w;
      }
    } else {
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        int koff = q_d_base + kt * 16;
        uint2 kb0 = *reinterpret_cast<const uint2*>(&kv_s[row][koff]);
        bfloat16x4_vec kb;
        memcpy(&kb, &kb0, sizeof(kb));
        s0 = __builtin_mxc_mma_16x16x16bf16(kb, q_nope[kt], s0);
      }
      if (valid_h) {
        s0[0] *= scv.x;
        s0[1] *= scv.y;
        s0[2] *= scv.z;
        s0[3] *= scv.w;
      }
    }
    if constexpr (HAS_ROPE) {
      uint2 krb0 =
          *reinterpret_cast<const uint2*>(&kpe_s[row][wid * 16 + grp * 4]);
      bfloat16x4_vec krb;
      memcpy(&krb, &krb0, sizeof(krb));
      float32x4 sr = {0.0f, 0.0f, 0.0f, 0.0f};
      sr = __builtin_mxc_mma_16x16x16bf16(krb, q_rope, sr);
      if (valid_h) {
        s0[0] += sr[0];
        s0[1] += sr[1];
        s0[2] += sr[2];
        s0[3] += sr[3];
      }
    }
    if (valid_h) {
      *reinterpret_cast<float4*>(&red_s[wid][row][n0]) =
          make_float4(s0[0], s0[1], s0[2], s0[3]);
    }
    __syncthreads();

    float sc[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    if (valid_h) {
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
    const float scv_arr[4] = {scv.x, scv.y, scv.z, scv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float e0 = (sc[j] > -1e20f) ? exp2f(sc[j] - new_m) : 0.0f;
      tile_sum += e0;
      p_bf0[j] = c550_f32_to_bf16_rn(e0 * scv_arr[j]);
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
      bfloat16x4_vec vb;
      if constexpr (I8_QKT) {
        uint2 v2 =
            make_uint2(c550_i8x2_to_bf16x2_exact(kv_i8_s[n0 + 0][d_col],
                                                 kv_i8_s[n0 + 1][d_col]),
                       c550_i8x2_to_bf16x2_exact(kv_i8_s[n0 + 2][d_col],
                                                 kv_i8_s[n0 + 3][d_col]));
        memcpy(&vb, &v2, sizeof(vb));
      } else {
        uint16_t vb0[4] = {kv_s[n0 + 0][d_col], kv_s[n0 + 1][d_col],
                           kv_s[n0 + 2][d_col], kv_s[n0 + 3][d_col]};
        memcpy(&vb, vb0, sizeof(vb));
      }
      acc_o[dt] = __builtin_mxc_mma_16x16x16bf16(vb, pa0, acc_o[dt]);
    }
    __syncthreads();
    cur_slot = next_slot;
    cur_raw0 = next_raw0;
    cur_raw1 = next_raw1;
    cur_sc = next_sc;
    cur_rope = next_rope;
  }

  if (valid_h) {
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if constexpr (DIRECT_OUT) {
      uint16_t* o_h =
          Out + (static_cast<size_t>(my_t) * H + my_h) * 512 + wid * 128;
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        uint16_t out4[4] = {
            c550_f32_to_bf16_rn(acc_o[dt][0] * inv_l),
            c550_f32_to_bf16_rn(acc_o[dt][1] * inv_l),
            c550_f32_to_bf16_rn(acc_o[dt][2] * inv_l),
            c550_f32_to_bf16_rn(acc_o[dt][3] * inv_l),
        };
        *reinterpret_cast<uint2*>(o_h + dt * 16 + grp * 4) =
            *reinterpret_cast<const uint2*>(out4);
      }
      if (wid == 0 && grp == 0) {
        int b = my_t / S;
        int s = my_t - b * S;
        OutLSE[(static_cast<size_t>(b) * H + my_h) * S + s] =
            (l_sum > 0.0f) ? ((m_max + log2f(l_sum)) * 0.6931471805599453f)
                           : -INFINITY;
      }
    } else {
      float* po_h =
          PartialO +
          ((static_cast<size_t>(my_t) * num_splits + sp) * H + my_h) * 512 +
          wid * 128;
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        float4 out4 = make_float4(acc_o[dt][0] * inv_l, acc_o[dt][1] * inv_l,
                                  acc_o[dt][2] * inv_l, acc_o[dt][3] * inv_l);
        *reinterpret_cast<float4*>(po_h + dt * 16 + grp * 4) = out4;
      }
      if (wid == 0 && grp == 0) {
        PartialLSE[(static_cast<size_t>(my_t) * num_splits + sp) * H + my_h] =
            (l_sum > 0.0f) ? (m_max + log2f(l_sum)) : -1e30f;
      }
    }
  }
}

template <int MAX_SPLITS>
__global__ void sparse_mla_int8_combine_kernel(
    const float* __restrict__ PartialO, const float* __restrict__ PartialLSE,
    uint16_t* __restrict__ Out, float* __restrict__ OutLSE, int H, int S,
    int num_splits) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;

  float lse[MAX_SPLITS];
  float max_lse = -1e30f;
  for (int sp = 0; sp < num_splits; ++sp) {
    float v = PartialLSE[(static_cast<size_t>(t) * num_splits + sp) * H + h];
    lse[sp] = v;
    max_lse = fmaxf(max_lse, v);
  }
  float denom = 0.0f;
  float w[MAX_SPLITS];
  for (int sp = 0; sp < num_splits; ++sp) {
    float e = (lse[sp] > -1e20f) ? exp2f(lse[sp] - max_lse) : 0.0f;
    w[sp] = e;
    denom += e;
  }
  float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int sp = 0; sp < num_splits; ++sp) {
    float ws = w[sp] * inv_d;
    if (ws > 0.0f) {
      float4 v = *reinterpret_cast<const float4*>(
          PartialO +
          ((static_cast<size_t>(t) * num_splits + sp) * H + h) * 512 + tid * 4);
      acc.x = fmaf(ws, v.x, acc.x);
      acc.y = fmaf(ws, v.y, acc.y);
      acc.z = fmaf(ws, v.z, acc.z);
      acc.w = fmaf(ws, v.w, acc.w);
    }
  }
  uint16_t out4[4] = {c550_f32_to_bf16_rn(acc.x), c550_f32_to_bf16_rn(acc.y),
                      c550_f32_to_bf16_rn(acc.z), c550_f32_to_bf16_rn(acc.w)};
  *reinterpret_cast<uint2*>(Out + (static_cast<size_t>(t) * H + h) * 512 +
                            tid * 4) = *reinterpret_cast<const uint2*>(out4);

  if (tid == 0) {
    int b = t / S;
    int s = t - b * S;
    OutLSE[(static_cast<size_t>(b) * H + h) * S + s] =
        (denom > 0.0f) ? ((max_lse + log2f(denom)) * 0.6931471805599453f)
                       : -INFINITY;
  }
}

// ===========================================================================
// Kernel 5 (#3): Single-CTA Wave64 Fast MoE Align Block Size
// Replaces moe_align_block_size_kernel + count_and_sort_expert_tokens_kernel.
// ===========================================================================
__device__ __forceinline__ int c550_warp_inclusive_scan_sum(int val) {
  const int lane = threadIdx.x & 63;
#pragma unroll
  for (int offset = 1; offset < 64; offset <<= 1) {
    int n = __shfl_up_sync(~0ULL, val, offset);
    if (lane >= offset) val += n;
  }
  return val;
}

template <typename scalar_t>
__global__ void fast_moe_align_block_size_1cta_kernel(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int N, int num_experts,
    int block_size, int max_num_tokens_padded, int max_num_m_blocks) {
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;

  __shared__ int s_cnt[512];
  __shared__ int s_off[512];
  __shared__ int s_cur[512];
  __shared__ int s_warp_tot[4];

  s_cnt[tid] = 0;
  s_cnt[tid + 256] = 0;
  s_cur[tid] = 0;
  s_cur[tid + 256] = 0;
  __syncthreads();

  for (int i = tid; i < N; i += 256) {
    int e = static_cast<int>(topk_ids[i]);
    if (e >= 0 && e < num_experts) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  int e0 = tid * 2;
  int e1 = e0 + 1;
  int c0 = (e0 < num_experts) ? s_cnt[e0] : 0;
  int c1 = (e1 < num_experts) ? s_cnt[e1] : 0;
  int b0 = (c0 > 0) ? ((c0 + block_size - 1) / block_size) : 0;
  int b1 = (c1 > 0) ? ((c1 + block_size - 1) / block_size) : 0;
  int b_pair = b0 + b1;

  int w_inc = c550_warp_inclusive_scan_sum(b_pair);
  if (lane == 63) {
    s_warp_tot[wid] = w_inc;
  }
  __syncthreads();

  int w_prefix = 0;
  if (wid == 1)
    w_prefix = s_warp_tot[0];
  else if (wid == 2)
    w_prefix = s_warp_tot[0] + s_warp_tot[1];
  else if (wid == 3)
    w_prefix = s_warp_tot[0] + s_warp_tot[1] + s_warp_tot[2];

  int blk_end1 = w_prefix + w_inc;
  int blk_start0 = blk_end1 - b_pair;
  int blk_start1 = blk_start0 + b0;

  if (e0 < num_experts) s_off[e0] = blk_start0 * block_size;
  if (e1 < num_experts) s_off[e1] = blk_start1 * block_size;

  int total_blocks =
      s_warp_tot[0] + s_warp_tot[1] + s_warp_tot[2] + s_warp_tot[3];
  if (tid == 0) {
    total_tokens_post_pad[0] = total_blocks * block_size;
  }

  for (int k = 0; k < b0; ++k) {
    expert_ids[blk_start0 + k] = e0;
  }
  for (int k = 0; k < b1; ++k) {
    expert_ids[blk_start1 + k] = e1;
  }
  for (int b = total_blocks + tid; b < max_num_m_blocks; b += 256) {
    expert_ids[b] = 0;
  }

  int vec_end = (max_num_tokens_padded >> 2);
  int4 fill4 = make_int4(N, N, N, N);
  int4* sorted4 = reinterpret_cast<int4*>(sorted_token_ids);
  for (int i = tid; i < vec_end; i += 256) {
    sorted4[i] = fill4;
  }
  for (int i = (vec_end << 2) + tid; i < max_num_tokens_padded; i += 256) {
    sorted_token_ids[i] = N;
  }
  __syncthreads();

  for (int i = tid; i < N; i += 256) {
    int e = static_cast<int>(topk_ids[i]);
    if (e >= 0 && e < num_experts) {
      int pos = s_off[e] + atomicAdd(&s_cur[e], 1);
      sorted_token_ids[pos] = i;
    }
  }
}

// ===========================================================================
// Kernel 6 (#4): Native mxcc SK-MMA Fused mHC Post + Sqrsum + BF16 MMA Prenorm
// Drop-in replacement for _MHC_FUSED_TILELANG_KERNEL for hc=4, H in {4096,
// 5120}, M<=64 (SK=64 for H=4096, SK=80 for H=5120; H_SLICE=64 in both cases).
// ===========================================================================
template <int H, int SK>
__global__ void fast_mhc_fused_post_mma_sk64_dropin_kernel(
    const float* __restrict__ comb_res_mix,
    const __maca_bfloat16* __restrict__ residual_in,
    const float* __restrict__ post_layer_mix,
    const __maca_bfloat16* __restrict__ x_in, const float* __restrict__ W,
    __maca_bfloat16* __restrict__ residual_out,
    float* __restrict__ Yp,  // [SK, M, 24]
    float* __restrict__ Rp,  // [SK, M]
    int M) {
  static_assert(H % SK == 0 && (H / SK) == 64,
                "H / SK must equal 64 for fast_mhc_fused_post_mma_sk_dropin");
  constexpr int H_SLICE = H / SK;  // 64
  constexpr int STRIDE = 256 + 8;  // 264

  const int sp = blockIdx.x;
  const int m_tile = blockIdx.y;
  const int m_base = m_tile * 16;
  const int m_cnt = (M - m_base < 16) ? (M - m_base) : 16;

  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;
  const int grp = lane >> 4;
  const int row = lane & 15;
  const int h_base = sp * H_SLICE;

  __shared__ uint16_t sX[16][STRIDE];
  __shared__ uint16_t sW[32][STRIDE];
  __shared__ float sRed[2][16][24];
  __shared__ float s_pm[16][4];
  __shared__ float s_cm[16][16];

  if (tid < m_cnt * 4)
    s_pm[tid >> 2][tid & 3] = post_layer_mix[m_base * 4 + tid];
  if (tid < m_cnt * 16)
    s_cm[tid >> 4][tid & 15] = comb_res_mix[m_base * 16 + tid];
  {
    int nr = 24 + (tid >> 5);
    int c = tid & 31;
    *reinterpret_cast<uint4*>(&sW[nr][c * 8]) = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  if (tid < 128) {
    const int mr = tid >> 3;
    const int c8 = tid & 7;
    const int h8 = (h_base >> 3) + c8;
    if (mr < m_cnt) {
      const int m = m_base + mr;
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

      const __maca_bfloat16* r_in_m =
          residual_in + static_cast<size_t>(m) * (4 * H);
      __maca_bfloat16* r_out_m =
          residual_out + static_cast<size_t>(m) * (4 * H);

      uint4 ux =
          reinterpret_cast<const uint4*>(x_in + static_cast<size_t>(m) * H)[h8];
      uint4 u0 = reinterpret_cast<const uint4*>(r_in_m + 0 * H)[h8];
      uint4 u1 = reinterpret_cast<const uint4*>(r_in_m + 1 * H)[h8];
      uint4 u2 = reinterpret_cast<const uint4*>(r_in_m + 2 * H)[h8];
      uint4 u3 = reinterpret_cast<const uint4*>(r_in_m + 3 * H)[h8];

      const __maca_bfloat16* bx = reinterpret_cast<const __maca_bfloat16*>(&ux);
      const __maca_bfloat16* b0 = reinterpret_cast<const __maca_bfloat16*>(&u0);
      const __maca_bfloat16* b1 = reinterpret_cast<const __maca_bfloat16*>(&u1);
      const __maca_bfloat16* b2 = reinterpret_cast<const __maca_bfloat16*>(&u2);
      const __maca_bfloat16* b3 = reinterpret_cast<const __maca_bfloat16*>(&u3);

      uint16_t o0[8], o1[8], o2[8], o3[8];
      float sq = 0.0f;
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
        o0[i] = c550_f32_to_bf16_rn(v0);
        o1[i] = c550_f32_to_bf16_rn(v1);
        o2[i] = c550_f32_to_bf16_rn(v2);
        o3[i] = c550_f32_to_bf16_rn(v3);
        sq = fmaf(v0, v0, sq);
        sq = fmaf(v1, v1, sq);
        sq = fmaf(v2, v2, sq);
        sq = fmaf(v3, v3, sq);
      }
      uint4 w0 = *reinterpret_cast<const uint4*>(o0);
      uint4 w1 = *reinterpret_cast<const uint4*>(o1);
      uint4 w2 = *reinterpret_cast<const uint4*>(o2);
      uint4 w3 = *reinterpret_cast<const uint4*>(o3);

      reinterpret_cast<uint4*>(r_out_m + 0 * H)[h8] = w0;
      reinterpret_cast<uint4*>(r_out_m + 1 * H)[h8] = w1;
      reinterpret_cast<uint4*>(r_out_m + 2 * H)[h8] = w2;
      reinterpret_cast<uint4*>(r_out_m + 3 * H)[h8] = w3;

      *reinterpret_cast<uint4*>(&sX[mr][0 * H_SLICE + c8 * 8]) = w0;
      *reinterpret_cast<uint4*>(&sX[mr][1 * H_SLICE + c8 * 8]) = w1;
      *reinterpret_cast<uint4*>(&sX[mr][2 * H_SLICE + c8 * 8]) = w2;
      *reinterpret_cast<uint4*>(&sX[mr][3 * H_SLICE + c8 * 8]) = w3;

      sq += __shfl_xor_sync(~0ULL, sq, 4);
      sq += __shfl_xor_sync(~0ULL, sq, 2);
      sq += __shfl_xor_sync(~0ULL, sq, 1);
      if (c8 == 0) Rp[static_cast<size_t>(sp) * M + m] = sq;
    } else {
      uint4 z = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&sX[mr][0 * H_SLICE + c8 * 8]) = z;
      *reinterpret_cast<uint4*>(&sX[mr][1 * H_SLICE + c8 * 8]) = z;
      *reinterpret_cast<uint4*>(&sX[mr][2 * H_SLICE + c8 * 8]) = z;
      *reinterpret_cast<uint4*>(&sX[mr][3 * H_SLICE + c8 * 8]) = z;
    }
  }

  const int rw0 = tid >> 6;
  const int cw4 = tid & 63;
  const int st_j = cw4 >> 4;
  const int st_h4 = cw4 & 15;
#pragma unroll
  for (int it = 0; it < 6; ++it) {
    int nr = rw0 + it * 4;
    const float* w_ptr = W + (static_cast<size_t>(nr) * 4 + st_j) * H + h_base;
    float4 f = reinterpret_cast<const float4*>(w_ptr)[st_h4];
    uint16_t b4[4] = {c550_f32_to_bf16_rn(f.x), c550_f32_to_bf16_rn(f.y),
                      c550_f32_to_bf16_rn(f.z), c550_f32_to_bf16_rn(f.w)};
    *reinterpret_cast<uint2*>(&sW[nr][cw4 * 4]) =
        *reinterpret_cast<const uint2*>(b4);
  }
  __syncthreads();

  const int n_half = wid & 1;
  const int k_half = wid >> 1;
  const int n_off = n_half * 16;
  const int k_sub = k_half * 128;

  float32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    int ko = k_sub + kt * 16 + grp * 4;
    uint2 a_v = *reinterpret_cast<const uint2*>(&sX[row][ko]);
    uint2 b_v = *reinterpret_cast<const uint2*>(&sW[n_off + row][ko]);
    acc = __builtin_mxc_mma_16x16x16bf16(
        *reinterpret_cast<bfloat16x4_vec*>(&b_v),
        *reinterpret_cast<bfloat16x4_vec*>(&a_v), acc);
  }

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
    Yp[(static_cast<size_t>(sp) * M + (m_base + mr_o)) * 24 + nc] =
        sRed[0][mr_o][nc] + sRed[1][mr_o][nc];
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> sparse_mla_int8_decode(
    torch::Tensor q, torch::Tensor kv_cache, torch::Tensor topk_indices,
    double softmax_scale, int64_t num_splits_override, bool use_nope_fast,
    bool use_i8_q_mma, bool shared_indices) {
  TORCH_CHECK(q.is_cuda() && q.is_contiguous() &&
              q.scalar_type() == torch::kBFloat16);
  const int q_head_stride = static_cast<int>(q.size(3));
  TORCH_CHECK(q.dim() == 4 && (q_head_stride == 576 ||
                               (use_nope_fast && q_head_stride == 512)));
  TORCH_CHECK(kv_cache.is_cuda() && kv_cache.is_contiguous() &&
              kv_cache.size(-1) == 656);
  TORCH_CHECK(topk_indices.is_cuda() && topk_indices.is_contiguous() &&
              topk_indices.scalar_type() == torch::kInt32);

  const int B = static_cast<int>(q.size(0));
  const int S = static_cast<int>(q.size(1));
  const int H = static_cast<int>(q.size(2));
  TORCH_CHECK(H == 8 || H == 16, "sparse_mla_int8_decode supports H=8 or H=16");
  const int T = B * S;
  const int topk = static_cast<int>(topk_indices.size(2));
  const bool broadcast_idx =
      (topk_indices.dim() == 3 && topk_indices.size(0) == B &&
       topk_indices.size(1) == 1);
  TORCH_CHECK(broadcast_idx || (topk_indices.size(0) == B &&
                                topk_indices.size(1) == S),
              "topk_indices must have shape [B, S, topk] or [B, 1, topk]");
  const int idx_stride_req = broadcast_idx ? topk : (S * topk);
  const int64_t total_slots = kv_cache.numel() / 656;

  auto out = torch::empty({B, S, H, 512}, q.options());
  auto lse = torch::empty({B, H, S}, q.options().dtype(torch::kFloat32));
  if (T == 0) {
    return {out, lse};
  }

  const bool use_q_pack2 =
      (H == 8 && use_i8_q_mma && S >= 2 && (broadcast_idx || shared_indices) &&
       T >= 24);
  const int q_ctas = use_q_pack2 ? (B * ((S + 1) / 2)) : T;

  int num_splits;
  if (num_splits_override > 0) {
    num_splits = static_cast<int>(num_splits_override);
  } else if (q_ctas <= 104) {
    // Fit <= 208 CTAs (2 CTAs/AP on 104-AP C550) for low/medium batch sizes.
    num_splits = std::min(16, std::max((topk >= 512) ? 2 : 1, 208 / q_ctas));
  } else {
    // For q_ctas > 104, ns=1 causes severe wave-tail imbalance (1.2-2.5
    // CTAs/AP); ns=4 cuts latency by 16-62% on 104-AP C550.
    num_splits = (topk >= 512) ? 4 : 2;
  }
  int max_useful_splits = std::max(1, (topk + 15) / 16);
  if (num_splits > max_useful_splits) num_splits = max_useful_splits;
  if (num_splits > 16) num_splits = 16;

  const float sm_scale_log2 =
      static_cast<float>(softmax_scale * 1.4426950408889634);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const uint16_t* q_ptr = reinterpret_cast<const uint16_t*>(q.data_ptr());
  const uint8_t* kv_ptr = reinterpret_cast<const uint8_t*>(kv_cache.data_ptr());
  const int32_t* idx_ptr = topk_indices.data_ptr<int32_t>();
  uint16_t* out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());
  float* lse_ptr = lse.data_ptr<float>();

  auto launch = [&](auto h_tag, auto direct_tag, auto rope_tag, auto i8_tag,
                    auto qp_tag, float* po_ptr, float* plse_ptr) {
    constexpr int kH = decltype(h_tag)::value;
    constexpr bool kDirect = decltype(direct_tag)::value;
    constexpr bool kRope = decltype(rope_tag)::value;
    constexpr bool kI8 = decltype(i8_tag)::value;
    constexpr int kQp = decltype(qp_tag)::value;
    sparse_mla_int8_656_decode_kernel<kH, kDirect, kRope, kI8, kQp>
        <<<dim3(q_ctas, num_splits), 256, 0, stream>>>(
            q_ptr, kv_ptr, idx_ptr, po_ptr, plse_ptr,
            kDirect ? out_ptr : nullptr, kDirect ? lse_ptr : nullptr, B, S,
            q_head_stride, total_slots, topk, num_splits, sm_scale_log2,
            idx_stride_req);
  };

  auto dispatch_all = [&](auto direct_tag, float* po_ptr, float* plse_ptr) {
    if (use_q_pack2) {
      if (use_nope_fast) {
        launch(std::integral_constant<int, 8>{}, direct_tag, std::false_type{},
               std::true_type{}, std::integral_constant<int, 2>{}, po_ptr,
               plse_ptr);
      } else {
        launch(std::integral_constant<int, 8>{}, direct_tag, std::true_type{},
               std::true_type{}, std::integral_constant<int, 2>{}, po_ptr,
               plse_ptr);
      }
      return;
    }
    auto dispatch_i8 = [&](auto h_tag, auto rope_tag) {
      if (use_i8_q_mma) {
        launch(h_tag, direct_tag, rope_tag, std::true_type{},
               std::integral_constant<int, 1>{}, po_ptr, plse_ptr);
      } else {
        launch(h_tag, direct_tag, rope_tag, std::false_type{},
               std::integral_constant<int, 1>{}, po_ptr, plse_ptr);
      }
    };
    auto dispatch_rope = [&](auto h_tag) {
      if (use_nope_fast) {
        dispatch_i8(h_tag, std::false_type{});
      } else {
        dispatch_i8(h_tag, std::true_type{});
      }
    };
    if (H == 8) {
      dispatch_rope(std::integral_constant<int, 8>{});
    } else {
      dispatch_rope(std::integral_constant<int, 16>{});
    }
  };

  if (num_splits == 1) {
    dispatch_all(std::true_type{}, nullptr, nullptr);
  } else {
    auto partial_o = torch::empty({T, num_splits, H, 512},
                                  q.options().dtype(torch::kFloat32));
    auto partial_lse =
        torch::empty({T, num_splits, H}, q.options().dtype(torch::kFloat32));
    float* po_ptr = partial_o.data_ptr<float>();
    float* plse_ptr = partial_lse.data_ptr<float>();
    dispatch_all(std::false_type{}, po_ptr, plse_ptr);
    sparse_mla_int8_combine_kernel<16><<<dim3(T, H), 128, 0, stream>>>(
        po_ptr, plse_ptr, out_ptr, lse_ptr, H, S, num_splits);
  }
  return {out, lse};
}

void fast_moe_align_block_size(torch::Tensor topk_ids, int64_t num_experts,
                               int64_t block_size,
                               torch::Tensor sorted_token_ids,
                               torch::Tensor expert_ids,
                               torch::Tensor num_tokens_post_pad) {
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous());
  TORCH_CHECK(sorted_token_ids.is_cuda() && sorted_token_ids.is_contiguous() &&
              sorted_token_ids.scalar_type() == torch::kInt32);
  TORCH_CHECK(expert_ids.is_cuda() && expert_ids.is_contiguous() &&
              expert_ids.scalar_type() == torch::kInt32);
  TORCH_CHECK(num_tokens_post_pad.is_cuda() &&
              num_tokens_post_pad.is_contiguous() &&
              num_tokens_post_pad.scalar_type() == torch::kInt32);
  TORCH_CHECK(num_experts > 0 && num_experts <= 512 &&
              topk_ids.numel() <= 1024 && block_size > 0 && block_size <= 64);
  const int N = static_cast<int>(topk_ids.numel());
  const int max_pad = static_cast<int>(sorted_token_ids.numel());
  const int max_blks = static_cast<int>(expert_ids.numel());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  if (topk_ids.scalar_type() == torch::kInt32) {
    fast_moe_align_block_size_1cta_kernel<int32_t><<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(), sorted_token_ids.data_ptr<int32_t>(),
        expert_ids.data_ptr<int32_t>(), num_tokens_post_pad.data_ptr<int32_t>(),
        N, static_cast<int>(num_experts), static_cast<int>(block_size), max_pad,
        max_blks);
  } else if (topk_ids.scalar_type() == torch::kInt64) {
    fast_moe_align_block_size_1cta_kernel<int64_t><<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int64_t>(), sorted_token_ids.data_ptr<int32_t>(),
        expert_ids.data_ptr<int32_t>(), num_tokens_post_pad.data_ptr<int32_t>(),
        N, static_cast<int>(num_experts), static_cast<int>(block_size), max_pad,
        max_blks);
  } else {
    TORCH_CHECK(false,
                "fast_moe_align_block_size supports int32 or int64 topk_ids");
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fast_mhc_post_mma_h(
    torch::Tensor comb_res_mix, torch::Tensor residual_in,
    torch::Tensor post_layer_mix, torch::Tensor x_in, torch::Tensor fn) {
  TORCH_CHECK(comb_res_mix.is_cuda() && comb_res_mix.is_contiguous() &&
              comb_res_mix.scalar_type() == torch::kFloat32);
  TORCH_CHECK(residual_in.is_cuda() && residual_in.is_contiguous() &&
              residual_in.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(post_layer_mix.is_cuda() && post_layer_mix.is_contiguous() &&
              post_layer_mix.scalar_type() == torch::kFloat32);
  TORCH_CHECK(x_in.is_cuda() && x_in.is_contiguous() &&
              x_in.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(fn.is_cuda() && fn.is_contiguous() &&
              fn.scalar_type() == torch::kFloat32);
  TORCH_CHECK(residual_in.dim() == 3,
              "fast_mhc_post_mma_h expects 3D residual_in [M, 4, 4096|5120]");
  const int M = static_cast<int>(residual_in.size(0));
  const int H = static_cast<int>(residual_in.size(2));
  TORCH_CHECK(residual_in.size(1) == 4 && (H == 4096 || H == 5120),
              "fast_mhc_post_mma_h expects residual_in [M, 4, 4096|5120]");
  TORCH_CHECK(fn.dim() == 2 && fn.size(0) == 24 && fn.size(1) == 4 * H,
              "fast_mhc_post_mma_h expects fn [24, 4 * H]");
  const int sk = (H == 4096) ? 64 : 80;
  auto res_out = torch::empty_like(residual_in);
  auto yp =
      torch::empty({sk, M, 24}, comb_res_mix.options().dtype(torch::kFloat32));
  auto rp =
      torch::empty({sk, M}, comb_res_mix.options().dtype(torch::kFloat32));
  if (M == 0) {
    return {yp, rp, res_out};
  }
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  int m_tiles = (M + 15) / 16;
  if (H == 4096) {
    fast_mhc_fused_post_mma_sk64_dropin_kernel<4096, 64>
        <<<dim3(64, m_tiles), 256, 0, stream>>>(
            comb_res_mix.data_ptr<float>(),
            reinterpret_cast<const __maca_bfloat16*>(residual_in.data_ptr()),
            post_layer_mix.data_ptr<float>(),
            reinterpret_cast<const __maca_bfloat16*>(x_in.data_ptr()),
            fn.data_ptr<float>(),
            reinterpret_cast<__maca_bfloat16*>(res_out.data_ptr()),
            yp.data_ptr<float>(), rp.data_ptr<float>(), M);
  } else {
    fast_mhc_fused_post_mma_sk64_dropin_kernel<5120, 80>
        <<<dim3(80, m_tiles), 256, 0, stream>>>(
            comb_res_mix.data_ptr<float>(),
            reinterpret_cast<const __maca_bfloat16*>(residual_in.data_ptr()),
            post_layer_mix.data_ptr<float>(),
            reinterpret_cast<const __maca_bfloat16*>(x_in.data_ptr()),
            fn.data_ptr<float>(),
            reinterpret_cast<__maca_bfloat16*>(res_out.data_ptr()),
            yp.data_ptr<float>(), rp.data_ptr<float>(), M);
  }
  return {yp, rp, res_out};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fast_mhc_post_mma_sk64(
    torch::Tensor comb_res_mix, torch::Tensor residual_in,
    torch::Tensor post_layer_mix, torch::Tensor x_in, torch::Tensor fn) {
  TORCH_CHECK(residual_in.dim() == 3 && residual_in.size(2) == 4096,
              "fast_mhc_post_mma_sk64 expects H=4096 (use fast_mhc_post_mma_h "
              "for H=5120)");
  return fast_mhc_post_mma_h(comb_res_mix, residual_in, post_layer_mix, x_in,
                             fn);
}

// ---------------------------------------------------------------------------
// Wave64 Native DeepSeek-V4(.1) sqrtsoftplus + bias Top-K Router
// Single Wave64 per token, zero LDS, zero __syncthreads(), exact tie-breaking
// (smallest expert id wins). Supports E in {128, 256, 384}, topk in {3, 6}.
// ---------------------------------------------------------------------------
namespace {

template <int NUM_EXPERTS, int TOPK, int SK, typename IdType>
__global__ void __launch_bounds__(64) fast_dsv4_topk_softplus_sqrt_kernel(
    const float* __restrict__ gating_output,
    const float* __restrict__ correction_bias,
    const bool* __restrict__ is_padding,
    const int64_t* __restrict__ input_ids_i64,
    const int32_t* __restrict__ input_ids_i32,
    const float* __restrict__ bias_vl, float* __restrict__ topk_weights,
    IdType* __restrict__ topk_ids, int num_tokens, float routed_scaling_factor,
    int64_t image_sentinel_lo) {
  constexpr int PER_LANE = NUM_EXPERTS / 64;
  const int row = blockIdx.x;
  if (row >= num_tokens) return;
  const int lane = threadIdx.x;

  if (is_padding != nullptr && is_padding[row]) {
    if (lane < TOPK) {
      topk_weights[row * TOPK + lane] = 0.0f;
      topk_ids[row * TOPK + lane] = static_cast<IdType>(-1);
    }
    return;
  }

  bool use_vl = false;
  if (bias_vl != nullptr && image_sentinel_lo > 0) {
    int64_t tok = (input_ids_i64 != nullptr)
                      ? input_ids_i64[row]
                      : static_cast<int64_t>(input_ids_i32[row]);
    use_vl = (tok >= image_sentinel_lo && tok < image_sentinel_lo + 5);
  }
  const float* bptr = use_vl ? bias_vl : correction_bias;
  const int64_t sk_stride = static_cast<int64_t>(num_tokens) * NUM_EXPERTS;
  const float* gptr = gating_output + static_cast<int64_t>(row) * NUM_EXPERTS;

  float w_reg[PER_LANE];
  float cur_reg[PER_LANE];
#pragma unroll
  for (int j = 0; j < PER_LANE; ++j) {
    const int e = j * 64 + lane;
    float lg = gptr[e];
    if constexpr (SK > 1) {
#pragma unroll
      for (int s = 1; s < SK; ++s) {
        lg += gptr[s * sk_stride + e];
      }
    }
    const float sp =
        (lg > 20.0f) ? lg
                     : ((lg < -20.0f) ? __expf(lg) : __logf(1.0f + __expf(lg)));
    const float w = sqrtf(sp);
    float c = w + bptr[e];
    if (isnan(c)) c = -1e30f;
    w_reg[j] = w;
    cur_reg[j] = c;
  }

  float sel_w[TOPK];
  int sel_id[TOPK];
  float w_sum = 0.0f;

#pragma unroll
  for (int slot = 0; slot < TOPK; ++slot) {
    float best_v = -INFINITY;
    int best_e = NUM_EXPERTS;
#pragma unroll
    for (int j = 0; j < PER_LANE; ++j) {
      const int e = j * 64 + lane;
      const float v = cur_reg[j];
      if (v > best_v || (v == best_v && e < best_e)) {
        best_v = v;
        best_e = e;
      }
    }
#pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
      const float ov = __shfl_xor_sync(~0ULL, best_v, offset);
      const int oe = __shfl_xor_sync(~0ULL, best_e, offset);
      if (ov > best_v || (ov == best_v && oe < best_e)) {
        best_v = ov;
        best_e = oe;
      }
    }
    float local_w = 0.0f;
#pragma unroll
    for (int j = 0; j < PER_LANE; ++j) {
      if (j * 64 + lane == best_e) {
        local_w = w_reg[j];
        cur_reg[j] = -INFINITY;
      }
    }
    const float best_w = __shfl_sync(~0ULL, local_w, best_e & 63);
    sel_id[slot] = best_e;
    sel_w[slot] = best_w;
    w_sum += best_w;
  }

  if (lane == 0) {
    const float scale = routed_scaling_factor / ((w_sum > 0.0f) ? w_sum : 1.0f);
    float* wp = topk_weights + static_cast<int64_t>(row) * TOPK;
    IdType* ip = topk_ids + static_cast<int64_t>(row) * TOPK;
#pragma unroll
    for (int slot = 0; slot < TOPK; ++slot) {
      wp[slot] = sel_w[slot] * scale;
      ip[slot] = static_cast<IdType>(sel_id[slot]);
    }
  }
}

template <int SK>
std::tuple<torch::Tensor, torch::Tensor> launch_dsv4_topk_softplus_sqrt_impl(
    const float* logits_ptr, int num_tokens, int num_experts, int topk,
    torch::Tensor correction_bias, float routed_scaling_factor,
    bool indices_int64, c10::optional<torch::Tensor> is_padding,
    c10::optional<torch::Tensor> input_ids,
    c10::optional<torch::Tensor> bias_vl, int64_t image_sentinel_lo) {
  auto id_dtype = indices_int64 ? torch::kInt64 : torch::kInt32;
  auto topk_weights =
      torch::empty({num_tokens, topk}, correction_bias.options());
  auto topk_ids = torch::empty({num_tokens, topk},
                               correction_bias.options().dtype(id_dtype));
  if (num_tokens == 0) {
    return {topk_weights, topk_ids};
  }

  const bool* pad_ptr =
      is_padding.has_value() ? is_padding->data_ptr<bool>() : nullptr;
  const float* bvl_ptr = (bias_vl.has_value() && image_sentinel_lo > 0)
                             ? bias_vl->data_ptr<float>()
                             : nullptr;
  const int64_t* ids64_ptr = nullptr;
  const int32_t* ids32_ptr = nullptr;
  if (bvl_ptr != nullptr) {
    TORCH_CHECK(input_ids.has_value() && input_ids->is_contiguous(),
                "bias_vl requires contiguous input_ids");
    if (input_ids->dtype() == torch::kInt64) {
      ids64_ptr = input_ids->data_ptr<int64_t>();
    } else {
      ids32_ptr = input_ids->data_ptr<int32_t>();
    }
  }

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  auto launch = [&](auto e_tag, auto k_tag) {
    constexpr int E = decltype(e_tag)::value;
    constexpr int K = decltype(k_tag)::value;
    if (indices_int64) {
      fast_dsv4_topk_softplus_sqrt_kernel<E, K, SK, int64_t>
          <<<num_tokens, 64, 0, stream>>>(
              logits_ptr, correction_bias.data_ptr<float>(), pad_ptr, ids64_ptr,
              ids32_ptr, bvl_ptr, topk_weights.data_ptr<float>(),
              topk_ids.data_ptr<int64_t>(), num_tokens, routed_scaling_factor,
              image_sentinel_lo);
    } else {
      fast_dsv4_topk_softplus_sqrt_kernel<E, K, SK, int32_t>
          <<<num_tokens, 64, 0, stream>>>(
              logits_ptr, correction_bias.data_ptr<float>(), pad_ptr, ids64_ptr,
              ids32_ptr, bvl_ptr, topk_weights.data_ptr<float>(),
              topk_ids.data_ptr<int32_t>(), num_tokens, routed_scaling_factor,
              image_sentinel_lo);
    }
  };

  if (num_experts == 384 && topk == 6) {
    launch(std::integral_constant<int, 384>{},
           std::integral_constant<int, 6>{});
  } else if (num_experts == 256 && topk == 6) {
    launch(std::integral_constant<int, 256>{},
           std::integral_constant<int, 6>{});
  } else if (num_experts == 128 && topk == 3) {
    launch(std::integral_constant<int, 128>{},
           std::integral_constant<int, 3>{});
  } else {
    TORCH_CHECK(false, "unsupported (num_experts, topk)");
  }
  return {topk_weights, topk_ids};
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> fast_dsv4_topk_softplus_sqrt(
    torch::Tensor gating_output, torch::Tensor correction_bias, int topk,
    float routed_scaling_factor, bool indices_int64,
    c10::optional<torch::Tensor> is_padding,
    c10::optional<torch::Tensor> input_ids,
    c10::optional<torch::Tensor> bias_vl, int64_t image_sentinel_lo) {
  TORCH_CHECK(gating_output.is_cuda() && correction_bias.is_cuda(),
              "inputs must be CUDA");
  TORCH_CHECK(gating_output.dim() == 2 && gating_output.is_contiguous(),
              "gating_output must be contiguous 2D");
  TORCH_CHECK(gating_output.dtype() == torch::kFloat32 &&
                  correction_bias.dtype() == torch::kFloat32,
              "fp32 required");
  const int num_tokens = gating_output.size(0);
  const int num_experts = gating_output.size(1);
  TORCH_CHECK(
      correction_bias.size(0) == num_experts && correction_bias.is_contiguous(),
      "correction_bias shape mismatch");
  return launch_dsv4_topk_softplus_sqrt_impl<1>(
      gating_output.data_ptr<float>(), num_tokens, num_experts, topk,
      correction_bias, routed_scaling_factor, indices_int64, is_padding,
      input_ids, bias_vl, image_sentinel_lo);
}

std::tuple<torch::Tensor, torch::Tensor> fused_dsv4_gate_topk_softplus_sqrt(
    torch::Tensor x, torch::Tensor weight, torch::Tensor correction_bias,
    int topk, float routed_scaling_factor, bool indices_int64,
    c10::optional<torch::Tensor> is_padding,
    c10::optional<torch::Tensor> input_ids,
    c10::optional<torch::Tensor> bias_vl, int64_t image_sentinel_lo) {
  TORCH_CHECK(x.is_cuda() && weight.is_cuda() && correction_bias.is_cuda(),
              "inputs must be CUDA");
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && weight.dim() == 2 &&
                  weight.is_contiguous(),
              "x and weight must be contiguous 2D");
  TORCH_CHECK(x.dtype() == torch::kBFloat16 &&
                  weight.dtype() == torch::kBFloat16 &&
                  correction_bias.dtype() == torch::kFloat32,
              "bf16 x/weight and fp32 bias required");
  const int M = x.size(0);
  const int K = x.size(1);
  const int N = weight.size(0);
  TORCH_CHECK(weight.size(1) == K && correction_bias.size(0) == N &&
                  correction_bias.is_contiguous(),
              "shape mismatch");

  if (M >= 4 && (K % 256 == 0) && (K >= 2048)) {
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const auto* xu = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const auto* wu = reinterpret_cast<const uint16_t*>(weight.data_ptr());
    const int n_tiles = (N + 15) / 16;
    if (N >= 256) {
      constexpr int SK = 4;
      auto partial =
          torch::empty({SK, M, N}, x.options().dtype(torch::kFloat32));
      auto* pp = partial.data_ptr<float>();
      if (M <= 16) {
        fused_gate_linear_fp32_mma_v3_kernel<16, SK>
            <<<dim3(n_tiles, 1, SK), 256, 0, stream>>>(xu, wu, pp, M, N, K);
      } else {
        int m_tiles = (M + 31) / 32;
        fused_gate_linear_fp32_mma_v3_kernel<32, SK>
            <<<dim3(n_tiles, m_tiles, SK), 256, 0, stream>>>(xu, wu, pp, M, N,
                                                             K);
      }
      return launch_dsv4_topk_softplus_sqrt_impl<SK>(
          pp, M, N, topk, correction_bias, routed_scaling_factor, indices_int64,
          is_padding, input_ids, bias_vl, image_sentinel_lo);
    } else {
      constexpr int SK = 8;
      auto partial =
          torch::empty({SK, M, N}, x.options().dtype(torch::kFloat32));
      auto* pp = partial.data_ptr<float>();
      if (M <= 16) {
        fused_gate_linear_fp32_mma_v3_kernel<16, SK>
            <<<dim3(n_tiles, 1, SK), 256, 0, stream>>>(xu, wu, pp, M, N, K);
      } else {
        int m_tiles = (M + 31) / 32;
        fused_gate_linear_fp32_mma_v3_kernel<32, SK>
            <<<dim3(n_tiles, m_tiles, SK), 256, 0, stream>>>(xu, wu, pp, M, N,
                                                             K);
      }
      return launch_dsv4_topk_softplus_sqrt_impl<SK>(
          pp, M, N, topk, correction_bias, routed_scaling_factor, indices_int64,
          is_padding, input_ids, bias_vl, image_sentinel_lo);
    }
  }

  auto logits = fused_gate_linear_fp32(x, weight, 256);
  return launch_dsv4_topk_softplus_sqrt_impl<1>(
      logits.data_ptr<float>(), M, N, topk, correction_bias,
      routed_scaling_factor, indices_int64, is_padding, input_ids, bias_vl,
      image_sentinel_lo);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_gate_linear_fp32", &fused_gate_linear_fp32,
        "Fused BF16->FP32 GateLinear GEMV", py::arg("x"), py::arg("weight"),
        py::arg("block_threads") = 256);
  m.def("fused_silu_mul_clamp_int8_quant", &fused_silu_mul_clamp_int8_quant,
        "Fused SiluAndMulWithClamp + Dynamic Symmetric INT8 Quant",
        py::arg("gate_up"), py::arg("limit"), py::arg("block_threads") = 256);
  m.def("fused_rmsnorm_int8_quant", &fused_rmsnorm_int8_quant,
        "Fused RMSNorm + Dynamic Symmetric INT8 Quant", py::arg("x"),
        py::arg("weight"), py::arg("eps"), py::arg("block_threads") = 256);
  m.def("fused_add_rmsnorm_int8_quant", &fused_add_rmsnorm_int8_quant,
        "Fused Residual Add + RMSNorm + Dynamic Symmetric INT8 Quant (3-in-1)",
        py::arg("x"), py::arg("residual"), py::arg("weight"), py::arg("eps"));
  m.def("skinny_bf16_gemm", &skinny_bf16_gemm,
        "Wave64 Skinny BF16 GEMV (M<=4) with optional fused bias + residual",
        py::arg("x"), py::arg("weight"), py::arg("bias") = py::none(),
        py::arg("residual") = py::none());
  m.def("skinny_w8a8_gemm", &skinny_w8a8_gemm,
        "Wave64 Skinny W8A8 INT8 GEMV (M<=4) with optional fused bias + "
        "residual",
        py::arg("x_i8"), py::arg("w_i8"), py::arg("x_scale"),
        py::arg("w_scale"), py::arg("bias") = py::none(),
        py::arg("residual") = py::none());
  m.def("rmsnorm_bf16", &rmsnorm_bf16, "C550 Wave64 RMSNorm (BF16)",
        py::arg("x"), py::arg("weight"), py::arg("eps"),
        py::arg("block_threads") = 256);
  m.def("fused_add_rmsnorm_bf16", &fused_add_rmsnorm_bf16,
        "C550 Wave64 Fused Add + RMSNorm (BF16, in-place)", py::arg("x"),
        py::arg("residual"), py::arg("weight"), py::arg("eps"),
        py::arg("block_threads") = 256);
  m.def("silu_and_mul_bf16", &silu_and_mul_bf16,
        "C550 Wave64 SiluAndMul (BF16)", py::arg("gate_up"),
        py::arg("block_threads") = 256);
  m.def("sparse_mla_int8_decode", &sparse_mla_int8_decode,
        "Native H=8/16 INT8 656B KV Sparse MLA (BF16 or Hybrid INT8-QKt MMA)",
        py::arg("q"), py::arg("kv_cache"), py::arg("topk_indices"),
        py::arg("softmax_scale"), py::arg("num_splits_override") = 0,
        py::arg("use_nope_fast") = false, py::arg("use_i8_q_mma") = false,
        py::arg("shared_indices") = false);
  m.def("fast_moe_align_block_size", &fast_moe_align_block_size,
        "Single-CTA Wave64 Fast MoE Align Block Size", py::arg("topk_ids"),
        py::arg("num_experts"), py::arg("block_size"),
        py::arg("sorted_token_ids"), py::arg("expert_ids"),
        py::arg("num_tokens_post_pad"));
  m.def("fast_mhc_post_mma_sk64", &fast_mhc_post_mma_sk64,
        "Fused mHC Post+Sqrsum+MMA Prenorm (H=4096, SK=64)",
        py::arg("comb_res_mix"), py::arg("residual_in"),
        py::arg("post_layer_mix"), py::arg("x_in"), py::arg("fn"));
  m.def("fast_mhc_post_mma_h", &fast_mhc_post_mma_h,
        "Fused mHC Post+Sqrsum+MMA Prenorm (H=4096 SK=64 / H=5120 SK=80)",
        py::arg("comb_res_mix"), py::arg("residual_in"),
        py::arg("post_layer_mix"), py::arg("x_in"), py::arg("fn"));
  m.def("fast_dsv4_topk_softplus_sqrt", &fast_dsv4_topk_softplus_sqrt,
        "Wave64 DeepSeek-V4(.1) sqrtsoftplus+bias Top-K Router",
        py::arg("gating_output"), py::arg("correction_bias"), py::arg("topk"),
        py::arg("routed_scaling_factor"), py::arg("indices_int64"),
        py::arg("is_padding") = py::none(), py::arg("input_ids") = py::none(),
        py::arg("bias_vl") = py::none(), py::arg("image_sentinel_lo") = 0);
  m.def("fused_dsv4_gate_topk_softplus_sqrt",
        &fused_dsv4_gate_topk_softplus_sqrt,
        "Fused Wave64 GateLinear MMA + Split-K Reduce + sqrtsoftplus Top-K",
        py::arg("x"), py::arg("weight"), py::arg("correction_bias"),
        py::arg("topk"), py::arg("routed_scaling_factor"),
        py::arg("indices_int64"), py::arg("is_padding") = py::none(),
        py::arg("input_ids") = py::none(), py::arg("bias_vl") = py::none(),
        py::arg("image_sentinel_lo") = 0);
}
