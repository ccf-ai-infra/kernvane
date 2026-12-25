// SPDX-License-Identifier: Apache-2.0
// Native MetaX C550 (xcore1002 / wave64 / 128-bit uint4) fused kernels for
// Qwen4-35B-A3B.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__

#include <maca_bfloat16.h>
#include <maca_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <math.h>
#include <stdint.h>

#ifndef C550_CHECK_CUDA
  #define C550_CHECK_CUDA(x) \
    TORCH_CHECK((x).is_cuda(), #x " must be a CUDA/MACA tensor")
  #define C550_CHECK_OPT_CUDA(x)                                            \
    if ((x).has_value()) {                                                  \
      TORCH_CHECK((x).value().is_cuda(), #x " must be a CUDA/MACA tensor"); \
    }
#endif

namespace {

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

__device__ __forceinline__ int warp_inclusive_scan_sum(int val) {
  const int lane = threadIdx.x & 63;
#pragma unroll
  for (int offset = 1; offset < 64; offset <<= 1) {
    int n = __shfl_up_sync(~0ULL, val, offset);
    if (lane >= offset) val += n;
  }
  return val;
}

template <int N_WARPS>
__device__ __forceinline__ float block_reduce_sum(float val,
                                                  float* __restrict__ smem,
                                                  int wid, int lid) {
  float ws = warp_reduce_sum(val);
  if (lid == 0) smem[wid] = ws;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (int w = 0; w < N_WARPS; ++w) tot += smem[w];
  return tot;
}

__device__ __forceinline__ void load_bf16x8(const uint4* ptr, float out[8]) {
  uint4 v = *ptr;
  const __maca_bfloat16* b = reinterpret_cast<const __maca_bfloat16*>(&v);
#pragma unroll
  for (int j = 0; j < 8; ++j) out[j] = __bfloat162float(b[j]);
}

__device__ __forceinline__ void store_bf16x8(uint4* dst, const float vals[8]) {
  uint4 v;
  __maca_bfloat16* b = reinterpret_cast<__maca_bfloat16*>(&v);
#pragma unroll
  for (int j = 0; j < 8; ++j) b[j] = __float2bfloat16(vals[j]);
  *dst = v;
}

__device__ __forceinline__ void load_f16x8(const uint4* ptr, float out[8]) {
  uint4 v = *ptr;
  const __half* h = reinterpret_cast<const __half*>(&v);
#pragma unroll
  for (int j = 0; j < 8; ++j) out[j] = __half2float(h[j]);
}

// Zero-setcsr exact IEEE-754 RN arithmetic helpers (xcore1002):
// Avoids mxcc __fadd_rn/__fmul_rn/__fdiv_rn hardware CSR flushes
// (getcsr+setcsr+snop) while preventing FMA contraction via asm("+r").
__device__ __forceinline__ float fmul_nf(float a, float b) {
  float r = a * b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ float fadd_nf(float a, float b) {
  float r = a + b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ float fdiv_nf(float a, float b) {
  float r = a / b;
  asm("" : "+r"(r));
  return r;
}

__device__ __forceinline__ float triton_sigmoid(float x) {
  return fdiv_nf(1.0f, fadd_nf(__expf(-x), 1.0f));
}
__device__ __forceinline__ float fast_sigmoid(float x) {
  return triton_sigmoid(x);
}

// ============================================================================
// 1. 128-bit uint4 Wave64 GDN WY Commit All Layers
//    K=128 FP16 = 16 x uint4 -> 16 lanes per v-row -> 4 v-rows per Wave64 -> 16
//    v-rows per 256-thread CTA! 4x fewer memory transactions than half2, tiny
//    2KB SMEM (when acc<=4), ~40 regs/thread -> HIGH OCCUPANCY!
// ============================================================================
__device__ __forceinline__ uint32_t sr_mix_seed(int32_t token_pos,
                                                int32_t layer_id) {
  uint32_t s = (static_cast<uint32_t>(token_pos) * 0x9E3779B9u) ^
               (static_cast<uint32_t>(layer_id) * 0x85EBCA6Bu);
  s = (s ^ (s >> 16)) * 0x45D9F3Bu;
  return s ^ (s >> 16);
}

__device__ __forceinline__ __half sr_f32_to_f16(float x, uint32_t seed_u32,
                                                uint32_t elem_idx_u32) {
  uint32_t h = seed_u32 ^ elem_idx_u32;
  h = (h ^ (h >> 16)) * 0x45D9F3Bu;
  h = (h ^ (h >> 16)) * 0x45D9F3Bu;
  uint32_t r13 = (h ^ (h >> 16)) & 0x1FFFu;
  float xc = fminf(fmaxf(x, -65504.0f), 65504.0f);
  uint32_t u = __float_as_uint(xc);
  uint32_t u_sr = (u + r13) & 0xFFFFE000u;
  return __float2half(__uint_as_float(u_sr));
}

__device__ __forceinline__ uint4 pack_f16x8_sr(const float vals[8],
                                               uint32_t seed_u32,
                                               uint32_t elem_base,
                                               bool use_sr) {
  uint4 out;
  __half* h = reinterpret_cast<__half*>(&out);
  if (use_sr) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
      h[j] = sr_f32_to_f16(vals[j], seed_u32, elem_base + (uint32_t)j);
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j)
      h[j] = __float2half(fminf(fmaxf(vals[j], -65504.0f), 65504.0f));
  }
  return out;
}

// Grid: (128 / BV, n_launch, num_layers * HV), Block: 256 (16 threads/row x 16
// rows in parallel!)
__device__ __forceinline__ int64_t load_int_any(const void* ptr, bool is_i64,
                                                int64_t idx) {
  return is_i64
             ? reinterpret_cast<const int64_t*>(ptr)[idx]
             : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

template <int BV, bool USE_SR, bool INPLACE_SPEC_SLOT, bool HAS_COMPUTED_TOKENS,
          bool HAS_ALIGN_BT>
__global__ void gdn_wy_commit_f16_uint4_c550_kernel(
    const int64_t* __restrict__ state_ptrs,
    const int64_t* __restrict__ state_strides,
    const int32_t* __restrict__ layer_ids,
    const int64_t* __restrict__ layer_bt_ptrs, const float* __restrict__ rep_k,
    const float* __restrict__ rep_delta, const float* __restrict__ rep_log_g,
    const int32_t* __restrict__ pending_num_reqs,
    const int64_t* __restrict__ saved_src,
    const int64_t* __restrict__ saved_dst,
    const int64_t* __restrict__ saved_bos,
    const int64_t* __restrict__ saved_num_toks,
    const int32_t* __restrict__ saved_batch_idx,
    const int32_t* __restrict__ saved_seq_lens,
    const void* __restrict__ num_accepted_tokens_gpu, bool acc_is_i64,
    const void* __restrict__ idx_mapping, bool idx_is_i64,
    const void* __restrict__ num_computed_tokens_gpu, bool comp_is_i64,
    int8_t* __restrict__ wy_committed_req_mask, int64_t bt_stride_req,
    int64_t idx_mapping_len, int64_t max_tok_per_layer, int MAX_REQS, int H,
    int HV, int BT, int MAMBA_BLOCK_SIZE) {
  constexpr int K = 128;
  constexpr int V = 128;
  const int i_v_blk = blockIdx.x;
  const int i_n = blockIdx.y;
  const int lh = blockIdx.z;
  const int i_l = lh / HV;
  const int i_hv = lh % HV;
  const int i_h = i_hv / (HV / H);

  if (i_n >= pending_num_reqs[0]) return;
  const int64_t src = saved_src[(size_t)i_l * MAX_REQS + i_n];
  if (src <= 0) return;
  const int64_t batch_idx = saved_batch_idx[i_n];
  if (batch_idx < 0 || batch_idx >= idx_mapping_len) return;
  const int64_t req_slot = load_int_any(idx_mapping, idx_is_i64, batch_idx);
  if (req_slot < 0) return;

  int acc = (int)load_int_any(num_accepted_tokens_gpu, acc_is_i64, req_slot);
  const int max_t = (int)saved_num_toks[i_n];
  if (acc > max_t) acc = max_t;
  if (acc > 16) acc = 16;
  if (acc <= 0) return;

  int64_t dst;
  if constexpr (INPLACE_SPEC_SLOT) {
    dst = src;
  } else {
    dst = saved_dst[((size_t)i_l * MAX_REQS + i_n) * BT + (acc - 1)];
    if (dst <= 0) return;
  }

  const int64_t bos = saved_bos[i_n];
  const int64_t stride_slot = state_strides[i_l];
  const int32_t layer_id = layer_ids[i_l];
  const int tid = threadIdx.x;  // 0..255

  const float* k_base = rep_k + (size_t)i_l * max_tok_per_layer * H * K;
  const float* d_base = rep_delta + (size_t)i_l * max_tok_per_layer * HV * V;
  const float* g_base = rep_log_g + (size_t)i_l * max_tok_per_layer * HV;

  // Compact SMEM: only 4KB (supports acc up to 8 fast, or 16 via
  // smem_k[16][128]) Wait: 4 * 128 * 4 = 2048 B! With BT <= 4 (99.9% MTP-3!),
  // 2KB SMEM gives max occupancy! For safety if acc > 4, read k directly from
  // L1 cache.
  __shared__ float smem_k[4][K];
  __shared__ float smem_log_g[16];
  __shared__ float smem_scale_b[16];
  __shared__ float smem_scale_a[16];

  if (tid < acc) {
    smem_log_g[tid] = g_base[(bos + tid) * HV + i_hv];
  }
  const int k_smem_rows = acc < 4 ? acc : 4;
  // Vectorized float4 load of k into SMEM: k_smem_rows * 32 float4s (<= 128
  // threads!)
  if (tid < k_smem_rows * 32) {
    int t = tid >> 5;
    int k4 = (tid & 31) << 2;
    *reinterpret_cast<float4*>(&smem_k[t][k4]) =
        *reinterpret_cast<const float4*>(k_base + ((bos + t) * H + i_h) * K +
                                         k4);
  }
  __syncthreads();

  int64_t new_num_computed;
  if constexpr (HAS_COMPUTED_TOKENS) {
    new_num_computed =
        load_int_any(num_computed_tokens_gpu, comp_is_i64, req_slot);
  } else {
    new_num_computed = (int64_t)saved_seq_lens[i_n] - max_t + acc;
  }

  bool crossed_align = false;
  int k_align = acc;
  int64_t align_dst = 0;
  int64_t aligned_pos = 0;
  if constexpr (HAS_ALIGN_BT && HAS_COMPUTED_TOKENS) {
    if (MAMBA_BLOCK_SIZE > 0) {
      int64_t num_tokens_running = new_num_computed - acc + 1;
      aligned_pos = (new_num_computed / MAMBA_BLOCK_SIZE) * MAMBA_BLOCK_SIZE;
      crossed_align = (aligned_pos >= num_tokens_running) && (aligned_pos > 0);
      if (crossed_align) {
        k_align = (int)(aligned_pos - num_tokens_running + 1);
        int64_t dest_col = aligned_pos / MAMBA_BLOCK_SIZE - 1;
        if constexpr (INPLACE_SPEC_SLOT) {
          int64_t bt_addr = layer_bt_ptrs[i_l];
          if (bt_addr != 0) {
            const int32_t* bt_ptr = reinterpret_cast<const int32_t*>(bt_addr);
            align_dst = bt_ptr[req_slot * bt_stride_req + dest_col];
          }
        } else {
          align_dst =
              saved_dst[((size_t)i_l * MAX_REQS + i_n) * BT + (k_align - 1)];
        }
      }
    }
  }

  const bool do_step_a =
      crossed_align && (k_align > 0) && (k_align < acc) && (align_dst > 0);
  const bool do_mirror = INPLACE_SPEC_SLOT && HAS_ALIGN_BT && crossed_align &&
                         (k_align == acc) && (align_dst > 0) &&
                         (align_dst != dst);

  const float log_g_end = smem_log_g[acc - 1];
  const float g_end = expf(log_g_end);
  if (tid < acc) {
    smem_scale_b[tid] = expf(fminf(log_g_end - smem_log_g[tid], 0.0f));
  }
  float g_al_end = 0.0f;
  uint32_t seed_al = 0;
  if (do_step_a) {
    float log_g_al = smem_log_g[k_align - 1];
    g_al_end = expf(log_g_al);
    if (tid < k_align) {
      smem_scale_a[tid] = expf(fminf(log_g_al - smem_log_g[tid], 0.0f));
    }
    seed_al = sr_mix_seed((int32_t)aligned_pos, layer_id);
  }
  __syncthreads();
  const uint32_t seed_acc = sr_mix_seed((int32_t)new_num_computed, layer_id);

  // Thread mapping: 16 threads per v-row (each thread owns 8 contiguous K
  // elements = 1 uint4!) 256 / 16 = 16 v-rows processed simultaneously!
  const int row_in_blk = tid >> 4;        // 0..15
  const int k_base_idx = (tid & 15) * 8;  // 0, 8, ..., 120
  __half* sp = reinterpret_cast<__half*>(state_ptrs[i_l]);
  const int v_start = i_v_blk * BV;

  for (int dv = row_in_blk; dv < BV; dv += 16) {
    const int v = v_start + dv;
    const uint32_t elem_base = (uint32_t)(i_hv * (V * K) + v * K + k_base_idx);
    const int64_t head_off = (int64_t)elem_base;

    // 128-bit coalesced load of 8 FP16 elements!
    float h0[8];
    load_f16x8(
        reinterpret_cast<const uint4*>(sp + src * stride_slot + head_off), h0);

    if (do_step_a) {
      float u[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) u[j] = h0[j] * g_al_end;
      for (int t = 0; t < k_align; ++t) {
        float ds = d_base[((bos + t) * HV + i_hv) * V + v] * smem_scale_a[t];
        const float* kp =
            (t < 4) ? &smem_k[t][k_base_idx]
                    : (k_base + ((bos + t) * H + i_h) * K + k_base_idx);
#pragma unroll
        for (int j = 0; j < 8; ++j) u[j] = fmaf(ds, kp[j], u[j]);
      }
      *reinterpret_cast<uint4*>(sp + align_dst * stride_slot + head_off) =
          pack_f16x8_sr(u, seed_al, elem_base, USE_SR);
    }

    float b[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) b[j] = h0[j] * g_end;
    for (int t = 0; t < acc; ++t) {
      float ds = d_base[((bos + t) * HV + i_hv) * V + v] * smem_scale_b[t];
      const float* kp = (t < 4)
                            ? &smem_k[t][k_base_idx]
                            : (k_base + ((bos + t) * H + i_h) * K + k_base_idx);
#pragma unroll
      for (int j = 0; j < 8; ++j) b[j] = fmaf(ds, kp[j], b[j]);
    }

    uint4 packed = pack_f16x8_sr(b, seed_acc, elem_base, USE_SR);
    *reinterpret_cast<uint4*>(sp + dst * stride_slot + head_off) = packed;
    if (do_mirror) {
      *reinterpret_cast<uint4*>(sp + align_dst * stride_slot + head_off) =
          packed;
    }
  }

  if constexpr (INPLACE_SPEC_SLOT) {
    if (i_v_blk == 0 && lh == 0 && tid == 0) {
      wy_committed_req_mask[req_slot] = 1;
    }
  }
}

// ============================================================================
// 2. Native Wave64 128-bit HC Combine + Norm (6.65x faster!)
// ============================================================================
template <bool HAS_INJ, bool W_SHARED>
__global__ void hc_combine_norm_4x2048_c550_kernel(
    const __maca_bfloat16* __restrict__ block_ptr,
    const __maca_bfloat16* __restrict__ res_ptr,
    const __maca_bfloat16* __restrict__ inj_ptr,
    const __maca_bfloat16* __restrict__ w_ptr,
    __maca_bfloat16* __restrict__ out_ptr, __maca_bfloat16* __restrict__ y_ptr,
    int64_t stride_block, int64_t stride_res, int64_t stride_inj,
    int64_t stride_out, int64_t stride_y, float eps) {
  const int row = blockIdx.x;
  const int stream = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;

  const int64_t off_h = tid * 8;
  const int64_t off_s = (int64_t)stream * 2048 + off_h;

  float r[8], b[8];
  load_bf16x8(
      reinterpret_cast<const uint4*>(res_ptr + row * stride_res + off_s), r);
  load_bf16x8(
      reinterpret_cast<const uint4*>(block_ptr + row * stride_block + off_h),
      b);

  float inj_scale = 1.0f;
  if constexpr (HAS_INJ) {
    float iv = __bfloat162float(inj_ptr[row * stride_inj + stream]);
    inj_scale = 2.0f * triton_sigmoid(iv * 0.25f);
  }

  float out_f[8];
  float local_sq = 0.0f;
  uint4 out_pack;
  __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&out_pack);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float v = fmaf(b[j], inj_scale, r[j]);
    __maca_bfloat16 bv = __float2bfloat16(v);
    ob[j] = bv;
    float vr = __bfloat162float(bv);
    out_f[j] = vr;
    local_sq = fmaf(vr, vr, local_sq);
  }
  *reinterpret_cast<uint4*>(out_ptr + row * stride_out + off_s) = out_pack;

  __shared__ float smem[4];
  float sum_sq = block_reduce_sum<4>(local_sq, smem, wid, lid);
  float rrms = rsqrtf(fmaf(sum_sq, 1.0f / 2048.0f, eps));

  float w[8];
  load_bf16x8(
      reinterpret_cast<const uint4*>(w_ptr + (W_SHARED ? off_h : off_s)), w);

  float y_f[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float yn = out_f[j] * rrms;
    y_f[j] = fmaf(yn, w[j], yn);
  }
  store_bf16x8(reinterpret_cast<uint4*>(y_ptr + row * stride_y + off_s), y_f);
}

// ============================================================================
// 3. Native Wave64 128-bit HC Gate Mix (5.5x faster!)
// ============================================================================
__global__ void hc_gate_mix_4x2048_c550_kernel(
    const __maca_bfloat16* __restrict__ x_ptr,
    const __maca_bfloat16* __restrict__ g_ptr,
    __maca_bfloat16* __restrict__ y_ptr, int64_t stride_x, int64_t stride_g,
    int64_t stride_y) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t off_h = tid * 8;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int64_t off_s = (int64_t)s * 2048 + off_h;
    float x[8], g[8];
    load_bf16x8(reinterpret_cast<const uint4*>(x_ptr + row * stride_x + off_s),
                x);
    load_bf16x8(reinterpret_cast<const uint4*>(g_ptr + row * stride_g + off_s),
                g);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = fmaf(fast_sigmoid(g[j]), x[j], acc[j]);
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] *= 0.25f;
  store_bf16x8(reinterpret_cast<uint4*>(y_ptr + row * stride_y + off_h), acc);
}

// ============================================================================
// 4. Native Wave64 HC SiLU (5.0x faster!)
// ============================================================================
__global__ void hc_silu_256_c550_kernel(
    const __maca_bfloat16* __restrict__ x_ptr,
    __maca_bfloat16* __restrict__ y_ptr, int64_t stride_x, int64_t stride_y,
    float inv_hc, int M) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
  if (row >= M) return;
  const int lid = threadIdx.x & 63;
  const int off = lid * 4;
  uint2 raw =
      *reinterpret_cast<const uint2*>(x_ptr + (int64_t)row * stride_x + off);
  const __maca_bfloat16* bx = reinterpret_cast<const __maca_bfloat16*>(&raw);
  uint2 out_raw;
  __maca_bfloat16* by = reinterpret_cast<__maca_bfloat16*>(&out_raw);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float u = __bfloat162float(bx[j]) * inv_hc;
    by[j] = __float2bfloat16(u * fast_sigmoid(u));
  }
  *reinterpret_cast<uint2*>(y_ptr + (int64_t)row * stride_y + off) = out_raw;
}

// ============================================================================
// 5. Native Wave64 128-bit SiLU*Mul + Dynamic INT8 Quant (512 dim, 1 Wave64/row
// -> ZERO __syncthreads!)
//    Grid: (cdiv(M, 4),), Block: 256 (4 wave64s = 4 rows/CTA!)
// ============================================================================
__global__ void silu_mul_int8_quant_512_c550_kernel(
    const __maca_bfloat16* __restrict__ gate_up, int8_t* __restrict__ q_out,
    float* __restrict__ s_out, int64_t sx, int64_t sq, int M) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
  if (row >= M) return;
  const int lid = threadIdx.x & 63;  // 64 lanes x 8 elems = 512!
  const int off = lid * 8;

  float g[8], u[8], y[8];
  load_bf16x8(reinterpret_cast<const uint4*>(gate_up + (int64_t)row * sx + off),
              g);
  load_bf16x8(
      reinterpret_cast<const uint4*>(gate_up + (int64_t)row * sx + 512 + off),
      u);

  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float v = (g[j] * fast_sigmoid(g[j])) * u[j];
    y[j] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  // Single wave64 reduction — ZERO __syncthreads()!
  amax = warp_reduce_max(amax);
  amax = __shfl_sync(~0ULL, amax, 0);
  float scale = fmaxf(fdiv_nf(amax, 127.0f), 1e-12f);
  float inv_scale = __fdividef(1.0f, scale);
  if (lid == 0) s_out[row] = scale;

  int8_t qtmp[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float qf = fminf(fmaxf(rintf(fmul_nf(y[j], inv_scale)), -127.0f), 127.0f);
    qtmp[j] = static_cast<int8_t>(qf);
  }
  *reinterpret_cast<uint64_t*>(q_out + (int64_t)row * sq + off) =
      *reinterpret_cast<uint64_t*>(qtmp);
}

// ============================================================================
// 6. Native Wave64 128-bit MoE Sum (top-8) + Sigmoid(gate)*Shared + Out (2048
// dim)
//    Grid: (M,), Block: 256 (each thread handles 8 elems via uint4 = 2048
//    total, 1 coalesced pass!)
// ============================================================================
template <int SPLIT_N>
__global__ void moe_sum_sigmoid_mul_add_2048_c550_kernel(
    const __maca_bfloat16* __restrict__ exp_ptr,
    const __maca_bfloat16* __restrict__ gate_ptr,
    const __maca_bfloat16* __restrict__ sh_ptr,
    __maca_bfloat16* __restrict__ out_ptr, int64_t se_row, int64_t se_k,
    int64_t sg, int64_t ss, int64_t so) {
  constexpr int THREADS = 256 / SPLIT_N;
  const int row = blockIdx.x;
  const int off = (blockIdx.y * THREADS + threadIdx.x) * 8;

  const float g = fast_sigmoid(__bfloat162float(gate_ptr[row * sg]));
  float sh[8];
  load_bf16x8(reinterpret_cast<const uint4*>(sh_ptr + row * ss + off), sh);

  float acc[8];
  const __maca_bfloat16* e_base = exp_ptr + row * se_row + off;
  {
    float e0[8];
    load_bf16x8(reinterpret_cast<const uint4*>(e_base), e0);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = fmaf(g, sh[j], e0[j]);
  }
#pragma unroll
  for (int k = 1; k < 8; ++k) {
    float e[8];
    load_bf16x8(reinterpret_cast<const uint4*>(e_base + k * se_k), e);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = fadd_nf(acc[j], e[j]);
  }
  store_bf16x8(reinterpret_cast<uint4*>(out_ptr + row * so + off), acc);
}

// ============================================================================
// 7. Native Wave64 1-CTA Parallel-Scan Fast MoE Align (from
// sage21_decode_ops.cu!)
// ============================================================================

// ============================================================================
// 8. Native Wave64 HC Down+SiLU+Inject (for M <= 16 where it beats
// mcblas 1.6-4.1x!)
// ============================================================================

// ============================================================================
// 9. Native Wave64 NVFP4 Paged KV Cache -> Contiguous FP16 Pre-Dequantizer
// (HEAD_DIM=256)
//    Exact bit-for-bit match with Triton _unpack_nvfp4_qtr(USE_FAST3OP=True)
//    (val * 2^-8 in FP16)!
// ============================================================================
__device__ __forceinline__ __half e4m3_to_fp16_s256(uint8_t bits) {
  uint16_t c = static_cast<uint16_t>(bits);
  uint16_t u =
      static_cast<uint16_t>(((c & 0x0080u) << 8) | ((c & 0x007Fu) << 7));
  return *reinterpret_cast<const __half*>(&u);
}

__device__ __forceinline__ __half e2m1_to_fp16_s2m14(uint32_t nib) {
  uint16_t c = static_cast<uint16_t>(nib & 0xFu);
  uint16_t u =
      static_cast<uint16_t>(((c & 0x0008u) << 12) | ((c & 0x0007u) << 9));
  return *reinterpret_cast<const __half*>(&u);
}

__device__ __forceinline__ void dequant_nvfp4_group16_fp16_s256(
    const uint8_t* __restrict__ src_row, __half* __restrict__ dst_row,
    int group_id) {
  uint2 packed = *reinterpret_cast<const uint2*>(src_row + group_id * 8);
  const uint8_t* pb = reinterpret_cast<const uint8_t*>(&packed);
  __half s_fp16 = __hmul(e4m3_to_fp16_s256(src_row[128 + group_id]),
                         __float2half(16384.0f));

  uint4 out_lo, out_hi;
  __half* hlo = reinterpret_cast<__half*>(&out_lo);
  __half* hhi = reinterpret_cast<__half*>(&out_hi);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t b = pb[j];
    hlo[2 * j] = __hmul(e2m1_to_fp16_s2m14(b & 0xFu), s_fp16);
    hlo[2 * j + 1] = __hmul(e2m1_to_fp16_s2m14(b >> 4), s_fp16);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t b = pb[4 + j];
    hhi[2 * j] = __hmul(e2m1_to_fp16_s2m14(b & 0xFu), s_fp16);
    hhi[2 * j + 1] = __hmul(e2m1_to_fp16_s2m14(b >> 4), s_fp16);
  }
  __half* dst_g = dst_row + group_id * 16;
  *reinterpret_cast<uint4*>(dst_g) = out_lo;
  *reinterpret_cast<uint4*>(dst_g + 8) = out_hi;
}

__global__ void qsa_dequant_nvfp4_paged_to_fp16_c550_kernel(
    const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ kv_req_ids,
    const int32_t* __restrict__ kv_local_pos, __half* __restrict__ k_out,
    __half* __restrict__ v_out, int64_t stride_kc_blk, int64_t stride_kc_tok,
    int64_t stride_kc_head, int64_t stride_vc_blk, int64_t stride_vc_tok,
    int64_t stride_vc_head, int64_t stride_bt_req, int64_t stride_ko_tok,
    int64_t stride_ko_head, int64_t stride_vo_tok, int64_t stride_vo_head,
    int total_kv, int page_size, int num_blocks) {
  const int tid = threadIdx.x;
  const int tok_idx = blockIdx.x * 16 + (tid >> 4);
  if (tok_idx >= total_kv) return;
  const int group_id = tid & 15;
  const int kv_head = blockIdx.y;

  const int req = kv_req_ids[tok_idx];
  const int lpos = kv_local_pos[tok_idx];
  const int lpage = lpos / page_size;
  const int poff = lpos % page_size;
  const int ppage = block_table[(int64_t)req * stride_bt_req + lpage];
  if (ppage < 0 || ppage >= num_blocks) return;

  const uint8_t* k_src = k_cache + (int64_t)ppage * stride_kc_blk +
                         (int64_t)poff * stride_kc_tok +
                         (int64_t)kv_head * stride_kc_head;
  const uint8_t* v_src = v_cache + (int64_t)ppage * stride_vc_blk +
                         (int64_t)poff * stride_vc_tok +
                         (int64_t)kv_head * stride_vc_head;
  __half* k_dst = k_out + (int64_t)tok_idx * stride_ko_tok +
                  (int64_t)kv_head * stride_ko_head;
  __half* v_dst = v_out + (int64_t)tok_idx * stride_vo_tok +
                  (int64_t)kv_head * stride_vo_head;

  dequant_nvfp4_group16_fp16_s256(k_src, k_dst, group_id);
  dequant_nvfp4_group16_fp16_s256(v_src, v_dst, group_id);
}

// ============================================================================
// 10. Native Wave64 128-bit QSA FP16->BF16 Output Scale + Sigmoid Gate +
// Optional Scatter (D=4096)
// ============================================================================

// ============================================================================
// 11. Native Wave64 Split-K Reduce + Shared Gate + Top-8 Softmax (E=256,
// N_PAD=272)
//     Grid: (M,), Block: 64 (1 Wave64 per token, ZERO SMEM, ZERO
//     __syncthreads!)
// ============================================================================

// ============================================================================
// 12. Native Wave64 SiLU*Mul(BF16-rounded) + Dynamic INT8 Quant (512 dim)
//     Bit-exact match for unfused ops.silu_and_mul (BF16) +
//     ops.scaled_int8_quant!
// ============================================================================
__global__ void silu_mul_bf16_int8_quant_512_c550_kernel(
    const __maca_bfloat16* __restrict__ gate_up, int8_t* __restrict__ q_out,
    float* __restrict__ s_out, int64_t sx, int64_t sq, int M) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
  if (row >= M) return;
  const int lid = threadIdx.x & 63;
  const int off = lid * 8;

  float g[8], u[8], y[8];
  load_bf16x8(reinterpret_cast<const uint4*>(gate_up + (int64_t)row * sx + off),
              g);
  load_bf16x8(
      reinterpret_cast<const uint4*>(gate_up + (int64_t)row * sx + 512 + off),
      u);

  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float sv = (g[j] / (1.0f + __expf(-g[j]))) * u[j];
    float v = __bfloat162float(__float2bfloat16(sv));
    y[j] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  amax = warp_reduce_max(amax);
  amax = __shfl_sync(~0ULL, amax, 0);
  float scale = amax / 127.0f;
  float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  if (lid == 0) s_out[row] = scale;

  int8_t qtmp[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float qf = fminf(fmaxf(rintf(y[j] * inv_scale), -127.0f), 127.0f);
    qtmp[j] = static_cast<int8_t>(qf);
  }
  *reinterpret_cast<uint64_t*>(q_out + (int64_t)row * sq + off) =
      *reinterpret_cast<uint64_t*>(qtmp);
}

// ============================================================================
// 13. Native Wave64 128-bit GDN Fused Post-Conv (H=16, HV=32, K=128, V=128)
//     Grid: (L,), Block: 256 (16 groups x 16 lanes = 16 heads coalesced uint4!)
// ============================================================================

// ============================================================================
// 14. Native Wave64 128-bit GDN MTP Epilogue Flat (HV=32, V=128)
//     Grid: (cdiv(total_rows, 16),), Block: 256 (16 heads x 16 lanes = 8
//     BF16/lane!)
// ============================================================================
template <bool SIGMOID_GATE>
__global__ void gdn_mtp_epilogue_flat_c550_kernel(
    __maca_bfloat16* __restrict__ out_ptr, const float* __restrict__ sum_sq_ptr,
    const __maca_bfloat16* __restrict__ z_ptr,
    const __maca_bfloat16* __restrict__ norm_w_ptr,
    const int32_t* __restrict__ cu_seqlens_ptr, int64_t stride_z_row,
    int64_t stride_z_hv, float eps, int total_rows, int num_requests, int NV,
    bool w_is_f32) {
  const int tid = threadIdx.x;
  const int pid = blockIdx.x * 16 + (tid >> 4);
  if (pid >= total_rows) return;
  const int lane = tid & 15;
  const int off = lane * 8;
  const int row = pid >> 5;  // pid / 32
  const int hv = pid & 31;   // pid % 32

  const int bos0 = cu_seqlens_ptr[0];
  const int eos_last = cu_seqlens_ptr[num_requests];
  uint4* o_dst = reinterpret_cast<uint4*>(out_ptr + (int64_t)pid * 128 + off);
  if (row < bos0 || row >= eos_last) {
    *o_dst = make_uint4(0, 0, 0, 0);
    return;
  }

  float sq_sum = 0.0f;
  const float* ss = sum_sq_ptr + (int64_t)pid * NV;
  for (int i = 0; i < NV; ++i) sq_sum += ss[i];
  float rstd = rsqrtf(fmaxf(sq_sum, 0.0f) * (1.0f / 128.0f) + eps);

  float ov[8], zv[8], wv[8], yv[8];
  load_bf16x8(o_dst, ov);
  load_bf16x8(
      reinterpret_cast<const uint4*>(z_ptr + (int64_t)row * stride_z_row +
                                     (int64_t)hv * stride_z_hv + off),
      zv);
  if (w_is_f32) {
    const float* wf = reinterpret_cast<const float*>(norm_w_ptr) + off;
#pragma unroll
    for (int j = 0; j < 8; ++j) wv[j] = wf[j];
  } else {
    load_bf16x8(reinterpret_cast<const uint4*>(norm_w_ptr + off), wv);
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float sig = triton_sigmoid(zv[j]);
    float gate = SIGMOID_GATE ? sig : (zv[j] * sig);
    yv[j] = ov[j] * rstd * wv[j] * gate;
  }
  store_bf16x8(o_dst, yv);
}

// ============================================================================
// 13. Wave 8C: Optimized GDN WY Commit v2 (SMEM rep_delta + reg-hoisted k +
// prefetch)
// ============================================================================
template <int BV, int NTHREADS, bool USE_SR, bool INPLACE_SPEC_SLOT,
          bool HAS_COMPUTED_TOKENS, bool HAS_ALIGN_BT>
__global__ void __launch_bounds__(NTHREADS) gdn_wy_commit_f16_uint4_v2_kernel(
    const int64_t* __restrict__ state_ptrs,
    const int64_t* __restrict__ state_strides,
    const int32_t* __restrict__ layer_ids,
    const int64_t* __restrict__ layer_bt_ptrs, const float* __restrict__ rep_k,
    const float* __restrict__ rep_delta, const float* __restrict__ rep_log_g,
    const int32_t* __restrict__ pending_num_reqs,
    const int64_t* __restrict__ saved_src,
    const int64_t* __restrict__ saved_dst,
    const int64_t* __restrict__ saved_bos,
    const int64_t* __restrict__ saved_num_toks,
    const int32_t* __restrict__ saved_batch_idx,
    const int32_t* __restrict__ saved_seq_lens,
    const void* __restrict__ num_accepted_tokens_gpu, bool acc_is_i64,
    const void* __restrict__ idx_mapping, bool idx_is_i64,
    const void* __restrict__ num_computed_tokens_gpu, bool comp_is_i64,
    int8_t* __restrict__ wy_committed_req_mask, int64_t bt_stride_req,
    int64_t idx_mapping_len, int64_t max_tok_per_layer, int MAX_REQS, int H,
    int HV, int BT, int MAMBA_BLOCK_SIZE) {
  constexpr int K = 128;
  constexpr int V = 128;
  constexpr int ROWS_PER_ITER = NTHREADS / 16;  // 16 for 256t, 8 for 128t
  const int i_v_blk = blockIdx.x;
  const int i_n = blockIdx.y;
  const int lh = blockIdx.z;
  const int i_l = lh / HV;
  const int i_hv = lh % HV;
  const int i_h = i_hv / (HV / H);

  if (i_n >= pending_num_reqs[0]) return;
  const int64_t src = saved_src[(size_t)i_l * MAX_REQS + i_n];
  if (src <= 0) return;
  const int64_t batch_idx = saved_batch_idx[i_n];
  if (batch_idx < 0 || batch_idx >= idx_mapping_len) return;
  const int64_t req_slot = load_int_any(idx_mapping, idx_is_i64, batch_idx);
  if (req_slot < 0) return;

  int acc = (int)load_int_any(num_accepted_tokens_gpu, acc_is_i64, req_slot);
  const int max_t = (int)saved_num_toks[i_n];
  if (acc > max_t) acc = max_t;
  if (acc > 16) acc = 16;
  if (acc <= 0) return;

  int64_t dst;
  if constexpr (INPLACE_SPEC_SLOT) {
    dst = src;
  } else {
    dst = saved_dst[((size_t)i_l * MAX_REQS + i_n) * BT + (acc - 1)];
    if (dst <= 0) return;
  }

  const int64_t bos = saved_bos[i_n];
  const int64_t stride_slot = state_strides[i_l];
  const int32_t layer_id = layer_ids[i_l];
  const int tid = threadIdx.x;

  const float* k_base = rep_k + (size_t)i_l * max_tok_per_layer * H * K;
  const float* d_base = rep_delta + (size_t)i_l * max_tok_per_layer * HV * V;
  const float* g_base = rep_log_g + (size_t)i_l * max_tok_per_layer * HV;

  __shared__ float smem_k[4][K];
  __shared__ float smem_d[4][BV];
  __shared__ float smem_log_g[16];
  __shared__ float smem_scale_b[16];
  __shared__ float smem_scale_a[16];

  const int v_start = i_v_blk * BV;
  if (tid < acc) {
    smem_log_g[tid] = g_base[(bos + tid) * HV + i_hv];
  }
  const int smem_rows = acc < 4 ? acc : 4;
  // Coalesced float4 load of k into SMEM
  for (int idx = tid; idx < smem_rows * 32; idx += NTHREADS) {
    int t = idx >> 5;
    int k4 = (idx & 31) << 2;
    *reinterpret_cast<float4*>(&smem_k[t][k4]) =
        *reinterpret_cast<const float4*>(k_base + ((bos + t) * H + i_h) * K +
                                         k4);
  }
  // Coalesced float4 load of rep_delta slice [v_start..v_start+BV) into SMEM
  constexpr int BV4 = BV / 4;
  for (int idx = tid; idx < smem_rows * BV4; idx += NTHREADS) {
    int t = idx / BV4;
    int dv4 = (idx % BV4) * 4;
    *reinterpret_cast<float4*>(&smem_d[t][dv4]) =
        *reinterpret_cast<const float4*>(d_base + ((bos + t) * HV + i_hv) * V +
                                         v_start + dv4);
  }
  __syncthreads();

  int64_t new_num_computed;
  if constexpr (HAS_COMPUTED_TOKENS) {
    new_num_computed =
        load_int_any(num_computed_tokens_gpu, comp_is_i64, req_slot);
  } else {
    new_num_computed = (int64_t)saved_seq_lens[i_n] - max_t + acc;
  }

  bool crossed_align = false;
  int k_align = acc;
  int64_t align_dst = 0;
  int64_t aligned_pos = 0;
  if constexpr (HAS_ALIGN_BT && HAS_COMPUTED_TOKENS) {
    if (MAMBA_BLOCK_SIZE > 0) {
      int64_t num_tokens_running = new_num_computed - acc + 1;
      aligned_pos = (new_num_computed / MAMBA_BLOCK_SIZE) * MAMBA_BLOCK_SIZE;
      crossed_align = (aligned_pos >= num_tokens_running) && (aligned_pos > 0);
      if (crossed_align) {
        k_align = (int)(aligned_pos - num_tokens_running + 1);
        int64_t dest_col = aligned_pos / MAMBA_BLOCK_SIZE - 1;
        if constexpr (INPLACE_SPEC_SLOT) {
          int64_t bt_addr = layer_bt_ptrs[i_l];
          if (bt_addr != 0) {
            const int32_t* bt_ptr = reinterpret_cast<const int32_t*>(bt_addr);
            align_dst = bt_ptr[req_slot * bt_stride_req + dest_col];
          }
        } else {
          align_dst =
              saved_dst[((size_t)i_l * MAX_REQS + i_n) * BT + (k_align - 1)];
        }
      }
    }
  }

  const bool do_step_a =
      crossed_align && (k_align > 0) && (k_align < acc) && (align_dst > 0);
  const bool do_mirror = INPLACE_SPEC_SLOT && HAS_ALIGN_BT && crossed_align &&
                         (k_align == acc) && (align_dst > 0) &&
                         (align_dst != dst);

  const float log_g_end = smem_log_g[acc - 1];
  const float g_end = expf(log_g_end);
  if (tid < acc) {
    smem_scale_b[tid] = expf(fminf(log_g_end - smem_log_g[tid], 0.0f));
  }
  float g_al_end = 0.0f;
  uint32_t seed_al = 0;
  if (do_step_a) {
    float log_g_al = smem_log_g[k_align - 1];
    g_al_end = expf(log_g_al);
    if (tid < k_align) {
      smem_scale_a[tid] = expf(fminf(log_g_al - smem_log_g[tid], 0.0f));
    }
    seed_al = sr_mix_seed((int32_t)aligned_pos, layer_id);
  }
  __syncthreads();
  const uint32_t seed_acc = sr_mix_seed((int32_t)new_num_computed, layer_id);

  const int row_in_blk = tid >> 4;
  const int k_base_idx = (tid & 15) * 8;
  __half* sp = reinterpret_cast<__half*>(state_ptrs[i_l]);
  __half* sp_src = sp + src * stride_slot;
  __half* sp_dst = sp + dst * stride_slot;

  // Fast path (~99.6% of commits): !do_step_a && !do_mirror && acc <= 4
  if (!do_step_a && !do_mirror && acc <= 4) {
    // Hoist k[0..acc-1][0..7] into registers ONCE across all dv iterations!
    float rk[4][8];
    float sb[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      sb[t] = (t < acc) ? smem_scale_b[t] : 0.0f;
      if (t < acc) {
        const float4 k_lo =
            *reinterpret_cast<const float4*>(&smem_k[t][k_base_idx]);
        const float4 k_hi =
            *reinterpret_cast<const float4*>(&smem_k[t][k_base_idx + 4]);
        rk[t][0] = k_lo.x;
        rk[t][1] = k_lo.y;
        rk[t][2] = k_lo.z;
        rk[t][3] = k_lo.w;
        rk[t][4] = k_hi.x;
        rk[t][5] = k_hi.y;
        rk[t][6] = k_hi.z;
        rk[t][7] = k_hi.w;
      }
    }

    constexpr int N_ITERS = BV / ROWS_PER_ITER;
    if constexpr (N_ITERS >= 2) {
      // Double-buffered uint4 prefetch pipeline!
      int dv = row_in_blk;
      uint32_t elem_cur =
          (uint32_t)(i_hv * (V * K) + (v_start + dv) * K + k_base_idx);
      uint4 raw_cur = *reinterpret_cast<const uint4*>(sp_src + elem_cur);

#pragma unroll
      for (int it = 0; it < N_ITERS; ++it) {
        uint4 raw_next;
        int dv_next = dv + ROWS_PER_ITER;
        uint32_t elem_next = elem_cur + (uint32_t)(ROWS_PER_ITER * K);
        if (it + 1 < N_ITERS) {
          raw_next = *reinterpret_cast<const uint4*>(sp_src + elem_next);
        }
        const __half* h = reinterpret_cast<const __half*>(&raw_cur);
        float b[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) b[j] = __half2float(h[j]) * g_end;
        // Exact same FMA order as baseline!
        if (acc == 4) {
          float ds0 = smem_d[0][dv] * sb[0];
          float ds1 = smem_d[1][dv] * sb[1];
          float ds2 = smem_d[2][dv] * sb[2];
          float ds3 = smem_d[3][dv] * sb[3];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            float v0 = fmaf(ds0, rk[0][j], b[j]);
            float v1 = fmaf(ds1, rk[1][j], v0);
            float v2 = fmaf(ds2, rk[2][j], v1);
            b[j] = fmaf(ds3, rk[3][j], v2);
          }
        } else {
          for (int t = 0; t < acc; ++t) {
            float ds = smem_d[t][dv] * sb[t];
#pragma unroll
            for (int j = 0; j < 8; ++j) b[j] = fmaf(ds, rk[t][j], b[j]);
          }
        }
        *reinterpret_cast<uint4*>(sp_dst + elem_cur) =
            pack_f16x8_sr(b, seed_acc, elem_cur, USE_SR);
        raw_cur = raw_next;
        dv = dv_next;
        elem_cur = elem_next;
      }
    } else {
      const int dv = row_in_blk;
      if (dv < BV) {
        const uint32_t elem_base =
            (uint32_t)(i_hv * (V * K) + (v_start + dv) * K + k_base_idx);
        float h0[8];
        load_f16x8(reinterpret_cast<const uint4*>(sp_src + elem_base), h0);
        float b[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) b[j] = h0[j] * g_end;
        for (int t = 0; t < acc; ++t) {
          float ds = smem_d[t][dv] * sb[t];
#pragma unroll
          for (int j = 0; j < 8; ++j) b[j] = fmaf(ds, rk[t][j], b[j]);
        }
        *reinterpret_cast<uint4*>(sp_dst + elem_base) =
            pack_f16x8_sr(b, seed_acc, elem_base, USE_SR);
      }
    }
  } else {
    // General fallback (alignment boundary crossing or acc > 4)
    for (int dv = row_in_blk; dv < BV; dv += ROWS_PER_ITER) {
      const int v = v_start + dv;
      const uint32_t elem_base =
          (uint32_t)(i_hv * (V * K) + v * K + k_base_idx);
      const int64_t head_off = (int64_t)elem_base;
      float h0[8];
      load_f16x8(reinterpret_cast<const uint4*>(sp_src + head_off), h0);
      if (do_step_a) {
        float u[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) u[j] = h0[j] * g_al_end;
        for (int t = 0; t < k_align; ++t) {
          float ds = ((t < 4) ? smem_d[t][dv]
                              : d_base[((bos + t) * HV + i_hv) * V + v]) *
                     smem_scale_a[t];
          const float* kp =
              (t < 4) ? &smem_k[t][k_base_idx]
                      : (k_base + ((bos + t) * H + i_h) * K + k_base_idx);
#pragma unroll
          for (int j = 0; j < 8; ++j) u[j] = fmaf(ds, kp[j], u[j]);
        }
        *reinterpret_cast<uint4*>(sp + align_dst * stride_slot + head_off) =
            pack_f16x8_sr(u, seed_al, elem_base, USE_SR);
      }
      float b[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) b[j] = h0[j] * g_end;
      for (int t = 0; t < acc; ++t) {
        float ds = ((t < 4) ? smem_d[t][dv]
                            : d_base[((bos + t) * HV + i_hv) * V + v]) *
                   smem_scale_b[t];
        const float* kp =
            (t < 4) ? &smem_k[t][k_base_idx]
                    : (k_base + ((bos + t) * H + i_h) * K + k_base_idx);
#pragma unroll
        for (int j = 0; j < 8; ++j) b[j] = fmaf(ds, kp[j], b[j]);
      }
      uint4 packed = pack_f16x8_sr(b, seed_acc, elem_base, USE_SR);
      *reinterpret_cast<uint4*>(sp_dst + head_off) = packed;
      if (do_mirror) {
        *reinterpret_cast<uint4*>(sp + align_dst * stride_slot + head_off) =
            packed;
      }
    }
  }

  if constexpr (INPLACE_SPEC_SLOT) {
    if (i_v_blk == 0 && lh == 0 && tid == 0) {
      wy_committed_req_mask[req_slot] = 1;
    }
  }
}

// ============================================================================
// 14. Wave 8A: Native Wave64 GemmaRMSNorm (H=2048, 8192) & Fused INT8 Quant
// ============================================================================
template <bool QUANT_OUT>
__global__ void gemma_rmsnorm_2048_c550_kernel(
    const __maca_bfloat16* __restrict__ x_ptr,
    const __maca_bfloat16* __restrict__ w_ptr,
    __maca_bfloat16* __restrict__ y_ptr, int8_t* __restrict__ q_ptr,
    float* __restrict__ s_ptr, int64_t sx, int64_t sy, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;
  const int off = tid * 8;

  float xv[8], wv[8];
  load_bf16x8(reinterpret_cast<const uint4*>(x_ptr + (int64_t)row * sx + off),
              xv);
  load_bf16x8(reinterpret_cast<const uint4*>(w_ptr + off), wv);

  float local_sq = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) local_sq = fmaf(xv[j], xv[j], local_sq);

  float wsq = warp_reduce_sum(local_sq);
  __shared__ float smem[4];
  if (lid == 0) smem[wid] = wsq;
  __syncthreads();
  float sum_sq = smem[0] + smem[1] + smem[2] + smem[3];
  float rrms = rsqrtf(sum_sq * (1.0f / 2048.0f) + eps);

  float yv[8];
  float local_amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float v = xv[j] * rrms * (wv[j] + 1.0f);
    if constexpr (QUANT_OUT) {
      float vr = __bfloat162float(__float2bfloat16(v));
      yv[j] = vr;
      local_amax = fmaxf(local_amax, fabsf(vr));
    } else {
      yv[j] = v;
    }
  }
  if constexpr (!QUANT_OUT) {
    store_bf16x8(reinterpret_cast<uint4*>(y_ptr + (int64_t)row * sy + off), yv);
  } else {
    float wmax = warp_reduce_max(local_amax);
    if (lid == 0) smem[wid] = wmax;
    __syncthreads();
    float absmax = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
    if (tid == 0) s_ptr[row] = absmax / 127.0f;
    float inv_s = (absmax == 0.0f) ? 0.0f : (127.0f / absmax);
    int8_t qt[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      qt[j] = static_cast<int8_t>(
          fminf(fmaxf(rintf(yv[j] * inv_s), -127.0f), 127.0f));
    }
    *reinterpret_cast<uint64_t*>(q_ptr + (int64_t)row * 2048 + off) =
        *reinterpret_cast<uint64_t*>(qt);
  }
}

// H = 8192 (= 4 branches x 2048): Grid=(M,), Block=256 (4 Wave64s!)
// Wave `wid` (0..3) owns branch `wid` (2048 elems = 64 lanes x 32 elems = 4
// uint4s/lane)! When QUANT_OUT=true: each Wave64 independently computes
// per-branch amax with ZERO extra sync and outputs q_ptr [M*4, 2048] + s_ptr
// [M*4, 1] ready directly for fc_hidden W8A8 GEMM!
template <bool QUANT_OUT>
__global__ void gemma_rmsnorm_8192_c550_kernel(
    const __maca_bfloat16* __restrict__ x_ptr,
    const __maca_bfloat16* __restrict__ w_ptr,
    __maca_bfloat16* __restrict__ y_ptr, int8_t* __restrict__ q_ptr,
    float* __restrict__ s_ptr, int64_t sx, int64_t sy, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;  // 0..3 -> HC branch index!
  const int lid = tid & 63;  // 0..63 -> 64 lanes across 2048 (4 x 512)

  const int branch_base = wid * 2048;
  const __maca_bfloat16* x_br = x_ptr + (int64_t)row * sx + branch_base;
  const __maca_bfloat16* w_br = w_ptr + branch_base;

  float xv[4][8];
  float local_sq = 0.0f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    int off = c * 512 + lid * 8;
    load_bf16x8(reinterpret_cast<const uint4*>(x_br + off), xv[c]);
#pragma unroll
    for (int j = 0; j < 8; ++j) local_sq = fmaf(xv[c][j], xv[c][j], local_sq);
  }

  float wsq = warp_reduce_sum(local_sq);
  __shared__ float smem[4];
  if (lid == 0) smem[wid] = wsq;
  __syncthreads();
  float sum_sq = smem[0] + smem[1] + smem[2] + smem[3];
  float rrms = rsqrtf(sum_sq * (1.0f / 8192.0f) + eps);

  if constexpr (!QUANT_OUT) {
    __maca_bfloat16* y_br = y_ptr + (int64_t)row * sy + branch_base;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      int off = c * 512 + lid * 8;
      float wv[8], yv[8];
      load_bf16x8(reinterpret_cast<const uint4*>(w_br + off), wv);
#pragma unroll
      for (int j = 0; j < 8; ++j) yv[j] = xv[c][j] * rrms * (wv[j] + 1.0f);
      store_bf16x8(reinterpret_cast<uint4*>(y_br + off), yv);
    }
  } else {
    float yv[4][8];
    float local_amax = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      int off = c * 512 + lid * 8;
      float wv[8];
      load_bf16x8(reinterpret_cast<const uint4*>(w_br + off), wv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float vr = __bfloat162float(
            __float2bfloat16(xv[c][j] * rrms * (wv[j] + 1.0f)));
        yv[c][j] = vr;
        local_amax = fmaxf(local_amax, fabsf(vr));
      }
    }
    // Single Wave64 max reduction — ZERO extra __syncthreads()!
    float absmax = warp_reduce_max(local_amax);
    absmax = __shfl_sync(~0ULL, absmax, 0);
    const int64_t out_row = (int64_t)row * 4 + wid;
    if (lid == 0) s_ptr[out_row] = absmax / 127.0f;
    float inv_s = (absmax == 0.0f) ? 0.0f : (127.0f / absmax);
    int8_t* q_br = q_ptr + out_row * 2048;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      int off = c * 512 + lid * 8;
      int8_t qt[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        qt[j] = static_cast<int8_t>(
            fminf(fmaxf(rintf(yv[c][j] * inv_s), -127.0f), 127.0f));
      }
      *reinterpret_cast<uint64_t*>(q_br + off) =
          *reinterpret_cast<uint64_t*>(qt);
    }
  }
}

// ============================================================================
// 15. Wave 8B: Native Wave64 QSA Indexer Decode (MQA + Radix TopK + Expand)
// ============================================================================
static constexpr int kWave = 64;
static constexpr uint32_t kNegInfKey = 0x007FFFFFu;
static constexpr int kSmemMaxVis = 4096;

__device__ __forceinline__ float e4m3_to_f32_scaled256(uint32_t c) {
  uint16_t u = static_cast<uint16_t>(((c & 0x80u) << 8) | ((c & 0x7Fu) << 7));
  return __half2float(*reinterpret_cast<const __half*>(&u));
}

__device__ __forceinline__ uint32_t fp32_to_ordered_u32(float s) {
  if (s != s) s = -INFINITY;
  if (s == 0.0f) s = 0.0f;
  uint32_t b = __float_as_uint(s);
  return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

__device__ __forceinline__ int fp32_to_fp16_bin8(float s) {
  if (s != s) s = -INFINITY;
  if (s == 0.0f) s = 0.0f;
  __half hv = __float2half(s);
  uint16_t h = *reinterpret_cast<const uint16_t*>(&hv);
  uint16_t oh = (h & 0x8000u) ? static_cast<uint16_t>(~h)
                              : static_cast<uint16_t>(h ^ 0x8000u);
  return static_cast<int>(oh >> 8);
}

__device__ __forceinline__ int ctz64_nonzero(uint64_t m) {
  uint64_t lsb = m & (~m + 1ULL);
  return __popcll(lsb - 1ULL);
}

// Deterministic Wave64 + Block exclusive prefix sum of a boolean predicate.
// Must be called uniformly by all NT threads (NT <= 512, NT % 64 == 0).
template <int NT>
__device__ __forceinline__ void block_bool_prefix_sum(
    bool pred,
    int* smem_w,  // at least NT/64 + 1 ints
    int* out_pos, int* out_tot) {
  constexpr int NW = NT / kWave;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;
  const uint64_t lower_mask = (1ULL << lane) - 1ULL;
  const uint64_t ballot = __ballot_sync(~0ULL, pred);
  const int w_pos = __popcll(ballot & lower_mask);
  const int w_tot = __popcll(ballot);
  if (lane == 0) {
    smem_w[wid] = w_tot;
  }
  __syncthreads();
  int base = 0;
  int total = 0;
#pragma unroll
  for (int w = 0; w < NW; ++w) {
    int wt = smem_w[w];
    if (w < wid) base += wt;
    total += wt;
  }
  *out_pos = base + w_pos;
  *out_tot = total;
  __syncthreads();
}

// Find largest bin thr_bin in [0..255] with sum_{b >= thr_bin} hist[b] >=
// target_k. Writes smem_meta[0]=thr_bin, smem_meta[1]=n_gt, smem_meta[2]=n_eq.
// Must be called uniformly by all NT threads (NT >= 256).
template <int NT>
__device__ __forceinline__ void find_hist_threshold_256(
    const int* smem_hist, int target_k,
    int* smem_meta,  // 4 ints
    int* smem_w      // 4+ ints
) {
  const int tid = threadIdx.x;
  int val = 0;
  int scan = 0;
  if (tid < 256) {
    val = smem_hist[255 - tid];
    scan = val;
    const int lane = tid & 63;
#pragma unroll
    for (int off = 1; off < kWave; off <<= 1) {
      int n = __shfl_up_sync(~0ULL, scan, off);
      if (lane >= off) scan += n;
    }
    if (lane == 63) {
      smem_w[tid >> 6] = scan;
    }
  }
  __syncthreads();
  if (tid < 256) {
    const int wid = tid >> 6;
    int prev = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (w < wid) prev += smem_w[w];
    }
    const int suffix_ge = scan + prev;
    const int suffix_gt = suffix_ge - val;
    if (suffix_ge >= target_k && suffix_gt < target_k) {
      smem_meta[0] = 255 - tid;  // thr_bin
      smem_meta[1] = suffix_gt;  // n_gt
      smem_meta[2] = val;        // n_eq
    }
  }
  __syncthreads();
}

// Expand anchor-shared selected blocks from smem_selected (or identity
// 0..complete-1 if IDENTITY=true).
template <int NT, bool IDENTITY>
__device__ __forceinline__ void expand_anchor_shared_rows(
    const int32_t* __restrict__ smem_selected,
    const int32_t* __restrict__ logical_positions, int32_t* __restrict__ out,
    int64_t stride_out_row, int anchor_row, int decode_query_len, int raw_vis0,
    int pos0, int block_topk, int compress_ratio, int output_width) {
  const int tid = threadIdx.x;
  const int tail_start_0 = ((pos0 + 1) / compress_ratio) * compress_ratio;
  for (int dq = 0; dq < decode_query_len; ++dq) {
    const int row = anchor_row + dq;
    const int pos_dq = logical_positions[row];
    const bool row_active = (pos0 >= 0) && (pos_dq >= pos0);
    const int vis_clamped =
        raw_vis0 > 0 ? (raw_vis0 < block_topk ? raw_vis0 : block_topk) : 0;
    const int complete_blocks = row_active ? vis_clamped : 0;
    const int expanded_count = complete_blocks * compress_ratio;
    const int raw_tail = row_active ? max(0, (pos_dq + 1) - tail_start_0) : 0;
    const int max_tail = max(0, output_width - expanded_count);
    const int tail_count = min(raw_tail, max_tail);
    int32_t* out_row = out + static_cast<int64_t>(row) * stride_out_row;

    for (int col = tid; col < output_width; col += NT) {
      int32_t tok = -1;
      if (col < expanded_count) {
        if constexpr (IDENTITY) {
          tok = col;
        } else {
          int blk_rank = col / compress_ratio;
          int blk_off = col - blk_rank * compress_ratio;
          int32_t blk = smem_selected[blk_rank];
          tok = (blk >= 0) ? (blk * compress_ratio + blk_off) : -1;
        }
      } else if (col < expanded_count + tail_count) {
        tok = tail_start_0 + (col - expanded_count);
      }
      out_row[col] = tok;
    }
    if (tid == 0) {
      out_row[output_width] = row_active ? (expanded_count + tail_count) : 0;
    }
  }
}

// Shared SMEM TopK refinement & emission (vis <= kSmemMaxVis,
// smem_keys/smem_bin/smem_hist already populated).
template <int NT>
__device__ __forceinline__ void topk_from_smem_keys(
    const uint32_t* smem_keys, const uint8_t* smem_bin, int* smem_hist,
    uint16_t* smem_eq_cols, int32_t* smem_selected, int* smem_meta, int* smem_w,
    int vis, int k) {
  const int tid = threadIdx.x;
  find_hist_threshold_256<NT>(smem_hist, k, smem_meta, smem_w);
  const int thr_bin = smem_meta[0];
  const int n_gt = smem_meta[1];
  const int n_eq = smem_meta[2];
  const int rem = k - n_gt;
  const bool exact_fit = (n_eq == rem);

  // Deterministic compaction in ascending col order (zero SMEM atomic
  // contention).
  int gt_base = 0;
  int eq_base = 0;
  for (int base = 0; base < vis; base += NT) {
    const int col = base + tid;
    const bool live = (col < vis);
    const int b = live ? static_cast<int>(smem_bin[col]) : -1;
    const bool is_gt = live && (b > thr_bin);
    const bool is_eq = live && (b == thr_bin);
    int gt_pos = 0, gt_tot = 0;
    int eq_pos = 0, eq_tot = 0;
    block_bool_prefix_sum<NT>(is_gt, smem_w, &gt_pos, &gt_tot);
    block_bool_prefix_sum<NT>(is_eq, smem_w, &eq_pos, &eq_tot);
    if (is_gt) {
      uint32_t key = smem_keys[col];
      smem_selected[gt_base + gt_pos] = (key > kNegInfKey) ? col : -1;
    }
    if (is_eq) {
      if (exact_fit) {
        uint32_t key = smem_keys[col];
        smem_selected[n_gt + eq_base + eq_pos] = (key > kNegInfKey) ? col : -1;
      } else {
        smem_eq_cols[eq_base + eq_pos] = static_cast<uint16_t>(col);
      }
    }
    gt_base += gt_tot;
    eq_base += eq_tot;
  }
  __syncthreads();

  if (exact_fit || rem <= 0) {
    return;
  }

  // Exact 4-pass 8-bit SMEM radix select over smem_eq_cols[0..n_eq-1] (already
  // ascending col order).
  uint32_t prefix_match = 0u;
  uint32_t prefix_mask = 0u;
  int cur_rem = rem;
  int out_off = n_gt;

  for (int shift = 24; shift >= 0 && cur_rem > 0; shift -= 8) {
    for (int i = tid; i < 256; i += NT) smem_hist[i] = 0;
    __syncthreads();
    for (int j = tid; j < n_eq; j += NT) {
      uint32_t key = smem_keys[smem_eq_cols[j]];
      if ((key & prefix_mask) == prefix_match) {
        atomicAdd(&smem_hist[(key >> shift) & 0xFFu], 1);
      }
    }
    __syncthreads();
    find_hist_threshold_256<NT>(smem_hist, cur_rem, smem_meta, smem_w);
    const int r_bin = smem_meta[0];
    const int r_gt = smem_meta[1];
    const int r_eq = smem_meta[2];

    if (r_gt > 0) {
      int emit_base = out_off;
      for (int base = 0; base < n_eq; base += NT) {
        int j = base + tid;
        bool live = (j < n_eq);
        uint32_t key = live ? smem_keys[smem_eq_cols[j]] : 0u;
        bool take = live && ((key & prefix_mask) == prefix_match) &&
                    (static_cast<int>((key >> shift) & 0xFFu) > r_bin);
        int pos = 0, tot = 0;
        block_bool_prefix_sum<NT>(take, smem_w, &pos, &tot);
        if (take) {
          int32_t col = static_cast<int32_t>(smem_eq_cols[j]);
          smem_selected[emit_base + pos] = (key > kNegInfKey) ? col : -1;
        }
        emit_base += tot;
      }
      out_off += r_gt;
      cur_rem -= r_gt;
    }
    prefix_match |= (static_cast<uint32_t>(r_bin) << shift);
    prefix_mask |= (0xFFu << shift);
    if (cur_rem > 0 && r_eq == cur_rem) {
      int emit_base = out_off;
      for (int base = 0; base < n_eq; base += NT) {
        int j = base + tid;
        bool live = (j < n_eq);
        uint32_t key = live ? smem_keys[smem_eq_cols[j]] : 0u;
        bool take = live && ((key & prefix_mask) == prefix_match);
        int pos = 0, tot = 0;
        block_bool_prefix_sum<NT>(take, smem_w, &pos, &tot);
        if (take) {
          int32_t col = static_cast<int32_t>(smem_eq_cols[j]);
          smem_selected[emit_base + pos] = (key > kNegInfKey) ? col : -1;
        }
        emit_base += tot;
      }
      cur_rem = 0;
      break;
    }
  }

  // Exact 32-bit float ties: emit first cur_rem entries in ascending col order.
  if (cur_rem > 0) {
    int emit_base = 0;
    for (int base = 0; base < n_eq && emit_base < cur_rem; base += NT) {
      int j = base + tid;
      bool live = (j < n_eq);
      uint32_t key = live ? smem_keys[smem_eq_cols[j]] : 0u;
      bool take = live && (key == prefix_match);
      int pos = 0, tot = 0;
      block_bool_prefix_sum<NT>(take, smem_w, &pos, &tot);
      if (take && (emit_base + pos) < cur_rem) {
        int32_t col = static_cast<int32_t>(smem_eq_cols[j]);
        smem_selected[out_off + emit_base + pos] =
            (key > kNegInfKey) ? col : -1;
      }
      emit_base += tot;
    }
  }
  __syncthreads();
}

// Streaming TopK over global logits[0..vis-1] for large vis > kSmemMaxVis (100%
// CG-safe up to 1M ctx).
template <int NT>
__device__ __forceinline__ void topk_from_global_logits(
    const float* __restrict__ row_logits, int* smem_hist,
    uint32_t* smem_eq_keys,   // up to kSmemMaxVis
    int32_t* smem_eq_cols32,  // up to 2048 (reuses smem_bin + smem_eq_cols =
                              // 12KB -> 3072 int32s)
    int32_t* smem_selected, int* smem_meta, int* smem_w, int vis, int k,
    bool hist_already_built) {
  const int tid = threadIdx.x;
  if (!hist_already_built) {
    for (int i = tid; i < 256; i += NT) smem_hist[i] = 0;
    __syncthreads();
    for (int col = tid; col < vis; col += NT) {
      int b = fp32_to_fp16_bin8(row_logits[col]);
      atomicAdd(&smem_hist[b], 1);
    }
    __syncthreads();
  }
  find_hist_threshold_256<NT>(smem_hist, k, smem_meta, smem_w);
  const int thr_bin = smem_meta[0];
  const int n_gt = smem_meta[1];
  const int n_eq = smem_meta[2];
  const int rem = k - n_gt;
  const bool exact_fit = (n_eq == rem);
  constexpr int kEqCap32 = 2048;

  int gt_base = 0;
  int eq_base = 0;
  const bool gather_eq = (!exact_fit && n_eq <= kEqCap32);
  for (int base = 0; base < vis; base += NT) {
    int col = base + tid;
    bool live = (col < vis);
    float s = live ? row_logits[col] : -INFINITY;
    int b = live ? fp32_to_fp16_bin8(s) : -1;
    bool is_gt = live && (b > thr_bin);
    bool is_eq = live && (b == thr_bin);
    int gt_pos = 0, gt_tot = 0;
    block_bool_prefix_sum<NT>(is_gt, smem_w, &gt_pos, &gt_tot);
    if (is_gt) {
      uint32_t key = fp32_to_ordered_u32(s);
      smem_selected[gt_base + gt_pos] = (key > kNegInfKey) ? col : -1;
    }
    gt_base += gt_tot;

    if (exact_fit || gather_eq) {
      int eq_pos = 0, eq_tot = 0;
      block_bool_prefix_sum<NT>(is_eq, smem_w, &eq_pos, &eq_tot);
      if (is_eq) {
        uint32_t key = fp32_to_ordered_u32(s);
        if (exact_fit) {
          smem_selected[n_gt + eq_base + eq_pos] =
              (key > kNegInfKey) ? col : -1;
        } else {
          smem_eq_keys[eq_base + eq_pos] = key;
          smem_eq_cols32[eq_base + eq_pos] = col;
        }
      }
      eq_base += eq_tot;
    }
  }
  __syncthreads();

  if (exact_fit || rem <= 0) return;

  if (gather_eq) {
    uint32_t prefix_match = 0u, prefix_mask = 0u;
    int cur_rem = rem, out_off = n_gt;
    for (int shift = 24; shift >= 0 && cur_rem > 0; shift -= 8) {
      for (int i = tid; i < 256; i += NT) smem_hist[i] = 0;
      __syncthreads();
      for (int j = tid; j < n_eq; j += NT) {
        uint32_t key = smem_eq_keys[j];
        if ((key & prefix_mask) == prefix_match) {
          atomicAdd(&smem_hist[(key >> shift) & 0xFFu], 1);
        }
      }
      __syncthreads();
      find_hist_threshold_256<NT>(smem_hist, cur_rem, smem_meta, smem_w);
      int r_bin = smem_meta[0], r_gt = smem_meta[1], r_eq = smem_meta[2];
      if (r_gt > 0) {
        int emit_base = out_off;
        for (int base = 0; base < n_eq; base += NT) {
          int j = base + tid;
          bool live = (j < n_eq);
          uint32_t key = live ? smem_eq_keys[j] : 0u;
          bool take = live && ((key & prefix_mask) == prefix_match) &&
                      (static_cast<int>((key >> shift) & 0xFFu) > r_bin);
          int pos = 0, tot = 0;
          block_bool_prefix_sum<NT>(take, smem_w, &pos, &tot);
          if (take) {
            smem_selected[emit_base + pos] =
                (key > kNegInfKey) ? smem_eq_cols32[j] : -1;
          }
          emit_base += tot;
        }
        out_off += r_gt;
        cur_rem -= r_gt;
      }
      prefix_match |= (static_cast<uint32_t>(r_bin) << shift);
      prefix_mask |= (0xFFu << shift);
      if (cur_rem > 0 && r_eq == cur_rem) {
        int emit_base = out_off;
        for (int base = 0; base < n_eq; base += NT) {
          int j = base + tid;
          bool live = (j < n_eq);
          uint32_t key = live ? smem_eq_keys[j] : 0u;
          bool take = live && ((key & prefix_mask) == prefix_match);
          int pos = 0, tot = 0;
          block_bool_prefix_sum<NT>(take, smem_w, &pos, &tot);
          if (take) {
            smem_selected[emit_base + pos] =
                (key > kNegInfKey) ? smem_eq_cols32[j] : -1;
          }
          emit_base += tot;
        }
        cur_rem = 0;
        break;
      }
    }
    if (cur_rem > 0) {
      int emit_base = 0;
      for (int base = 0; base < n_eq && emit_base < cur_rem; base += NT) {
        int j = base + tid;
        bool live = (j < n_eq);
        uint32_t key = live ? smem_eq_keys[j] : 0u;
        bool take = live && (key == prefix_match);
        int pos = 0, tot = 0;
        block_bool_prefix_sum<NT>(take, smem_w, &pos, &tot);
        if (take && (emit_base + pos) < cur_rem) {
          smem_selected[out_off + emit_base + pos] =
              (key > kNegInfKey) ? smem_eq_cols32[j] : -1;
        }
        emit_base += tot;
      }
    }
  } else {
    // Streaming 4-pass 8-bit radix directly over row_logits[0..vis-1] (handles
    // arbitrary n_eq!)
    uint32_t prefix_match = 0u, prefix_mask = 0u;
    int cur_rem = k, out_off = 0;
    for (int shift = 24; shift >= 0 && cur_rem > 0; shift -= 8) {
      for (int i = tid; i < 256; i += NT) smem_hist[i] = 0;
      __syncthreads();
      for (int col = tid; col < vis; col += NT) {
        uint32_t key = fp32_to_ordered_u32(row_logits[col]);
        if ((key & prefix_mask) == prefix_match) {
          atomicAdd(&smem_hist[(key >> shift) & 0xFFu], 1);
        }
      }
      __syncthreads();
      find_hist_threshold_256<NT>(smem_hist, cur_rem, smem_meta, smem_w);
      int r_bin = smem_meta[0], r_gt = smem_meta[1], r_eq = smem_meta[2];
      if (r_gt > 0) {
        int emit_base = out_off;
        for (int base = 0; base < vis; base += NT) {
          int col = base + tid;
          bool live = (col < vis);
          uint32_t key = live ? fp32_to_ordered_u32(row_logits[col]) : 0u;
          bool take = live && ((key & prefix_mask) == prefix_match) &&
                      (static_cast<int>((key >> shift) & 0xFFu) > r_bin);
          int pos = 0, tot = 0;
          block_bool_prefix_sum<NT>(take, smem_w, &pos, &tot);
          if (take) {
            smem_selected[emit_base + pos] = (key > kNegInfKey) ? col : -1;
          }
          emit_base += tot;
        }
        out_off += r_gt;
        cur_rem -= r_gt;
      }
      prefix_match |= (static_cast<uint32_t>(r_bin) << shift);
      prefix_mask |= (0xFFu << shift);
      if (cur_rem > 0 && r_eq == cur_rem) {
        int emit_base = out_off;
        for (int base = 0; base < vis; base += NT) {
          int col = base + tid;
          bool live = (col < vis);
          uint32_t key = live ? fp32_to_ordered_u32(row_logits[col]) : 0u;
          bool take = live && ((key & prefix_mask) == prefix_match);
          int pos = 0, tot = 0;
          block_bool_prefix_sum<NT>(take, smem_w, &pos, &tot);
          if (take) {
            smem_selected[emit_base + pos] = (key > kNegInfKey) ? col : -1;
          }
          emit_base += tot;
        }
        cur_rem = 0;
        break;
      }
    }
    if (cur_rem > 0) {
      int emit_base = 0;
      for (int base = 0; base < vis && emit_base < cur_rem; base += NT) {
        int col = base + tid;
        bool live = (col < vis);
        uint32_t key = live ? fp32_to_ordered_u32(row_logits[col]) : 0u;
        bool take = live && (key == prefix_match);
        int pos = 0, tot = 0;
        block_bool_prefix_sum<NT>(take, smem_w, &pos, &tot);
        if (take && (emit_base + pos) < cur_rem) {
          smem_selected[out_off + emit_base + pos] =
              (key > kNegInfKey) ? col : -1;
        }
        emit_base += tot;
      }
    }
  }
  __syncthreads();
}

// Compute 4-head FP8-uint8 MQA score for one column using an 8-lane sub-warp.
__device__ __forceinline__ float score_col_fp8_subwarp8(
    const float q_f[4][16], const uint8_t* __restrict__ k_cache,
    const int32_t* __restrict__ bt_row, int col, int page_size,
    int page_table_width, int num_cache_blocks, int64_t stride_k_block,
    int64_t stride_k_token, int lane8, float scale_out) {
  const int logical_page = col / page_size;
  const int page_off = col - logical_page * page_size;
  const int phys_page =
      (logical_page < page_table_width) ? bt_row[logical_page] : -1;
  if (phys_page < 0 || phys_page >= num_cache_blocks) {
    return -INFINITY;
  }
  const uint8_t* k_ptr =
      k_cache + static_cast<int64_t>(phys_page) * stride_k_block +
      static_cast<int64_t>(page_off) * stride_k_token + lane8 * 16;
  const uint4 raw = *reinterpret_cast<const uint4*>(k_ptr);
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};

  float kf[16];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t wd = words[w];
    kf[w * 4 + 0] = e4m3_to_f32_scaled256(wd & 0xFFu);
    kf[w * 4 + 1] = e4m3_to_f32_scaled256((wd >> 8) & 0xFFu);
    kf[w * 4 + 2] = e4m3_to_f32_scaled256((wd >> 16) & 0xFFu);
    kf[w * 4 + 3] = e4m3_to_f32_scaled256((wd >> 24) & 0xFFu);
  }
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    float kv = kf[j];
    s0 = fmaf(q_f[0][j], kv, s0);
    s1 = fmaf(q_f[1][j], kv, s1);
    s2 = fmaf(q_f[2][j], kv, s2);
    s3 = fmaf(q_f[3][j], kv, s3);
  }
#pragma unroll
  for (int mask = 4; mask >= 1; mask >>= 1) {
    s0 += __shfl_xor_sync(~0ULL, s0, mask);
    s1 += __shfl_xor_sync(~0ULL, s1, mask);
    s2 += __shfl_xor_sync(~0ULL, s2, mask);
    s3 += __shfl_xor_sync(~0ULL, s3, mask);
  }
  return (fmaxf(s0, 0.0f) + fmaxf(s1, 0.0f) + fmaxf(s2, 0.0f) +
          fmaxf(s3, 0.0f)) *
         scale_out;
}

// ============================================================================
// Kernel 1 (Option 1A): 1-Launch Fused MQA + Exact Radix TopK + Anchor Expand
// ============================================================================

// ============================================================================
// Kernel 2 (Option 1B Stage 1): Split-MQA across ALL 104 SMs (dynamic vis
// chunking)
// ============================================================================

// ============================================================================
// Kernel 3 (Option 1B Stage 2): Fused TopK + Anchor-Shared Expand from logits
// ============================================================================

// ============================================================================
// 16. Wave 9: Fused MoE silu_mul_int8_quant_512 + Contiguous Router Extract
//     Zero extra kernel launch when shared_gate_up + merged_gate are fused!
// ============================================================================
template <bool ROUTER_F32>
__global__ void silu_mul_int8_quant_512_extract_router_c550_kernel(
    const __maca_bfloat16* __restrict__ fused_out, int8_t* __restrict__ q_out,
    float* __restrict__ s_out, void* __restrict__ router_out, int64_t sx,
    int64_t sq, int M) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
  if (row >= M) return;
  const int lid =
      threadIdx.x & 63;  // 64 lanes x 8 elems = 512; 64 lanes x 4 elems = 256!
  const int off = lid * 8;
  const __maca_bfloat16* row_ptr = fused_out + (int64_t)row * sx;

  float g[8], u[8], y[8];
  load_bf16x8(reinterpret_cast<const uint4*>(row_ptr + off), g);
  load_bf16x8(reinterpret_cast<const uint4*>(row_ptr + 512 + off), u);

  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float v = (g[j] * fast_sigmoid(g[j])) * u[j];
    y[j] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  amax = warp_reduce_max(amax);
  amax = __shfl_sync(~0ULL, amax, 0);
  float scale = fmaxf(fdiv_nf(amax, 127.0f), 1e-12f);
  float inv_scale = __fdividef(1.0f, scale);
  if (lid == 0) s_out[row] = scale;

  int8_t qtmp[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float qf = fminf(fmaxf(rintf(fmul_nf(y[j], inv_scale)), -127.0f), 127.0f);
    qtmp[j] = static_cast<int8_t>(qf);
  }
  *reinterpret_cast<uint64_t*>(q_out + (int64_t)row * sq + off) =
      *reinterpret_cast<uint64_t*>(qtmp);

  // Extract 256 router logits from cols [1024..1279] into contiguous [M, 256]
  uint2 rv = *reinterpret_cast<const uint2*>(row_ptr + 1024 + lid * 4);
  if constexpr (!ROUTER_F32) {
    *reinterpret_cast<uint2*>(reinterpret_cast<__maca_bfloat16*>(router_out) +
                              (int64_t)row * 256 + lid * 4) = rv;
  } else {
    const __maca_bfloat16* rb = reinterpret_cast<const __maca_bfloat16*>(&rv);
    float4 rf = make_float4(__bfloat162float(rb[0]), __bfloat162float(rb[1]),
                            __bfloat162float(rb[2]), __bfloat162float(rb[3]));
    *reinterpret_cast<float4*>(reinterpret_cast<float*>(router_out) +
                               (int64_t)row * 256 + lid * 4) = rf;
  }
}

// ============================================================================
// 17. Wave 9A: HC Down Split-K Reduce + SiLU + Inject (+ optional INT8 quant)
// ============================================================================
template <int SK, bool QUANT_LORA, bool HAS_INJ>
__global__ void hc_down_reduce_silu_inject_w9_c550_kernel(
    const float* __restrict__ partials,  // [SK, M, n_tot]
    __maca_bfloat16* __restrict__ lora_bf16, int8_t* __restrict__ lora_q,
    float* __restrict__ lora_s, __maca_bfloat16* __restrict__ inj_out, int M,
    int n_tot, float inv_hc) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;  // 0..255
  const int wid = tid >> 6;
  const int lid = tid & 63;
  const int64_t split_stride = static_cast<int64_t>(M) * n_tot;
  const int64_t row_off = static_cast<int64_t>(m) * n_tot;

  float acc = 0.0f;
#pragma unroll
  for (int s = 0; s < SK; ++s) {
    acc += partials[static_cast<int64_t>(s) * split_stride + row_off + tid];
  }
  float u = acc * inv_hc;
  float val = u * fast_sigmoid(u);
  __maca_bfloat16 vb = __float2bfloat16(val);

  if constexpr (!QUANT_LORA) {
    lora_bf16[static_cast<int64_t>(m) * 256 + tid] = vb;
  } else {
    float vr = __bfloat162float(vb);
    float wmax = warp_reduce_max(fabsf(vr));
    __shared__ float smem[4];
    if (lid == 0) smem[wid] = wmax;
    __syncthreads();
    float absmax = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
    float scale = fmaxf(fdiv_nf(absmax, 127.0f), 1e-12f);
    if (tid == 0) lora_s[m] = scale;
    float inv_scale = __fdividef(1.0f, scale);
    float qf = fminf(fmaxf(rintf(fmul_nf(vr, inv_scale)), -127.0f), 127.0f);
    lora_q[static_cast<int64_t>(m) * 256 + tid] = static_cast<int8_t>(qf);
  }

  if constexpr (HAS_INJ) {
    if (tid < 4 && (256 + tid) < n_tot) {
      float iacc = 0.0f;
#pragma unroll
      for (int s = 0; s < SK; ++s) {
        iacc += partials[static_cast<int64_t>(s) * split_stride + row_off +
                         256 + tid];
      }
      inj_out[static_cast<int64_t>(m) * 4 + tid] = __float2bfloat16(iacc);
    }
  }
}

// ============================================================================
// 18. Wave 9A: HC SiLU + Per-Row INT8 Quant (dim=256, 1 Wave64 warp per row!)
// ============================================================================
__global__ void hc_silu_int8_quant_256_c550_kernel(
    const __maca_bfloat16* __restrict__ x_ptr, int8_t* __restrict__ q_out,
    float* __restrict__ s_out, int64_t sx, float inv_hc, int M) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
  if (row >= M) return;
  const int lid = threadIdx.x & 63;  // 64 lanes x 4 elems = 256!
  uint2 raw =
      *reinterpret_cast<const uint2*>(x_ptr + (int64_t)row * sx + lid * 4);
  const __maca_bfloat16* xb = reinterpret_cast<const __maca_bfloat16*>(&raw);

  float y[4];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float u = __bfloat162float(xb[j]) * inv_hc;
    float vr = __bfloat162float(__float2bfloat16(u * fast_sigmoid(u)));
    y[j] = vr;
    amax = fmaxf(amax, fabsf(vr));
  }
  amax = warp_reduce_max(amax);
  amax = __shfl_sync(~0ULL, amax, 0);
  float scale = fmaxf(fdiv_nf(amax, 127.0f), 1e-12f);
  float inv_scale = __fdividef(1.0f, scale);
  if (lid == 0) s_out[row] = scale;

  int8_t qt[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float qf = fminf(fmaxf(rintf(fmul_nf(y[j], inv_scale)), -127.0f), 127.0f);
    qt[j] = static_cast<int8_t>(qf);
  }
  *reinterpret_cast<uint32_t*>(q_out + (int64_t)row * 256 + lid * 4) =
      *reinterpret_cast<uint32_t*>(qt);
}

// ============================================================================
// 19. Wave 9A: Fused HC Combine+Norm (or GroupedNorm) + Row-Wide INT8 Quant
//     Grid: (M,), Block: (256,) -> 4 Wave64 warps = 1 warp per HC stream!
//     Outputs BF16 y [M, 8192] AND INT8 (q [M, 8192], s [M, 1]) in ONE launch!
// ============================================================================
template <bool HAS_COMBINE, bool HAS_INJ, bool W_SHARED>
__global__ void hc_combine_norm_int8_quant_4x2048_c550_kernel(
    const __maca_bfloat16* __restrict__ block_ptr,
    const __maca_bfloat16* __restrict__ res_ptr,
    const __maca_bfloat16* __restrict__ inj_ptr,
    const __maca_bfloat16* __restrict__ w_ptr,
    __maca_bfloat16* __restrict__ out_ptr, __maca_bfloat16* __restrict__ y_ptr,
    int8_t* __restrict__ q_ptr, float* __restrict__ s_ptr, int64_t stride_block,
    int64_t stride_res, int64_t stride_inj, int64_t stride_out,
    int64_t stride_y, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;  // 0..3 -> HC stream
  const int lid = tid & 63;  // 0..63 -> 64 lanes x 4 chunks x 8 = 2048

  float inj_scale = 1.0f;
  if constexpr (HAS_COMBINE && HAS_INJ) {
    float iv = __bfloat162float(inj_ptr[(int64_t)row * stride_inj + wid]);
    inj_scale = 2.0f * triton_sigmoid(iv * 0.25f);
  }

  float out_f[4][8];
  float local_sq = 0.0f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int64_t off_h = c * 512 + lid * 8;
    const int64_t off_s = (int64_t)wid * 2048 + off_h;
    float r[8];
    load_bf16x8(reinterpret_cast<const uint4*>(
                    res_ptr + (int64_t)row * stride_res + off_s),
                r);
    if constexpr (HAS_COMBINE) {
      float b[8];
      load_bf16x8(reinterpret_cast<const uint4*>(
                      block_ptr + (int64_t)row * stride_block + off_h),
                  b);
      uint4 out_pack;
      __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&out_pack);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float v = fmaf(b[j], inj_scale, r[j]);
        __maca_bfloat16 bv = __float2bfloat16(v);
        ob[j] = bv;
        float vr = __bfloat162float(bv);
        out_f[c][j] = vr;
        local_sq = fmaf(vr, vr, local_sq);
      }
      *reinterpret_cast<uint4*>(out_ptr + (int64_t)row * stride_out + off_s) =
          out_pack;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        out_f[c][j] = r[j];
        local_sq = fmaf(r[j], r[j], local_sq);
      }
    }
  }

  float sum_sq = warp_reduce_sum(local_sq);
  sum_sq = __shfl_sync(~0ULL, sum_sq, 0);
  float rrms = rsqrtf(fmaf(sum_sq, 1.0f / 2048.0f, eps));

  float y_f[4][8];
  float local_amax = 0.0f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int64_t off_h = c * 512 + lid * 8;
    const int64_t off_s = (int64_t)wid * 2048 + off_h;
    float w[8];
    load_bf16x8(
        reinterpret_cast<const uint4*>(w_ptr + (W_SHARED ? off_h : off_s)), w);
    uint4 y_pack;
    __maca_bfloat16* yb = reinterpret_cast<__maca_bfloat16*>(&y_pack);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float yn = out_f[c][j] * rrms;
      float yf = fmaf(yn, w[j], yn);
      __maca_bfloat16 bv = __float2bfloat16(yf);
      yb[j] = bv;
      float vr = __bfloat162float(bv);
      y_f[c][j] = vr;
      local_amax = fmaxf(local_amax, fabsf(vr));
    }
    *reinterpret_cast<uint4*>(y_ptr + (int64_t)row * stride_y + off_s) = y_pack;
  }

  float wmax = warp_reduce_max(local_amax);
  __shared__ float smem[4];
  if (lid == 0) smem[wid] = wmax;
  __syncthreads();
  float absmax = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
  float scale = fmaxf(fdiv_nf(absmax, 127.0f), 1e-12f);
  float inv_scale = __fdividef(1.0f, scale);
  if (tid == 0) s_ptr[row] = scale;

#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int64_t off_s = (int64_t)wid * 2048 + c * 512 + lid * 8;
    int8_t qt[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float qf =
          fminf(fmaxf(rintf(fmul_nf(y_f[c][j], inv_scale)), -127.0f), 127.0f);
      qt[j] = static_cast<int8_t>(qf);
    }
    *reinterpret_cast<uint64_t*>(q_ptr + (int64_t)row * 8192 + off_s) =
        *reinterpret_cast<uint64_t*>(qt);
  }
}

}  // namespace

void gdn_wy_commit_f16_uint4(
    torch::Tensor state_ptrs, torch::Tensor state_strides,
    torch::Tensor layer_ids, torch::Tensor layer_bt_ptrs, torch::Tensor rep_k,
    torch::Tensor rep_delta, torch::Tensor rep_log_g,
    torch::Tensor pending_num_reqs, torch::Tensor saved_src,
    torch::Tensor saved_dst, torch::Tensor saved_bos,
    torch::Tensor saved_num_toks, torch::Tensor saved_batch_idx,
    torch::Tensor saved_seq_lens, torch::Tensor num_accepted_tokens_gpu,
    torch::Tensor idx_mapping,
    c10::optional<torch::Tensor> num_computed_tokens_gpu,
    torch::Tensor wy_committed_req_mask, int64_t bt_stride_req,
    int64_t max_tok_per_layer, int MAX_REQS, int H, int HV, int BT,
    int mamba_block_size, bool use_sr, bool inplace_spec_slot,
    bool has_align_bt, int n_launch, int num_layers, int bv) {
  C550_CHECK_CUDA(state_ptrs);
  C550_CHECK_CUDA(state_strides);
  C550_CHECK_CUDA(layer_ids);
  C550_CHECK_CUDA(layer_bt_ptrs);
  C550_CHECK_CUDA(rep_k);
  C550_CHECK_CUDA(rep_delta);
  C550_CHECK_CUDA(rep_log_g);
  C550_CHECK_CUDA(pending_num_reqs);
  C550_CHECK_CUDA(saved_src);
  C550_CHECK_CUDA(saved_dst);
  C550_CHECK_CUDA(saved_bos);
  C550_CHECK_CUDA(saved_num_toks);
  C550_CHECK_CUDA(saved_batch_idx);
  C550_CHECK_CUDA(saved_seq_lens);
  C550_CHECK_CUDA(num_accepted_tokens_gpu);
  C550_CHECK_CUDA(idx_mapping);
  C550_CHECK_OPT_CUDA(num_computed_tokens_gpu);
  C550_CHECK_CUDA(wy_committed_req_mask);
  dim3 block(256);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const void* comp_ptr = num_computed_tokens_gpu.has_value()
                             ? num_computed_tokens_gpu.value().data_ptr()
                             : nullptr;
  const bool has_comp = (comp_ptr != nullptr);
  const bool comp_is_i64 =
      has_comp &&
      (num_computed_tokens_gpu.value().scalar_type() == torch::kInt64);
  const bool acc_is_i64 =
      (num_accepted_tokens_gpu.scalar_type() == torch::kInt64);
  const bool idx_is_i64 = (idx_mapping.scalar_type() == torch::kInt64);
  const int64_t idx_len = idx_mapping.numel();

#define LAUNCH_U4(BV_, SR_, INP_, HC_, HA_)                                    \
  do {                                                                         \
    dim3 grid(128 / (BV_), n_launch, num_layers * HV);                         \
    gdn_wy_commit_f16_uint4_c550_kernel<BV_, SR_, INP_, HC_, HA_>              \
        <<<grid, block, 0, stream>>>(                                          \
            state_ptrs.data_ptr<int64_t>(), state_strides.data_ptr<int64_t>(), \
            layer_ids.data_ptr<int32_t>(), layer_bt_ptrs.data_ptr<int64_t>(),  \
            rep_k.data_ptr<float>(), rep_delta.data_ptr<float>(),              \
            rep_log_g.data_ptr<float>(), pending_num_reqs.data_ptr<int32_t>(), \
            saved_src.data_ptr<int64_t>(), saved_dst.data_ptr<int64_t>(),      \
            saved_bos.data_ptr<int64_t>(), saved_num_toks.data_ptr<int64_t>(), \
            saved_batch_idx.data_ptr<int32_t>(),                               \
            saved_seq_lens.data_ptr<int32_t>(),                                \
            num_accepted_tokens_gpu.data_ptr(), acc_is_i64,                    \
            idx_mapping.data_ptr(), idx_is_i64, comp_ptr, comp_is_i64,         \
            wy_committed_req_mask.data_ptr<int8_t>(), bt_stride_req, idx_len,  \
            max_tok_per_layer, MAX_REQS, H, HV, BT, mamba_block_size);         \
  } while (0)

  if (bv == 16) {
    if (use_sr && inplace_spec_slot && has_comp && has_align_bt)
      LAUNCH_U4(16, true, true, true, true);
    else if (use_sr && inplace_spec_slot && has_comp && !has_align_bt)
      LAUNCH_U4(16, true, true, true, false);
    else if (use_sr && !inplace_spec_slot && has_comp && has_align_bt)
      LAUNCH_U4(16, true, false, true, true);
    else if (!use_sr && inplace_spec_slot && has_comp && has_align_bt)
      LAUNCH_U4(16, false, true, true, true);
    else
      LAUNCH_U4(16, true, true, false, false);
  } else if (bv == 128) {
    if (use_sr && inplace_spec_slot && has_comp && has_align_bt)
      LAUNCH_U4(128, true, true, true, true);
    else if (use_sr && inplace_spec_slot && has_comp && !has_align_bt)
      LAUNCH_U4(128, true, true, true, false);
    else if (use_sr && !inplace_spec_slot && has_comp && has_align_bt)
      LAUNCH_U4(128, true, false, true, true);
    else if (!use_sr && inplace_spec_slot && has_comp && has_align_bt)
      LAUNCH_U4(128, false, true, true, true);
    else
      LAUNCH_U4(128, true, true, false, false);
  } else if (bv == 64) {
    if (use_sr && inplace_spec_slot && has_comp && has_align_bt)
      LAUNCH_U4(64, true, true, true, true);
    else if (use_sr && inplace_spec_slot && has_comp && !has_align_bt)
      LAUNCH_U4(64, true, true, true, false);
    else if (use_sr && !inplace_spec_slot && has_comp && has_align_bt)
      LAUNCH_U4(64, true, false, true, true);
    else if (!use_sr && inplace_spec_slot && has_comp && has_align_bt)
      LAUNCH_U4(64, false, true, true, true);
    else
      LAUNCH_U4(64, true, true, false, false);
  } else {
    if (use_sr && inplace_spec_slot && has_comp && has_align_bt)
      LAUNCH_U4(32, true, true, true, true);
    else if (use_sr && inplace_spec_slot && has_comp && !has_align_bt)
      LAUNCH_U4(32, true, true, true, false);
    else if (use_sr && !inplace_spec_slot && has_comp && has_align_bt)
      LAUNCH_U4(32, true, false, true, true);
    else if (!use_sr && inplace_spec_slot && has_comp && has_align_bt)
      LAUNCH_U4(32, false, true, true, true);
    else
      LAUNCH_U4(32, true, true, false, false);
  }
#undef LAUNCH_U4
}

void hc_combine_norm_4x2048(torch::Tensor block_out, torch::Tensor res,
                            c10::optional<torch::Tensor> inj, torch::Tensor w,
                            torch::Tensor out, torch::Tensor y, double eps) {
  C550_CHECK_CUDA(block_out);
  C550_CHECK_CUDA(res);
  C550_CHECK_OPT_CUDA(inj);
  C550_CHECK_CUDA(w);
  C550_CHECK_CUDA(out);
  C550_CHECK_CUDA(y);
  const int M = res.size(0);
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const bool w_shared = (w.numel() == 2048);
  const bool has_inj = inj.has_value();
  const __maca_bfloat16* inj_p =
      has_inj ? reinterpret_cast<const __maca_bfloat16*>(inj.value().data_ptr())
              : nullptr;
  int64_t s_inj = has_inj ? inj.value().stride(0) : 0;
#define LAUNCH_HCN(HI, WS)                                                    \
  hc_combine_norm_4x2048_c550_kernel<HI, WS><<<dim3(M, 4), 256, 0, stream>>>( \
      reinterpret_cast<const __maca_bfloat16*>(block_out.data_ptr()),         \
      reinterpret_cast<const __maca_bfloat16*>(res.data_ptr()), inj_p,        \
      reinterpret_cast<const __maca_bfloat16*>(w.data_ptr()),                 \
      reinterpret_cast<__maca_bfloat16*>(out.data_ptr()),                     \
      reinterpret_cast<__maca_bfloat16*>(y.data_ptr()), block_out.stride(0),  \
      res.stride(0), s_inj, out.stride(0), y.stride(0), (float)eps)
  if (has_inj && w_shared)
    LAUNCH_HCN(true, true);
  else if (has_inj && !w_shared)
    LAUNCH_HCN(true, false);
  else if (!has_inj && w_shared)
    LAUNCH_HCN(false, true);
  else
    LAUNCH_HCN(false, false);
#undef LAUNCH_HCN
}

void hc_gate_mix_4x2048(torch::Tensor x, torch::Tensor g, torch::Tensor y) {
  C550_CHECK_CUDA(x);
  C550_CHECK_CUDA(g);
  C550_CHECK_CUDA(y);
  const int M = x.size(0);
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  hc_gate_mix_4x2048_c550_kernel<<<M, 256, 0, stream>>>(
      reinterpret_cast<const __maca_bfloat16*>(x.data_ptr()),
      reinterpret_cast<const __maca_bfloat16*>(g.data_ptr()),
      reinterpret_cast<__maca_bfloat16*>(y.data_ptr()), x.stride(0),
      g.stride(0), y.stride(0));
}

void hc_silu_256(torch::Tensor x, torch::Tensor y, int hc_count) {
  C550_CHECK_CUDA(x);
  C550_CHECK_CUDA(y);
  const int M = x.size(0);
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  hc_silu_256_c550_kernel<<<(M + 3) / 4, 256, 0, stream>>>(
      reinterpret_cast<const __maca_bfloat16*>(x.data_ptr()),
      reinterpret_cast<__maca_bfloat16*>(y.data_ptr()), x.stride(0),
      y.stride(0), 1.0f / (float)hc_count, M);
}

void silu_mul_int8_quant_512(torch::Tensor gate_up, torch::Tensor q,
                             torch::Tensor s) {
  C550_CHECK_CUDA(gate_up);
  C550_CHECK_CUDA(q);
  C550_CHECK_CUDA(s);
  const int M = gate_up.size(0);
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  silu_mul_int8_quant_512_c550_kernel<<<(M + 3) / 4, 256, 0, stream>>>(
      reinterpret_cast<const __maca_bfloat16*>(gate_up.data_ptr()),
      q.data_ptr<int8_t>(), s.data_ptr<float>(), gate_up.stride(0), q.stride(0),
      M);
}

void moe_sum_sigmoid_mul_add_2048(torch::Tensor expert_output,
                                  torch::Tensor gate, torch::Tensor shared_out,
                                  torch::Tensor output) {
  C550_CHECK_CUDA(expert_output);
  C550_CHECK_CUDA(gate);
  C550_CHECK_CUDA(shared_out);
  C550_CHECK_CUDA(output);
  const int M = output.size(0);
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  if (M <= 64) {
    moe_sum_sigmoid_mul_add_2048_c550_kernel<2><<<dim3(M, 2), 128, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(expert_output.data_ptr()),
        reinterpret_cast<const __maca_bfloat16*>(gate.data_ptr()),
        reinterpret_cast<const __maca_bfloat16*>(shared_out.data_ptr()),
        reinterpret_cast<__maca_bfloat16*>(output.data_ptr()),
        expert_output.stride(0), expert_output.stride(1), gate.stride(0),
        shared_out.stride(0), output.stride(0));
  } else {
    moe_sum_sigmoid_mul_add_2048_c550_kernel<1><<<dim3(M, 1), 256, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(expert_output.data_ptr()),
        reinterpret_cast<const __maca_bfloat16*>(gate.data_ptr()),
        reinterpret_cast<const __maca_bfloat16*>(shared_out.data_ptr()),
        reinterpret_cast<__maca_bfloat16*>(output.data_ptr()),
        expert_output.stride(0), expert_output.stride(1), gate.stride(0),
        shared_out.stride(0), output.stride(0));
  }
}

void qsa_dequant_nvfp4_paged_to_fp16(
    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor block_table,
    torch::Tensor kv_req_ids, torch::Tensor kv_local_pos, torch::Tensor k_out,
    torch::Tensor v_out, int page_size) {
  C550_CHECK_CUDA(k_cache);
  C550_CHECK_CUDA(v_cache);
  C550_CHECK_CUDA(block_table);
  C550_CHECK_CUDA(kv_req_ids);
  C550_CHECK_CUDA(kv_local_pos);
  C550_CHECK_CUDA(k_out);
  C550_CHECK_CUDA(v_out);
  const int total_kv = (int)kv_req_ids.numel();
  if (total_kv == 0) return;
  const int num_kv_heads = (int)k_out.size(1);
  const int num_blocks = (int)k_cache.size(0);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  dim3 grid((total_kv + 15) / 16, num_kv_heads);
  qsa_dequant_nvfp4_paged_to_fp16_c550_kernel<<<grid, 256, 0, stream>>>(
      k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
      block_table.data_ptr<int32_t>(), kv_req_ids.data_ptr<int32_t>(),
      kv_local_pos.data_ptr<int32_t>(),
      reinterpret_cast<__half*>(k_out.data_ptr()),
      reinterpret_cast<__half*>(v_out.data_ptr()), k_cache.stride(0),
      k_cache.stride(1), k_cache.stride(2), v_cache.stride(0),
      v_cache.stride(1), v_cache.stride(2), block_table.stride(0),
      k_out.stride(0), k_out.stride(1), v_out.stride(0), v_out.stride(1),
      total_kv, page_size, num_blocks);
}

void silu_mul_bf16_int8_quant_512(torch::Tensor gate_up, torch::Tensor q,
                                  torch::Tensor s) {
  C550_CHECK_CUDA(gate_up);
  C550_CHECK_CUDA(q);
  C550_CHECK_CUDA(s);
  const int M = (int)gate_up.size(0);
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  silu_mul_bf16_int8_quant_512_c550_kernel<<<(M + 3) / 4, 256, 0, stream>>>(
      reinterpret_cast<const __maca_bfloat16*>(gate_up.data_ptr()),
      q.data_ptr<int8_t>(), s.data_ptr<float>(), gate_up.stride(0), q.stride(0),
      M);
}

void gdn_mtp_epilogue_flat(torch::Tensor out, torch::Tensor sum_sq,
                           torch::Tensor z, torch::Tensor norm_w,
                           torch::Tensor cu_seqlens, double eps, int total_rows,
                           int num_requests, int NV, bool sigmoid_gate) {
  C550_CHECK_CUDA(out);
  C550_CHECK_CUDA(sum_sq);
  C550_CHECK_CUDA(z);
  C550_CHECK_CUDA(norm_w);
  C550_CHECK_CUDA(cu_seqlens);
  if (total_rows == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  bool w_is_f32 = (norm_w.scalar_type() == torch::kFloat32);
  int grid = (total_rows + 15) / 16;
  if (sigmoid_gate) {
    gdn_mtp_epilogue_flat_c550_kernel<true><<<grid, 256, 0, stream>>>(
        reinterpret_cast<__maca_bfloat16*>(out.data_ptr()),
        sum_sq.data_ptr<float>(),
        reinterpret_cast<const __maca_bfloat16*>(z.data_ptr()),
        reinterpret_cast<const __maca_bfloat16*>(norm_w.data_ptr()),
        cu_seqlens.data_ptr<int32_t>(), z.stride(0), z.stride(1), (float)eps,
        total_rows, num_requests, NV, w_is_f32);
  } else {
    gdn_mtp_epilogue_flat_c550_kernel<false><<<grid, 256, 0, stream>>>(
        reinterpret_cast<__maca_bfloat16*>(out.data_ptr()),
        sum_sq.data_ptr<float>(),
        reinterpret_cast<const __maca_bfloat16*>(z.data_ptr()),
        reinterpret_cast<const __maca_bfloat16*>(norm_w.data_ptr()),
        cu_seqlens.data_ptr<int32_t>(), z.stride(0), z.stride(1), (float)eps,
        total_rows, num_requests, NV, w_is_f32);
  }
}

void gdn_wy_commit_f16_uint4_v2(
    torch::Tensor state_ptrs, torch::Tensor state_strides,
    torch::Tensor layer_ids, torch::Tensor layer_bt_ptrs, torch::Tensor rep_k,
    torch::Tensor rep_delta, torch::Tensor rep_log_g,
    torch::Tensor pending_num_reqs, torch::Tensor saved_src,
    torch::Tensor saved_dst, torch::Tensor saved_bos,
    torch::Tensor saved_num_toks, torch::Tensor saved_batch_idx,
    torch::Tensor saved_seq_lens, torch::Tensor num_accepted_tokens_gpu,
    torch::Tensor idx_mapping,
    c10::optional<torch::Tensor> num_computed_tokens_gpu,
    torch::Tensor wy_committed_req_mask, int64_t bt_stride_req,
    int64_t max_tok_per_layer, int MAX_REQS, int H, int HV, int BT,
    int mamba_block_size, bool use_sr, bool inplace_spec_slot,
    bool has_align_bt, int n_launch, int num_layers, int bv, int nthreads) {
  C550_CHECK_CUDA(state_ptrs);
  C550_CHECK_CUDA(state_strides);
  C550_CHECK_CUDA(layer_ids);
  C550_CHECK_CUDA(layer_bt_ptrs);
  C550_CHECK_CUDA(rep_k);
  C550_CHECK_CUDA(rep_delta);
  C550_CHECK_CUDA(rep_log_g);
  C550_CHECK_CUDA(pending_num_reqs);
  C550_CHECK_CUDA(saved_src);
  C550_CHECK_CUDA(saved_dst);
  C550_CHECK_CUDA(saved_bos);
  C550_CHECK_CUDA(saved_num_toks);
  C550_CHECK_CUDA(saved_batch_idx);
  C550_CHECK_CUDA(saved_seq_lens);
  C550_CHECK_CUDA(num_accepted_tokens_gpu);
  C550_CHECK_CUDA(idx_mapping);
  C550_CHECK_OPT_CUDA(num_computed_tokens_gpu);
  C550_CHECK_CUDA(wy_committed_req_mask);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const void* comp_ptr = num_computed_tokens_gpu.has_value()
                             ? num_computed_tokens_gpu.value().data_ptr()
                             : nullptr;
  const bool has_comp = (comp_ptr != nullptr);
  const bool comp_is_i64 =
      has_comp &&
      (num_computed_tokens_gpu.value().scalar_type() == torch::kInt64);
  const bool acc_is_i64 =
      (num_accepted_tokens_gpu.scalar_type() == torch::kInt64);
  const bool idx_is_i64 = (idx_mapping.scalar_type() == torch::kInt64);
  const int64_t idx_len = idx_mapping.numel();

#define LAUNCH_V2(BV_, NT_, SR_, INP_, HC_, HA_)                               \
  do {                                                                         \
    dim3 grid(128 / (BV_), n_launch, num_layers * HV);                         \
    gdn_wy_commit_f16_uint4_v2_kernel<BV_, NT_, SR_, INP_, HC_, HA_>           \
        <<<grid, NT_, 0, stream>>>(                                            \
            state_ptrs.data_ptr<int64_t>(), state_strides.data_ptr<int64_t>(), \
            layer_ids.data_ptr<int32_t>(), layer_bt_ptrs.data_ptr<int64_t>(),  \
            rep_k.data_ptr<float>(), rep_delta.data_ptr<float>(),              \
            rep_log_g.data_ptr<float>(), pending_num_reqs.data_ptr<int32_t>(), \
            saved_src.data_ptr<int64_t>(), saved_dst.data_ptr<int64_t>(),      \
            saved_bos.data_ptr<int64_t>(), saved_num_toks.data_ptr<int64_t>(), \
            saved_batch_idx.data_ptr<int32_t>(),                               \
            saved_seq_lens.data_ptr<int32_t>(),                                \
            num_accepted_tokens_gpu.data_ptr(), acc_is_i64,                    \
            idx_mapping.data_ptr(), idx_is_i64, comp_ptr, comp_is_i64,         \
            wy_committed_req_mask.data_ptr<int8_t>(), bt_stride_req, idx_len,  \
            max_tok_per_layer, MAX_REQS, H, HV, BT, mamba_block_size);         \
  } while (0)

#define DISPATCH_NT(BV_, NT_)                                        \
  if (use_sr && inplace_spec_slot && has_comp && has_align_bt)       \
    LAUNCH_V2(BV_, NT_, true, true, true, true);                     \
  else if (use_sr && inplace_spec_slot && has_comp && !has_align_bt) \
    LAUNCH_V2(BV_, NT_, true, true, true, false);                    \
  else if (use_sr && !inplace_spec_slot && has_comp && has_align_bt) \
    LAUNCH_V2(BV_, NT_, true, false, true, true);                    \
  else if (!use_sr && inplace_spec_slot && has_comp && has_align_bt) \
    LAUNCH_V2(BV_, NT_, false, true, true, true);                    \
  else                                                               \
    LAUNCH_V2(BV_, NT_, true, true, false, false)

  if (nthreads == 128) {
    if (bv == 16) {
      DISPATCH_NT(16, 128);
    } else if (bv == 32) {
      DISPATCH_NT(32, 128);
    } else if (bv == 64) {
      DISPATCH_NT(64, 128);
    } else {
      DISPATCH_NT(128, 128);
    }
  } else {
    if (bv == 16) {
      DISPATCH_NT(16, 256);
    } else if (bv == 32) {
      DISPATCH_NT(32, 256);
    } else if (bv == 64) {
      DISPATCH_NT(64, 256);
    } else {
      DISPATCH_NT(128, 256);
    }
  }
#undef DISPATCH_NT
#undef LAUNCH_V2
}

void gemma_rmsnorm_bf16_c550(torch::Tensor x, torch::Tensor w, torch::Tensor y,
                             double eps) {
  C550_CHECK_CUDA(x);
  C550_CHECK_CUDA(w);
  C550_CHECK_CUDA(y);
  const int M = (int)x.size(0);
  const int H = (int)x.size(1);
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  if (H == 2048) {
    gemma_rmsnorm_2048_c550_kernel<false><<<M, 256, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __maca_bfloat16*>(w.data_ptr()),
        reinterpret_cast<__maca_bfloat16*>(y.data_ptr()), nullptr, nullptr,
        x.stride(0), y.stride(0), (float)eps);
  } else {
    TORCH_CHECK(H == 8192, "Expected H=2048 or 8192, got ", H);
    gemma_rmsnorm_8192_c550_kernel<false><<<M, 256, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __maca_bfloat16*>(w.data_ptr()),
        reinterpret_cast<__maca_bfloat16*>(y.data_ptr()), nullptr, nullptr,
        x.stride(0), y.stride(0), (float)eps);
  }
}

void gemma_rmsnorm_int8_quant_c550(torch::Tensor x, torch::Tensor w,
                                   torch::Tensor q, torch::Tensor s,
                                   double eps) {
  C550_CHECK_CUDA(x);
  C550_CHECK_CUDA(w);
  C550_CHECK_CUDA(q);
  C550_CHECK_CUDA(s);
  const int M = (int)x.size(0);
  const int H = (int)x.size(1);
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  if (H == 2048) {
    gemma_rmsnorm_2048_c550_kernel<true><<<M, 256, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __maca_bfloat16*>(w.data_ptr()), nullptr,
        q.data_ptr<int8_t>(), s.data_ptr<float>(), x.stride(0), 0, (float)eps);
  } else {
    TORCH_CHECK(H == 8192, "Expected H=2048 or 8192, got ", H);
    gemma_rmsnorm_8192_c550_kernel<true><<<M, 256, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __maca_bfloat16*>(w.data_ptr()), nullptr,
        q.data_ptr<int8_t>(), s.data_ptr<float>(), x.stride(0), 0, (float)eps);
  }
}

void silu_mul_int8_quant_512_extract_router(torch::Tensor fused_out,
                                            torch::Tensor q, torch::Tensor s,
                                            torch::Tensor router_out) {
  C550_CHECK_CUDA(fused_out);
  C550_CHECK_CUDA(q);
  C550_CHECK_CUDA(s);
  C550_CHECK_CUDA(router_out);
  const int M = static_cast<int>(fused_out.size(0));
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const bool router_f32 = (router_out.scalar_type() == torch::kFloat32);
  if (router_f32) {
    silu_mul_int8_quant_512_extract_router_c550_kernel<true>
        <<<(M + 3) / 4, 256, 0, stream>>>(
            reinterpret_cast<const __maca_bfloat16*>(fused_out.data_ptr()),
            q.data_ptr<int8_t>(), s.data_ptr<float>(), router_out.data_ptr(),
            fused_out.stride(0), q.stride(0), M);
  } else {
    silu_mul_int8_quant_512_extract_router_c550_kernel<false>
        <<<(M + 3) / 4, 256, 0, stream>>>(
            reinterpret_cast<const __maca_bfloat16*>(fused_out.data_ptr()),
            q.data_ptr<int8_t>(), s.data_ptr<float>(), router_out.data_ptr(),
            fused_out.stride(0), q.stride(0), M);
  }
}

void hc_down_reduce_silu_inject_w9(torch::Tensor partials,
                                   c10::optional<torch::Tensor> lora_bf16,
                                   c10::optional<torch::Tensor> lora_q,
                                   c10::optional<torch::Tensor> lora_s,
                                   c10::optional<torch::Tensor> inj_out,
                                   int64_t hc_count) {
  C550_CHECK_CUDA(partials);
  C550_CHECK_OPT_CUDA(lora_bf16);
  C550_CHECK_OPT_CUDA(lora_q);
  C550_CHECK_OPT_CUDA(lora_s);
  C550_CHECK_OPT_CUDA(inj_out);
  const int sk = static_cast<int>(partials.size(0));
  const int M = static_cast<int>(partials.size(1));
  const int n_tot = static_cast<int>(partials.size(2));
  if (M == 0) return;
  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const bool quant_lora = lora_q.has_value() && lora_s.has_value();
  const bool has_inj = inj_out.has_value();
  __maca_bfloat16* lbf_ptr =
      lora_bf16.has_value()
          ? reinterpret_cast<__maca_bfloat16*>(lora_bf16->data_ptr())
          : nullptr;
  int8_t* lq_ptr = quant_lora ? lora_q->data_ptr<int8_t>() : nullptr;
  float* ls_ptr = quant_lora ? lora_s->data_ptr<float>() : nullptr;
  __maca_bfloat16* inj_ptr =
      has_inj ? reinterpret_cast<__maca_bfloat16*>(inj_out->data_ptr())
              : nullptr;

#define LAUNCH_HC_RED(SK_, Q_, HI_)                                        \
  hc_down_reduce_silu_inject_w9_c550_kernel<SK_, Q_, HI_>                  \
      <<<M, 256, 0, stream>>>(partials.data_ptr<float>(), lbf_ptr, lq_ptr, \
                              ls_ptr, inj_ptr, M, n_tot, inv_hc)

  if (sk == 16) {
    if (quant_lora && has_inj)
      LAUNCH_HC_RED(16, true, true);
    else if (quant_lora && !has_inj)
      LAUNCH_HC_RED(16, true, false);
    else if (!quant_lora && has_inj)
      LAUNCH_HC_RED(16, false, true);
    else
      LAUNCH_HC_RED(16, false, false);
  } else if (sk == 8) {
    if (quant_lora && has_inj)
      LAUNCH_HC_RED(8, true, true);
    else if (quant_lora && !has_inj)
      LAUNCH_HC_RED(8, true, false);
    else if (!quant_lora && has_inj)
      LAUNCH_HC_RED(8, false, true);
    else
      LAUNCH_HC_RED(8, false, false);
  } else {
    TORCH_CHECK(false, "hc_down_reduce_silu_inject_w9: unsupported SK=", sk);
  }
#undef LAUNCH_HC_RED
}

void hc_silu_int8_quant_256(torch::Tensor x, torch::Tensor q, torch::Tensor s,
                            int64_t hc_count) {
  C550_CHECK_CUDA(x);
  C550_CHECK_CUDA(q);
  C550_CHECK_CUDA(s);
  const int M = static_cast<int>(x.size(0));
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  hc_silu_int8_quant_256_c550_kernel<<<(M + 3) / 4, 256, 0, stream>>>(
      reinterpret_cast<const __maca_bfloat16*>(x.data_ptr()),
      q.data_ptr<int8_t>(), s.data_ptr<float>(), x.stride(0),
      1.0f / static_cast<float>(hc_count), M);
}

void hc_combine_norm_int8_quant_4x2048(
    c10::optional<torch::Tensor> block_opt, torch::Tensor res,
    c10::optional<torch::Tensor> inj_opt, torch::Tensor w,
    c10::optional<torch::Tensor> out_opt, torch::Tensor y, torch::Tensor q,
    torch::Tensor s, double eps, bool w_shared) {
  C550_CHECK_OPT_CUDA(block_opt);
  C550_CHECK_CUDA(res);
  C550_CHECK_OPT_CUDA(inj_opt);
  C550_CHECK_CUDA(w);
  C550_CHECK_OPT_CUDA(out_opt);
  C550_CHECK_CUDA(y);
  C550_CHECK_CUDA(q);
  C550_CHECK_CUDA(s);
  const int M = static_cast<int>(res.size(0));
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const bool has_combine = block_opt.has_value() && out_opt.has_value();
  const bool has_inj = has_combine && inj_opt.has_value();
  const __maca_bfloat16* b_ptr =
      has_combine
          ? reinterpret_cast<const __maca_bfloat16*>(block_opt->data_ptr())
          : nullptr;
  const __maca_bfloat16* r_ptr =
      reinterpret_cast<const __maca_bfloat16*>(res.data_ptr());
  const __maca_bfloat16* i_ptr =
      has_inj ? reinterpret_cast<const __maca_bfloat16*>(inj_opt->data_ptr())
              : nullptr;
  const __maca_bfloat16* w_ptr =
      reinterpret_cast<const __maca_bfloat16*>(w.data_ptr());
  __maca_bfloat16* o_ptr =
      has_combine ? reinterpret_cast<__maca_bfloat16*>(out_opt->data_ptr())
                  : nullptr;
  __maca_bfloat16* y_ptr = reinterpret_cast<__maca_bfloat16*>(y.data_ptr());
  int64_t sb = has_combine ? block_opt->stride(0) : 0;
  int64_t sr = res.stride(0);
  int64_t si = has_inj ? inj_opt->stride(0) : 0;
  int64_t so = has_combine ? out_opt->stride(0) : 0;
  int64_t sy = y.stride(0);
  float feps = static_cast<float>(eps);

#define LAUNCH_HCNQ(HC_, HI_, WS_)                                           \
  hc_combine_norm_int8_quant_4x2048_c550_kernel<HC_, HI_, WS_>               \
      <<<M, 256, 0, stream>>>(b_ptr, r_ptr, i_ptr, w_ptr, o_ptr, y_ptr,      \
                              q.data_ptr<int8_t>(), s.data_ptr<float>(), sb, \
                              sr, si, so, sy, feps)

  if (has_combine) {
    if (has_inj && !w_shared)
      LAUNCH_HCNQ(true, true, false);
    else if (has_inj && w_shared)
      LAUNCH_HCNQ(true, true, true);
    else if (!has_inj && !w_shared)
      LAUNCH_HCNQ(true, false, false);
    else
      LAUNCH_HCNQ(true, false, true);
  } else {
    if (!w_shared)
      LAUNCH_HCNQ(false, false, false);
    else
      LAUNCH_HCNQ(false, false, true);
  }
#undef LAUNCH_HCNQ
}

// ============================================================================
// Wave 13: 2-Stage Zero-Semaphore Wave64 BF16 Argmax (M=1..64, V=248320, bd=0)
// ============================================================================
namespace {
__device__ __forceinline__ void w13_warp_reduce_argmax64(float& val, int& idx) {
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1) {
    float ov = __shfl_xor_sync(~0ULL, val, off);
    int oi = __shfl_xor_sync(~0ULL, idx, off);
    if (ov > val || (ov == val && oi < idx)) {
      val = ov;
      idx = oi;
    }
  }
}

__global__ void __launch_bounds__(256)
    argmax_bf16_stage1_c550_kernel(const __maca_bfloat16* __restrict__ logits,
                                   int64_t stride_m,
                                   float* __restrict__ blk_val,
                                   int32_t* __restrict__ blk_idx, int V,
                                   int n_blocks) {
  const int row = blockIdx.x;
  const int bid = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;
  const int col_base = bid * 4096;
  const __maca_bfloat16* rp = logits + static_cast<int64_t>(row) * stride_m;

  float bv = -INFINITY;
  int bi = col_base;
  if (col_base + 4096 <= V) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      int col = col_base + (it * 256 + tid) * 8;
      float v[8];
      load_bf16x8(reinterpret_cast<const uint4*>(rp + col), v);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (v[j] > bv || (v[j] == bv && (col + j) < bi)) {
          bv = v[j];
          bi = col + j;
        }
      }
    }
  } else {
    for (int it = 0; it < 2; ++it) {
      int col = col_base + (it * 256 + tid) * 8;
      if (col + 8 <= V) {
        float v[8];
        load_bf16x8(reinterpret_cast<const uint4*>(rp + col), v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (v[j] > bv || (v[j] == bv && (col + j) < bi)) {
            bv = v[j];
            bi = col + j;
          }
        }
      } else {
        for (int j = 0; j < 8; ++j) {
          if (col + j < V) {
            float vj = __bfloat162float(rp[col + j]);
            if (vj > bv || (vj == bv && (col + j) < bi)) {
              bv = vj;
              bi = col + j;
            }
          }
        }
      }
    }
  }
  w13_warp_reduce_argmax64(bv, bi);
  __shared__ float sv[4];
  __shared__ int si[4];
  if (lid == 0) {
    sv[wid] = bv;
    si[wid] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = sv[0];
    int fi = si[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) {
        fv = sv[w];
        fi = si[w];
      }
    }
    blk_val[static_cast<int64_t>(row) * n_blocks + bid] = fv;
    blk_idx[static_cast<int64_t>(row) * n_blocks + bid] = fi;
  }
}

__global__ void __launch_bounds__(64)
    argmax_bf16_stage2_c550_kernel(const float* __restrict__ blk_val,
                                   const int32_t* __restrict__ blk_idx,
                                   int64_t* __restrict__ out_idx,
                                   int n_blocks) {
  const int row = blockIdx.x;
  const int lid = threadIdx.x;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int b = lid; b < n_blocks; b += 64) {
    float v = blk_val[static_cast<int64_t>(row) * n_blocks + b];
    int idx = blk_idx[static_cast<int64_t>(row) * n_blocks + b];
    if (v > bv || (v == bv && idx < bi)) {
      bv = v;
      bi = idx;
    }
  }
  w13_warp_reduce_argmax64(bv, bi);
  if (lid == 0) out_idx[row] = static_cast<int64_t>(bi);
}

}  // namespace

void argmax_bf16_vocab_c550(torch::Tensor logits, torch::Tensor tmp_val,
                            torch::Tensor tmp_idx, torch::Tensor out_idx) {
  C550_CHECK_CUDA(logits);
  C550_CHECK_CUDA(tmp_val);
  C550_CHECK_CUDA(tmp_idx);
  C550_CHECK_CUDA(out_idx);
  const int M = static_cast<int>(logits.size(0));
  const int V = static_cast<int>(logits.size(1));
  if (M == 0 || V == 0) return;
  const int n_blocks = (V + 4095) / 4096;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  argmax_bf16_stage1_c550_kernel<<<dim3(M, n_blocks), 256, 0, stream>>>(
      reinterpret_cast<const __maca_bfloat16*>(logits.data_ptr()),
      logits.stride(0), tmp_val.data_ptr<float>(), tmp_idx.data_ptr<int32_t>(),
      V, n_blocks);
  argmax_bf16_stage2_c550_kernel<<<M, 64, 0, stream>>>(
      tmp_val.data_ptr<float>(), tmp_idx.data_ptr<int32_t>(),
      out_idx.data_ptr<int64_t>(), n_blocks);
}

// ============================================================================
// Wave 13: No-Spill GDN WY Commit v3 (acc=1..8 SMEM float4 LDS, BV=32/64/128,
// bd=0)
// ============================================================================
namespace {
template <int BV, int NTHREADS, int MODE, bool USE_SR, bool INPLACE_SPEC_SLOT,
          bool HAS_COMPUTED_TOKENS, bool HAS_ALIGN_BT>
__global__ void __launch_bounds__(NTHREADS) gdn_wy_commit_f16_uint4_v3_kernel(
    const int64_t* __restrict__ state_ptrs,
    const int64_t* __restrict__ state_strides,
    const int32_t* __restrict__ layer_ids,
    const int64_t* __restrict__ layer_bt_ptrs, const float* __restrict__ rep_k,
    const float* __restrict__ rep_delta, const float* __restrict__ rep_log_g,
    const int32_t* __restrict__ pending_num_reqs,
    const int64_t* __restrict__ saved_src,
    const int64_t* __restrict__ saved_dst,
    const int64_t* __restrict__ saved_bos,
    const int64_t* __restrict__ saved_num_toks,
    const int32_t* __restrict__ saved_batch_idx,
    const int32_t* __restrict__ saved_seq_lens,
    const void* __restrict__ num_accepted_tokens_gpu, bool acc_is_i64,
    const void* __restrict__ idx_mapping, bool idx_is_i64,
    const void* __restrict__ num_computed_tokens_gpu, bool comp_is_i64,
    int8_t* __restrict__ wy_committed_req_mask, int64_t bt_stride_req,
    int64_t idx_mapping_len, int64_t max_tok_per_layer, int MAX_REQS, int H,
    int HV, int BT, int MAMBA_BLOCK_SIZE) {
  constexpr int K = 128;
  constexpr int V = 128;
  constexpr int ROWS_PER_ITER = NTHREADS / 16;
  const int i_v_blk = blockIdx.x;
  const int i_n = blockIdx.y;
  const int lh = blockIdx.z;
  const int i_l = lh / HV;
  const int i_hv = lh % HV;
  const int i_h = i_hv / (HV / H);

  if (i_n >= pending_num_reqs[0]) return;
  const int64_t src = saved_src[(size_t)i_l * MAX_REQS + i_n];
  if (src <= 0) return;
  const int64_t batch_idx = saved_batch_idx[i_n];
  if (batch_idx < 0 || batch_idx >= idx_mapping_len) return;
  const int64_t req_slot = load_int_any(idx_mapping, idx_is_i64, batch_idx);
  if (req_slot < 0) return;

  int acc = (int)load_int_any(num_accepted_tokens_gpu, acc_is_i64, req_slot);
  const int max_t = (int)saved_num_toks[i_n];
  if (acc > max_t) acc = max_t;
  if (acc > 16) acc = 16;
  if (acc <= 0) return;

  int64_t dst;
  if constexpr (INPLACE_SPEC_SLOT) {
    dst = src;
  } else {
    dst = saved_dst[((size_t)i_l * MAX_REQS + i_n) * BT + (acc - 1)];
    if (dst <= 0) return;
  }

  const int64_t bos = saved_bos[i_n];
  const int64_t stride_slot = state_strides[i_l];
  const int32_t layer_id = layer_ids[i_l];
  const int tid = threadIdx.x;

  const float* k_base = rep_k + (size_t)i_l * max_tok_per_layer * H * K;
  const float* d_base = rep_delta + (size_t)i_l * max_tok_per_layer * HV * V;
  const float* g_base = rep_log_g + (size_t)i_l * max_tok_per_layer * HV;

  __shared__ float smem_k[8][K];
  __shared__ float smem_d[8][BV];
  __shared__ float smem_log_g[16];
  __shared__ float smem_scale_b[16];
  __shared__ float smem_scale_a[16];

  const int v_start = i_v_blk * BV;
  if (tid < acc) {
    smem_log_g[tid] = g_base[(bos + tid) * HV + i_hv];
  }
  const int smem_rows = acc < 8 ? acc : 8;
  for (int idx = tid; idx < smem_rows * 32; idx += NTHREADS) {
    int t = idx >> 5;
    int k4 = (idx & 31) << 2;
    *reinterpret_cast<float4*>(&smem_k[t][k4]) =
        *reinterpret_cast<const float4*>(k_base + ((bos + t) * H + i_h) * K +
                                         k4);
  }
  constexpr int BV4 = BV / 4;
  for (int idx = tid; idx < smem_rows * BV4; idx += NTHREADS) {
    int t = idx / BV4;
    int dv4 = (idx % BV4) * 4;
    *reinterpret_cast<float4*>(&smem_d[t][dv4]) =
        *reinterpret_cast<const float4*>(d_base + ((bos + t) * HV + i_hv) * V +
                                         v_start + dv4);
  }
  __syncthreads();

  int64_t new_num_computed;
  if constexpr (HAS_COMPUTED_TOKENS) {
    new_num_computed =
        load_int_any(num_computed_tokens_gpu, comp_is_i64, req_slot);
  } else {
    new_num_computed = (int64_t)saved_seq_lens[i_n] - max_t + acc;
  }

  bool crossed_align = false;
  int k_align = acc;
  int64_t align_dst = 0;
  int64_t aligned_pos = 0;
  if constexpr (HAS_ALIGN_BT && HAS_COMPUTED_TOKENS) {
    if (MAMBA_BLOCK_SIZE > 0) {
      int64_t num_tokens_running = new_num_computed - acc + 1;
      aligned_pos = (new_num_computed / MAMBA_BLOCK_SIZE) * MAMBA_BLOCK_SIZE;
      crossed_align = (aligned_pos >= num_tokens_running) && (aligned_pos > 0);
      if (crossed_align) {
        k_align = (int)(aligned_pos - num_tokens_running + 1);
        int64_t dest_col = aligned_pos / MAMBA_BLOCK_SIZE - 1;
        if constexpr (INPLACE_SPEC_SLOT) {
          int64_t bt_addr = layer_bt_ptrs[i_l];
          if (bt_addr != 0) {
            const int32_t* bt_ptr = reinterpret_cast<const int32_t*>(bt_addr);
            align_dst = bt_ptr[req_slot * bt_stride_req + dest_col];
          }
        } else {
          align_dst =
              saved_dst[((size_t)i_l * MAX_REQS + i_n) * BT + (k_align - 1)];
        }
      }
    }
  }

  const bool do_step_a =
      crossed_align && (k_align > 0) && (k_align < acc) && (align_dst > 0);
  const bool do_mirror = INPLACE_SPEC_SLOT && HAS_ALIGN_BT && crossed_align &&
                         (k_align == acc) && (align_dst > 0) &&
                         (align_dst != dst);

  const float log_g_end = smem_log_g[acc - 1];
  const float g_end = expf(log_g_end);
  if (tid < acc) {
    smem_scale_b[tid] = expf(fminf(log_g_end - smem_log_g[tid], 0.0f));
  }
  float g_al_end = 0.0f;
  uint32_t seed_al = 0;
  if (do_step_a) {
    float log_g_al = smem_log_g[k_align - 1];
    g_al_end = expf(log_g_al);
    if (tid < k_align) {
      smem_scale_a[tid] = expf(fminf(log_g_al - smem_log_g[tid], 0.0f));
    }
    seed_al = sr_mix_seed((int32_t)aligned_pos, layer_id);
  }
  __syncthreads();
  const uint32_t seed_acc = sr_mix_seed((int32_t)new_num_computed, layer_id);

  const int row_in_blk = tid >> 4;
  const int k_base_idx = (tid & 15) * 8;
  __half* sp = reinterpret_cast<__half*>(state_ptrs[i_l]);
  __half* sp_src = sp + src * stride_slot;
  __half* sp_dst = sp + dst * stride_slot;

  if (!do_step_a && !do_mirror && acc <= 8) {
    constexpr int N_ITERS = BV / ROWS_PER_ITER;
    if constexpr (MODE == 0) {
      int dv = row_in_blk;
      uint32_t elem_cur =
          (uint32_t)(i_hv * (V * K) + (v_start + dv) * K + k_base_idx);
      uint4 raw_cur = *reinterpret_cast<const uint4*>(sp_src + elem_cur);
#pragma unroll
      for (int it = 0; it < N_ITERS; ++it) {
        uint4 raw_next;
        int dv_next = dv + ROWS_PER_ITER;
        uint32_t elem_next = elem_cur + (uint32_t)(ROWS_PER_ITER * K);
        if (it + 1 < N_ITERS) {
          raw_next = *reinterpret_cast<const uint4*>(sp_src + elem_next);
        }
        const __half* h = reinterpret_cast<const __half*>(&raw_cur);
        float b[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) b[j] = __half2float(h[j]) * g_end;
        for (int t = 0; t < acc; ++t) {
          float ds = smem_d[t][dv] * smem_scale_b[t];
          const float4 k_lo =
              *reinterpret_cast<const float4*>(&smem_k[t][k_base_idx]);
          const float4 k_hi =
              *reinterpret_cast<const float4*>(&smem_k[t][k_base_idx + 4]);
          b[0] = fmaf(ds, k_lo.x, b[0]);
          b[1] = fmaf(ds, k_lo.y, b[1]);
          b[2] = fmaf(ds, k_lo.z, b[2]);
          b[3] = fmaf(ds, k_lo.w, b[3]);
          b[4] = fmaf(ds, k_hi.x, b[4]);
          b[5] = fmaf(ds, k_hi.y, b[5]);
          b[6] = fmaf(ds, k_hi.z, b[6]);
          b[7] = fmaf(ds, k_hi.w, b[7]);
        }
        *reinterpret_cast<uint4*>(sp_dst + elem_cur) =
            pack_f16x8_sr(b, seed_acc, elem_cur, USE_SR);
        raw_cur = raw_next;
        dv = dv_next;
        elem_cur = elem_next;
      }
    } else {
      float rk[4][8];
      float sb[4];
      const int n_hoist = acc < 4 ? acc : 4;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        sb[t] = (t < n_hoist) ? smem_scale_b[t] : 0.0f;
        if (t < n_hoist) {
          const float4 k_lo =
              *reinterpret_cast<const float4*>(&smem_k[t][k_base_idx]);
          const float4 k_hi =
              *reinterpret_cast<const float4*>(&smem_k[t][k_base_idx + 4]);
          rk[t][0] = k_lo.x;
          rk[t][1] = k_lo.y;
          rk[t][2] = k_lo.z;
          rk[t][3] = k_lo.w;
          rk[t][4] = k_hi.x;
          rk[t][5] = k_hi.y;
          rk[t][6] = k_hi.z;
          rk[t][7] = k_hi.w;
        }
      }
      int dv = row_in_blk;
      uint32_t elem_cur =
          (uint32_t)(i_hv * (V * K) + (v_start + dv) * K + k_base_idx);
      uint4 raw_cur = *reinterpret_cast<const uint4*>(sp_src + elem_cur);
#pragma unroll
      for (int it = 0; it < N_ITERS; ++it) {
        uint4 raw_next;
        int dv_next = dv + ROWS_PER_ITER;
        uint32_t elem_next = elem_cur + (uint32_t)(ROWS_PER_ITER * K);
        if (it + 1 < N_ITERS) {
          raw_next = *reinterpret_cast<const uint4*>(sp_src + elem_next);
        }
        const __half* h = reinterpret_cast<const __half*>(&raw_cur);
        float b[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) b[j] = __half2float(h[j]) * g_end;
        if (acc >= 4) {
          float ds0 = smem_d[0][dv] * sb[0];
          float ds1 = smem_d[1][dv] * sb[1];
          float ds2 = smem_d[2][dv] * sb[2];
          float ds3 = smem_d[3][dv] * sb[3];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            float v0 = fmaf(ds0, rk[0][j], b[j]);
            float v1 = fmaf(ds1, rk[1][j], v0);
            float v2 = fmaf(ds2, rk[2][j], v1);
            b[j] = fmaf(ds3, rk[3][j], v2);
          }
          for (int t = 4; t < acc; ++t) {
            float ds = smem_d[t][dv] * smem_scale_b[t];
            const float4 k_lo =
                *reinterpret_cast<const float4*>(&smem_k[t][k_base_idx]);
            const float4 k_hi =
                *reinterpret_cast<const float4*>(&smem_k[t][k_base_idx + 4]);
            b[0] = fmaf(ds, k_lo.x, b[0]);
            b[1] = fmaf(ds, k_lo.y, b[1]);
            b[2] = fmaf(ds, k_lo.z, b[2]);
            b[3] = fmaf(ds, k_lo.w, b[3]);
            b[4] = fmaf(ds, k_hi.x, b[4]);
            b[5] = fmaf(ds, k_hi.y, b[5]);
            b[6] = fmaf(ds, k_hi.z, b[6]);
            b[7] = fmaf(ds, k_hi.w, b[7]);
          }
        } else {
          for (int t = 0; t < acc; ++t) {
            float ds = smem_d[t][dv] * sb[t];
#pragma unroll
            for (int j = 0; j < 8; ++j) b[j] = fmaf(ds, rk[t][j], b[j]);
          }
        }
        *reinterpret_cast<uint4*>(sp_dst + elem_cur) =
            pack_f16x8_sr(b, seed_acc, elem_cur, USE_SR);
        raw_cur = raw_next;
        dv = dv_next;
        elem_cur = elem_next;
      }
    }
  } else {
    for (int dv = row_in_blk; dv < BV; dv += ROWS_PER_ITER) {
      const int v = v_start + dv;
      const uint32_t elem_base =
          (uint32_t)(i_hv * (V * K) + v * K + k_base_idx);
      const int64_t head_off = (int64_t)elem_base;
      float h0[8];
      load_f16x8(reinterpret_cast<const uint4*>(sp_src + head_off), h0);
      if (do_step_a) {
        float u[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) u[j] = h0[j] * g_al_end;
        for (int t = 0; t < k_align; ++t) {
          float ds = ((t < 8) ? smem_d[t][dv]
                              : d_base[((bos + t) * HV + i_hv) * V + v]) *
                     smem_scale_a[t];
          const float* kp =
              (t < 8) ? &smem_k[t][k_base_idx]
                      : (k_base + ((bos + t) * H + i_h) * K + k_base_idx);
#pragma unroll
          for (int j = 0; j < 8; ++j) u[j] = fmaf(ds, kp[j], u[j]);
        }
        *reinterpret_cast<uint4*>(sp + align_dst * stride_slot + head_off) =
            pack_f16x8_sr(u, seed_al, elem_base, USE_SR);
      }
      float b[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) b[j] = h0[j] * g_end;
      for (int t = 0; t < acc; ++t) {
        float ds = ((t < 8) ? smem_d[t][dv]
                            : d_base[((bos + t) * HV + i_hv) * V + v]) *
                   smem_scale_b[t];
        const float* kp =
            (t < 8) ? &smem_k[t][k_base_idx]
                    : (k_base + ((bos + t) * H + i_h) * K + k_base_idx);
#pragma unroll
        for (int j = 0; j < 8; ++j) b[j] = fmaf(ds, kp[j], b[j]);
      }
      uint4 packed = pack_f16x8_sr(b, seed_acc, elem_base, USE_SR);
      *reinterpret_cast<uint4*>(sp_dst + head_off) = packed;
      if (do_mirror) {
        *reinterpret_cast<uint4*>(sp + align_dst * stride_slot + head_off) =
            packed;
      }
    }
  }

  if constexpr (INPLACE_SPEC_SLOT) {
    if (i_v_blk == 0 && lh == 0 && tid == 0) {
      wy_committed_req_mask[req_slot] = 1;
    }
  }
}

}  // namespace

void gdn_wy_commit_f16_uint4_v3(
    torch::Tensor state_ptrs, torch::Tensor state_strides,
    torch::Tensor layer_ids, torch::Tensor layer_bt_ptrs, torch::Tensor rep_k,
    torch::Tensor rep_delta, torch::Tensor rep_log_g,
    torch::Tensor pending_num_reqs, torch::Tensor saved_src,
    torch::Tensor saved_dst, torch::Tensor saved_bos,
    torch::Tensor saved_num_toks, torch::Tensor saved_batch_idx,
    torch::Tensor saved_seq_lens, torch::Tensor num_accepted_tokens_gpu,
    torch::Tensor idx_mapping,
    c10::optional<torch::Tensor> num_computed_tokens_gpu,
    torch::Tensor wy_committed_req_mask, int64_t bt_stride_req,
    int64_t max_tok_per_layer, int MAX_REQS, int H, int HV, int BT,
    int mamba_block_size, bool use_sr, bool inplace_spec_slot,
    bool has_align_bt, int n_launch, int num_layers, int bv, int nthreads,
    int mode) {
  C550_CHECK_CUDA(state_ptrs);
  C550_CHECK_CUDA(state_strides);
  C550_CHECK_CUDA(layer_ids);
  C550_CHECK_CUDA(layer_bt_ptrs);
  C550_CHECK_CUDA(rep_k);
  C550_CHECK_CUDA(rep_delta);
  C550_CHECK_CUDA(rep_log_g);
  C550_CHECK_CUDA(pending_num_reqs);
  C550_CHECK_CUDA(saved_src);
  C550_CHECK_CUDA(saved_dst);
  C550_CHECK_CUDA(saved_bos);
  C550_CHECK_CUDA(saved_num_toks);
  C550_CHECK_CUDA(saved_batch_idx);
  C550_CHECK_CUDA(saved_seq_lens);
  C550_CHECK_CUDA(num_accepted_tokens_gpu);
  C550_CHECK_CUDA(idx_mapping);
  C550_CHECK_OPT_CUDA(num_computed_tokens_gpu);
  C550_CHECK_CUDA(wy_committed_req_mask);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  bool has_comp =
      num_computed_tokens_gpu.has_value() && num_computed_tokens_gpu->defined();
  bool acc_is_i64 = (num_accepted_tokens_gpu.scalar_type() == torch::kInt64);
  bool idx_is_i64 = (idx_mapping.scalar_type() == torch::kInt64);
  bool comp_is_i64 =
      has_comp && (num_computed_tokens_gpu->scalar_type() == torch::kInt64);
  const void* comp_ptr =
      has_comp ? num_computed_tokens_gpu->data_ptr() : nullptr;
  const int64_t idx_len = idx_mapping.numel();

#define LAUNCH_V3(BV_, NT_, M_, SR_, INP_, HC_, HA_)                           \
  do {                                                                         \
    dim3 grid(128 / (BV_), n_launch, num_layers * HV);                         \
    gdn_wy_commit_f16_uint4_v3_kernel<BV_, NT_, M_, SR_, INP_, HC_, HA_>       \
        <<<grid, NT_, 0, stream>>>(                                            \
            state_ptrs.data_ptr<int64_t>(), state_strides.data_ptr<int64_t>(), \
            layer_ids.data_ptr<int32_t>(), layer_bt_ptrs.data_ptr<int64_t>(),  \
            rep_k.data_ptr<float>(), rep_delta.data_ptr<float>(),              \
            rep_log_g.data_ptr<float>(), pending_num_reqs.data_ptr<int32_t>(), \
            saved_src.data_ptr<int64_t>(), saved_dst.data_ptr<int64_t>(),      \
            saved_bos.data_ptr<int64_t>(), saved_num_toks.data_ptr<int64_t>(), \
            saved_batch_idx.data_ptr<int32_t>(),                               \
            saved_seq_lens.data_ptr<int32_t>(),                                \
            num_accepted_tokens_gpu.data_ptr(), acc_is_i64,                    \
            idx_mapping.data_ptr(), idx_is_i64, comp_ptr, comp_is_i64,         \
            wy_committed_req_mask.data_ptr<int8_t>(), bt_stride_req, idx_len,  \
            max_tok_per_layer, MAX_REQS, H, HV, BT, mamba_block_size);         \
  } while (0)

#define DISPATCH_V3(BV_, NT_, M_)                                    \
  if (use_sr && inplace_spec_slot && has_comp && has_align_bt)       \
    LAUNCH_V3(BV_, NT_, M_, true, true, true, true);                 \
  else if (use_sr && inplace_spec_slot && has_comp && !has_align_bt) \
    LAUNCH_V3(BV_, NT_, M_, true, true, true, false);                \
  else if (use_sr && !inplace_spec_slot && has_comp && has_align_bt) \
    LAUNCH_V3(BV_, NT_, M_, true, false, true, true);                \
  else if (!use_sr && inplace_spec_slot && has_comp && has_align_bt) \
    LAUNCH_V3(BV_, NT_, M_, false, true, true, true);                \
  else                                                               \
    LAUNCH_V3(BV_, NT_, M_, true, true, false, false)

  if (mode == 0) {
    if (bv == 128) {
      DISPATCH_V3(128, 128, 0);
    } else if (bv == 64) {
      DISPATCH_V3(64, 128, 0);
    } else {
      DISPATCH_V3(32, 128, 0);
    }
  } else {
    if (bv == 128) {
      DISPATCH_V3(128, 128, 1);
    } else if (bv == 64) {
      DISPATCH_V3(64, 128, 1);
    } else {
      DISPATCH_V3(32, 128, 1);
    }
  }
#undef DISPATCH_V3
#undef LAUNCH_V3
}

// ============================================================================
// Wave 14 Decode Fast Ops:
//   1. hc_combine_norm_int8_quant_4x2048_v2 (block=512: 4 parallel stream
//   groups)
//   2. gdn_mtp_epilogue_int8_quant_c550 (block=512: fused RMSNormGated + INT8
//   quant)
//   3. qsa_q_norm_rope_only_c550 (MTP s2..sk skip_topk=True: Q norm+RoPE + gate
//   copy)
// ============================================================================
namespace {

__device__ __forceinline__ float w14_warp_reduce_sum64(float v) {
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1) v += __shfl_xor_sync(~0ULL, v, off);
  return v;
}

__device__ __forceinline__ float w14_warp_reduce_max64(float v) {
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1)
    v = fmaxf(v, __shfl_xor_sync(~0ULL, v, off));
  return v;
}

template <int NT, bool HAS_COMBINE, bool HAS_INJ, bool W_SHARED>
__global__ void __launch_bounds__(NT)
    hc_combine_norm_int8_quant_4x2048_v2_kernel(
        const __maca_bfloat16* __restrict__ block_ptr,
        const __maca_bfloat16* __restrict__ res_ptr,
        const __maca_bfloat16* __restrict__ inj_ptr,
        const __maca_bfloat16* __restrict__ w_ptr,
        __maca_bfloat16* __restrict__ out_ptr,
        __maca_bfloat16* __restrict__ y_ptr, int8_t* __restrict__ q_ptr,
        float* __restrict__ s_ptr, int64_t stride_block, int64_t stride_res,
        int64_t stride_inj, int64_t stride_out, int64_t stride_y, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  constexpr int GRP_T = NT / 4;
  constexpr int GRP_W = GRP_T / 64;
  constexpr int CHUNKS = 2048 / (GRP_T * 8);
  const int s = tid / GRP_T;
  const int ltid = tid - s * GRP_T;
  const int lwid = ltid >> 6;
  const int llid = ltid & 63;

  float inj_scale = 1.0f;
  if constexpr (HAS_COMBINE && HAS_INJ) {
    float iv = __bfloat162float(inj_ptr[(int64_t)row * stride_inj + s]);
    inj_scale = 2.0f * triton_sigmoid(iv * 0.25f);
  }

  float buf[CHUNKS][8];
  float local_sq = 0.0f;
#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
    const int64_t off_h = (c * GRP_T + ltid) * 8;
    const int64_t off_s = (int64_t)s * 2048 + off_h;
    float r[8];
    load_bf16x8(reinterpret_cast<const uint4*>(
                    res_ptr + (int64_t)row * stride_res + off_s),
                r);
    if constexpr (HAS_COMBINE) {
      float b[8];
      load_bf16x8(reinterpret_cast<const uint4*>(
                      block_ptr + (int64_t)row * stride_block + off_h),
                  b);
      uint4 out_pack;
      __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&out_pack);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float v = fmaf(b[j], inj_scale, r[j]);
        __maca_bfloat16 bv = __float2bfloat16(v);
        ob[j] = bv;
        float vr = __bfloat162float(bv);
        buf[c][j] = vr;
        local_sq = fmaf(vr, vr, local_sq);
      }
      *reinterpret_cast<uint4*>(out_ptr + (int64_t)row * stride_out + off_s) =
          out_pack;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        buf[c][j] = r[j];
        local_sq = fmaf(r[j], r[j], local_sq);
      }
    }
  }

  float wsq = w14_warp_reduce_sum64(local_sq);
  __shared__ float s_sq[4][GRP_W];
  if (llid == 0) s_sq[s][lwid] = wsq;
  __syncthreads();

  float sum_sq = s_sq[s][0];
#pragma unroll
  for (int w = 1; w < GRP_W; ++w) sum_sq += s_sq[s][w];
  const float rrms = rsqrtf(fmaf(sum_sq, 1.0f / 2048.0f, eps));

  float local_amax = 0.0f;
#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
    const int64_t off_h = (c * GRP_T + ltid) * 8;
    const int64_t off_s = (int64_t)s * 2048 + off_h;
    float w[8];
    load_bf16x8(
        reinterpret_cast<const uint4*>(w_ptr + (W_SHARED ? off_h : off_s)), w);
    uint4 y_pack;
    __maca_bfloat16* yb = reinterpret_cast<__maca_bfloat16*>(&y_pack);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float yn = buf[c][j] * rrms;
      float yf = fmaf(yn, w[j], yn);
      __maca_bfloat16 bv = __float2bfloat16(yf);
      yb[j] = bv;
      float vr = __bfloat162float(bv);
      buf[c][j] = vr;
      local_amax = fmaxf(local_amax, fabsf(vr));
    }
    *reinterpret_cast<uint4*>(y_ptr + (int64_t)row * stride_y + off_s) = y_pack;
  }

  float wmax = w14_warp_reduce_max64(local_amax);
  __shared__ float s_max[NT / 64];
  if (llid == 0) s_max[tid >> 6] = wmax;
  __syncthreads();

  float absmax = s_max[0];
#pragma unroll
  for (int w = 1; w < NT / 64; ++w) absmax = fmaxf(absmax, s_max[w]);
  const float scale = fmaxf(fdiv_nf(absmax, 127.0f), 1e-12f);
  const float inv_scale = __fdividef(1.0f, scale);
  if (tid == 0) s_ptr[row] = scale;

#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
    const int64_t off_s = (int64_t)s * 2048 + (c * GRP_T + ltid) * 8;
    int8_t qt[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float qf =
          fminf(fmaxf(rintf(fmul_nf(buf[c][j], inv_scale)), -127.0f), 127.0f);
      qt[j] = static_cast<int8_t>(qf);
    }
    *reinterpret_cast<uint64_t*>(q_ptr + (int64_t)row * 8192 + off_s) =
        *reinterpret_cast<uint64_t*>(qt);
  }
}

template <bool SIGMOID_GATE>
__global__ void __launch_bounds__(512) gdn_mtp_epilogue_int8_quant_c550_kernel(
    const __maca_bfloat16* __restrict__ o_in_ptr,
    const float* __restrict__ sum_sq_ptr,
    const __maca_bfloat16* __restrict__ z_ptr,
    const __maca_bfloat16* __restrict__ norm_w_ptr,
    const int32_t* __restrict__ cu_seqlens_ptr, int8_t* __restrict__ q_out_ptr,
    float* __restrict__ s_out_ptr, int64_t stride_z_row, int64_t stride_z_hv,
    float eps, int num_requests, int NV, bool w_is_f32) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int hv = tid >> 4;
  const int lane = tid & 15;
  const int off = lane * 8;
  const int wid = tid >> 6;
  const int lid = tid & 63;

  const int bos0 = cu_seqlens_ptr[0];
  const int eos_last = cu_seqlens_ptr[num_requests];
  if (row < bos0 || row >= eos_last) {
    *reinterpret_cast<uint64_t*>(q_out_ptr + (int64_t)row * 4096 + hv * 128 +
                                 off) = 0ULL;
    if (tid == 0) s_out_ptr[row] = 1e-12f;
    return;
  }

  const int pid = row * 32 + hv;
  float sq_sum = 0.0f;
  const float* ss = sum_sq_ptr + (int64_t)pid * NV;
  for (int i = 0; i < NV; ++i) sq_sum += ss[i];
  const float rstd = rsqrtf(fmaxf(sq_sum, 0.0f) * (1.0f / 128.0f) + eps);

  float ov[8], zv[8], wv[8], yv[8];
  load_bf16x8(
      reinterpret_cast<const uint4*>(o_in_ptr + (int64_t)pid * 128 + off), ov);
  load_bf16x8(
      reinterpret_cast<const uint4*>(z_ptr + (int64_t)row * stride_z_row +
                                     (int64_t)hv * stride_z_hv + off),
      zv);
  if (w_is_f32) {
    const float* wf = reinterpret_cast<const float*>(norm_w_ptr) + off;
#pragma unroll
    for (int j = 0; j < 8; ++j) wv[j] = wf[j];
  } else {
    load_bf16x8(reinterpret_cast<const uint4*>(norm_w_ptr + off), wv);
  }

  float local_amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float sig = triton_sigmoid(zv[j]);
    float gate = SIGMOID_GATE ? sig : (zv[j] * sig);
    float yr = __bfloat162float(__float2bfloat16(ov[j] * rstd * wv[j] * gate));
    yv[j] = yr;
    local_amax = fmaxf(local_amax, fabsf(yr));
  }

  float wmax = w14_warp_reduce_max64(local_amax);
  __shared__ float s_max[8];
  if (lid == 0) s_max[wid] = wmax;
  __syncthreads();

  float absmax =
      fmaxf(fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3])),
            fmaxf(fmaxf(s_max[4], s_max[5]), fmaxf(s_max[6], s_max[7])));
  const float scale = fmaxf(fdiv_nf(absmax, 127.0f), 1e-12f);
  const float inv_scale = __fdividef(1.0f, scale);
  if (tid == 0) s_out_ptr[row] = scale;

  int8_t qt[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float qf = fminf(fmaxf(rintf(fmul_nf(yv[j], inv_scale)), -127.0f), 127.0f);
    qt[j] = static_cast<int8_t>(qf);
  }
  *reinterpret_cast<uint64_t*>(q_out_ptr + (int64_t)row * 4096 + hv * 128 +
                               off) = *reinterpret_cast<uint64_t*>(qt);
}

template <bool CS_FP32>
__global__ void __launch_bounds__(64, 8) qsa_q_norm_rope_only_c550_kernel(
    const __maca_bfloat16* __restrict__ qkv_ptr, int64_t stride_qkv_row,
    const void* __restrict__ pos_ptr, bool pos_is_i64,
    const void* __restrict__ cos_sin_ptr, int cos_sin_stride, int64_t max_pos,
    const __maca_bfloat16* __restrict__ q_norm_w_ptr,
    __maca_bfloat16* __restrict__ q_out_ptr, int64_t stride_qo_row,
    int64_t stride_qo_head, __maca_bfloat16* __restrict__ gate_out_ptr,
    int64_t stride_go_row, int64_t stride_go_head, float eps, int rot_half) {
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int lid = threadIdx.x;
  const int d0 = lid * 4;

  const __maca_bfloat16* q_src =
      qkv_ptr + (int64_t)row * stride_qkv_row + (int64_t)(2 * head) * 256;
  const __maca_bfloat16* g_src = q_src + 256;

  *reinterpret_cast<uint2*>(gate_out_ptr + (int64_t)row * stride_go_row +
                            (int64_t)head * stride_go_head + d0) =
      *reinterpret_cast<const uint2*>(g_src + d0);

  uint2 qraw = *reinterpret_cast<const uint2*>(q_src + d0);
  uint2 wraw = *reinterpret_cast<const uint2*>(q_norm_w_ptr + d0);
  const __maca_bfloat16* qb = reinterpret_cast<const __maca_bfloat16*>(&qraw);
  const __maca_bfloat16* wb = reinterpret_cast<const __maca_bfloat16*>(&wraw);
  float x[4], w[4];
  float lsq = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    x[j] = __bfloat162float(qb[j]);
    w[j] = __bfloat162float(wb[j]) + 1.0f;
    lsq = fmaf(x[j], x[j], lsq);
  }
  float sum_sq = w14_warp_reduce_sum64(lsq);
  const float inv_rms = rsqrtf(sum_sq * (1.0f / 256.0f) + eps);

  float y[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    y[j] = __bfloat162float(__float2bfloat16(x[j] * inv_rms * w[j]));
  }

  // Convergent Wave64 shuffle across all 64 lanes before predicated RoPE
  // rotation
  const int rot_lanes = rot_half >> 2;
  float partner[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    partner[j] = __shfl_xor_sync(~0ULL, y[j], rot_lanes);
  }

  if (lid < 2 * rot_lanes) {
    int64_t pos = load_int_any(pos_ptr, pos_is_i64, row);
    if (pos < 0) pos = 0;
    if (pos >= max_pos) pos = max_pos - 1;
    const int pair_lane = lid & (rot_lanes - 1);
    const int p0 = pair_lane * 4;
    const bool is_hi = (lid >= rot_lanes);
    float cv[4], sv[4];
    if constexpr (CS_FP32) {
      const float* cs =
          reinterpret_cast<const float*>(cos_sin_ptr) + pos * cos_sin_stride;
      float4 craw = *reinterpret_cast<const float4*>(cs + p0);
      float4 sraw = *reinterpret_cast<const float4*>(cs + rot_half + p0);
      cv[0] = craw.x;
      cv[1] = craw.y;
      cv[2] = craw.z;
      cv[3] = craw.w;
      sv[0] = sraw.x;
      sv[1] = sraw.y;
      sv[2] = sraw.z;
      sv[3] = sraw.w;
    } else {
      const __maca_bfloat16* cs =
          reinterpret_cast<const __maca_bfloat16*>(cos_sin_ptr) +
          pos * cos_sin_stride;
      uint2 craw = *reinterpret_cast<const uint2*>(cs + p0);
      uint2 sraw = *reinterpret_cast<const uint2*>(cs + rot_half + p0);
      const __maca_bfloat16* cb =
          reinterpret_cast<const __maca_bfloat16*>(&craw);
      const __maca_bfloat16* sb =
          reinterpret_cast<const __maca_bfloat16*>(&sraw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        cv[j] = __bfloat162float(cb[j]);
        sv[j] = __bfloat162float(sb[j]);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      y[j] = is_hi ? (y[j] * cv[j] + partner[j] * sv[j])
                   : (y[j] * cv[j] - partner[j] * sv[j]);
    }
  }

  uint2 opack;
  __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&opack);
#pragma unroll
  for (int j = 0; j < 4; ++j) ob[j] = __float2bfloat16(y[j]);
  *reinterpret_cast<uint2*>(q_out_ptr + (int64_t)row * stride_qo_row +
                            (int64_t)head * stride_qo_head + d0) = opack;
}

}  // namespace

void hc_combine_norm_int8_quant_4x2048_v2(
    c10::optional<torch::Tensor> block_opt, torch::Tensor residual,
    c10::optional<torch::Tensor> inj_opt, torch::Tensor norm_weight,
    c10::optional<torch::Tensor> out_opt, torch::Tensor y, torch::Tensor q,
    torch::Tensor s, double eps, bool w_shared, int nthreads) {
  C550_CHECK_OPT_CUDA(block_opt);
  C550_CHECK_CUDA(residual);
  C550_CHECK_OPT_CUDA(inj_opt);
  C550_CHECK_CUDA(norm_weight);
  C550_CHECK_OPT_CUDA(out_opt);
  C550_CHECK_CUDA(y);
  C550_CHECK_CUDA(q);
  C550_CHECK_CUDA(s);
  const int M = static_cast<int>(residual.size(0));
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  bool has_comb = block_opt.has_value() && block_opt->defined();
  bool has_inj = has_comb && inj_opt.has_value() && inj_opt->defined();
  const __maca_bfloat16* bp =
      has_comb ? reinterpret_cast<const __maca_bfloat16*>(block_opt->data_ptr())
               : nullptr;
  const __maca_bfloat16* rp =
      reinterpret_cast<const __maca_bfloat16*>(residual.data_ptr());
  const __maca_bfloat16* ip =
      has_inj ? reinterpret_cast<const __maca_bfloat16*>(inj_opt->data_ptr())
              : nullptr;
  const __maca_bfloat16* wp =
      reinterpret_cast<const __maca_bfloat16*>(norm_weight.data_ptr());
  __maca_bfloat16* op =
      (has_comb && out_opt.has_value() && out_opt->defined())
          ? reinterpret_cast<__maca_bfloat16*>(out_opt->data_ptr())
          : nullptr;
  __maca_bfloat16* yp = reinterpret_cast<__maca_bfloat16*>(y.data_ptr());
  int64_t sb = has_comb ? block_opt->stride(0) : 0;
  int64_t sr = residual.stride(0);
  int64_t si = has_inj ? inj_opt->stride(0) : 0;
  int64_t so = (op != nullptr) ? out_opt->stride(0) : 0;
  int64_t sy = y.stride(0);
  float feps = static_cast<float>(eps);

#define LAUNCH_V2(NT_, HC_, HI_, WS_)                                       \
  hc_combine_norm_int8_quant_4x2048_v2_kernel<NT_, HC_, HI_, WS_>           \
      <<<M, NT_, 0, stream>>>(bp, rp, ip, wp, op, yp, q.data_ptr<int8_t>(), \
                              s.data_ptr<float>(), sb, sr, si, so, sy, feps)

  if (nthreads == 1024) {
    if (has_comb && has_inj && w_shared)
      LAUNCH_V2(1024, true, true, true);
    else if (has_comb && has_inj && !w_shared)
      LAUNCH_V2(1024, true, true, false);
    else if (has_comb && !has_inj && w_shared)
      LAUNCH_V2(1024, true, false, true);
    else if (has_comb && !has_inj && !w_shared)
      LAUNCH_V2(1024, true, false, false);
    else if (!has_comb && w_shared)
      LAUNCH_V2(1024, false, false, true);
    else
      LAUNCH_V2(1024, false, false, false);
  } else {
    if (has_comb && has_inj && w_shared)
      LAUNCH_V2(512, true, true, true);
    else if (has_comb && has_inj && !w_shared)
      LAUNCH_V2(512, true, true, false);
    else if (has_comb && !has_inj && w_shared)
      LAUNCH_V2(512, true, false, true);
    else if (has_comb && !has_inj && !w_shared)
      LAUNCH_V2(512, true, false, false);
    else if (!has_comb && w_shared)
      LAUNCH_V2(512, false, false, true);
    else
      LAUNCH_V2(512, false, false, false);
  }
#undef LAUNCH_V2
}

void gdn_mtp_epilogue_int8_quant_c550(torch::Tensor o_in, torch::Tensor sum_sq,
                                      torch::Tensor z, torch::Tensor norm_w,
                                      torch::Tensor cu_seqlens,
                                      torch::Tensor q_out, torch::Tensor s_out,
                                      double eps, int num_requests, int nv,
                                      bool sigmoid_gate) {
  C550_CHECK_CUDA(o_in);
  C550_CHECK_CUDA(sum_sq);
  C550_CHECK_CUDA(z);
  C550_CHECK_CUDA(norm_w);
  C550_CHECK_CUDA(cu_seqlens);
  C550_CHECK_CUDA(q_out);
  C550_CHECK_CUDA(s_out);
  const int M = static_cast<int>(q_out.size(0));
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  bool w_is_f32 = (norm_w.scalar_type() == torch::kFloat32);
  if (sigmoid_gate) {
    gdn_mtp_epilogue_int8_quant_c550_kernel<true><<<M, 512, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(o_in.data_ptr()),
        sum_sq.data_ptr<float>(),
        reinterpret_cast<const __maca_bfloat16*>(z.data_ptr()),
        reinterpret_cast<const __maca_bfloat16*>(norm_w.data_ptr()),
        cu_seqlens.data_ptr<int32_t>(), q_out.data_ptr<int8_t>(),
        s_out.data_ptr<float>(), z.stride(0), z.stride(1),
        static_cast<float>(eps), num_requests, nv, w_is_f32);
  } else {
    gdn_mtp_epilogue_int8_quant_c550_kernel<false><<<M, 512, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(o_in.data_ptr()),
        sum_sq.data_ptr<float>(),
        reinterpret_cast<const __maca_bfloat16*>(z.data_ptr()),
        reinterpret_cast<const __maca_bfloat16*>(norm_w.data_ptr()),
        cu_seqlens.data_ptr<int32_t>(), q_out.data_ptr<int8_t>(),
        s_out.data_ptr<float>(), z.stride(0), z.stride(1),
        static_cast<float>(eps), num_requests, nv, w_is_f32);
  }
}

void qsa_q_norm_rope_only_c550(torch::Tensor qkv, torch::Tensor positions,
                               torch::Tensor cos_sin_cache,
                               torch::Tensor q_norm_weight, torch::Tensor q_out,
                               torch::Tensor gate_out, double eps,
                               int rot_half) {
  C550_CHECK_CUDA(qkv);
  C550_CHECK_CUDA(positions);
  C550_CHECK_CUDA(cos_sin_cache);
  C550_CHECK_CUDA(q_norm_weight);
  C550_CHECK_CUDA(q_out);
  C550_CHECK_CUDA(gate_out);
  const int M = static_cast<int>(qkv.size(0));
  if (M == 0) return;
  TORCH_CHECK(rot_half == 32 || rot_half == 64,
              "qsa_q_norm_rope_only_c550 supports rot_half in {32, 64}");
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  bool pos_is_i64 = (positions.scalar_type() == torch::kInt64);
  int64_t max_pos = cos_sin_cache.size(0);
  if (cos_sin_cache.scalar_type() == torch::kFloat32) {
    qsa_q_norm_rope_only_c550_kernel<true><<<dim3(M, 16), 64, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(qkv.data_ptr()), qkv.stride(0),
        positions.data_ptr(), pos_is_i64, cos_sin_cache.data_ptr(),
        static_cast<int>(cos_sin_cache.stride(0)), max_pos,
        reinterpret_cast<const __maca_bfloat16*>(q_norm_weight.data_ptr()),
        reinterpret_cast<__maca_bfloat16*>(q_out.data_ptr()), q_out.stride(0),
        q_out.stride(1),
        reinterpret_cast<__maca_bfloat16*>(gate_out.data_ptr()),
        gate_out.stride(0), gate_out.stride(1), static_cast<float>(eps),
        rot_half);
  } else {
    qsa_q_norm_rope_only_c550_kernel<false><<<dim3(M, 16), 64, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(qkv.data_ptr()), qkv.stride(0),
        positions.data_ptr(), pos_is_i64, cos_sin_cache.data_ptr(),
        static_cast<int>(cos_sin_cache.stride(0)), max_pos,
        reinterpret_cast<const __maca_bfloat16*>(q_norm_weight.data_ptr()),
        reinterpret_cast<__maca_bfloat16*>(q_out.data_ptr()), q_out.stride(0),
        q_out.stride(1),
        reinterpret_cast<__maca_bfloat16*>(gate_out.data_ptr()),
        gate_out.stride(0), gate_out.stride(1), static_cast<float>(eps),
        rot_half);
  }
}

// ============================================================================
// Wave 15: Native Wave64 uint4/float4 compute_local_logits_stats_c550 (0
// setcsr)
//   Replaces Triton _compute_local_logits_stats_kernel (BLOCK_SIZE=8192) which
//   suffered 32-44x eager slowdown in live serving (985us @M=48, 2,604us
//   @M=128). Grid: (vocab_num_blocks, num_logits) for contiguous-row L2/HBM
//   coalescing.
// ============================================================================
namespace {

__device__ __forceinline__ void w15_warp_reduce_argmax64(float& v, int& idx) {
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1) {
    float ov = __shfl_xor_sync(~0ULL, v, off);
    int oi = __shfl_xor_sync(~0ULL, idx, off);
    if (ov > v || (ov == v && oi < idx)) {
      v = ov;
      idx = oi;
    }
  }
}

template <bool IS_FP32, bool ALL_GREEDY>
__global__ void __launch_bounds__(256) compute_local_logits_stats_c550_kernel(
    int64_t* __restrict__ target_local_argmax, int64_t s_t_arg,
    float* __restrict__ target_local_max, int64_t s_t_max,
    float* __restrict__ target_local_sumexp, int64_t s_t_sum,
    const void* __restrict__ target_logits_void, int64_t s_t_log,
    const void* __restrict__ expanded_idx_mapping, bool idx_is_i64,
    const void* __restrict__ expanded_local_pos, bool pos_is_i64,
    const float* __restrict__ temp_ptr, int vocab_size, int num_logits) {
  const int block_idx = blockIdx.x;
  const int64_t logit_idx = static_cast<int64_t>(blockIdx.y);
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;
  const int col_base = block_idx * 8192;

  float temp = 0.0f;
  if constexpr (!ALL_GREEDY) {
    const int64_t req_state_idx =
        load_int_any(expanded_idx_mapping, idx_is_i64, logit_idx);
    temp = temp_ptr[req_state_idx];
    if (temp != 0.0f) {
      const int64_t next_pos =
          (logit_idx + 1 < num_logits)
              ? load_int_any(expanded_local_pos, pos_is_i64, logit_idx + 1)
              : 0;
      if (next_pos == 0) return;
    }
  }

  __shared__ float smem_val[4];
  __shared__ int smem_idx[4];

  if (ALL_GREEDY || temp == 0.0f) {
    float best_v = -INFINITY;
    int best_i = col_base;
    const bool full_block = (col_base + 8192 <= vocab_size);
    if constexpr (!IS_FP32) {
      const __maca_bfloat16* row_ptr =
          reinterpret_cast<const __maca_bfloat16*>(target_logits_void) +
          logit_idx * s_t_log;
      if (full_block) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          const int col = col_base + (it * 256 + tid) * 8;
          float v[8];
          load_bf16x8(reinterpret_cast<const uint4*>(row_ptr + col), v);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            if (v[j] > best_v || (v[j] == best_v && (col + j) < best_i)) {
              best_v = v[j];
              best_i = col + j;
            }
          }
        }
      } else {
        for (int it = 0; it < 4; ++it) {
          const int col = col_base + (it * 256 + tid) * 8;
          if (col + 8 <= vocab_size) {
            float v[8];
            load_bf16x8(reinterpret_cast<const uint4*>(row_ptr + col), v);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              if (v[j] > best_v || (v[j] == best_v && (col + j) < best_i)) {
                best_v = v[j];
                best_i = col + j;
              }
            }
          } else if (col < vocab_size) {
            for (int j = 0; j < 8; ++j) {
              if (col + j < vocab_size) {
                float vj = __bfloat162float(row_ptr[col + j]);
                if (vj > best_v || (vj == best_v && (col + j) < best_i)) {
                  best_v = vj;
                  best_i = col + j;
                }
              }
            }
          }
        }
      }
    } else {
      const float* row_ptr =
          reinterpret_cast<const float*>(target_logits_void) +
          logit_idx * s_t_log;
      if (full_block) {
#pragma unroll
        for (int it = 0; it < 8; ++it) {
          const int col = col_base + (it * 256 + tid) * 4;
          float4 fv = *reinterpret_cast<const float4*>(row_ptr + col);
          float v[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (v[j] > best_v || (v[j] == best_v && (col + j) < best_i)) {
              best_v = v[j];
              best_i = col + j;
            }
          }
        }
      } else {
        for (int it = 0; it < 8; ++it) {
          const int col = col_base + (it * 256 + tid) * 4;
          if (col + 4 <= vocab_size) {
            float4 fv = *reinterpret_cast<const float4*>(row_ptr + col);
            float v[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              if (v[j] > best_v || (v[j] == best_v && (col + j) < best_i)) {
                best_v = v[j];
                best_i = col + j;
              }
            }
          } else if (col < vocab_size) {
            for (int j = 0; j < 4; ++j) {
              if (col + j < vocab_size) {
                float vj = row_ptr[col + j];
                if (vj > best_v || (vj == best_v && (col + j) < best_i)) {
                  best_v = vj;
                  best_i = col + j;
                }
              }
            }
          }
        }
      }
    }
    w15_warp_reduce_argmax64(best_v, best_i);
    if (lid == 0) {
      smem_val[wid] = best_v;
      smem_idx[wid] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
      float bv = smem_val[0];
      int bi = smem_idx[0];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        if (smem_val[w] > bv || (smem_val[w] == bv && smem_idx[w] < bi)) {
          bv = smem_val[w];
          bi = smem_idx[w];
        }
      }
      target_local_argmax[logit_idx * s_t_arg + block_idx] =
          static_cast<int64_t>(bi);
      target_local_max[logit_idx * s_t_max + block_idx] = bv;
    }
  } else if constexpr (!ALL_GREEDY) {
    __shared__ float smem_sum[4];
    float vals[32];
    float local_max = -INFINITY;
    const bool full_block = (col_base + 8192 <= vocab_size);
    if constexpr (!IS_FP32) {
      const __maca_bfloat16* row_ptr =
          reinterpret_cast<const __maca_bfloat16*>(target_logits_void) +
          logit_idx * s_t_log;
      if (full_block) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          const int col = col_base + (it * 256 + tid) * 8;
          float v[8];
          load_bf16x8(reinterpret_cast<const uint4*>(row_ptr + col), v);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            vals[it * 8 + j] = v[j];
            local_max = fmaxf(local_max, v[j]);
          }
        }
      } else {
        for (int it = 0; it < 4; ++it) {
          const int col = col_base + (it * 256 + tid) * 8;
          if (col + 8 <= vocab_size) {
            float v[8];
            load_bf16x8(reinterpret_cast<const uint4*>(row_ptr + col), v);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              vals[it * 8 + j] = v[j];
              local_max = fmaxf(local_max, v[j]);
            }
          } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              float vj = (col + j < vocab_size)
                             ? __bfloat162float(row_ptr[col + j])
                             : -INFINITY;
              vals[it * 8 + j] = vj;
              local_max = fmaxf(local_max, vj);
            }
          }
        }
      }
    } else {
      const float* row_ptr =
          reinterpret_cast<const float*>(target_logits_void) +
          logit_idx * s_t_log;
      if (full_block) {
#pragma unroll
        for (int it = 0; it < 8; ++it) {
          const int col = col_base + (it * 256 + tid) * 4;
          float4 fv = *reinterpret_cast<const float4*>(row_ptr + col);
          vals[it * 4 + 0] = fv.x;
          local_max = fmaxf(local_max, fv.x);
          vals[it * 4 + 1] = fv.y;
          local_max = fmaxf(local_max, fv.y);
          vals[it * 4 + 2] = fv.z;
          local_max = fmaxf(local_max, fv.z);
          vals[it * 4 + 3] = fv.w;
          local_max = fmaxf(local_max, fv.w);
        }
      } else {
        for (int it = 0; it < 8; ++it) {
          const int col = col_base + (it * 256 + tid) * 4;
          if (col + 4 <= vocab_size) {
            float4 fv = *reinterpret_cast<const float4*>(row_ptr + col);
            vals[it * 4 + 0] = fv.x;
            local_max = fmaxf(local_max, fv.x);
            vals[it * 4 + 1] = fv.y;
            local_max = fmaxf(local_max, fv.y);
            vals[it * 4 + 2] = fv.z;
            local_max = fmaxf(local_max, fv.z);
            vals[it * 4 + 3] = fv.w;
            local_max = fmaxf(local_max, fv.w);
          } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              float vj = (col + j < vocab_size) ? row_ptr[col + j] : -INFINITY;
              vals[it * 4 + j] = vj;
              local_max = fmaxf(local_max, vj);
            }
          }
        }
      }
    }
    local_max = w14_warp_reduce_max64(local_max);
    if (lid == 0) smem_val[wid] = local_max;
    __syncthreads();
    const float tmax =
        fmaxf(fmaxf(smem_val[0], smem_val[1]), fmaxf(smem_val[2], smem_val[3]));
    float tsum = 0.0f;
    if (tmax > -INFINITY) {
#pragma unroll
      for (int k = 0; k < 32; ++k) {
        if (vals[k] > -INFINITY) {
          tsum += expf(vals[k] - tmax);
        }
      }
    }
    tsum = w14_warp_reduce_sum64(tsum);
    if (lid == 0) smem_sum[wid] = tsum;
    __syncthreads();
    if (tid == 0) {
      const float tot =
          (tmax > -INFINITY)
              ? (smem_sum[0] + smem_sum[1] + smem_sum[2] + smem_sum[3])
              : 0.0f;
      target_local_max[logit_idx * s_t_max + block_idx] = tmax;
      target_local_sumexp[logit_idx * s_t_sum + block_idx] = tot;
    }
  }
}

}  // namespace

void compute_local_logits_stats_c550(torch::Tensor target_local_argmax,
                                     torch::Tensor target_local_max,
                                     torch::Tensor target_local_sumexp,
                                     torch::Tensor target_logits,
                                     torch::Tensor expanded_idx_mapping,
                                     torch::Tensor expanded_local_pos,
                                     torch::Tensor temperature, int vocab_size,
                                     int num_logits, bool all_greedy) {
  C550_CHECK_CUDA(target_local_argmax);
  C550_CHECK_CUDA(target_local_max);
  C550_CHECK_CUDA(target_local_sumexp);
  C550_CHECK_CUDA(target_logits);
  C550_CHECK_CUDA(expanded_idx_mapping);
  C550_CHECK_CUDA(expanded_local_pos);
  C550_CHECK_CUDA(temperature);
  if (num_logits <= 0 || vocab_size <= 0) return;
  const int vocab_num_blocks = (vocab_size + 8191) / 8192;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const bool is_fp32 = (target_logits.scalar_type() == torch::kFloat32);
  const bool idx_is_i64 = (expanded_idx_mapping.scalar_type() == torch::kInt64);
  const bool pos_is_i64 = (expanded_local_pos.scalar_type() == torch::kInt64);
  dim3 grid(vocab_num_blocks, num_logits);

#define LAUNCH_STATS(FP32_, GRD_)                                            \
  compute_local_logits_stats_c550_kernel<FP32_, GRD_>                        \
      <<<grid, 256, 0, stream>>>(                                            \
          target_local_argmax.data_ptr<int64_t>(),                           \
          target_local_argmax.stride(0), target_local_max.data_ptr<float>(), \
          target_local_max.stride(0), target_local_sumexp.data_ptr<float>(), \
          target_local_sumexp.stride(0), target_logits.data_ptr(),           \
          target_logits.stride(0), expanded_idx_mapping.data_ptr(),          \
          idx_is_i64, expanded_local_pos.data_ptr(), pos_is_i64,             \
          temperature.data_ptr<float>(), vocab_size, num_logits)

  if (!is_fp32 && all_greedy) {
    LAUNCH_STATS(false, true);
  } else if (!is_fp32 && !all_greedy) {
    LAUNCH_STATS(false, false);
  } else if (is_fp32 && all_greedy) {
    LAUNCH_STATS(true, true);
  } else {
    LAUNCH_STATS(true, false);
  }
#undef LAUNCH_STATS
}

// ============================================================================
// Wave 17 Decode Winners (xcore1002, 0 setcsr, priv=0):
//   1. int8_lm_head_argmax_16x128_c550: exact mctlass 16x128x256 20.25KB (3
//   CTAs/CU)
//      + fused BF16-rounded argmax (zero 4MB logits HBM traffic, 1587 GB/s,
//      EXACT_100%!)
//   2. hc_up_gate_mix_w8a8_c550: native LDG_BSM + mma_16x16x16i8
//   (M<=48, 1.05-1.35x, bd=0..1!)
// ============================================================================
#ifndef arrive_gvmcnt
  #define arrive_gvmcnt(count) __builtin_mxc_arrive(64 + (count))
#endif
#ifndef arrive_bsmcnt
  #define arrive_bsmcnt(count) __builtin_mxc_arrive(4096 + 128 * (count))
#endif

namespace {

using w17_v4i = int32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float w17_fadd_nf(float a, float b) {
  float r = a + b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ float w17_fdiv_nf(float a, float b) {
  float r = a / b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ float w17_triton_sigmoid(float x) {
  return w17_fdiv_nf(1.0f, w17_fadd_nf(__expf(-x), 1.0f));
}

__global__ void __launch_bounds__(256)
    int8_lm_head_argmax_16x128_stage1_c550_kernel(
        const int8_t* __restrict__ x_q, const float* __restrict__ x_scale,
        const int8_t* __restrict__ w_nk, const float* __restrict__ w_scale,
        float* __restrict__ partial_val, int32_t* __restrict__ partial_idx,
        int M, int N, int K) {
  constexpr int kTileM = 16;
  constexpr int kTileN = 128;
  constexpr int kTileK = 256;
  constexpr int kSizeA = kTileM * kTileK;
  constexpr int kSizeBHalf = (kTileN / 2) * kTileK;
  alignas(16) __shared__ int8_t smem_A[kSizeA];
  alignas(16) __shared__ int8_t smem_B[kSizeBHalf];
  __shared__ float s_val[4][8];
  __shared__ int32_t s_idx[4][8];

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int m16 = lane & 15;
  const int g = lane >> 4;

  const int n_block_base = blockIdx.x * kTileN;
  const int ldg_ak = ((wave * 4 + g) ^ m16) << 4;
  const int ldg_bk = m16 << 4;
  const int ldg_m0 = ((wave * 4 + g) < M) ? (wave * 4 + g) : (M - 1);
  const int bsm_off_A = (wave * 4) * kTileK;

  int8_t* a_base =
      const_cast<int8_t*>(x_q) + static_cast<int64_t>(ldg_m0) * K + ldg_ak;
  int8_t* b_base[2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int n_even = n_block_base + (g + i * 4) * 2 + wave * 32;
    int n_odd = n_even + 1;
    if (n_even >= N) n_even = N - 1;
    if (n_odd >= N) n_odd = N - 1;
    b_base[0][i] =
        const_cast<int8_t*>(w_nk) + static_cast<int64_t>(n_even) * K + ldg_bk;
    b_base[1][i] =
        const_cast<int8_t*>(w_nk) + static_cast<int64_t>(n_odd) * K + ldg_bk;
  }

  int sts_offB[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int sr = wave * 16 + g + i * 4;
    const int sc = (m16 ^ (g + i * 4)) << 4;
    sts_offB[i] = sr * kTileK + sc;
  }

  const int lds_n = wave * 16 + m16;
  const int lds_m = m16;
  int lds_k[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    lds_k[i] = (m16 ^ (g + i * 4)) << 4;
  }

  w17_v4i B_reg[2][4];
  auto ldg_b = [&](int st, int i, int k_off) {
    B_reg[st][i] = __builtin_mxc_ldg_b128(b_base[st][i] + k_off, 0, -1, true,
                                          true, false, true);
  };
  auto ldg_a = [&](int k_off) {
    __builtin_mxc_ldg_b128_bsm(smem_A + bsm_off_A, a_base + k_off, 0, -1, true,
                               true, false, true);
  };
  auto sts_b = [&](int st, int i) {
    *reinterpret_cast<w17_v4i*>(smem_B + sts_offB[i]) = B_reg[st][i];
  };

#pragma unroll
  for (int i = 0; i < 4; ++i) ldg_b(0, i, 0);
  ldg_a(0);
#pragma unroll
  for (int i = 0; i < 4; ++i) ldg_b(1, i, 0);

  arrive_gvmcnt(4);
  __syncthreadshared();
#pragma unroll
  for (int i = 0; i < 4; ++i) sts_b(0, i);
  arrive_bsmcnt(0);

  w17_v4i a_f[4];
  w17_v4i b_f[2][4];
  auto lds_a = [&](int q) {
    a_f[q] =
        *reinterpret_cast<const w17_v4i*>(smem_A + lds_m * kTileK + lds_k[q]);
  };
  auto lds_b = [&](int n_st, int q) {
    b_f[n_st][q] =
        *reinterpret_cast<const w17_v4i*>(smem_B + lds_n * kTileK + lds_k[q]);
  };

  lds_a(0);
  lds_b(0, 0);
  lds_a(1);
  lds_b(0, 1);

  w17_v4i accum[2];
  accum[0] = {0, 0, 0, 0};
  accum[1] = {0, 0, 0, 0};

#define W17_MMA128(n_st, q, j) \
  accum[n_st] =                \
      __builtin_mxc_mma_16x16x16i8(b_f[n_st][q][j], a_f[q][j], accum[n_st])

  const int num_tile_k = K / kTileK;
  for (int tk = 1; tk < num_tile_k; ++tk) {
    const int k_off = tk * kTileK;

    ldg_b(0, 0, k_off);
    W17_MMA128(0, 0, 0);
    lds_a(2);
    W17_MMA128(0, 0, 1);
    lds_b(0, 2);
    W17_MMA128(0, 0, 2);
    ldg_b(0, 1, k_off);
    W17_MMA128(0, 0, 3);
    W17_MMA128(0, 1, 0);
    lds_a(3);
    W17_MMA128(0, 1, 1);
    ldg_b(0, 2, k_off);
    W17_MMA128(0, 1, 2);
    lds_b(0, 3);
    W17_MMA128(0, 1, 3);

    W17_MMA128(0, 2, 0);
    ldg_b(0, 3, k_off);
    W17_MMA128(0, 2, 1);
    arrive_gvmcnt(4);
    __syncthreadshared();
    W17_MMA128(0, 2, 2);
    sts_b(1, 0);
    W17_MMA128(0, 2, 3);
    ldg_a(k_off);
    sts_b(1, 1);
    W17_MMA128(0, 3, 0);
    sts_b(1, 2);
    W17_MMA128(0, 3, 1);
    sts_b(1, 3);
    W17_MMA128(0, 3, 2);
    ldg_b(1, 0, k_off);
    W17_MMA128(0, 3, 3);
    arrive_bsmcnt(0);
    lds_b(1, 0);
    lds_b(1, 1);

    W17_MMA128(1, 0, 0);
    lds_b(1, 2);
    W17_MMA128(1, 0, 1);
    ldg_b(1, 1, k_off);
    W17_MMA128(1, 0, 2);
    lds_b(1, 3);
    W17_MMA128(1, 0, 3);
    W17_MMA128(1, 1, 0);
    ldg_b(1, 2, k_off);
    W17_MMA128(1, 1, 1);
    W17_MMA128(1, 1, 2);
    W17_MMA128(1, 1, 3);
    ldg_b(1, 3, k_off);

    W17_MMA128(1, 2, 0);
    arrive_gvmcnt(4);
    arrive_bsmcnt(0);
    W17_MMA128(1, 2, 1);
    sts_b(0, 0);
    W17_MMA128(1, 2, 2);
    W17_MMA128(1, 2, 3);
    sts_b(0, 1);
    W17_MMA128(1, 3, 0);
    W17_MMA128(1, 3, 1);
    sts_b(0, 2);
    W17_MMA128(1, 3, 2);
    W17_MMA128(1, 3, 3);
    sts_b(0, 3);
    __syncthreadshared();
    lds_a(0);
    lds_b(0, 0);
    lds_a(1);
    lds_b(0, 1);
  }

  W17_MMA128(0, 0, 0);
  lds_a(2);
  W17_MMA128(0, 0, 1);
  lds_b(0, 2);
  W17_MMA128(0, 0, 2);
  W17_MMA128(0, 0, 3);
  lds_a(3);
  W17_MMA128(0, 1, 0);
  W17_MMA128(0, 1, 1);
  lds_b(0, 3);
  W17_MMA128(0, 1, 2);
  W17_MMA128(0, 1, 3);

  arrive_gvmcnt(0);
  arrive_bsmcnt(0);
  W17_MMA128(0, 2, 0);
  sts_b(1, 0);
  W17_MMA128(0, 2, 1);
  W17_MMA128(0, 2, 2);
  sts_b(1, 1);
  W17_MMA128(0, 2, 3);
  W17_MMA128(0, 3, 0);
  sts_b(1, 2);
  W17_MMA128(0, 3, 1);
  sts_b(1, 3);
  W17_MMA128(0, 3, 2);
  arrive_bsmcnt(0);
  lds_b(1, 0);
  W17_MMA128(0, 3, 3);
  lds_b(1, 1);

  W17_MMA128(1, 0, 0);
  W17_MMA128(1, 0, 1);
  W17_MMA128(1, 0, 2);
  lds_b(1, 2);
  W17_MMA128(1, 0, 3);
  W17_MMA128(1, 1, 0);
  W17_MMA128(1, 1, 1);
  lds_b(1, 3);
  W17_MMA128(1, 1, 2);
  W17_MMA128(1, 1, 3);

  W17_MMA128(1, 2, 0);
  W17_MMA128(1, 2, 1);
  W17_MMA128(1, 2, 2);
  W17_MMA128(1, 2, 3);
  W17_MMA128(1, 3, 0);
  W17_MMA128(1, 3, 1);
  W17_MMA128(1, 3, 2);
  W17_MMA128(1, 3, 3);
#undef W17_MMA128

  float best_v = -INFINITY;
  int32_t best_i = n_block_base;
  const bool m_valid = (m16 < M);
  if (m_valid) {
    const float xs = x_scale[m16];
    const int n0 = n_block_base + wave * 32 + g * 8;
    if (n0 + 8 <= N) {
      const float4 w0 = *reinterpret_cast<const float4*>(w_scale + n0);
      const float4 w1 = *reinterpret_cast<const float4*>(w_scale + n0 + 4);
      const float ws_even[4] = {w0.x, w0.z, w1.x, w1.z};
      const float ws_odd[4] = {w0.y, w0.w, w1.y, w1.w};
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        float ve = __bfloat162float(__float2bfloat16(
            static_cast<float>(accum[0][r]) * (xs * ws_even[r])));
        float vo = __bfloat162float(__float2bfloat16(
            static_cast<float>(accum[1][r]) * (xs * ws_odd[r])));
        const int32_t ne = n0 + 2 * r;
        const int32_t no = ne + 1;
        if (ve > best_v || (ve == best_v && ne < best_i)) {
          best_v = ve;
          best_i = ne;
        }
        if (vo > best_v || (vo == best_v && no < best_i)) {
          best_v = vo;
          best_i = no;
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int32_t ne = n0 + 2 * r;
        const int32_t no = ne + 1;
        if (ne < N) {
          float ve = __bfloat162float(__float2bfloat16(
              static_cast<float>(accum[0][r]) * (xs * w_scale[ne])));
          if (ve > best_v || (ve == best_v && ne < best_i)) {
            best_v = ve;
            best_i = ne;
          }
        }
        if (no < N) {
          float vo = __bfloat162float(__float2bfloat16(
              static_cast<float>(accum[1][r]) * (xs * w_scale[no])));
          if (vo > best_v || (vo == best_v && no < best_i)) {
            best_v = vo;
            best_i = no;
          }
        }
      }
    }
  }

  {
    float ov = __shfl_xor_sync(~0ULL, best_v, 32);
    int32_t oi = __shfl_xor_sync(~0ULL, best_i, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
    ov = __shfl_xor_sync(~0ULL, best_v, 16);
    oi = __shfl_xor_sync(~0ULL, best_i, 16);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }

  if (g == 0 && m_valid) {
    s_val[wave][m16] = best_v;
    s_idx[wave][m16] = best_i;
  }
  __syncthreads();

  if (tid < M) {
    float bv = s_val[0][tid];
    int32_t bi = s_idx[0][tid];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      float wv = s_val[w][tid];
      int32_t wi = s_idx[w][tid];
      if (wv > bv || (wv == bv && wi < bi)) {
        bv = wv;
        bi = wi;
      }
    }
    const int nb = gridDim.x;
    partial_val[tid * nb + blockIdx.x] = bv;
    partial_idx[tid * nb + blockIdx.x] = bi;
  }
}

__global__ void __launch_bounds__(256)
    int8_lm_head_argmax_16x128_stage2_c550_kernel(
        const float* __restrict__ partial_val,
        const int32_t* __restrict__ partial_idx,
        int64_t* __restrict__ out_tokens, int num_blocks) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;

  const float* pv = partial_val + static_cast<int64_t>(row) * num_blocks;
  const int32_t* pi = partial_idx + static_cast<int64_t>(row) * num_blocks;

  float best_v = -INFINITY;
  int32_t best_i = 0x7FFFFFFF;
  for (int b = tid; b < num_blocks; b += 256) {
    float v = pv[b];
    int32_t idx = pi[b];
    if (v > best_v || (v == best_v && idx < best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1) {
    float ov = __shfl_xor_sync(~0ULL, best_v, off);
    int32_t oi = __shfl_xor_sync(~0ULL, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  __shared__ float sv[4];
  __shared__ int32_t si[4];
  if (lid == 0) {
    sv[wid] = best_v;
    si[wid] = best_i;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = sv[0];
    int32_t bi = si[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
        bv = sv[w];
        bi = si[w];
      }
    }
    out_tokens[row] = static_cast<int64_t>(bi);
  }
}

__global__ void __launch_bounds__(256) hc_up_gate_mix_w8a8_m16_c550_kernel(
    const int8_t* __restrict__ lq_ptr, const float* __restrict__ ls_ptr,
    const int8_t* __restrict__ wq_ptr, const float* __restrict__ ws_ptr,
    const __maca_bfloat16* __restrict__ xn_ptr,
    __maca_bfloat16* __restrict__ out_ptr, int M, int64_t stride_x_m,
    int64_t stride_o_m) {
  alignas(16) __shared__ int8_t sB[4][4096];
  alignas(16) __shared__ float s_out[4][16][20];

  const int tid = threadIdx.x;
  const int w = tid >> 6;
  const int lane = tid & 63;
  const int m = lane & 15;
  const int g = lane >> 4;
  const int n_block = blockIdx.x * 16;

  const int ldg_mn = tid >> 4;
  const int ldg_k = ((16 - (tid >> 4) + (tid & 15)) & 15) << 4;
  const int bsm_w_off = w * 1024;

#pragma unroll
  for (int h = 0; h < 4; ++h) {
    int8_t* wp = const_cast<int8_t*>(wq_ptr) +
                 static_cast<int64_t>(h * 2048 + n_block + ldg_mn) * 256 +
                 ldg_k;
    __builtin_mxc_ldg_b128_bsm(sB[h] + bsm_w_off, wp, 0, -1, true, true, false,
                               true);
  }

  const bool m_valid = (m < M);
  w17_v4i a_f[4];
  float ls = 0.0f;
  uint2 xn_raw = {0u, 0u};
  if (m_valid) {
    const int8_t* lp = lq_ptr + static_cast<int64_t>(m) * 256;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      a_f[q] = *reinterpret_cast<const w17_v4i*>(lp + (g + 4 * q) * 16);
    }
    ls = ls_ptr[m];
    xn_raw = *reinterpret_cast<const uint2*>(
        xn_ptr + static_cast<int64_t>(m) * stride_x_m + w * 2048 + n_block +
        g * 4);
  } else {
#pragma unroll
    for (int q = 0; q < 4; ++q) a_f[q] = {0, 0, 0, 0};
  }
  const float4 ws4 =
      *reinterpret_cast<const float4*>(ws_ptr + w * 2048 + n_block + g * 4);
  const float ws[4] = {ws4.x, ws4.y, ws4.z, ws4.w};

  arrive_gvmcnt(0);
  __builtin_mxc_barrier_inst();

  w17_v4i acc = {0, 0, 0, 0};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int sc = ((g + 4 * q + m) & 15) << 4;
    const w17_v4i b_f = *reinterpret_cast<const w17_v4i*>(sB[w] + m * 256 + sc);
    acc = __builtin_mxc_mma_16x16x16i8(b_f[0], a_f[q][0], acc);
    acc = __builtin_mxc_mma_16x16x16i8(b_f[1], a_f[q][1], acc);
    acc = __builtin_mxc_mma_16x16x16i8(b_f[2], a_f[q][2], acc);
    acc = __builtin_mxc_mma_16x16x16i8(b_f[3], a_f[q][3], acc);
  }

  if (m_valid) {
    const __maca_bfloat16* xbf =
        reinterpret_cast<const __maca_bfloat16*>(&xn_raw);
    float4 o4;
    o4.x = __bfloat162float(xbf[0]) *
           w17_triton_sigmoid(static_cast<float>(acc[0]) * (ls * ws[0]));
    o4.y = __bfloat162float(xbf[1]) *
           w17_triton_sigmoid(static_cast<float>(acc[1]) * (ls * ws[1]));
    o4.z = __bfloat162float(xbf[2]) *
           w17_triton_sigmoid(static_cast<float>(acc[2]) * (ls * ws[2]));
    o4.w = __bfloat162float(xbf[3]) *
           w17_triton_sigmoid(static_cast<float>(acc[3]) * (ls * ws[3]));
    *reinterpret_cast<float4*>(&s_out[w][m][g * 4]) = o4;
  }
  __syncthreads();

  if (w == 0 && m_valid) {
    const float4 v0 = *reinterpret_cast<const float4*>(&s_out[0][m][g * 4]);
    const float4 v1 = *reinterpret_cast<const float4*>(&s_out[1][m][g * 4]);
    const float4 v2 = *reinterpret_cast<const float4*>(&s_out[2][m][g * 4]);
    const float4 v3 = *reinterpret_cast<const float4*>(&s_out[3][m][g * 4]);
    uint2 out_pack;
    __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&out_pack);
    ob[0] = __float2bfloat16((v0.x + v1.x + v2.x + v3.x) * 0.25f);
    ob[1] = __float2bfloat16((v0.y + v1.y + v2.y + v3.y) * 0.25f);
    ob[2] = __float2bfloat16((v0.z + v1.z + v2.z + v3.z) * 0.25f);
    ob[3] = __float2bfloat16((v0.w + v1.w + v2.w + v3.w) * 0.25f);
    *reinterpret_cast<uint2*>(out_ptr + static_cast<int64_t>(m) * stride_o_m +
                              n_block + g * 4) = out_pack;
  }
}

__global__ void __launch_bounds__(256) hc_up_gate_mix_w8a8_m64_c550_kernel(
    const int8_t* __restrict__ lq_ptr, const float* __restrict__ ls_ptr,
    const int8_t* __restrict__ wq_ptr, const float* __restrict__ ws_ptr,
    const __maca_bfloat16* __restrict__ xn_ptr,
    __maca_bfloat16* __restrict__ out_ptr, int M, int64_t stride_x_m,
    int64_t stride_o_m) {
  alignas(16) __shared__ int8_t sB[2][4096];

  const int tid = threadIdx.x;
  const int w = tid >> 6;
  const int lane = tid & 63;
  const int m = lane & 15;
  const int g = lane >> 4;
  const int n_block = blockIdx.x * 16;

  const int ldg_mn = tid >> 4;
  const int ldg_k = ((16 - (tid >> 4) + (tid & 15)) & 15) << 4;
  const int bsm_w_off = w * 1024;

  auto issue_w = [&](int h) {
    int8_t* wp = const_cast<int8_t*>(wq_ptr) +
                 static_cast<int64_t>(h * 2048 + n_block + ldg_mn) * 256 +
                 ldg_k;
    __builtin_mxc_ldg_b128_bsm(sB[h & 1] + bsm_w_off, wp, 0, -1, true, true,
                               false, true);
  };

  issue_w(0);

  const int r = w * 16 + m;
  const bool r_valid = (r < M);
  w17_v4i a_f[4];
  float ls = 0.0f;
  if (r_valid) {
    const int8_t* lp = lq_ptr + static_cast<int64_t>(r) * 256;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      a_f[q] = *reinterpret_cast<const w17_v4i*>(lp + (g + 4 * q) * 16);
    }
    ls = ls_ptr[r];
  } else {
#pragma unroll
    for (int q = 0; q < 4; ++q) a_f[q] = {0, 0, 0, 0};
  }

  float acc_out[4] = {0.f, 0.f, 0.f, 0.f};

  arrive_gvmcnt(0);
  __builtin_mxc_barrier_inst();

#pragma unroll
  for (int h = 0; h < 4; ++h) {
    if (h + 1 < 4) issue_w(h + 1);

    w17_v4i b_f[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int sc = ((g + 4 * q + m) & 15) << 4;
      b_f[q] = *reinterpret_cast<const w17_v4i*>(sB[h & 1] + m * 256 + sc);
    }

    const float4 ws4 =
        *reinterpret_cast<const float4*>(ws_ptr + h * 2048 + n_block + g * 4);
    const float ws[4] = {ws4.x, ws4.y, ws4.z, ws4.w};

    w17_v4i gi = {0, 0, 0, 0};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      gi = __builtin_mxc_mma_16x16x16i8(b_f[q][0], a_f[q][0], gi);
      gi = __builtin_mxc_mma_16x16x16i8(b_f[q][1], a_f[q][1], gi);
      gi = __builtin_mxc_mma_16x16x16i8(b_f[q][2], a_f[q][2], gi);
      gi = __builtin_mxc_mma_16x16x16i8(b_f[q][3], a_f[q][3], gi);
    }
    if (r_valid) {
      const uint2 xraw = *reinterpret_cast<const uint2*>(
          xn_ptr + static_cast<int64_t>(r) * stride_x_m + h * 2048 + n_block +
          g * 4);
      const __maca_bfloat16* xbf =
          reinterpret_cast<const __maca_bfloat16*>(&xraw);
      acc_out[0] +=
          __bfloat162float(xbf[0]) *
          w17_triton_sigmoid(static_cast<float>(gi[0]) * (ls * ws[0]));
      acc_out[1] +=
          __bfloat162float(xbf[1]) *
          w17_triton_sigmoid(static_cast<float>(gi[1]) * (ls * ws[1]));
      acc_out[2] +=
          __bfloat162float(xbf[2]) *
          w17_triton_sigmoid(static_cast<float>(gi[2]) * (ls * ws[2]));
      acc_out[3] +=
          __bfloat162float(xbf[3]) *
          w17_triton_sigmoid(static_cast<float>(gi[3]) * (ls * ws[3]));
    }

    if (h + 1 < 4) {
      arrive_gvmcnt(0);
      __builtin_mxc_barrier_inst();
    }
  }

  if (r_valid) {
    uint2 out_pack;
    __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&out_pack);
    ob[0] = __float2bfloat16(acc_out[0] * 0.25f);
    ob[1] = __float2bfloat16(acc_out[1] * 0.25f);
    ob[2] = __float2bfloat16(acc_out[2] * 0.25f);
    ob[3] = __float2bfloat16(acc_out[3] * 0.25f);
    *reinterpret_cast<uint2*>(out_ptr + static_cast<int64_t>(r) * stride_o_m +
                              n_block + g * 4) = out_pack;
  }
}

}  // namespace

void int8_lm_head_argmax_16x128_c550(torch::Tensor x_q, torch::Tensor x_scale,
                                     torch::Tensor w_nk, torch::Tensor w_scale,
                                     torch::Tensor partial_val,
                                     torch::Tensor partial_idx,
                                     torch::Tensor out_tokens) {
  C550_CHECK_CUDA(x_q);
  C550_CHECK_CUDA(x_scale);
  C550_CHECK_CUDA(w_nk);
  C550_CHECK_CUDA(w_scale);
  C550_CHECK_CUDA(partial_val);
  C550_CHECK_CUDA(partial_idx);
  C550_CHECK_CUDA(out_tokens);
  const int M = static_cast<int>(x_q.size(0));
  const int K = static_cast<int>(x_q.size(1));
  const int N = static_cast<int>(w_nk.size(0));
  TORCH_CHECK(M >= 1 && M <= 8,
              "int8_lm_head_argmax_16x128_c550 requires 1 <= M <= 8");
  TORCH_CHECK(K >= 256 && (K % 256) == 0,
              "int8_lm_head_argmax_16x128_c550 requires K % 256 == 0");
  const int num_blocks = (N + 127) / 128;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  int8_lm_head_argmax_16x128_stage1_c550_kernel<<<num_blocks, 256, 0, stream>>>(
      x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(),
      w_nk.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
      partial_val.data_ptr<float>(), partial_idx.data_ptr<int32_t>(), M, N, K);
  int8_lm_head_argmax_16x128_stage2_c550_kernel<<<M, 256, 0, stream>>>(
      partial_val.data_ptr<float>(), partial_idx.data_ptr<int32_t>(),
      out_tokens.data_ptr<int64_t>(), num_blocks);
}

void hc_up_gate_mix_w8a8_c550(torch::Tensor lora_q, torch::Tensor lora_s,
                              torch::Tensor w_up_q, torch::Tensor w_up_s,
                              torch::Tensor xn, torch::Tensor out) {
  C550_CHECK_CUDA(lora_q);
  C550_CHECK_CUDA(lora_s);
  C550_CHECK_CUDA(w_up_q);
  C550_CHECK_CUDA(w_up_s);
  C550_CHECK_CUDA(xn);
  C550_CHECK_CUDA(out);
  const int M = static_cast<int>(lora_q.size(0));
  if (M <= 0) return;
  TORCH_CHECK(M <= 64, "hc_up_gate_mix_w8a8_c550 supports M <= 64");
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int8_t* lq_p = lora_q.data_ptr<int8_t>();
  const float* ls_p = lora_s.data_ptr<float>();
  const int8_t* wq_p = w_up_q.data_ptr<int8_t>();
  const float* ws_p = w_up_s.data_ptr<float>();
  const auto* xn_p = reinterpret_cast<const __maca_bfloat16*>(xn.data_ptr());
  auto* o_p = reinterpret_cast<__maca_bfloat16*>(out.data_ptr());
  const int64_t sx = xn.stride(0);
  const int64_t so = out.stride(0);

  if (M <= 16) {
    hc_up_gate_mix_w8a8_m16_c550_kernel<<<128, 256, 0, stream>>>(
        lq_p, ls_p, wq_p, ws_p, xn_p, o_p, M, sx, so);
  } else {
    hc_up_gate_mix_w8a8_m64_c550_kernel<<<128, 256, 0, stream>>>(
        lq_p, ls_p, wq_p, ws_p, xn_p, o_p, M, sx, so);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdn_wy_commit_f16_uint4", &gdn_wy_commit_f16_uint4);
  m.def("hc_combine_norm_4x2048", &hc_combine_norm_4x2048);
  m.def("hc_gate_mix_4x2048", &hc_gate_mix_4x2048);
  m.def("hc_silu_256", &hc_silu_256);
  m.def("silu_mul_int8_quant_512", &silu_mul_int8_quant_512);
  m.def("moe_sum_sigmoid_mul_add_2048", &moe_sum_sigmoid_mul_add_2048);
  m.def("qsa_dequant_nvfp4_paged_to_fp16", &qsa_dequant_nvfp4_paged_to_fp16);
  m.def("silu_mul_bf16_int8_quant_512", &silu_mul_bf16_int8_quant_512);
  m.def("gdn_mtp_epilogue_flat", &gdn_mtp_epilogue_flat);
  m.def("gdn_wy_commit_f16_uint4_v2", &gdn_wy_commit_f16_uint4_v2);
  m.def("gemma_rmsnorm_bf16_c550", &gemma_rmsnorm_bf16_c550);
  m.def("gemma_rmsnorm_int8_quant_c550", &gemma_rmsnorm_int8_quant_c550);
  m.def("silu_mul_int8_quant_512_extract_router",
        &silu_mul_int8_quant_512_extract_router);
  m.def("hc_down_reduce_silu_inject_w9", &hc_down_reduce_silu_inject_w9);
  m.def("hc_silu_int8_quant_256", &hc_silu_int8_quant_256);
  m.def("hc_combine_norm_int8_quant_4x2048",
        &hc_combine_norm_int8_quant_4x2048);
  m.def("argmax_bf16_vocab_c550", &argmax_bf16_vocab_c550);
  m.def("gdn_wy_commit_f16_uint4_v3", &gdn_wy_commit_f16_uint4_v3);
  m.def("hc_combine_norm_int8_quant_4x2048_v2",
        &hc_combine_norm_int8_quant_4x2048_v2);
  m.def("gdn_mtp_epilogue_int8_quant_c550", &gdn_mtp_epilogue_int8_quant_c550);
  m.def("qsa_q_norm_rope_only_c550", &qsa_q_norm_rope_only_c550);
  m.def("compute_local_logits_stats_c550", &compute_local_logits_stats_c550);
  m.def("int8_lm_head_argmax_16x128_c550", &int8_lm_head_argmax_16x128_c550);
  m.def("hc_up_gate_mix_w8a8_c550", &hc_up_gate_mix_w8a8_c550);
}
