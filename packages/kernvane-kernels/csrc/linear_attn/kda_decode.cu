// SPDX-License-Identifier: Apache-2.0
// 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights
// Reserved.
//
// MetaX C550 (wave64) Fused KDA Decode Kernels v2 (K=128, V=128, W=4)
//
// Two race-free, zero-spin-wait architectures benchmarked head-to-head:
//   A) Split-V 2-Kernel Architecture (Full 104-AP utilization at C=1..16):
//      1. fast_conv_kda_splitv_v2:
//         Fuses read-only W=4 causal_conv1d (silu) + q/k L2Norm + safe_gate +
//         sigmoid_beta + KDA state recurrence with zero shared memory and zero
//         __syncthreads(). Keeps full V-split CTA parallelism (up to 128 CTAs
//         at C=1).
//      2. fast_onorm_and_cs_update_v2:
//         Single launch that runs HalfWave32 FusedRMSNormGated(D=128) AND
//         in-place conv_state shift-update concurrently across disjoint CTAs
//         (strict kernel-boundary ordering guarantees zero read/write race on
//         conv_state).
//
//   B) Optimized 3-in-1 Megakernel v2 (1 CTA per (i_n, i_h)):
//      Vectorized uint2 SD conv_state access + parallel dg/beta across
//      halfwaves.

#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>
#include <maca_bfloat16.h>
#include "launch_guard.cuh"

#include <cmath>
#include <cstdint>

namespace {

constexpr int MAX_MK_T = 8;

__device__ __forceinline__ float halfwave_sum(float v) {
  v += __shfl_xor_sync(0xffffffffffffffffULL, v, 16);
  v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
  v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
  v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
  v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
  return v;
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

template <bool BF16_STATE>
__device__ __forceinline__ float4
load_h_state_4(const void* __restrict__ h_state, int64_t elem_off) {
  if constexpr (BF16_STATE) {
    return load_bf16_as_f4(reinterpret_cast<const __maca_bfloat16*>(h_state) +
                           elem_off);
  } else {
    return *reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(h_state) + elem_off);
  }
}

template <bool BF16_STATE, bool NT_STORE>
__device__ __forceinline__ void store_h_state_4(void* __restrict__ h_state,
                                                int64_t elem_off, float4 v) {
  if constexpr (BF16_STATE) {
    uint2 raw;
    __maca_bfloat16* b = reinterpret_cast<__maca_bfloat16*>(&raw);
    b[0] = __float2bfloat16(v.x);
    b[1] = __float2bfloat16(v.y);
    b[2] = __float2bfloat16(v.z);
    b[3] = __float2bfloat16(v.w);
    __maca_bfloat16* dst_p =
        reinterpret_cast<__maca_bfloat16*>(h_state) + elem_off;
    if constexpr (NT_STORE) {
      uint32_t* dst = reinterpret_cast<uint32_t*>(dst_p);
      __builtin_nontemporal_store(raw.x, dst + 0);
      __builtin_nontemporal_store(raw.y, dst + 1);
    } else {
      *reinterpret_cast<uint2*>(dst_p) = raw;
    }
  } else {
    float* dst_p = reinterpret_cast<float*>(h_state) + elem_off;
    if constexpr (NT_STORE) {
      __builtin_nontemporal_store(v.x, dst_p + 0);
      __builtin_nontemporal_store(v.y, dst_p + 1);
      __builtin_nontemporal_store(v.z, dst_p + 2);
      __builtin_nontemporal_store(v.w, dst_p + 3);
    } else {
      *reinterpret_cast<float4*>(dst_p) = v;
    }
  }
}

__device__ __forceinline__ float silu_f(float x) {
  return x / (1.0f + __expf(-x));
}

// Vectorized load of 4 contiguous channels at token offset tok_pos from
// conv_state. Fast path when CS_SD_LAYOUT=true (stride_cs_dim == 1): single
// uint2 load!
template <bool CS_SD_LAYOUT>
__device__ __forceinline__ float4
load_cs_4ch(const __maca_bfloat16* __restrict__ cs_seq_ptr, int64_t c0,
            int64_t tok_pos, int64_t stride_cs_dim, int64_t stride_cs_tok) {
  if constexpr (CS_SD_LAYOUT) {
    return load_bf16_as_f4(cs_seq_ptr + tok_pos * stride_cs_tok + c0);
  } else {
    const __maca_bfloat16* p = cs_seq_ptr + tok_pos * stride_cs_tok;
    return make_float4(__bfloat162float(p[(c0 + 0) * stride_cs_dim]),
                       __bfloat162float(p[(c0 + 1) * stride_cs_dim]),
                       __bfloat162float(p[(c0 + 2) * stride_cs_dim]),
                       __bfloat162float(p[(c0 + 3) * stride_cs_dim]));
  }
}

template <bool CS_SD_LAYOUT>
__device__ __forceinline__ void store_cs_4ch_raw(
    __maca_bfloat16* __restrict__ cs_seq_ptr, int64_t c0, int64_t tok_pos,
    int64_t stride_cs_dim, int64_t stride_cs_tok, uint2 raw) {
  if constexpr (CS_SD_LAYOUT) {
    *reinterpret_cast<uint2*>(cs_seq_ptr + tok_pos * stride_cs_tok + c0) = raw;
  } else {
    const __maca_bfloat16* b = reinterpret_cast<const __maca_bfloat16*>(&raw);
    __maca_bfloat16* p = cs_seq_ptr + tok_pos * stride_cs_tok;
    p[(c0 + 0) * stride_cs_dim] = b[0];
    p[(c0 + 1) * stride_cs_dim] = b[1];
    p[(c0 + 2) * stride_cs_dim] = b[2];
    p[(c0 + 3) * stride_cs_dim] = b[3];
  }
}

template <bool CS_SD_LAYOUT>
__device__ __forceinline__ uint2
load_cs_4ch_raw(const __maca_bfloat16* __restrict__ cs_seq_ptr, int64_t c0,
                int64_t tok_pos, int64_t stride_cs_dim, int64_t stride_cs_tok) {
  if constexpr (CS_SD_LAYOUT) {
    return *reinterpret_cast<const uint2*>(cs_seq_ptr +
                                           tok_pos * stride_cs_tok + c0);
  } else {
    uint2 raw;
    __maca_bfloat16* b = reinterpret_cast<__maca_bfloat16*>(&raw);
    const __maca_bfloat16* p = cs_seq_ptr + tok_pos * stride_cs_tok;
    b[0] = p[(c0 + 0) * stride_cs_dim];
    b[1] = p[(c0 + 1) * stride_cs_dim];
    b[2] = p[(c0 + 2) * stride_cs_dim];
    b[3] = p[(c0 + 3) * stride_cs_dim];
    return raw;
  }
}

// ===========================================================================
// Architecture A1: Split-V Fused conv1d (read-only conv_state) + KDA Recurrent
//   - Zero shared memory, zero __syncthreads(), zero conv_state write races
//   - Full 104-AP parallelism across C=1..16 (grid = (N*H, 128/(HW*R)))
// ===========================================================================
template <int HW_PER_CTA, int R, bool IS_SPEC, bool NT_STORE, bool CS_SD_LAYOUT,
          bool BF16_STATE>
__global__ void fast_conv_kda_splitv_v2_kernel(
    const __maca_bfloat16* __restrict__ qkv_raw,
    const __maca_bfloat16* __restrict__ conv_state,
    const __maca_bfloat16* __restrict__ conv_w,
    const __maca_bfloat16* __restrict__ g1_ptr,
    const __maca_bfloat16* __restrict__ beta_ptr,
    __maca_bfloat16* __restrict__ o_mid, void* __restrict__ h_state,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ ssm_state_indices,
    const int32_t* __restrict__ conv_state_indices,
    const int32_t* __restrict__ num_accepted, const float* __restrict__ a_log,
    const __maca_bfloat16* __restrict__ g_bias_ptr, float scale,
    float lower_bound, int N, int T_fixed, int H, int64_t stride_qkv_t,
    int64_t stride_beta_t, int64_t stride_cs_seq, int64_t stride_cs_dim,
    int64_t stride_cs_tok, int64_t stride_h_token, int64_t stride_idx_seq,
    int64_t stride_idx_tok, int64_t stride_conv_idx) {
  constexpr int BV = HW_PER_CTA * R;
  const int i_nh = blockIdx.x;
  const int i_vb = blockIdx.y;
  const int i_n = i_nh / H;
  const int i_h = i_nh - i_n * H;

  const int hw_id = threadIdx.x >> 5;
  const int lane32 = threadIdx.x & 31;
  const int v_base = i_vb * BV + hw_id * R;
  if (v_base >= 128) return;
  const int k_off = lane32 * 4;

  int64_t bos = 0;
  int64_t seq_len = T_fixed;
  if (cu_seqlens != nullptr) {
    bos = static_cast<int64_t>(cu_seqlens[i_n]);
    seq_len = static_cast<int64_t>(cu_seqlens[i_n + 1]) - bos;
  } else {
    bos = static_cast<int64_t>(i_n) * T_fixed;
  }
  if (seq_len <= 0) return;

  int64_t conv_idx =
      (conv_state_indices != nullptr)
          ? static_cast<int64_t>(
                conv_state_indices[static_cast<int64_t>(i_n) * stride_conv_idx])
          : static_cast<int64_t>(i_n);
  if (conv_state_indices != nullptr && conv_idx <= 0) return;

  int64_t i_t0 = 0;
  if constexpr (IS_SPEC) {
    i_t0 = static_cast<int64_t>(num_accepted[i_n]) - 1;
  }
  int64_t init_state_idx = static_cast<int64_t>(
      ssm_state_indices[static_cast<int64_t>(i_n) * stride_idx_seq +
                        i_t0 * stride_idx_tok]);
  if (init_state_idx <= 0) return;

  // 1. Load h0 into FP32 registers first (overlap with conv weight/state loads)
  const int64_t hv_k_base =
      (static_cast<int64_t>(i_h) * 128 + v_base) * 128 + k_off;
  const int64_t h0_off = init_state_idx * stride_h_token + hv_k_base;
  float4 h_reg[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    h_reg[r] = load_h_state_4<BF16_STATE>(h_state, h0_off + r * 128);
  }

  // 2. Load read-only conv1d history & weights for q (4ch), k (4ch), and v
  // (lane r < R)
  const int64_t proj_dim = static_cast<int64_t>(H) * 128;
  const int64_t q_c0 = static_cast<int64_t>(i_h) * 128 + k_off;
  const int64_t k_c0 = proj_dim + q_c0;
  const int64_t v_c_lane =
      2 * proj_dim + static_cast<int64_t>(i_h) * 128 + v_base + lane32;

  const __maca_bfloat16* cs_seq_ptr = conv_state + conv_idx * stride_cs_seq;

  float4 q_col0 = load_cs_4ch<CS_SD_LAYOUT>(cs_seq_ptr, q_c0, i_t0 + 0,
                                            stride_cs_dim, stride_cs_tok);
  float4 q_col1 = load_cs_4ch<CS_SD_LAYOUT>(cs_seq_ptr, q_c0, i_t0 + 1,
                                            stride_cs_dim, stride_cs_tok);
  float4 q_col2 = load_cs_4ch<CS_SD_LAYOUT>(cs_seq_ptr, q_c0, i_t0 + 2,
                                            stride_cs_dim, stride_cs_tok);

  float4 k_col0 = load_cs_4ch<CS_SD_LAYOUT>(cs_seq_ptr, k_c0, i_t0 + 0,
                                            stride_cs_dim, stride_cs_tok);
  float4 k_col1 = load_cs_4ch<CS_SD_LAYOUT>(cs_seq_ptr, k_c0, i_t0 + 1,
                                            stride_cs_dim, stride_cs_tok);
  float4 k_col2 = load_cs_4ch<CS_SD_LAYOUT>(cs_seq_ptr, k_c0, i_t0 + 2,
                                            stride_cs_dim, stride_cs_tok);

  // Load 4x4 conv weights for q and k (transposed into w0, w1, w2, w3 float4s)
  float4 qw_r0 = load_bf16_as_f4(conv_w + (q_c0 + 0) * 4);
  float4 qw_r1 = load_bf16_as_f4(conv_w + (q_c0 + 1) * 4);
  float4 qw_r2 = load_bf16_as_f4(conv_w + (q_c0 + 2) * 4);
  float4 qw_r3 = load_bf16_as_f4(conv_w + (q_c0 + 3) * 4);
  float4 qw0 = make_float4(qw_r0.x, qw_r1.x, qw_r2.x, qw_r3.x);
  float4 qw1 = make_float4(qw_r0.y, qw_r1.y, qw_r2.y, qw_r3.y);
  float4 qw2 = make_float4(qw_r0.z, qw_r1.z, qw_r2.z, qw_r3.z);
  float4 qw3 = make_float4(qw_r0.w, qw_r1.w, qw_r2.w, qw_r3.w);

  float4 kw_r0 = load_bf16_as_f4(conv_w + (k_c0 + 0) * 4);
  float4 kw_r1 = load_bf16_as_f4(conv_w + (k_c0 + 1) * 4);
  float4 kw_r2 = load_bf16_as_f4(conv_w + (k_c0 + 2) * 4);
  float4 kw_r3 = load_bf16_as_f4(conv_w + (k_c0 + 3) * 4);
  float4 kw0 = make_float4(kw_r0.x, kw_r1.x, kw_r2.x, kw_r3.x);
  float4 kw1 = make_float4(kw_r0.y, kw_r1.y, kw_r2.y, kw_r3.y);
  float4 kw2 = make_float4(kw_r0.z, kw_r1.z, kw_r2.z, kw_r3.z);
  float4 kw3 = make_float4(kw_r0.w, kw_r1.w, kw_r2.w, kw_r3.w);

  // Lanes 0..R-1 hold the v conv1d state & weights for rows v_base + 0 ..
  // v_base + R - 1!
  float v_col0 = 0.f, v_col1 = 0.f, v_col2 = 0.f;
  float4 vw = make_float4(0.f, 0.f, 0.f, 0.f);
  if (lane32 < R) {
    const __maca_bfloat16* cs_v = cs_seq_ptr + v_c_lane * stride_cs_dim;
    v_col0 = __bfloat162float(cs_v[(i_t0 + 0) * stride_cs_tok]);
    v_col1 = __bfloat162float(cs_v[(i_t0 + 1) * stride_cs_tok]);
    v_col2 = __bfloat162float(cs_v[(i_t0 + 2) * stride_cs_tok]);
    vw = load_bf16_as_f4(conv_w + v_c_lane * 4);
  }

  float b_a_log = __expf(a_log[i_h]);
  float4 g_bias_v = load_bf16_as_f4(g_bias_ptr + i_h * 128 + k_off);
  __maca_bfloat16* p_o = o_mid + (bos * H + i_h) * 128 + v_base;

  // 3. Token recurrence loop: conv1d + silu + L2norm + safe_gate + KDA state
  // update
  for (int64_t t = 0; t < seq_len; ++t) {
    const __maca_bfloat16* qkv_t = qkv_raw + (bos + t) * stride_qkv_t;

    // Q conv1d + silu
    float4 qx = load_bf16_as_f4(qkv_t + q_c0);
    float4 qv;
    qv.x = silu_f(
        fmaf(qx.x, qw3.x,
             fmaf(q_col2.x, qw2.x, fmaf(q_col1.x, qw1.x, q_col0.x * qw0.x))));
    qv.y = silu_f(
        fmaf(qx.y, qw3.y,
             fmaf(q_col2.y, qw2.y, fmaf(q_col1.y, qw1.y, q_col0.y * qw0.y))));
    qv.z = silu_f(
        fmaf(qx.z, qw3.z,
             fmaf(q_col2.z, qw2.z, fmaf(q_col1.z, qw1.z, q_col0.z * qw0.z))));
    qv.w = silu_f(
        fmaf(qx.w, qw3.w,
             fmaf(q_col2.w, qw2.w, fmaf(q_col1.w, qw1.w, q_col0.w * qw0.w))));
    q_col0 = q_col1;
    q_col1 = q_col2;
    q_col2 = qx;

    // K conv1d + silu
    float4 kx = load_bf16_as_f4(qkv_t + k_c0);
    float4 kv;
    kv.x = silu_f(
        fmaf(kx.x, kw3.x,
             fmaf(k_col2.x, kw2.x, fmaf(k_col1.x, kw1.x, k_col0.x * kw0.x))));
    kv.y = silu_f(
        fmaf(kx.y, kw3.y,
             fmaf(k_col2.y, kw2.y, fmaf(k_col1.y, kw1.y, k_col0.y * kw0.y))));
    kv.z = silu_f(
        fmaf(kx.z, kw3.z,
             fmaf(k_col2.z, kw2.z, fmaf(k_col1.z, kw1.z, k_col0.z * kw0.z))));
    kv.w = silu_f(
        fmaf(kx.w, kw3.w,
             fmaf(k_col2.w, kw2.w, fmaf(k_col1.w, kw1.w, k_col0.w * kw0.w))));
    k_col0 = k_col1;
    k_col1 = k_col2;
    k_col2 = kx;

    // V conv1d + silu in lanes 0..R-1 (broadcast via __shfl_sync inside
    // r-loop!)
    float v_silu_lane = 0.f;
    if (lane32 < R) {
      float vx = __bfloat162float(qkv_t[v_c_lane]);
      float vacc =
          fmaf(vx, vw.w, fmaf(v_col2, vw.z, fmaf(v_col1, vw.y, v_col0 * vw.x)));
      v_col0 = v_col1;
      v_col1 = v_col2;
      v_col2 = vx;
      v_silu_lane = silu_f(vacc);
    }

    // Q/K L2Norm
    float q_sq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
    float k_sq = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
    float inv_q = rsqrtf(halfwave_sum(q_sq) + 1e-6f) * scale;
    float inv_k = rsqrtf(halfwave_sum(k_sq) + 1e-6f);
    qv.x *= inv_q;
    qv.y *= inv_q;
    qv.z *= inv_q;
    qv.w *= inv_q;
    kv.x *= inv_k;
    kv.y *= inv_k;
    kv.z *= inv_k;
    kv.w *= inv_k;

    // Safe gate + exp + sigmoid(beta)
    int64_t gk_pos = ((bos + t) * H + i_h) * 128 + k_off;
    float4 gkv = load_bf16_as_f4(g1_ptr + gk_pos);
    gkv.x = lower_bound / (1.0f + __expf(-(b_a_log * (gkv.x + g_bias_v.x))));
    gkv.y = lower_bound / (1.0f + __expf(-(b_a_log * (gkv.y + g_bias_v.y))));
    gkv.z = lower_bound / (1.0f + __expf(-(b_a_log * (gkv.z + g_bias_v.z))));
    gkv.w = lower_bound / (1.0f + __expf(-(b_a_log * (gkv.w + g_bias_v.w))));
    float4 dg =
        make_float4(__expf(gkv.x), __expf(gkv.y), __expf(gkv.z), __expf(gkv.w));

    float beta_val =
        1.0f / (1.0f + __expf(-__bfloat162float(
                           beta_ptr[(bos + t) * stride_beta_t + i_h])));

    int64_t final_idx = static_cast<int64_t>(
        ssm_state_indices[static_cast<int64_t>(i_n) * stride_idx_seq +
                          t * stride_idx_tok]);
    const int64_t ht_off = final_idx * stride_h_token + hv_k_base;

    // Halfwave32 shfl src lane within wave64: (hw_id & 1) * 32 + r
    const int hw_base_lane = (threadIdx.x & 32);

#pragma unroll
    for (int r = 0; r < R; ++r) {
      h_reg[r].x *= dg.x;
      h_reg[r].y *= dg.y;
      h_reg[r].z *= dg.z;
      h_reg[r].w *= dg.w;

      float hk = h_reg[r].x * kv.x + h_reg[r].y * kv.y + h_reg[r].z * kv.z +
                 h_reg[r].w * kv.w;
      float v_val =
          __shfl_sync(0xffffffffffffffffULL, v_silu_lane, hw_base_lane + r);
      float dv = (v_val - halfwave_sum(hk)) * beta_val;

      h_reg[r].x = fmaf(dv, kv.x, h_reg[r].x);
      h_reg[r].y = fmaf(dv, kv.y, h_reg[r].y);
      h_reg[r].z = fmaf(dv, kv.z, h_reg[r].z);
      h_reg[r].w = fmaf(dv, kv.w, h_reg[r].w);

      float hq = h_reg[r].x * qv.x + h_reg[r].y * qv.y + h_reg[r].z * qv.z +
                 h_reg[r].w * qv.w;
      float out_val = halfwave_sum(hq);
      if (lane32 == 0) p_o[r] = __float2bfloat16(out_val);

      if (final_idx > 0) {
        store_h_state_4<BF16_STATE, NT_STORE>(h_state, ht_off + r * 128,
                                              h_reg[r]);
      }
    }
    p_o += static_cast<int64_t>(H) * 128;
  }
}

// ===========================================================================
// Architecture A2: Concurrent FusedRMSNormGated(D=128) + conv_state
// shift-update
//   - Flat 1D grid = onorm_blocks + cs_blocks (256 threads/CTA)
//   - Blocks [0 .. onorm_blocks - 1]: exact HalfWave32 FusedRMSNormGated(D=128)
//   - Blocks [onorm_blocks .. end]: vectorized uint2 conv_state shift-update
// ===========================================================================
template <bool IS_SPEC, bool CS_SD_LAYOUT>
__global__ void fast_onorm_and_cs_update_v2_kernel(
    // RMSNormGated args
    const __maca_bfloat16* __restrict__ x_mid,
    const __maca_bfloat16* __restrict__ g2,
    const __maca_bfloat16* __restrict__ w_norm,
    __maca_bfloat16* __restrict__ o_out, int64_t num_rows, float eps,
    // conv_state update args
    const __maca_bfloat16* __restrict__ qkv_raw,
    __maca_bfloat16* __restrict__ conv_state,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ conv_state_indices,
    const int32_t* __restrict__ num_accepted, int N, int T_fixed,
    int dim4,  // dim / 4 (e.g. 1536 / 4 = 384)
    int64_t stride_qkv_t, int64_t stride_cs_seq, int64_t stride_cs_dim,
    int64_t stride_cs_tok, int64_t stride_conv_idx, int onorm_blocks) {
  if (static_cast<int>(blockIdx.x) < onorm_blocks) {
    const int hw = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + hw;
    if (row >= num_rows) return;

    const int64_t off = row * 128 + lane * 4;
    float4 xv = load_bf16_as_f4(x_mid + off);
    float4 gv = load_bf16_as_f4(g2 + off);
    float sq = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    float inv_rms = rsqrtf(halfwave_sum(sq) * (1.0f / 128.0f) + eps);
    float4 wv = load_bf16_as_f4(w_norm + lane * 4);

    float4 ov;
    ov.x = (xv.x * inv_rms * wv.x) / (1.0f + __expf(-gv.x));
    ov.y = (xv.y * inv_rms * wv.y) / (1.0f + __expf(-gv.y));
    ov.z = (xv.z * inv_rms * wv.z) / (1.0f + __expf(-gv.z));
    ov.w = (xv.w * inv_rms * wv.w) / (1.0f + __expf(-gv.w));
    store_f4_as_bf16(o_out + off, ov);
    return;
  }

  // conv_state shift-update branch (256 threads/CTA, each thread handles 4
  // contiguous channels!)
  const int cs_blk = static_cast<int>(blockIdx.x) - onorm_blocks;
  const int blks_per_seq = (dim4 + 255) >> 8;
  const int i_n = cs_blk / blks_per_seq;
  const int blk_in_seq = cs_blk - i_n * blks_per_seq;
  if (i_n >= N) return;

  const int g4 = blk_in_seq * 256 + threadIdx.x;
  if (g4 >= dim4) return;
  const int64_t c0 = static_cast<int64_t>(g4) * 4;

  int64_t conv_idx =
      (conv_state_indices != nullptr)
          ? static_cast<int64_t>(
                conv_state_indices[static_cast<int64_t>(i_n) * stride_conv_idx])
          : static_cast<int64_t>(i_n);
  if (conv_state_indices != nullptr && conv_idx <= 0) return;

  int64_t bos = 0;
  int64_t seq_len = T_fixed;
  if (cu_seqlens != nullptr) {
    bos = static_cast<int64_t>(cu_seqlens[i_n]);
    seq_len = static_cast<int64_t>(cu_seqlens[i_n + 1]) - bos;
  } else {
    bos = static_cast<int64_t>(i_n) * T_fixed;
  }
  if (seq_len <= 0) return;

  __maca_bfloat16* cs_seq_ptr = conv_state + conv_idx * stride_cs_seq;

  if constexpr (IS_SPEC) {
    int64_t tok_off = static_cast<int64_t>(num_accepted[i_n]) - 1;
    uint2 col1 = load_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, tok_off + 1,
                                               stride_cs_dim, stride_cs_tok);
    uint2 col2 = load_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, tok_off + 2,
                                               stride_cs_dim, stride_cs_tok);
    store_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, 0, stride_cs_dim,
                                   stride_cs_tok, col1);
    store_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, 1, stride_cs_dim,
                                   stride_cs_tok, col2);
    for (int64_t t = 0; t < seq_len; ++t) {
      uint2 xraw = *reinterpret_cast<const uint2*>(
          qkv_raw + (bos + t) * stride_qkv_t + c0);
      store_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, 2 + t, stride_cs_dim,
                                     stride_cs_tok, xraw);
    }
  } else {
    // Plain decode: shift left by seq_len (typically 1)
    uint2 col0 = load_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, 0, stride_cs_dim,
                                               stride_cs_tok);
    uint2 col1 = load_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, 1, stride_cs_dim,
                                               stride_cs_tok);
    uint2 col2 = load_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, 2, stride_cs_dim,
                                               stride_cs_tok);
    for (int64_t t = 0; t < seq_len; ++t) {
      uint2 xraw = *reinterpret_cast<const uint2*>(
          qkv_raw + (bos + t) * stride_qkv_t + c0);
      col0 = col1;
      col1 = col2;
      col2 = xraw;
    }
    store_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, 0, stride_cs_dim,
                                   stride_cs_tok, col0);
    store_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, 1, stride_cs_dim,
                                   stride_cs_tok, col1);
    store_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, 2, stride_cs_dim,
                                   stride_cs_tok, col2);
  }
}

// ===========================================================================
// Architecture B: Optimized 3-in-1 Megakernel v2 (1 CTA per (i_n, i_h))
//   - Vectorized uint2 SD conv_state loads/stores
//   - Parallel dg/beta across seq_len halfwaves (hw_id = 3..3+seq_len-1)
// ===========================================================================
template <bool IS_SPEC, bool CS_SD_LAYOUT, bool APPLY_L2NORM>
__device__ __forceinline__ void run_conv1d_4ch_vec(
    const __maca_bfloat16* __restrict__ qkv_raw,
    __maca_bfloat16* __restrict__ conv_state,
    const __maca_bfloat16* __restrict__ conv_w, float (&s_dst)[MAX_MK_T][128],
    int64_t bos, int64_t seq_len, int64_t stride_qkv_t, int64_t conv_idx,
    int64_t conv_tok_off, int64_t stride_cs_seq, int64_t stride_cs_dim,
    int64_t stride_cs_tok, int64_t c0, int k_off, float norm_scale) {
  __maca_bfloat16* cs_seq_ptr = conv_state + conv_idx * stride_cs_seq;

  uint2 col0_raw = load_cs_4ch_raw<CS_SD_LAYOUT>(
      cs_seq_ptr, c0, conv_tok_off + 0, stride_cs_dim, stride_cs_tok);
  uint2 col1_raw = load_cs_4ch_raw<CS_SD_LAYOUT>(
      cs_seq_ptr, c0, conv_tok_off + 1, stride_cs_dim, stride_cs_tok);
  uint2 col2_raw = load_cs_4ch_raw<CS_SD_LAYOUT>(
      cs_seq_ptr, c0, conv_tok_off + 2, stride_cs_dim, stride_cs_tok);

  if constexpr (IS_SPEC) {
    store_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, 0, stride_cs_dim,
                                   stride_cs_tok, col1_raw);
    store_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, 1, stride_cs_dim,
                                   stride_cs_tok, col2_raw);
  }

  auto u2_to_f4 = [](uint2 raw) -> float4 {
    const __maca_bfloat16* b = reinterpret_cast<const __maca_bfloat16*>(&raw);
    return make_float4(__bfloat162float(b[0]), __bfloat162float(b[1]),
                       __bfloat162float(b[2]), __bfloat162float(b[3]));
  };
  float4 c0v = u2_to_f4(col0_raw);
  float4 c1v = u2_to_f4(col1_raw);
  float4 c2v = u2_to_f4(col2_raw);

  float4 wr0 = load_bf16_as_f4(conv_w + (c0 + 0) * 4);
  float4 wr1 = load_bf16_as_f4(conv_w + (c0 + 1) * 4);
  float4 wr2 = load_bf16_as_f4(conv_w + (c0 + 2) * 4);
  float4 wr3 = load_bf16_as_f4(conv_w + (c0 + 3) * 4);
  float4 w0 = make_float4(wr0.x, wr1.x, wr2.x, wr3.x);
  float4 w1 = make_float4(wr0.y, wr1.y, wr2.y, wr3.y);
  float4 w2 = make_float4(wr0.z, wr1.z, wr2.z, wr3.z);
  float4 w3 = make_float4(wr0.w, wr1.w, wr2.w, wr3.w);

  for (int64_t t = 0; t < seq_len; ++t) {
    uint2 x_raw = *reinterpret_cast<const uint2*>(
        qkv_raw + (bos + t) * stride_qkv_t + c0);
    if constexpr (IS_SPEC) {
      store_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, 2 + t, stride_cs_dim,
                                     stride_cs_tok, x_raw);
    }
    float4 xv = u2_to_f4(x_raw);
    float4 ov;
    ov.x = silu_f(
        fmaf(xv.x, w3.x, fmaf(c2v.x, w2.x, fmaf(c1v.x, w1.x, c0v.x * w0.x))));
    ov.y = silu_f(
        fmaf(xv.y, w3.y, fmaf(c2v.y, w2.y, fmaf(c1v.y, w1.y, c0v.y * w0.y))));
    ov.z = silu_f(
        fmaf(xv.z, w3.z, fmaf(c2v.z, w2.z, fmaf(c1v.z, w1.z, c0v.z * w0.z))));
    ov.w = silu_f(
        fmaf(xv.w, w3.w, fmaf(c2v.w, w2.w, fmaf(c1v.w, w1.w, c0v.w * w0.w))));
    c0v = c1v;
    c1v = c2v;
    c2v = xv;
    if constexpr (!IS_SPEC) {
      col0_raw = col1_raw;
      col1_raw = col2_raw;
      col2_raw = x_raw;
    }
    if constexpr (APPLY_L2NORM) {
      float sq = ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w;
      float inv = rsqrtf(halfwave_sum(sq) + 1e-6f) * norm_scale;
      ov.x *= inv;
      ov.y *= inv;
      ov.z *= inv;
      ov.w *= inv;
    }
    *reinterpret_cast<float4*>(&s_dst[t][k_off]) = ov;
  }

  if constexpr (!IS_SPEC) {
    store_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, 0, stride_cs_dim,
                                   stride_cs_tok, col0_raw);
    store_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, 1, stride_cs_dim,
                                   stride_cs_tok, col1_raw);
    store_cs_4ch_raw<CS_SD_LAYOUT>(cs_seq_ptr, c0, 2, stride_cs_dim,
                                   stride_cs_tok, col2_raw);
  }
}

template <int HW_PER_CTA, bool IS_SPEC, bool NT_STORE, bool CS_SD_LAYOUT,
          bool BF16_STATE>
__global__ void fast_kda_megakernel_3in1_v2_kernel(
    const __maca_bfloat16* __restrict__ qkv_raw,
    __maca_bfloat16* __restrict__ conv_state,
    const __maca_bfloat16* __restrict__ conv_w,
    const __maca_bfloat16* __restrict__ g1_ptr,
    const __maca_bfloat16* __restrict__ g2_ptr,
    const __maca_bfloat16* __restrict__ beta_ptr,
    const __maca_bfloat16* __restrict__ o_norm_w,
    __maca_bfloat16* __restrict__ o_out, void* __restrict__ h_state,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ ssm_state_indices,
    const int32_t* __restrict__ conv_state_indices,
    const int32_t* __restrict__ num_accepted, const float* __restrict__ a_log,
    const __maca_bfloat16* __restrict__ g_bias_ptr, float scale,
    float lower_bound, float norm_eps, int N, int T_fixed, int H,
    int64_t stride_qkv_t, int64_t stride_beta_t, int64_t stride_cs_seq,
    int64_t stride_cs_dim, int64_t stride_cs_tok, int64_t stride_h_token,
    int64_t stride_idx_seq, int64_t stride_idx_tok, int64_t stride_conv_idx) {
  constexpr int R = 128 / HW_PER_CTA;
  const int i_nh = blockIdx.x;
  const int i_n = i_nh / H;
  const int i_h = i_nh - i_n * H;
  const int hw_id = threadIdx.x >> 5;
  const int lane32 = threadIdx.x & 31;
  const int v_base = hw_id * R;
  const int k_off = lane32 * 4;

  int64_t bos = 0;
  int64_t seq_len = T_fixed;
  if (cu_seqlens != nullptr) {
    bos = static_cast<int64_t>(cu_seqlens[i_n]);
    seq_len = static_cast<int64_t>(cu_seqlens[i_n + 1]) - bos;
  } else {
    bos = static_cast<int64_t>(i_n) * T_fixed;
  }
  if (seq_len <= 0 || seq_len > MAX_MK_T) return;

  int64_t conv_idx =
      (conv_state_indices != nullptr)
          ? static_cast<int64_t>(
                conv_state_indices[static_cast<int64_t>(i_n) * stride_conv_idx])
          : static_cast<int64_t>(i_n);
  if (conv_state_indices != nullptr && conv_idx <= 0) return;

  int64_t i_t0 = 0;
  if constexpr (IS_SPEC) {
    i_t0 = static_cast<int64_t>(num_accepted[i_n]) - 1;
  }
  int64_t init_state_idx = static_cast<int64_t>(
      ssm_state_indices[static_cast<int64_t>(i_n) * stride_idx_seq +
                        i_t0 * stride_idx_tok]);
  if (init_state_idx <= 0) return;

  __shared__ float s_q[MAX_MK_T][128];
  __shared__ float s_k[MAX_MK_T][128];
  __shared__ float s_v[MAX_MK_T][128];
  __shared__ float s_dg[MAX_MK_T][128];
  __shared__ float s_out[MAX_MK_T][128];
  __shared__ float s_beta[MAX_MK_T];

  const int64_t hv_k_base =
      (static_cast<int64_t>(i_h) * 128 + v_base) * 128 + k_off;
  const int64_t h0_off = init_state_idx * stride_h_token + hv_k_base;
  float4 h_reg[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    h_reg[r] = load_h_state_4<BF16_STATE>(h_state, h0_off + r * 128);
  }

  const int64_t proj_dim = static_cast<int64_t>(H) * 128;
  if (hw_id == 0) {
    run_conv1d_4ch_vec<IS_SPEC, CS_SD_LAYOUT, true>(
        qkv_raw, conv_state, conv_w, s_q, bos, seq_len, stride_qkv_t, conv_idx,
        i_t0, stride_cs_seq, stride_cs_dim, stride_cs_tok,
        static_cast<int64_t>(i_h) * 128 + k_off, k_off, scale);
  } else if (hw_id == 1) {
    run_conv1d_4ch_vec<IS_SPEC, CS_SD_LAYOUT, true>(
        qkv_raw, conv_state, conv_w, s_k, bos, seq_len, stride_qkv_t, conv_idx,
        i_t0, stride_cs_seq, stride_cs_dim, stride_cs_tok,
        proj_dim + static_cast<int64_t>(i_h) * 128 + k_off, k_off, 1.0f);
  } else if (hw_id == 2) {
    run_conv1d_4ch_vec<IS_SPEC, CS_SD_LAYOUT, false>(
        qkv_raw, conv_state, conv_w, s_v, bos, seq_len, stride_qkv_t, conv_idx,
        i_t0, stride_cs_seq, stride_cs_dim, stride_cs_tok,
        2 * proj_dim + static_cast<int64_t>(i_h) * 128 + k_off, k_off, 1.0f);
  } else if (hw_id >= 3 && hw_id < 3 + seq_len) {
    // Parallel dg + beta across seq_len halfwaves!
    const int64_t t = hw_id - 3;
    float b_a_log = __expf(a_log[i_h]);
    float4 g_bias_v = load_bf16_as_f4(g_bias_ptr + i_h * 128 + k_off);
    int64_t gk_pos = ((bos + t) * H + i_h) * 128 + k_off;
    float4 gkv = load_bf16_as_f4(g1_ptr + gk_pos);
    gkv.x = lower_bound / (1.0f + __expf(-(b_a_log * (gkv.x + g_bias_v.x))));
    gkv.y = lower_bound / (1.0f + __expf(-(b_a_log * (gkv.y + g_bias_v.y))));
    gkv.z = lower_bound / (1.0f + __expf(-(b_a_log * (gkv.z + g_bias_v.z))));
    gkv.w = lower_bound / (1.0f + __expf(-(b_a_log * (gkv.w + g_bias_v.w))));
    *reinterpret_cast<float4*>(&s_dg[t][k_off]) =
        make_float4(__expf(gkv.x), __expf(gkv.y), __expf(gkv.z), __expf(gkv.w));
    if (lane32 == 0) {
      s_beta[t] =
          1.0f / (1.0f + __expf(-__bfloat162float(
                             beta_ptr[(bos + t) * stride_beta_t + i_h])));
    }
  }

  __syncthreads();

  for (int64_t t = 0; t < seq_len; ++t) {
    float4 qv = *reinterpret_cast<const float4*>(&s_q[t][k_off]);
    float4 kv = *reinterpret_cast<const float4*>(&s_k[t][k_off]);
    float4 dg = *reinterpret_cast<const float4*>(&s_dg[t][k_off]);
    float beta_val = s_beta[t];

    int64_t final_idx = static_cast<int64_t>(
        ssm_state_indices[static_cast<int64_t>(i_n) * stride_idx_seq +
                          t * stride_idx_tok]);
    const int64_t ht_off = final_idx * stride_h_token + hv_k_base;

#pragma unroll
    for (int r = 0; r < R; ++r) {
      h_reg[r].x *= dg.x;
      h_reg[r].y *= dg.y;
      h_reg[r].z *= dg.z;
      h_reg[r].w *= dg.w;
      float hk = h_reg[r].x * kv.x + h_reg[r].y * kv.y + h_reg[r].z * kv.z +
                 h_reg[r].w * kv.w;
      float dv = (s_v[t][v_base + r] - halfwave_sum(hk)) * beta_val;
      h_reg[r].x = fmaf(dv, kv.x, h_reg[r].x);
      h_reg[r].y = fmaf(dv, kv.y, h_reg[r].y);
      h_reg[r].z = fmaf(dv, kv.z, h_reg[r].z);
      h_reg[r].w = fmaf(dv, kv.w, h_reg[r].w);
      float hq = h_reg[r].x * qv.x + h_reg[r].y * qv.y + h_reg[r].z * qv.z +
                 h_reg[r].w * qv.w;
      float out_val = halfwave_sum(hq);
      if (lane32 == 0) s_out[t][v_base + r] = out_val;
      if (final_idx > 0) {
        store_h_state_4<BF16_STATE, NT_STORE>(h_state, ht_off + r * 128,
                                              h_reg[r]);
      }
    }
  }

  __syncthreads();

  if (hw_id < seq_len) {
    const int64_t t = hw_id;
    float4 xv = *reinterpret_cast<const float4*>(&s_out[t][k_off]);
    const int64_t off = ((bos + t) * H + i_h) * 128 + k_off;
    float4 gv = load_bf16_as_f4(g2_ptr + off);
    float sq = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    float inv_rms = rsqrtf(halfwave_sum(sq) * (1.0f / 128.0f) + norm_eps);
    float4 wv = load_bf16_as_f4(o_norm_w + k_off);
    float4 ov;
    ov.x = (xv.x * inv_rms * wv.x) / (1.0f + __expf(-gv.x));
    ov.y = (xv.y * inv_rms * wv.y) / (1.0f + __expf(-gv.y));
    ov.z = (xv.z * inv_rms * wv.z) / (1.0f + __expf(-gv.z));
    ov.w = (xv.w * inv_rms * wv.w) / (1.0f + __expf(-gv.w));
    store_f4_as_bf16(o_out + off, ov);
  }
}

}  // namespace

extern "C" {

int launch_fast_conv_kda_splitv_v3(
    const void* qkv_raw, const void* conv_state, const void* conv_w,
    const void* g1_ptr, const void* beta_ptr, void* o_mid, void* h_state,
    const void* cu_seqlens, const void* ssm_state_indices,
    const void* conv_state_indices, const void* num_accepted, const void* a_log,
    const void* g_bias_ptr, float scale, float lower_bound, int N, int T_fixed,
    int H, int64_t stride_qkv_t, int64_t stride_beta_t, int64_t stride_cs_seq,
    int64_t stride_cs_dim, int64_t stride_cs_tok, int64_t stride_h_token,
    int64_t stride_idx_seq, int64_t stride_idx_tok, int64_t stride_conv_idx,
    int is_spec,
    int cfg_id,  // 0: HW4xR1(32blk), 1: HW2xR2(32blk), 2: HW4xR2(16blk), 3:
                 // HW2xR4(16blk), 4: HW4xR4(8blk), 5: HW8xR4(4blk)
    int nt_store, int state_is_bf16, mcStream_t stream) {
  if (N <= 0 || H <= 0) return -1;
  if (const int err = kernvane_kernels::check_maca_prelaunch(stream))
    return err;
  const bool sd = (stride_cs_dim == 1);

#define LAUNCH_SV(HW, RVAL, SPEC, NT, SD, BF16)                          \
  do {                                                                   \
    dim3 grid(N * H, (128 + (HW) * (RVAL) - 1) / ((HW) * (RVAL)));       \
    fast_conv_kda_splitv_v2_kernel<HW, RVAL, SPEC, NT, SD, BF16>         \
        <<<grid, (HW) * 32, 0, stream>>>(                                \
            reinterpret_cast<const __maca_bfloat16*>(qkv_raw),           \
            reinterpret_cast<const __maca_bfloat16*>(conv_state),        \
            reinterpret_cast<const __maca_bfloat16*>(conv_w),            \
            reinterpret_cast<const __maca_bfloat16*>(g1_ptr),            \
            reinterpret_cast<const __maca_bfloat16*>(beta_ptr),          \
            reinterpret_cast<__maca_bfloat16*>(o_mid), h_state,          \
            reinterpret_cast<const int32_t*>(cu_seqlens),                \
            reinterpret_cast<const int32_t*>(ssm_state_indices),         \
            reinterpret_cast<const int32_t*>(conv_state_indices),        \
            reinterpret_cast<const int32_t*>(num_accepted),              \
            reinterpret_cast<const float*>(a_log),                       \
            reinterpret_cast<const __maca_bfloat16*>(g_bias_ptr), scale, \
            lower_bound, N, T_fixed, H, stride_qkv_t, stride_beta_t,     \
            stride_cs_seq, stride_cs_dim, stride_cs_tok, stride_h_token, \
            stride_idx_seq, stride_idx_tok, stride_conv_idx);            \
  } while (0)

#define DISPATCH_SV_NT_SD(HW, RVAL, SPEC, BF16)        \
  do {                                                 \
    if (nt_store) {                                    \
      if (sd)                                          \
        LAUNCH_SV(HW, RVAL, SPEC, true, true, BF16);   \
      else                                             \
        LAUNCH_SV(HW, RVAL, SPEC, true, false, BF16);  \
    } else {                                           \
      if (sd)                                          \
        LAUNCH_SV(HW, RVAL, SPEC, false, true, BF16);  \
      else                                             \
        LAUNCH_SV(HW, RVAL, SPEC, false, false, BF16); \
    }                                                  \
  } while (0)

#define DISPATCH_SV_CFG(SPEC, BF16)        \
  do {                                     \
    if (cfg_id == 0)                       \
      DISPATCH_SV_NT_SD(4, 1, SPEC, BF16); \
    else if (cfg_id == 1)                  \
      DISPATCH_SV_NT_SD(2, 2, SPEC, BF16); \
    else if (cfg_id == 2)                  \
      DISPATCH_SV_NT_SD(4, 2, SPEC, BF16); \
    else if (cfg_id == 3)                  \
      DISPATCH_SV_NT_SD(2, 4, SPEC, BF16); \
    else if (cfg_id == 4)                  \
      DISPATCH_SV_NT_SD(4, 4, SPEC, BF16); \
    else                                   \
      DISPATCH_SV_NT_SD(8, 4, SPEC, BF16); \
  } while (0)

  if (state_is_bf16) {
    if (is_spec)
      DISPATCH_SV_CFG(true, true);
    else
      DISPATCH_SV_CFG(false, true);
  } else {
    if (is_spec)
      DISPATCH_SV_CFG(true, false);
    else
      DISPATCH_SV_CFG(false, false);
  }

#undef DISPATCH_SV_CFG
#undef DISPATCH_SV_NT_SD
#undef LAUNCH_SV
  return static_cast<int>(mcGetLastError());
}

int launch_fast_onorm_and_cs_update_v2(
    const void* x_mid, const void* g2, const void* w_norm, void* o_out,
    int64_t num_rows, float eps, const void* qkv_raw, void* conv_state,
    const void* cu_seqlens, const void* conv_state_indices,
    const void* num_accepted, int N, int T_fixed, int dim, int64_t stride_qkv_t,
    int64_t stride_cs_seq, int64_t stride_cs_dim, int64_t stride_cs_tok,
    int64_t stride_conv_idx, int is_spec, mcStream_t stream) {
  if (N <= 0 || dim <= 0 || (dim & 3) != 0) return -1;
  if (const int err = kernvane_kernels::check_maca_prelaunch(stream))
    return err;
  const int dim4 = dim >> 2;
  const int onorm_blocks = static_cast<int>((num_rows + 7) >> 3);
  const int cs_blocks = N * ((dim4 + 255) >> 8);
  const int total_blocks = onorm_blocks + cs_blocks;
  const bool sd = (stride_cs_dim == 1);

#define LAUNCH_OCS(SPEC, SD)                                                \
  fast_onorm_and_cs_update_v2_kernel<SPEC, SD>                              \
      <<<total_blocks, 256, 0, stream>>>(                                   \
          reinterpret_cast<const __maca_bfloat16*>(x_mid),                  \
          reinterpret_cast<const __maca_bfloat16*>(g2),                     \
          reinterpret_cast<const __maca_bfloat16*>(w_norm),                 \
          reinterpret_cast<__maca_bfloat16*>(o_out), num_rows, eps,         \
          reinterpret_cast<const __maca_bfloat16*>(qkv_raw),                \
          reinterpret_cast<__maca_bfloat16*>(conv_state),                   \
          reinterpret_cast<const int32_t*>(cu_seqlens),                     \
          reinterpret_cast<const int32_t*>(conv_state_indices),             \
          reinterpret_cast<const int32_t*>(num_accepted), N, T_fixed, dim4, \
          stride_qkv_t, stride_cs_seq, stride_cs_dim, stride_cs_tok,        \
          stride_conv_idx, onorm_blocks)

  if (is_spec) {
    if (sd)
      LAUNCH_OCS(true, true);
    else
      LAUNCH_OCS(true, false);
  } else {
    if (sd)
      LAUNCH_OCS(false, true);
    else
      LAUNCH_OCS(false, false);
  }
#undef LAUNCH_OCS
  return static_cast<int>(mcGetLastError());
}

int launch_fast_kda_megakernel_3in1_v3(
    const void* qkv_raw, void* conv_state, const void* conv_w,
    const void* g1_ptr, const void* g2_ptr, const void* beta_ptr,
    const void* o_norm_w, void* o_out, void* h_state, const void* cu_seqlens,
    const void* ssm_state_indices, const void* conv_state_indices,
    const void* num_accepted, const void* a_log, const void* g_bias_ptr,
    float scale, float lower_bound, float norm_eps, int N, int T_fixed, int H,
    int64_t stride_qkv_t, int64_t stride_beta_t, int64_t stride_cs_seq,
    int64_t stride_cs_dim, int64_t stride_cs_tok, int64_t stride_h_token,
    int64_t stride_idx_seq, int64_t stride_idx_tok, int64_t stride_conv_idx,
    int is_spec,
    int cfg_id,  // 0: HW16xR8(512t), 1: HW32xR4(1024t)
    int nt_store, int state_is_bf16, mcStream_t stream) {
  if (N <= 0 || H <= 0) return -1;
  if (const int err = kernvane_kernels::check_maca_prelaunch(stream))
    return err;
  const int grid = N * H;
  const bool sd = (stride_cs_dim == 1);

#define LAUNCH_MK2(HW, SPEC, NT, SD, BF16)                                   \
  fast_kda_megakernel_3in1_v2_kernel<HW, SPEC, NT, SD, BF16>                 \
      <<<grid, (HW) * 32, 0, stream>>>(                                      \
          reinterpret_cast<const __maca_bfloat16*>(qkv_raw),                 \
          reinterpret_cast<__maca_bfloat16*>(conv_state),                    \
          reinterpret_cast<const __maca_bfloat16*>(conv_w),                  \
          reinterpret_cast<const __maca_bfloat16*>(g1_ptr),                  \
          reinterpret_cast<const __maca_bfloat16*>(g2_ptr),                  \
          reinterpret_cast<const __maca_bfloat16*>(beta_ptr),                \
          reinterpret_cast<const __maca_bfloat16*>(o_norm_w),                \
          reinterpret_cast<__maca_bfloat16*>(o_out), h_state,                \
          reinterpret_cast<const int32_t*>(cu_seqlens),                      \
          reinterpret_cast<const int32_t*>(ssm_state_indices),               \
          reinterpret_cast<const int32_t*>(conv_state_indices),              \
          reinterpret_cast<const int32_t*>(num_accepted),                    \
          reinterpret_cast<const float*>(a_log),                             \
          reinterpret_cast<const __maca_bfloat16*>(g_bias_ptr), scale,       \
          lower_bound, norm_eps, N, T_fixed, H, stride_qkv_t, stride_beta_t, \
          stride_cs_seq, stride_cs_dim, stride_cs_tok, stride_h_token,       \
          stride_idx_seq, stride_idx_tok, stride_conv_idx)

#define DISPATCH_MK2(HW, SPEC, BF16)              \
  do {                                            \
    if (nt_store) {                               \
      if (sd)                                     \
        LAUNCH_MK2(HW, SPEC, true, true, BF16);   \
      else                                        \
        LAUNCH_MK2(HW, SPEC, true, false, BF16);  \
    } else {                                      \
      if (sd)                                     \
        LAUNCH_MK2(HW, SPEC, false, true, BF16);  \
      else                                        \
        LAUNCH_MK2(HW, SPEC, false, false, BF16); \
    }                                             \
  } while (0)

#define DISPATCH_MK2_ALL(BF16)         \
  do {                                 \
    if (is_spec) {                     \
      if (cfg_id == 0)                 \
        DISPATCH_MK2(16, true, BF16);  \
      else                             \
        DISPATCH_MK2(32, true, BF16);  \
    } else {                           \
      if (cfg_id == 0)                 \
        DISPATCH_MK2(16, false, BF16); \
      else                             \
        DISPATCH_MK2(32, false, BF16); \
    }                                  \
  } while (0)

  if (state_is_bf16)
    DISPATCH_MK2_ALL(true);
  else
    DISPATCH_MK2_ALL(false);

#undef DISPATCH_MK2_ALL
#undef DISPATCH_MK2
#undef LAUNCH_MK2
  return static_cast<int>(mcGetLastError());
}

}  // extern "C"
