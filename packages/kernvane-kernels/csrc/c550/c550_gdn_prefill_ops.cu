// SPDX-License-Identifier: Apache-2.0
// Dedicated strictly 0-bit-diff C550 Wave64 GDN prefill & mixed-batch kernels:
//   1. gdn_single_chunk_16_c550: 1-launch single-chunk (L<=16) GDN prefill
//   collapsing
//      all 6 FLA Triton kernels (cumsum + kkt + solve_tril + recompute_w_u +
//      chunk_delta_h + chunk_fwd_o)
//   2. rms_norm_gated_strided_c550: zero-copy strided RMSNormGated (bf16/fp32
//   shared weight, silu(z))
//   3. merge_16x16_to_64x64_c550: 3-barrier, 0-reload chained-MMA solve_tril
//   (BT=64, fp32 -> bf16)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <maca_bfloat16.h>
#include <cstdint>
#include <cmath>

typedef float v4f __attribute__((ext_vector_type(4)));

// Zero-setcsr exact IEEE-754 RN helpers (prevents mxcc getcsr+setcsr+snop
// flushes while blocking FMA contraction via asm("+r") for strict 0-bit-diff
// parity!)
__device__ __forceinline__ float gdn_fmul_nf(float a, float b) {
  float r = a * b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ float gdn_fadd_nf(float a, float b) {
  float r = a + b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ float gdn_fsub_nf(float a, float b) {
  float r = a - b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ float gdn_fdiv_nf(float a, float b) {
  float r = a / b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ float gdn_fneg_sub0(float x) {
  float z = 0.0f;
  asm("" : "+r"(z));
  float r = z - x;
  asm("" : "+r"(r));
  return r;
}

typedef float v2f __attribute__((ext_vector_type(2)));
typedef int32_t v2i __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint32_t gdn_pack_bf16x2(uint16_t a, uint16_t b) {
  return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t gdn_f32_to_bf16_u16(float x) {
  __maca_bfloat16 b = __float2bfloat16(x);
  return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ uint32_t gdn_sr_mix_seed(uint32_t token_pos,
                                                    uint32_t layer_id) {
  uint32_t s = (token_pos * 0x9E3779B9u) ^ (layer_id * 0x85EBCA6Bu);
  s = (s ^ (s >> 16)) * 0x45D9F3Bu;
  return s ^ (s >> 16);
}

__device__ __forceinline__ __half gdn_sr_f32_to_f16(float x_f32,
                                                    uint32_t seed_u32,
                                                    uint32_t elem_idx_u32) {
  uint32_t h = seed_u32 ^ elem_idx_u32;
  h = (h ^ (h >> 16)) * 0x45D9F3Bu;
  h = (h ^ (h >> 16)) * 0x45D9F3Bu;
  uint32_t r13 = (h ^ (h >> 16)) & 0x1FFFu;
  float xc = fminf(fmaxf(x_f32, -65504.0f), 65504.0f);
  uint32_t u_sr = (__float_as_uint(xc) + r13) & 0xFFFFE000u;
  return __float2half(__uint_as_float(u_sr));
}

__device__ __forceinline__ v2i
gdn_load_bf16_row4_v2i(const __maca_bfloat16* p) {
  const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
  v2i out;
  out[0] = static_cast<int32_t>(p32[0]);
  out[1] = static_cast<int32_t>(p32[1]);
  return out;
}

__device__ __forceinline__ v2i gdn_load_bf16_col4_v2i(
    const __maca_bfloat16* base, int row_stride, int r0, int col) {
  uint16_t b0 =
      *reinterpret_cast<const uint16_t*>(base + (r0 + 0) * row_stride + col);
  uint16_t b1 =
      *reinterpret_cast<const uint16_t*>(base + (r0 + 1) * row_stride + col);
  uint16_t b2 =
      *reinterpret_cast<const uint16_t*>(base + (r0 + 2) * row_stride + col);
  uint16_t b3 =
      *reinterpret_cast<const uint16_t*>(base + (r0 + 3) * row_stride + col);
  v2i out;
  out[0] = static_cast<int32_t>(gdn_pack_bf16x2(b0, b1));
  out[1] = static_cast<int32_t>(gdn_pack_bf16x2(b2, b3));
  return out;
}

// =============================================================================
// 1. 1-Launch Native C550 Single-Chunk GDN Prefill (L <= 16, H=32, Hg=16,
// K=V=128) Matches Triton FLA: __expf (@llvm.exp.f32), chained wh across
// K=0..127, exact Hillis-Steele cumsum, 16x16x8tf32 KKT, exact 14-step
// solve_tril, exact SR.
// =============================================================================
__global__ void __launch_bounds__(128) gdn_single_chunk_16_c550_kernel(
    const __maca_bfloat16* __restrict__ q_ptr,   // [1, T, 16, 128]
    const __maca_bfloat16* __restrict__ k_ptr,   // [1, T, 16, 128]
    const __maca_bfloat16* __restrict__ v_ptr,   // [1, T, 32, 128]
    const float* __restrict__ g_ptr,             // [1, T, 32]
    const float* __restrict__ beta_ptr,          // [1, T, 32]
    __half* __restrict__ ssm_state_ptr,          // [slots, 32, 128, 128]
    const int32_t* __restrict__ state_indices,   // [N]
    const bool* __restrict__ has_initial_state,  // [N]
    const int32_t* __restrict__ cu_seqlens,      // [N+1]
    const int32_t* __restrict__ seq_lens,        // [N] (nullable)
    __maca_bfloat16* __restrict__ out_ptr,       // [1, T, 32, 128]
    int64_t stride_state_slot, int64_t stride_state_idx,
    int64_t stride_has_init, int64_t stride_seq_lens, float scale, int layer_id,
    int use_sr, int has_seq_lens) {
  const int i_v = blockIdx.x;
  const int i_nh = blockIdx.y;
  const int i_n = i_nh >> 5;
  const int i_h = i_nh & 31;
  const int i_hg = i_h >> 1;
  const int v_base = i_v * 16;

  const int bos = cu_seqlens[i_n];
  const int eos = cu_seqlens[i_n + 1];
  const int L = eos - bos;
  if (L <= 0) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;
  const int m = lid & 15;
  const int g = lid >> 4;
  const int r0 = g * 4;

  // 16-byte aligned padded SMEM stride 136 (272B = 16*17 -> 16B aligned + 0
  // bank conflicts)
  __shared__ __maca_bfloat16 s_q[16][136];
  __shared__ __maca_bfloat16 s_k[16][136];
  __shared__ __maca_bfloat16 s_w[16][136];
  __shared__ __maca_bfloat16 s_h0[16][136];
  __shared__ __maca_bfloat16 s_Ainv[16][20];
  __shared__ __maca_bfloat16 s_Aqk[16][20];
  __shared__ __maca_bfloat16 s_vb[16][20];
  __shared__ __maca_bfloat16 s_vs[16][20];
  __shared__ float s_g[16];
  __shared__ float s_beta[16];

  // Phase 0: Cooperative load Q, K, g, beta, h0 + exact Hillis-Steele cumsum
  {
    const int row = tid >> 3;
    const int col8 = (tid & 7) * 8;
    const uint4 z4 = make_uint4(0, 0, 0, 0);
    if (row < L) {
      const int64_t qk_off = ((int64_t)(bos + row) * 16 + i_hg) * 128;
      *reinterpret_cast<uint4*>(&s_q[row][col8]) =
          *reinterpret_cast<const uint4*>(q_ptr + qk_off + col8);
      *reinterpret_cast<uint4*>(&s_q[row][col8 + 64]) =
          *reinterpret_cast<const uint4*>(q_ptr + qk_off + col8 + 64);
      *reinterpret_cast<uint4*>(&s_k[row][col8]) =
          *reinterpret_cast<const uint4*>(k_ptr + qk_off + col8);
      *reinterpret_cast<uint4*>(&s_k[row][col8 + 64]) =
          *reinterpret_cast<const uint4*>(k_ptr + qk_off + col8 + 64);
    } else {
      *reinterpret_cast<uint4*>(&s_q[row][col8]) = z4;
      *reinterpret_cast<uint4*>(&s_q[row][col8 + 64]) = z4;
      *reinterpret_cast<uint4*>(&s_k[row][col8]) = z4;
      *reinterpret_cast<uint4*>(&s_k[row][col8 + 64]) = z4;
    }
  }

  if (wid == 0) {
    float gv = (lid < L) ? g_ptr[(int64_t)(bos + lid) * 32 + i_h] : 0.0f;
    float bv = (lid < L) ? beta_ptr[(int64_t)(bos + lid) * 32 + i_h] : 0.0f;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      float up = __shfl_up_sync(~0ULL, gv, d);
      if (lid >= d && lid < 16) {
        gv = gdn_fadd_nf(up, gv);
      }
    }
    if (lid < 16) {
      s_g[lid] = (lid < L) ? gv : 0.0f;
      s_beta[lid] = bv;
    }
  }

  const int slot = state_indices[(int64_t)i_n * stride_state_idx];
  const bool do_init =
      (slot > 0) && has_initial_state[(int64_t)i_n * stride_has_init];
  const int k_half_off = wid * 64;
  v4f h_reg[4];
  if (do_init) {
    const __half* h0_row = ssm_state_ptr + (int64_t)slot * stride_state_slot +
                           ((int64_t)i_h * 128 + (v_base + m)) * 128 +
                           k_half_off;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint2 raw = *reinterpret_cast<const uint2*>(h0_row + kb * 16 + r0);
      const __half* hh = reinterpret_cast<const __half*>(&raw);
      h_reg[kb][0] = __half2float(hh[0]);
      h_reg[kb][1] = __half2float(hh[1]);
      h_reg[kb][2] = __half2float(hh[2]);
      h_reg[kb][3] = __half2float(hh[3]);
      uint32_t p0 = gdn_pack_bf16x2(gdn_f32_to_bf16_u16(h_reg[kb][0]),
                                    gdn_f32_to_bf16_u16(h_reg[kb][1]));
      uint32_t p1 = gdn_pack_bf16x2(gdn_f32_to_bf16_u16(h_reg[kb][2]),
                                    gdn_f32_to_bf16_u16(h_reg[kb][3]));
      *reinterpret_cast<uint2*>(&s_h0[m][k_half_off + kb * 16 + r0]) =
          make_uint2(p0, p1);
    }
  } else {
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      h_reg[kb] = {0.f, 0.f, 0.f, 0.f};
      *reinterpret_cast<uint2*>(&s_h0[m][k_half_off + kb * 16 + r0]) =
          make_uint2(0, 0);
    }
  }
  __syncthreads();

  // Phase 1: Warp 0 -> KKT (tf32 MMA) + 14-step solve_tril; Warp 1 -> A_qk +
  // v*beta
  if (wid == 0) {
    v4f a_kkt = {0.f, 0.f, 0.f, 0.f};
    const float beta_m = s_beta[m];
#pragma unroll
    for (int k8 = 0; k8 < 16; ++k8) {
      const int k_idx = k8 * 8 + g * 2;
      float k0 = __bfloat162float(s_k[m][k_idx + 0]);
      float k1 = __bfloat162float(s_k[m][k_idx + 1]);
      v2f a_kb = {gdn_fmul_nf(k0, beta_m), gdn_fmul_nf(k1, beta_m)};
      v2f b_kt = {k0, k1};
      a_kkt = __builtin_mxc_mma_16x16x8tf32(a_kb, b_kt, a_kkt);
    }
    const float gm = s_g[m];
    float orig[4];
    float ai[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = r0 + r;
      float val = 0.0f;
      if (row > m && row < L && m < L) {
        val = gdn_fmul_nf(a_kkt[r], __expf(gdn_fsub_nf(s_g[row], gm)));
      }
      orig[r] = gdn_fneg_sub0(val);
      ai[r] = (row > m) ? orig[r] : gdn_fneg_sub0(0.0f);
    }

    for (int i = 2; i < L; ++i) {
      const int src_g = i >> 2;
      const int src_s = i & 3;
      float my_orig_i =
          (src_s == 0)
              ? orig[0]
              : (src_s == 1 ? orig[1] : (src_s == 2 ? orig[2] : orig[3]));
      float ba0 = __shfl_sync(~0ULL, my_orig_i, src_g * 16 + r0 + 0);
      float ba1 = __shfl_sync(~0ULL, my_orig_i, src_g * 16 + r0 + 1);
      float ba2 = __shfl_sync(~0ULL, my_orig_i, src_g * 16 + r0 + 2);
      float ba3 = __shfl_sync(~0ULL, my_orig_i, src_g * 16 + r0 + 3);
      float p0 = gdn_fmul_nf(ba0, ai[0]);
      float p1 = gdn_fmul_nf(ba1, ai[1]);
      float p2 = gdn_fmul_nf(ba2, ai[2]);
      float p3 = gdn_fmul_nf(ba3, ai[3]);
      float wg = gdn_fadd_nf(gdn_fadd_nf(p0, p2), gdn_fadd_nf(p1, p3));
      wg = gdn_fadd_nf(wg, __shfl_xor_sync(~0ULL, wg, 32));
      float s = gdn_fadd_nf(wg, __shfl_xor_sync(~0ULL, wg, 16));
      if (g == src_g) {
        if (src_s == 0)
          ai[0] = gdn_fadd_nf(orig[0], s);
        else if (src_s == 1)
          ai[1] = gdn_fadd_nf(orig[1], s);
        else if (src_s == 2)
          ai[2] = gdn_fadd_nf(orig[2], s);
        else
          ai[3] = gdn_fadd_nf(orig[3], s);
      }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = r0 + r;
      float out_v = gdn_fadd_nf(ai[r], (row == m) ? 1.0f : 0.0f);
      s_Ainv[row][m] =
          (row < L) ? __float2bfloat16(out_v) : __float2bfloat16(0.0f);
    }
  } else {
    v4f a_qk = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      v2i qa = gdn_load_bf16_row4_v2i(&s_q[m][kb * 16 + r0]);
      v2i kb_t = gdn_load_bf16_row4_v2i(&s_k[m][kb * 16 + r0]);
      a_qk = __builtin_mxc_mma_16x16x16bf16(qa, kb_t, a_qk);
    }
    const float gm = s_g[m];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = r0 + r;
      float val = 0.0f;
      if (row >= m && row < L && m < L) {
        val = gdn_fmul_nf(a_qk[r], __expf(gdn_fsub_nf(s_g[row], gm)));
      }
      s_Aqk[row][m] = __float2bfloat16(val);
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = r0 + r;
      if (row < L) {
        float vv = __bfloat162float(
            v_ptr[((int64_t)(bos + row) * 32 + i_h) * 128 + v_base + m]);
        s_vb[row][m] = __float2bfloat16(gdn_fmul_nf(vv, s_beta[row]));
      } else {
        s_vb[row][m] = __float2bfloat16(0.0f);
      }
    }
  }
  __syncthreads();

  // Phase 2: Both warps -> w[16, 64]; Warp 0 -> u; Warp 1 -> qh = Q @ h0^T
  v4f qh_reg = {0.f, 0.f, 0.f, 0.f};
  {
    v2i ainv_row = gdn_load_bf16_row4_v2i(&s_Ainv[m][r0]);
    const float bt0 = s_beta[r0 + 0], bt1 = s_beta[r0 + 1],
                bt2 = s_beta[r0 + 2], bt3 = s_beta[r0 + 3];
    const float eg0 = __expf(s_g[r0 + 0]), eg1 = __expf(s_g[r0 + 1]),
                eg2 = __expf(s_g[r0 + 2]), eg3 = __expf(s_g[r0 + 3]);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int col = k_half_off + kb * 16 + m;
      uint16_t k0 = gdn_f32_to_bf16_u16(gdn_fmul_nf(
          gdn_fmul_nf(__bfloat162float(s_k[r0 + 0][col]), bt0), eg0));
      uint16_t k1 = gdn_f32_to_bf16_u16(gdn_fmul_nf(
          gdn_fmul_nf(__bfloat162float(s_k[r0 + 1][col]), bt1), eg1));
      uint16_t k2 = gdn_f32_to_bf16_u16(gdn_fmul_nf(
          gdn_fmul_nf(__bfloat162float(s_k[r0 + 2][col]), bt2), eg2));
      uint16_t k3 = gdn_f32_to_bf16_u16(gdn_fmul_nf(
          gdn_fmul_nf(__bfloat162float(s_k[r0 + 3][col]), bt3), eg3));
      v2i kb_col;
      kb_col[0] = static_cast<int32_t>(gdn_pack_bf16x2(k0, k1));
      kb_col[1] = static_cast<int32_t>(gdn_pack_bf16x2(k2, k3));
      v4f w_out = __builtin_mxc_mma_16x16x16bf16(ainv_row, kb_col,
                                                 v4f{0.f, 0.f, 0.f, 0.f});
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        s_w[r0 + r][col] =
            (r0 + r < L) ? __float2bfloat16(w_out[r]) : __float2bfloat16(0.0f);
      }
    }

    if (wid == 0) {
      v2i vb_col = gdn_load_bf16_col4_v2i(&s_vb[0][0], 20, r0, m);
      v4f u_out = __builtin_mxc_mma_16x16x16bf16(ainv_row, vb_col,
                                                 v4f{0.f, 0.f, 0.f, 0.f});
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        s_vs[r0 + r][m] =
            (r0 + r < L) ? __float2bfloat16(u_out[r]) : __float2bfloat16(0.0f);
      }
    } else {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        v2i qa = gdn_load_bf16_row4_v2i(&s_q[m][kb * 16 + r0]);
        v2i hb = gdn_load_bf16_row4_v2i(&s_h0[m][kb * 16 + r0]);
        qh_reg = __builtin_mxc_mma_16x16x16bf16(qa, hb, qh_reg);
      }
    }
  }
  __syncthreads();

  // Phase 3: Warp 0 -> chained wh across K=0..127 (matching
  // chunk_delta_h.llir:1332!) -> v_new & v_scaled
  const float g_last = s_g[L - 1];
  const float exp_g_last = __expf(g_last);
  if (wid == 0) {
    v4f wh = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      v2i wa = gdn_load_bf16_row4_v2i(&s_w[m][kb * 16 + r0]);
      v2i hb = gdn_load_bf16_row4_v2i(&s_h0[m][kb * 16 + r0]);
      wh = __builtin_mxc_mma_16x16x16bf16(wa, hb, wh);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = r0 + r;
      float u_val = __bfloat162float(s_vs[row][m]);
      float vf = gdn_fsub_nf(u_val, wh[r]);
      s_vb[row][m] = (row < L) ? __float2bfloat16(vf) : __float2bfloat16(0.0f);
      float v_sc = (row < L)
                       ? gdn_fmul_nf(vf, __expf(gdn_fsub_nf(g_last, s_g[row])))
                       : 0.0f;
      s_vs[row][m] = __float2bfloat16(v_sc);
    }
  }
  __syncthreads();

  // Phase 4: Both warps -> ht update + exact SR store; Warp 1 -> o store
  if (slot > 0) {
    v2i vs_col = gdn_load_bf16_col4_v2i(&s_vs[0][0], 20, r0, m);
    uint32_t seed_u32 = 0u;
    uint32_t head_elem_base = 0u;
    if (use_sr) {
      uint32_t tok_pos =
          has_seq_lens
              ? static_cast<uint32_t>(seq_lens[(int64_t)i_n * stride_seq_lens])
              : static_cast<uint32_t>(L);
      seed_u32 = gdn_sr_mix_seed(tok_pos, static_cast<uint32_t>(layer_id));
      head_elem_base = static_cast<uint32_t>(i_h * 128 * 128);
    }
    __half* ht_row = ssm_state_ptr + (int64_t)slot * stride_state_slot +
                     ((int64_t)i_h * 128 + (v_base + m)) * 128 + k_half_off;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int k_col = k_half_off + kb * 16 + m;
      v2i kt_row = gdn_load_bf16_col4_v2i(&s_k[0][0], 136, r0, k_col);
      v4f dh = __builtin_mxc_mma_16x16x16bf16(kt_row, vs_col,
                                              v4f{0.f, 0.f, 0.f, 0.f});
      __half out_h[4];
      const uint32_t base_e =
          head_elem_base +
          static_cast<uint32_t>((v_base + m) * 128 + k_half_off + kb * 16 + r0);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        float hv = gdn_fadd_nf(gdn_fmul_nf(h_reg[kb][r], exp_g_last), dh[r]);
        out_h[r] = use_sr ? gdn_sr_f32_to_f16(hv, seed_u32,
                                              base_e + static_cast<uint32_t>(r))
                          : __float2half(hv);
      }
      *reinterpret_cast<uint2*>(ht_row + kb * 16 + r0) =
          *reinterpret_cast<const uint2*>(out_h);
    }
  }

  if (wid == 1) {
    v2i aqk_row = gdn_load_bf16_row4_v2i(&s_Aqk[m][r0]);
    v2i vnew_col = gdn_load_bf16_col4_v2i(&s_vb[0][0], 20, r0, m);
    v4f av = __builtin_mxc_mma_16x16x16bf16(aqk_row, vnew_col,
                                            v4f{0.f, 0.f, 0.f, 0.f});
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = r0 + r;
      if (row < L) {
        float o_val = gdn_fadd_nf(
            gdn_fmul_nf(gdn_fmul_nf(qh_reg[r], __expf(s_g[row])), scale),
            gdn_fmul_nf(av[r], scale));
        out_ptr[((int64_t)(bos + row) * 32 + i_h) * 128 + v_base + m] =
            __float2bfloat16(o_val);
      }
    }
  }
}

void gdn_single_chunk_16_c550(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
    torch::Tensor beta, torch::Tensor ssm_state, torch::Tensor state_indices,
    torch::Tensor has_initial_state, torch::Tensor cu_seqlens,
    c10::optional<torch::Tensor> seq_lens, torch::Tensor out, double scale,
    int64_t layer_id, bool use_sr) {
  const int N = static_cast<int>(cu_seqlens.size(0)) - 1;
  if (N <= 0) return;
  const int32_t* sl_ptr =
      seq_lens.has_value() ? seq_lens->data_ptr<int32_t>() : nullptr;
  const int has_sl = seq_lens.has_value() ? 1 : 0;
  dim3 grid(8, N * 32);
  dim3 block(128);
  gdn_single_chunk_16_c550_kernel<<<grid, block, 0,
                                    at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __maca_bfloat16*>(q.data_ptr()),
      reinterpret_cast<const __maca_bfloat16*>(k.data_ptr()),
      reinterpret_cast<const __maca_bfloat16*>(v.data_ptr()),
      g.data_ptr<float>(), beta.data_ptr<float>(),
      reinterpret_cast<__half*>(ssm_state.data_ptr()),
      state_indices.data_ptr<int32_t>(), has_initial_state.data_ptr<bool>(),
      cu_seqlens.data_ptr<int32_t>(), sl_ptr,
      reinterpret_cast<__maca_bfloat16*>(out.data_ptr()), ssm_state.stride(0),
      state_indices.stride(0), has_initial_state.stride(0),
      has_sl ? seq_lens->stride(0) : 1, static_cast<float>(scale),
      static_cast<int>(layer_id), use_sr ? 1 : 0, has_sl);
}

// =============================================================================
// 2. Zero-Copy Strided RMSNormGated (H=32, D=128, shared w[128] bf16/fp32,
// silu(z)) Matches Triton layer_norm_fwd_kernel bit-for-bit (__expf ->
// @llvm.exp.f32)!
// =============================================================================
__device__ __forceinline__ __maca_bfloat16 gdn_rms_fast_bf16(float x) {
  uint32_t u = __float_as_uint(x);
  u = u + 0x7FFFu + ((u >> 16) & 1u);
  uint16_t b = static_cast<uint16_t>(u >> 16);
  return *reinterpret_cast<const __maca_bfloat16*>(&b);
}

// Wave 25: 1-NR fast_rcp + finite-RN BF16 (0 cmp_u_f32, 8/8 STRICT bd=0 across
// SiLU & Sigmoid!) NTHREADS=64 (4 heads/CTA, M<32) and NTHREADS=256 (16
// heads/CTA, M>=32, 1.07-1.13x!).
template <int NTHREADS, bool W_FP32, bool IS_SIGMOID>
__global__ void __launch_bounds__(NTHREADS) rms_norm_gated_strided_c550_kernel(
    const __maca_bfloat16* __restrict__ x_ptr,
    const __maca_bfloat16* __restrict__ z_ptr, const void* __restrict__ w_ptr,
    __maca_bfloat16* __restrict__ out_ptr, int64_t stride_x_tok,
    int64_t stride_z_tok, int64_t stride_out_tok, int M, float eps) {
  constexpr int HPC = NTHREADS / 16;
  constexpr int NY = 32 / HPC;
  const int tok = blockIdx.x;
  const int h_grp = blockIdx.y;
  if (tok >= M || h_grp >= NY) return;
  const int tid = threadIdx.x;
  const int head = h_grp * HPC + (tid >> 4);
  const int d0 = (tid & 15) * 8;

  const uint4 x_u4 = *reinterpret_cast<const uint4*>(
      x_ptr + (int64_t)tok * stride_x_tok + head * 128 + d0);
  const uint4 z_u4 = *reinterpret_cast<const uint4*>(
      z_ptr + (int64_t)tok * stride_z_tok + head * 128 + d0);
  const __maca_bfloat16* xb = reinterpret_cast<const __maca_bfloat16*>(&x_u4);
  const __maca_bfloat16* zb = reinterpret_cast<const __maca_bfloat16*>(&z_u4);

  float wf[8];
  if constexpr (W_FP32) {
    const float4 w0 = *reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(w_ptr) + d0);
    const float4 w1 = *reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(w_ptr) + d0 + 4);
    wf[0] = w0.x;
    wf[1] = w0.y;
    wf[2] = w0.z;
    wf[3] = w0.w;
    wf[4] = w1.x;
    wf[5] = w1.y;
    wf[6] = w1.z;
    wf[7] = w1.w;
  } else {
    const uint4 w_u4 = *reinterpret_cast<const uint4*>(
        reinterpret_cast<const __maca_bfloat16*>(w_ptr) + d0);
    const __maca_bfloat16* wb = reinterpret_cast<const __maca_bfloat16*>(&w_u4);
#pragma unroll
    for (int i = 0; i < 8; ++i) wf[i] = __bfloat162float(wb[i]);
  }

  float xf[8];
  float sq[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    xf[i] = __bfloat162float(xb[i]);
    sq[i] = gdn_fmul_nf(xf[i], xf[i]);
  }
  float even =
      gdn_fadd_nf(gdn_fadd_nf(sq[0], sq[2]), gdn_fadd_nf(sq[4], sq[6]));
  float odd = gdn_fadd_nf(gdn_fadd_nf(sq[1], sq[3]), gdn_fadd_nf(sq[5], sq[7]));
  float sum = gdn_fadd_nf(even, odd);
  sum = gdn_fadd_nf(sum, __shfl_xor_sync(~0ULL, sum, 8));
  sum = gdn_fadd_nf(sum, __shfl_xor_sync(~0ULL, sum, 4));
  sum = gdn_fadd_nf(sum, __shfl_xor_sync(~0ULL, sum, 2));
  sum = gdn_fadd_nf(sum, __shfl_xor_sync(~0ULL, sum, 1));

  const float rstd = rsqrtf(gdn_fadd_nf(gdn_fmul_nf(sum, 0.0078125f), eps));

  uint4 out_u4;
  __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&out_u4);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float zf = __bfloat162float(zb[i]);
    float y = gdn_fmul_nf(gdn_fmul_nf(xf[i], rstd), wf[i]);
    float d = gdn_fadd_nf(1.0f, __expf(gdn_fneg_sub0(zf)));
    float r = __builtin_mxc_rcpf(d);
    float sig = fmaf(r, fmaf(-d, r, 1.0f), r);
    float gate = IS_SIGMOID ? sig : gdn_fmul_nf(zf, sig);
    ob[i] = gdn_rms_fast_bf16(gdn_fmul_nf(y, gate));
  }
  *reinterpret_cast<uint4*>(out_ptr + (int64_t)tok * stride_out_tok +
                            head * 128 + d0) = out_u4;
}

void rms_norm_gated_strided_c550(torch::Tensor x, torch::Tensor z,
                                 torch::Tensor weight, torch::Tensor out,
                                 double eps, bool is_sigmoid) {
  const int M = static_cast<int>(x.size(0));
  if (M <= 0) return;
  TORCH_CHECK(x.is_cuda() && z.is_cuda() && weight.is_cuda() && out.is_cuda(),
              "rms_norm_gated CUDA");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 &&
                  z.scalar_type() == torch::kBFloat16 &&
                  out.scalar_type() == torch::kBFloat16 &&
                  (weight.scalar_type() == torch::kFloat32 ||
                   weight.scalar_type() == torch::kBFloat16),
              "rms_norm_gated dtypes");
  TORCH_CHECK(M <= 65535 && weight.is_contiguous() && weight.numel() == 128,
              "rms_norm_gated shape/grid");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) |
                reinterpret_cast<uintptr_t>(z.data_ptr()) |
                reinterpret_cast<uintptr_t>(out.data_ptr()) |
                reinterpret_cast<uintptr_t>(weight.data_ptr())) &
               15) == 0,
              "rms_norm_gated 16B align");
  const int64_t sx = x.stride(0);
  const int64_t sz = z.stride(0);
  const int64_t so = out.stride(0);
  TORCH_CHECK((sx & 7) == 0 && (sz & 7) == 0 && (so & 7) == 0,
              "rms_norm_gated stride 16B align");
  auto stream = at::cuda::getCurrentCUDAStream();
  auto xp = reinterpret_cast<const __maca_bfloat16*>(x.data_ptr());
  auto zp = reinterpret_cast<const __maca_bfloat16*>(z.data_ptr());
  auto op = reinterpret_cast<__maca_bfloat16*>(out.data_ptr());
  const float eps_f = static_cast<float>(eps);
  const bool w32 = (weight.scalar_type() == torch::kFloat32);
#define LAUNCH_RMS_GATED(NT, NY, W32, SIG)                     \
  rms_norm_gated_strided_c550_kernel<NT, W32, SIG>             \
      <<<dim3(static_cast<unsigned>(M), NY), NT, 0, stream>>>( \
          xp, zp, weight.data_ptr(), op, sx, sz, so, M, eps_f)
  if (M >= 32) {
    if (w32) {
      if (is_sigmoid)
        LAUNCH_RMS_GATED(256, 2u, true, true);
      else
        LAUNCH_RMS_GATED(256, 2u, true, false);
    } else {
      if (is_sigmoid)
        LAUNCH_RMS_GATED(256, 2u, false, true);
      else
        LAUNCH_RMS_GATED(256, 2u, false, false);
    }
  } else {
    if (w32) {
      if (is_sigmoid)
        LAUNCH_RMS_GATED(64, 8u, true, true);
      else
        LAUNCH_RMS_GATED(64, 8u, true, false);
    } else {
      if (is_sigmoid)
        LAUNCH_RMS_GATED(64, 8u, false, true);
      else
        LAUNCH_RMS_GATED(64, 8u, false, false);
    }
  }
#undef LAUNCH_RMS_GATED
}

// =============================================================================
// 3. Strict bd=0 merge_16x16_to_64x64_c550 (3 barriers, 0 reloads, chained
// MMA!) Matches _merge_16x16_to_64x64_c550_kernel.llir lines
// 2047/2248/2435/2495!
// =============================================================================
__device__ __forceinline__ v4f m16_mma_acc(const float sA[16][17],
                                           const float sB[16][17], v4f c, int m,
                                           int g) {
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int k = kb * 4 + g;
    c = __builtin_mxc_mma_16x16x4f32(sA[m][k], sB[k][m], c);
  }
  return c;
}

__device__ __forceinline__ v4f m16_mma(const float sA[16][17],
                                       const float sB[16][17], int m, int g) {
  return m16_mma_acc(sA, sB, v4f{0.f, 0.f, 0.f, 0.f}, m, g);
}

__device__ __forceinline__ void m16_store_smem(float dst[16][17], v4f c, int m,
                                               int g) {
  const int r0 = g * 4;
  dst[r0 + 0][m] = c[0];
  dst[r0 + 1][m] = c[1];
  dst[r0 + 2][m] = c[2];
  dst[r0 + 3][m] = c[3];
}

__device__ __forceinline__ v4f m16_load_smem(const float src[16][17], int m,
                                             int g) {
  const int r0 = g * 4;
  return v4f{src[r0 + 0][m], src[r0 + 1][m], src[r0 + 2][m], src[r0 + 3][m]};
}

__device__ __forceinline__ void m16_store_bf16_gmem(
    __maca_bfloat16* __restrict__ Ai_base, int64_t row_stride, int row_off,
    int col_off, int T_seq, v4f c, int m, int g) {
  const int r0 = g * 4;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int gr = row_off + r0 + r;
    if (gr < T_seq) {
      Ai_base[(int64_t)gr * row_stride + col_off + m] = __float2bfloat16(c[r]);
    }
  }
}

__device__ __forceinline__ void m16_load_gmem_smem(
    float dst[16][17], const float* __restrict__ A_base, int64_t row_stride,
    int row_off, int col_off, int T_seq, int m, int g) {
  const int r0 = g * 4;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int gr = row_off + r0 + r;
    dst[r0 + r][m] =
        (gr < T_seq) ? A_base[(int64_t)gr * row_stride + col_off + m] : 0.0f;
  }
}

__device__ __forceinline__ v4f
m16_invert_diag_exact(const float* __restrict__ A_base, int64_t row_stride,
                      int row_off, int col_off, int T_seq, int m, int g) {
  const int r0 = g * 4;
  float orig[4];
  float ai[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int gr = row_off + r0 + r;
    float v =
        (gr < T_seq) ? A_base[(int64_t)gr * row_stride + col_off + m] : 0.0f;
    orig[r] = gdn_fneg_sub0(v);
    ai[r] = gdn_fneg_sub0((r0 + r > m) ? v : 0.0f);
  }

  int rem_w = T_seq - row_off;
  if (rem_w > 16) rem_w = 16;
  for (int i = 2; i < rem_w; ++i) {
    const int src_g = i >> 2;
    const int src_s = i & 3;
    float my_orig_i =
        (src_s == 0)
            ? orig[0]
            : (src_s == 1 ? orig[1] : (src_s == 2 ? orig[2] : orig[3]));
    float ba0 = __shfl_sync(~0ULL, my_orig_i, src_g * 16 + r0 + 0);
    float ba1 = __shfl_sync(~0ULL, my_orig_i, src_g * 16 + r0 + 1);
    float ba2 = __shfl_sync(~0ULL, my_orig_i, src_g * 16 + r0 + 2);
    float ba3 = __shfl_sync(~0ULL, my_orig_i, src_g * 16 + r0 + 3);
    float p0 = gdn_fmul_nf(ba0, ai[0]);
    float p1 = gdn_fmul_nf(ba1, ai[1]);
    float p2 = gdn_fmul_nf(ba2, ai[2]);
    float p3 = gdn_fmul_nf(ba3, ai[3]);
    float wg = gdn_fadd_nf(gdn_fadd_nf(p0, p2), gdn_fadd_nf(p1, p3));
    wg = gdn_fadd_nf(wg, __shfl_xor_sync(~0ULL, wg, 32));
    float s = gdn_fadd_nf(wg, __shfl_xor_sync(~0ULL, wg, 16));
    if (g == src_g) {
      if (src_s == 0)
        ai[0] = gdn_fadd_nf(orig[0], s);
      else if (src_s == 1)
        ai[1] = gdn_fadd_nf(orig[1], s);
      else if (src_s == 2)
        ai[2] = gdn_fadd_nf(orig[2], s);
      else
        ai[3] = gdn_fadd_nf(orig[3], s);
    }
  }

  v4f out;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    out[r] = gdn_fadd_nf(ai[r], (r0 + r == m) ? 1.0f : 0.0f);
  }
  return out;
}

__global__ void __launch_bounds__(256)
    merge_16x16_to_64x64_c550_kernel(const float* __restrict__ A_ptr,
                                     __maca_bfloat16* __restrict__ Ai_ptr,
                                     const int32_t* __restrict__ cu_seqlens,
                                     const int32_t* __restrict__ chunk_indices,
                                     int T_total, int H, int is_varlen) {
  int i_t = blockIdx.x;
  const int i_bh = blockIdx.y;
  const int i_b = i_bh / H;
  const int i_h = i_bh % H;
  int bos, T_seq;
  if (is_varlen) {
    const int i_n = chunk_indices[i_t * 2];
    i_t = chunk_indices[i_t * 2 + 1];
    bos = cu_seqlens[i_n];
    T_seq = cu_seqlens[i_n + 1] - bos;
  } else {
    bos = i_b * T_total;
    T_seq = T_total;
  }

  const int64_t row_stride = static_cast<int64_t>(H) * 64;
  const float* A_base = A_ptr + ((int64_t)bos * H + i_h) * 64;
  __maca_bfloat16* Ai_base = Ai_ptr + ((int64_t)bos * H + i_h) * 64;
  const int t0 = i_t * 64;

  const int wid = threadIdx.x >> 6;
  const int lid = threadIdx.x & 63;
  const int m = lid & 15;
  const int g = lid >> 4;

  __shared__ float s_Ai_d[4][16][17];
  __shared__ float s_A_od[6][16][17];
  __shared__ float s_Tmp[4][16][17];

  v4f diag_ai = m16_invert_diag_exact(A_base, row_stride, t0 + wid * 16,
                                      wid * 16, T_seq, m, g);
  m16_store_smem(s_Ai_d[wid], diag_ai, m, g);
  m16_store_bf16_gmem(Ai_base, row_stride, t0 + wid * 16, wid * 16, T_seq,
                      diag_ai, m, g);

  static constexpr int od_r[6] = {16, 32, 32, 48, 48, 48};
  static constexpr int od_c[6] = {0, 0, 16, 0, 16, 32};
  m16_load_gmem_smem(s_A_od[wid], A_base, row_stride, t0 + od_r[wid], od_c[wid],
                     T_seq, m, g);
  if (wid < 2) {
    m16_load_gmem_smem(s_A_od[wid + 4], A_base, row_stride, t0 + od_r[wid + 4],
                       od_c[wid + 4], T_seq, m, g);
  }
  __syncthreads();

  auto neg_v4f = [](v4f v) -> v4f {
    return v4f{gdn_fneg_sub0(v[0]), gdn_fneg_sub0(v[1]), gdn_fneg_sub0(v[2]),
               gdn_fneg_sub0(v[3])};
  };

  if (wid == 0) {
    v4f t = m16_mma(s_Ai_d[1], s_A_od[0], m, g);
    m16_store_smem(s_Tmp[0], t, m, g);
    __syncwarp();
    v4f r = neg_v4f(m16_mma(s_Tmp[0], s_Ai_d[0], m, g));
    m16_store_smem(s_Tmp[0], r, m, g);
    m16_store_bf16_gmem(Ai_base, row_stride, t0 + 16, 0, T_seq, r, m, g);
  } else if (wid == 1) {
    v4f t = m16_mma(s_Ai_d[2], s_A_od[2], m, g);
    m16_store_smem(s_Tmp[1], t, m, g);
    __syncwarp();
    v4f r = neg_v4f(m16_mma(s_Tmp[1], s_Ai_d[1], m, g));
    m16_store_smem(s_Tmp[1], r, m, g);
    m16_store_bf16_gmem(Ai_base, row_stride, t0 + 32, 16, T_seq, r, m, g);
  } else if (wid == 2) {
    v4f t = m16_mma(s_Ai_d[3], s_A_od[5], m, g);
    m16_store_smem(s_Tmp[2], t, m, g);
    __syncwarp();
    v4f r = neg_v4f(m16_mma(s_Tmp[2], s_Ai_d[2], m, g));
    m16_store_bf16_gmem(Ai_base, row_stride, t0 + 48, 32, T_seq, r, m, g);
  } else {
    const v4f z = {0.f, 0.f, 0.f, 0.f};
    m16_store_bf16_gmem(Ai_base, row_stride, t0 + 0, 16, T_seq, z, m, g);
    m16_store_bf16_gmem(Ai_base, row_stride, t0 + 0, 32, T_seq, z, m, g);
    m16_store_bf16_gmem(Ai_base, row_stride, t0 + 0, 48, T_seq, z, m, g);
    m16_store_bf16_gmem(Ai_base, row_stride, t0 + 16, 32, T_seq, z, m, g);
    m16_store_bf16_gmem(Ai_base, row_stride, t0 + 16, 48, T_seq, z, m, g);
    m16_store_bf16_gmem(Ai_base, row_stride, t0 + 32, 48, T_seq, z, m, g);
  }
  __syncthreads();

  if (wid == 0) {
    // Chained MMA matching Triton: dot(A_32, Ai_21, acc=dot(A_31, Ai_11))
    v4f sm = m16_mma(s_A_od[1], s_Ai_d[0], m, g);
    sm = m16_mma_acc(s_A_od[2], s_Tmp[0], sm, m, g);
    m16_store_smem(s_Tmp[2], sm, m, g);
    __syncwarp();
    v4f r = neg_v4f(m16_mma(s_Ai_d[2], s_Tmp[2], m, g));
    m16_store_smem(s_Tmp[2], r, m, g);
    m16_store_bf16_gmem(Ai_base, row_stride, t0 + 32, 0, T_seq, r, m, g);
  } else if (wid == 1) {
    // Chained MMA matching Triton: dot(A_43, Ai_32, acc=dot(A_42, Ai_22))
    v4f sm = m16_mma(s_A_od[4], s_Ai_d[1], m, g);
    sm = m16_mma_acc(s_A_od[5], s_Tmp[1], sm, m, g);
    m16_store_smem(s_A_od[0], sm, m, g);
    __syncwarp();
    v4f r = neg_v4f(m16_mma(s_Ai_d[3], s_A_od[0], m, g));
    m16_store_bf16_gmem(Ai_base, row_stride, t0 + 48, 16, T_seq, r, m, g);
  } else if (wid == 2) {
    // Chained MMA for b_Ai_41 first two terms: dot(A_42, Ai_21, acc=dot(A_41,
    // Ai_11))
    v4f p01 = m16_mma(s_A_od[3], s_Ai_d[0], m, g);
    p01 = m16_mma_acc(s_A_od[4], s_Tmp[0], p01, m, g);
    m16_store_smem(s_Tmp[3], p01, m, g);
  }
  __syncthreads();

  if (wid == 0) {
    // Final chained term for b_Ai_41: dot(A_43, Ai_31, acc=p01)
    v4f acc = m16_load_smem(s_Tmp[3], m, g);
    v4f sm = m16_mma_acc(s_A_od[5], s_Tmp[2], acc, m, g);
    __syncwarp();
    m16_store_smem(s_Tmp[3], sm, m, g);
    __syncwarp();
    v4f r = neg_v4f(m16_mma(s_Ai_d[3], s_Tmp[3], m, g));
    m16_store_bf16_gmem(Ai_base, row_stride, t0 + 48, 0, T_seq, r, m, g);
  }
}

void merge_16x16_to_64x64_c550(torch::Tensor A, torch::Tensor Ai,
                               c10::optional<torch::Tensor> cu_seqlens,
                               c10::optional<torch::Tensor> chunk_indices,
                               int64_t NT, int64_t B, int64_t T, int64_t H) {
  const int is_varlen = cu_seqlens.has_value() ? 1 : 0;
  const int32_t* cu_ptr = is_varlen ? cu_seqlens->data_ptr<int32_t>() : nullptr;
  const int32_t* ci_ptr =
      is_varlen ? chunk_indices->data_ptr<int32_t>() : nullptr;
  dim3 grid(static_cast<unsigned>(NT), static_cast<unsigned>(B * H));
  dim3 block(256);
  merge_16x16_to_64x64_c550_kernel<<<grid, block, 0,
                                     at::cuda::getCurrentCUDAStream()>>>(
      A.data_ptr<float>(), reinterpret_cast<__maca_bfloat16*>(Ai.data_ptr()),
      cu_ptr, ci_ptr, static_cast<int>(T), static_cast<int>(H), is_varlen);
}

// =============================================================================
// PART 1: Zero-setcsr, Zero-Spill, Coalesced-Weight, SW-Pipelined F2
// conv1d+post_conv
//         Strictly bd=0 across all 6 outputs (q, k, v, g, beta, conv_state)!
// =============================================================================
__device__ __forceinline__ void f2_tap_acc_v2(float acc[8], uint4 col_u4,
                                              uint4 w_u4) {
  const __maca_bfloat16* c = reinterpret_cast<const __maca_bfloat16*>(&col_u4);
  const __maca_bfloat16* w = reinterpret_cast<const __maca_bfloat16*>(&w_u4);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float prod = gdn_fmul_nf(__bfloat162float(c[j]), __bfloat162float(w[j]));
    float prod_bf16 = __bfloat162float(__float2bfloat16(prod));
    acc[j] = gdn_fadd_nf(acc[j], prod_bf16);
  }
}

template <bool CS_DIM1>
__device__ __forceinline__ uint4 f2_load_cs_u4_t(const __maca_bfloat16* base,
                                                 int64_t stride_dim,
                                                 int64_t tok_off) {
  if constexpr (CS_DIM1) {
    return *reinterpret_cast<const uint4*>(base + tok_off);
  } else {
    uint4 out;
    __maca_bfloat16* b = reinterpret_cast<__maca_bfloat16*>(&out);
#pragma unroll
    for (int j = 0; j < 8; ++j) b[j] = base[j * stride_dim + tok_off];
    return out;
  }
}

template <bool CS_DIM1>
__device__ __forceinline__ void f2_store_cs_u4_t(__maca_bfloat16* base,
                                                 int64_t stride_dim,
                                                 int64_t tok_off, uint4 val) {
  if constexpr (CS_DIM1) {
    *reinterpret_cast<uint4*>(base + tok_off) = val;
  } else {
    const __maca_bfloat16* b = reinterpret_cast<const __maca_bfloat16*>(&val);
#pragma unroll
    for (int j = 0; j < 8; ++j) base[j * stride_dim + tok_off] = b[j];
  }
}

template <int HEADS_PER_CTA, bool DTB_BF16, bool W_ROW4, bool CS_DIM1>
__global__ void __launch_bounds__(HEADS_PER_CTA * 16)
    fused_conv1d_post_conv_f2_v2_c550_kernel(
        const __maca_bfloat16* __restrict__ x_ptr,
        const __maca_bfloat16* __restrict__ w_ptr,
        __maca_bfloat16* __restrict__ conv_states_ptr,
        const int32_t* __restrict__ cache_indices_ptr,
        const uint8_t* __restrict__ has_initial_state_ptr,
        const int32_t* __restrict__ query_start_loc_ptr,
        const int32_t* __restrict__ batch_ptr,
        const int32_t* __restrict__ token_chunk_offset_ptr,
        const __maca_bfloat16* __restrict__ a_ptr,
        const __maca_bfloat16* __restrict__ b_ptr,
        const float* __restrict__ A_log_ptr,
        const void* __restrict__ dt_bias_ptr,
        __maca_bfloat16* __restrict__ q_ptr,
        __maca_bfloat16* __restrict__ k_ptr,
        __maca_bfloat16* __restrict__ v_ptr, float* __restrict__ g_ptr,
        float* __restrict__ beta_ptr, int64_t stride_x_tok,
        int64_t stride_w_dim, int64_t stride_w_width, int64_t stride_istate_seq,
        int64_t stride_istate_dim, int64_t stride_istate_tok,
        int64_t stride_a_tok, int64_t stride_b_tok, int64_t stride_q_tok,
        int64_t stride_k_tok, int64_t stride_v_tok, int64_t stride_ci,
        int64_t stride_his, int pad_slot_id, int null_block_id, int block_m,
        int apply_l2norm) {
  const int idx_chunk = blockIdx.x;
  const int h_blk = blockIdx.y;
  const int idx_seq = batch_ptr[idx_chunk];
  if (idx_seq == pad_slot_id) return;
  const int cache_idx = cache_indices_ptr[idx_seq * stride_ci];
  if (cache_idx == pad_slot_id || cache_idx == null_block_id) return;

  const int64_t seq_start = static_cast<int64_t>(query_start_loc_ptr[idx_seq]);
  const int64_t seq_end =
      static_cast<int64_t>(query_start_loc_ptr[idx_seq + 1]);
  const int64_t seqlen = seq_end - seq_start;
  const int chunk_offset = token_chunk_offset_ptr[idx_chunk];
  const int64_t token_offset = static_cast<int64_t>(chunk_offset) * block_m;
  if (token_offset >= seqlen) return;
  const int segment_len = static_cast<int>(
      (seqlen - token_offset < block_m) ? (seqlen - token_offset) : block_m);

  const int tid = threadIdx.x;
  const int h_local = tid >> 4;
  const int d_lane = tid & 15;
  const int h_global = h_blk * HEADS_PER_CTA + h_local;
  const int feat_off = h_global * 128 + d_lane * 8;

  // Coalesced 128-bit weight loading (4 uint4 loads instead of 32 scalar
  // ldg_u16!)
  uint4 w0, w1, w2, w3;
  {
    const __maca_bfloat16* wb = w_ptr + (int64_t)feat_off * stride_w_dim;
    if constexpr (W_ROW4) {
      // weight [8192, 4] contiguous: 8 channels x 4 taps = 32 contiguous bf16 =
      // 4 x uint4
      uint4 raw0 = *reinterpret_cast<const uint4*>(wb + 0);
      uint4 raw1 = *reinterpret_cast<const uint4*>(wb + 8);
      uint4 raw2 = *reinterpret_cast<const uint4*>(wb + 16);
      uint4 raw3 = *reinterpret_cast<const uint4*>(wb + 24);
      const uint16_t* r0 = reinterpret_cast<const uint16_t*>(&raw0);
      const uint16_t* r1 = reinterpret_cast<const uint16_t*>(&raw1);
      const uint16_t* r2 = reinterpret_cast<const uint16_t*>(&raw2);
      const uint16_t* r3 = reinterpret_cast<const uint16_t*>(&raw3);
      uint16_t* b0 = reinterpret_cast<uint16_t*>(&w0);
      uint16_t* b1 = reinterpret_cast<uint16_t*>(&w1);
      uint16_t* b2 = reinterpret_cast<uint16_t*>(&w2);
      uint16_t* b3 = reinterpret_cast<uint16_t*>(&w3);
      b0[0] = r0[0];
      b1[0] = r0[1];
      b2[0] = r0[2];
      b3[0] = r0[3];
      b0[1] = r0[4];
      b1[1] = r0[5];
      b2[1] = r0[6];
      b3[1] = r0[7];
      b0[2] = r1[0];
      b1[2] = r1[1];
      b2[2] = r1[2];
      b3[2] = r1[3];
      b0[3] = r1[4];
      b1[3] = r1[5];
      b2[3] = r1[6];
      b3[3] = r1[7];
      b0[4] = r2[0];
      b1[4] = r2[1];
      b2[4] = r2[2];
      b3[4] = r2[3];
      b0[5] = r2[4];
      b1[5] = r2[5];
      b2[5] = r2[6];
      b3[5] = r2[7];
      b0[6] = r3[0];
      b1[6] = r3[1];
      b2[6] = r3[2];
      b3[6] = r3[3];
      b0[7] = r3[4];
      b1[7] = r3[5];
      b2[7] = r3[6];
      b3[7] = r3[7];
    } else if (stride_w_dim == 1) {
      w0 = *reinterpret_cast<const uint4*>(wb + 0 * stride_w_width);
      w1 = *reinterpret_cast<const uint4*>(wb + 1 * stride_w_width);
      w2 = *reinterpret_cast<const uint4*>(wb + 2 * stride_w_width);
      w3 = *reinterpret_cast<const uint4*>(wb + 3 * stride_w_width);
    } else {
      __maca_bfloat16* b0 = reinterpret_cast<__maca_bfloat16*>(&w0);
      __maca_bfloat16* b1 = reinterpret_cast<__maca_bfloat16*>(&w1);
      __maca_bfloat16* b2 = reinterpret_cast<__maca_bfloat16*>(&w2);
      __maca_bfloat16* b3 = reinterpret_cast<__maca_bfloat16*>(&w3);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const __maca_bfloat16* wj = wb + (int64_t)j * stride_w_dim;
        b0[j] = wj[0 * stride_w_width];
        b1[j] = wj[1 * stride_w_width];
        b2[j] = wj[2 * stride_w_width];
        b3[j] = wj[3 * stride_w_width];
      }
    }
  }

  const __maca_bfloat16* x_base = x_ptr + seq_start * stride_x_tok + feat_off;
  const uint4 zero_u4 = {0u, 0u, 0u, 0u};
  uint4 col0 = zero_u4, col1 = zero_u4, col2 = zero_u4;

  if (chunk_offset == 0) {
    __maca_bfloat16* cs_base = conv_states_ptr +
                               (int64_t)cache_idx * stride_istate_seq +
                               (int64_t)feat_off * stride_istate_dim;
    if (has_initial_state_ptr[idx_seq * stride_his] != 0) {
      col0 = f2_load_cs_u4_t<CS_DIM1>(cs_base, stride_istate_dim,
                                      0 * stride_istate_tok);
      col1 = f2_load_cs_u4_t<CS_DIM1>(cs_base, stride_istate_dim,
                                      1 * stride_istate_tok);
      col2 = f2_load_cs_u4_t<CS_DIM1>(cs_base, stride_istate_dim,
                                      2 * stride_istate_tok);
    }
    if (seqlen >= 3) {
      uint4 s0 =
          *reinterpret_cast<const uint4*>(x_base + (seqlen - 3) * stride_x_tok);
      uint4 s1 =
          *reinterpret_cast<const uint4*>(x_base + (seqlen - 2) * stride_x_tok);
      uint4 s2 =
          *reinterpret_cast<const uint4*>(x_base + (seqlen - 1) * stride_x_tok);
      f2_store_cs_u4_t<CS_DIM1>(cs_base, stride_istate_dim,
                                0 * stride_istate_tok, s0);
      f2_store_cs_u4_t<CS_DIM1>(cs_base, stride_istate_dim,
                                1 * stride_istate_tok, s1);
      f2_store_cs_u4_t<CS_DIM1>(cs_base, stride_istate_dim,
                                2 * stride_istate_tok, s2);
    } else if (seqlen == 2) {
      uint4 s1 = *reinterpret_cast<const uint4*>(x_base + 0 * stride_x_tok);
      uint4 s2 = *reinterpret_cast<const uint4*>(x_base + 1 * stride_x_tok);
      f2_store_cs_u4_t<CS_DIM1>(cs_base, stride_istate_dim,
                                0 * stride_istate_tok, col2);
      f2_store_cs_u4_t<CS_DIM1>(cs_base, stride_istate_dim,
                                1 * stride_istate_tok, s1);
      f2_store_cs_u4_t<CS_DIM1>(cs_base, stride_istate_dim,
                                2 * stride_istate_tok, s2);
    } else {
      uint4 s2 = *reinterpret_cast<const uint4*>(x_base + 0 * stride_x_tok);
      f2_store_cs_u4_t<CS_DIM1>(cs_base, stride_istate_dim,
                                0 * stride_istate_tok, col1);
      f2_store_cs_u4_t<CS_DIM1>(cs_base, stride_istate_dim,
                                1 * stride_istate_tok, col2);
      f2_store_cs_u4_t<CS_DIM1>(cs_base, stride_istate_dim,
                                2 * stride_istate_tok, s2);
    }
  } else {
    const __maca_bfloat16* prior = x_base + (token_offset - 1) * stride_x_tok;
    col2 = *reinterpret_cast<const uint4*>(prior);
    col1 = *reinterpret_cast<const uint4*>(prior - 1 * stride_x_tok);
    col0 = *reinterpret_cast<const uint4*>(prior - 2 * stride_x_tok);
  }

  // CTA-uniform branch: HEADS_PER_CTA in {4, 8, 16} divides 16 and 32!
  const bool is_qk = (h_blk * HEADS_PER_CTA < 32);
  const __maca_bfloat16* x_chunk = x_base + token_offset * stride_x_tok;
  uint4 cur_x = *reinterpret_cast<const uint4*>(x_chunk);

  if (is_qk) {
    const bool is_q = (h_blk * HEADS_PER_CTA < 16);
    __maca_bfloat16* out_base =
        is_q ? (q_ptr + (seq_start + token_offset) * stride_q_tok +
                h_global * 128 + d_lane * 8)
             : (k_ptr + (seq_start + token_offset) * stride_k_tok +
                (h_global - 16) * 128 + d_lane * 8);
    const int64_t out_stride = is_q ? stride_q_tok : stride_k_tok;

    for (int idx_t = 0; idx_t < segment_len; ++idx_t) {
      uint4 next_x = (idx_t + 1 < segment_len)
                         ? *reinterpret_cast<const uint4*>(
                               x_chunk + (int64_t)(idx_t + 1) * stride_x_tok)
                         : zero_u4;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      f2_tap_acc_v2(acc, col0, w0);
      f2_tap_acc_v2(acc, col1, w1);
      f2_tap_acc_v2(acc, col2, w2);
      f2_tap_acc_v2(acc, cur_x, w3);
      col0 = col1;
      col1 = col2;
      col2 = cur_x;
      cur_x = next_x;

      uint4 out_u4;
      __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&out_u4);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float s = gdn_fdiv_nf(acc[j],
                              gdn_fadd_nf(1.0f, __expf(gdn_fneg_sub0(acc[j]))));
        ob[j] = __float2bfloat16(s);
      }
      if (apply_l2norm) {
        float qf[8], sq[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          qf[j] = __bfloat162float(ob[j]);
          sq[j] = gdn_fmul_nf(qf[j], qf[j]);
        }
        float s02 = gdn_fadd_nf(sq[0], sq[2]);
        float s13 = gdn_fadd_nf(sq[1], sq[3]);
        float s46 = gdn_fadd_nf(sq[4], sq[6]);
        float s57 = gdn_fadd_nf(sq[5], sq[7]);
        float sum8 = gdn_fadd_nf(gdn_fadd_nf(s02, s46), gdn_fadd_nf(s13, s57));
        sum8 = gdn_fadd_nf(sum8, __shfl_xor_sync(~0ULL, sum8, 8));
        sum8 = gdn_fadd_nf(sum8, __shfl_xor_sync(~0ULL, sum8, 4));
        sum8 = gdn_fadd_nf(sum8, __shfl_xor_sync(~0ULL, sum8, 2));
        sum8 = gdn_fadd_nf(sum8, __shfl_xor_sync(~0ULL, sum8, 1));
        float inv = gdn_fdiv_nf(1.0f, sqrtf(gdn_fadd_nf(sum8, 1.0e-6f)));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          ob[j] = __float2bfloat16(gdn_fmul_nf(qf[j], inv));
        }
      }
      *reinterpret_cast<uint4*>(out_base + (int64_t)idx_t * out_stride) =
          out_u4;
    }
  } else {
    __maca_bfloat16* out_base = v_ptr +
                                (seq_start + token_offset) * stride_v_tok +
                                (h_global - 32) * 128 + d_lane * 8;
    for (int idx_t = 0; idx_t < segment_len; ++idx_t) {
      uint4 next_x = (idx_t + 1 < segment_len)
                         ? *reinterpret_cast<const uint4*>(
                               x_chunk + (int64_t)(idx_t + 1) * stride_x_tok)
                         : zero_u4;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      f2_tap_acc_v2(acc, col0, w0);
      f2_tap_acc_v2(acc, col1, w1);
      f2_tap_acc_v2(acc, col2, w2);
      f2_tap_acc_v2(acc, cur_x, w3);
      col0 = col1;
      col1 = col2;
      col2 = cur_x;
      cur_x = next_x;

      uint4 out_u4;
      __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&out_u4);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float s = gdn_fdiv_nf(acc[j],
                              gdn_fadd_nf(1.0f, __expf(gdn_fneg_sub0(acc[j]))));
        ob[j] = __float2bfloat16(s);
      }
      *reinterpret_cast<uint4*>(out_base + (int64_t)idx_t * stride_v_tok) =
          out_u4;
    }

    // Exact softplus + sigmoid (logf == Triton @mc_math_func_logf, __expf ==
    // @llvm.exp.f32)
    const int hv = h_global - 32;
    const float neg_exp_A = gdn_fneg_sub0(__expf(A_log_ptr[hv]));
    const float dt_b =
        DTB_BF16 ? __bfloat162float(reinterpret_cast<const __maca_bfloat16*>(
                       dt_bias_ptr)[hv])
                 : reinterpret_cast<const float*>(dt_bias_ptr)[hv];
    const int64_t tok_glob_base = seq_start + token_offset;
    for (int idx_t = d_lane; idx_t < segment_len; idx_t += 16) {
      const int64_t tg = tok_glob_base + idx_t;
      const float av = __bfloat162float(a_ptr[tg * stride_a_tok + hv]);
      const float bv = __bfloat162float(b_ptr[tg * stride_b_tok + hv]);
      const float x_sp = gdn_fadd_nf(av, dt_b);
      float sp;
      if (x_sp > 20.0f) {
        sp = x_sp;
      } else if (x_sp > 0.0f) {
        float lg = __logf(gdn_fadd_nf(1.0f, __expf(gdn_fneg_sub0(x_sp))));
        asm("" : "+r"(lg));
        sp = gdn_fadd_nf(x_sp, lg);
      } else {
        float lg = __logf(gdn_fadd_nf(1.0f, __expf(x_sp)));
        asm("" : "+r"(lg));
        sp = lg;
      }
      g_ptr[tg * 32 + hv] = gdn_fmul_nf(neg_exp_A, sp);
      beta_ptr[tg * 32 + hv] =
          gdn_fdiv_nf(1.0f, gdn_fadd_nf(1.0f, __expf(gdn_fneg_sub0(bv))));
    }
  }
}

void fused_conv1d_post_conv_f2_v2_c550(
    torch::Tensor x, torch::Tensor w, torch::Tensor conv_states,
    torch::Tensor cache_indices, torch::Tensor has_initial_state,
    torch::Tensor query_start_loc, torch::Tensor batch_ptr,
    torch::Tensor token_chunk_offset, torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor q,
    torch::Tensor k, torch::Tensor v, torch::Tensor g, torch::Tensor beta,
    int n_chunks, int block_m, int pad_slot_id, int null_block_id,
    bool apply_l2norm, int heads_per_cta) {
  auto stream = at::cuda::getCurrentCUDAStream();
  auto xp = reinterpret_cast<const __maca_bfloat16*>(x.data_ptr());
  auto wp = reinterpret_cast<const __maca_bfloat16*>(w.data_ptr());
  auto csp = reinterpret_cast<__maca_bfloat16*>(conv_states.data_ptr());
  auto ap = reinterpret_cast<const __maca_bfloat16*>(a.data_ptr());
  auto bp = reinterpret_cast<const __maca_bfloat16*>(b.data_ptr());
  auto qp = reinterpret_cast<__maca_bfloat16*>(q.data_ptr());
  auto kp = reinterpret_cast<__maca_bfloat16*>(k.data_ptr());
  auto vp = reinterpret_cast<__maca_bfloat16*>(v.data_ptr());
  const int l2 = apply_l2norm ? 1 : 0;
  const bool dtb_bf16 = (dt_bias.scalar_type() == torch::kBFloat16);
  const bool w_row4 = (w.stride(0) == 4 && w.stride(1) == 1);
  const bool cs_dim1 = (conv_states.stride(1) == 1);

#define LAUNCH_F2V2(HPC, B16, WR4, CSD1)                                      \
  fused_conv1d_post_conv_f2_v2_c550_kernel<HPC, B16, WR4, CSD1>               \
      <<<dim3(n_chunks, 64 / HPC), HPC * 16, 0, stream>>>(                    \
          xp, wp, csp, cache_indices.data_ptr<int32_t>(),                     \
          reinterpret_cast<const uint8_t*>(has_initial_state.data_ptr()),     \
          query_start_loc.data_ptr<int32_t>(), batch_ptr.data_ptr<int32_t>(), \
          token_chunk_offset.data_ptr<int32_t>(), ap, bp,                     \
          A_log.data_ptr<float>(), dt_bias.data_ptr(), qp, kp, vp,            \
          g.data_ptr<float>(), beta.data_ptr<float>(), x.stride(0),           \
          w.stride(0), w.stride(1), conv_states.stride(0),                    \
          conv_states.stride(1), conv_states.stride(2), a.stride(0),          \
          b.stride(0), q.stride(0), k.stride(0), v.stride(0),                 \
          cache_indices.stride(0), has_initial_state.stride(0), pad_slot_id,  \
          null_block_id, block_m, l2)

#define DISPATCH_F2V2_HPC(HPC)                 \
  do {                                         \
    if (w_row4 && cs_dim1) {                   \
      if (dtb_bf16)                            \
        LAUNCH_F2V2(HPC, true, true, true);    \
      else                                     \
        LAUNCH_F2V2(HPC, false, true, true);   \
    } else if (cs_dim1) {                      \
      if (dtb_bf16)                            \
        LAUNCH_F2V2(HPC, true, false, true);   \
      else                                     \
        LAUNCH_F2V2(HPC, false, false, true);  \
    } else {                                   \
      if (dtb_bf16)                            \
        LAUNCH_F2V2(HPC, true, false, false);  \
      else                                     \
        LAUNCH_F2V2(HPC, false, false, false); \
    }                                          \
  } while (0)

  if (heads_per_cta == 4) {
    DISPATCH_F2V2_HPC(4);
  } else if (heads_per_cta == 8) {
    DISPATCH_F2V2_HPC(8);
  } else {
    DISPATCH_F2V2_HPC(16);
  }
#undef DISPATCH_F2V2_HPC
#undef LAUNCH_F2V2
}

// =============================================================================
// 5. 4-in-1 Fused GDN WY Kernel (cumsum + kkt + solve_tril + recompute_w_u)
//    19.8KB SMEM (3 CTAs/SM = 12 waves/SM!), priv=0, setcsr=0, stg_b128,
//    elementsK=8 MMA k-striding matching Triton
//    _recompute_w_u_fwd_kernel_direct (SQ2HL elementsMNK=[1,4,8]) for strict
//    0-bit-diff parity on g, w, u!
// =============================================================================
// Wave 24: Bit-exact finite-RN FP32->BF16 (0 cmp_u_f32 + 0 snop3) & In-Warp
// 4-Shuffle Transpose
__device__ __forceinline__ float gdn_fast_bf16_round_f32(float x) {
  uint32_t u = __float_as_uint(x);
  uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
  return __uint_as_float(r);
}
__device__ __forceinline__ uint16_t gdn_fast_bf16_u16(float x) {
  uint32_t u = __float_as_uint(x);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ __maca_bfloat16 gdn_fast_bf16(float x) {
  uint16_t b = gdn_fast_bf16_u16(x);
  return *reinterpret_cast<const __maca_bfloat16*>(&b);
}
__device__ __forceinline__ uint32_t gdn_w24_pack_u16x2(uint16_t lo,
                                                       uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
__device__ __forceinline__ uint4 gdn_warp_shfl_transpose_4x8_16b(uint4 in,
                                                                 int r_sub) {
  const int b0 = r_sub & 1;
  const int b1 = r_sub >> 1;
  const uint32_t w0 = in.x, w1 = in.y, w2 = in.z, w3 = in.w;
  const uint32_t p0 = __shfl_xor_sync(~0ULL, b0 ? w0 : w1, 8);
  const uint32_t p1 = __shfl_xor_sync(~0ULL, b0 ? w2 : w3, 8);
  const uint32_t a0 = b0 ? p0 : w0, a1 = b0 ? w1 : p0;
  const uint32_t c0 = b0 ? p1 : w2, c1 = b0 ? w3 : p1;
  const uint32_t r0 = __shfl_xor_sync(~0ULL, b1 ? a0 : c0, 16);
  const uint32_t r1 = __shfl_xor_sync(~0ULL, b1 ? a1 : c1, 16);
  const uint32_t x0 = b1 ? r0 : a0, x1 = b1 ? r1 : a1;
  const uint32_t x2 = b1 ? c0 : r0, x3 = b1 ? c1 : r1;
  uint4 out;
  out.x = (x0 & 0xFFFFu) | (x1 << 16);
  out.y = (x2 & 0xFFFFu) | (x3 << 16);
  out.z = (x0 >> 16) | (x1 & 0xFFFF0000u);
  out.w = (x2 >> 16) | (x3 & 0xFFFF0000u);
  return out;
}
__device__ __forceinline__ int gdn_swz_vt64_pair(int pair) {
  return pair ^ (pair >> 2);
}
__device__ __forceinline__ int gdn_swz_vt64_u2(int col64) {
  const int pair = col64 >> 1;
  return ((pair ^ (pair >> 2)) << 1) | (col64 & 1);
}

__device__ __forceinline__ float wy_bf16_bits_to_f32(uint32_t b16) {
  return __uint_as_float(b16 << 16);
}

__device__ __forceinline__ v4f wy_m16_neg(v4f v) {
  return v4f{gdn_fneg_sub0(v[0]), gdn_fneg_sub0(v[1]), gdn_fneg_sub0(v[2]),
             gdn_fneg_sub0(v[3])};
}

__device__ __forceinline__ void wy_store_row16_bf16_u4(__maca_bfloat16* row_ptr,
                                                       int col_base16,
                                                       bool row_ok, float val,
                                                       int m) {
  uint32_t b0 = static_cast<uint32_t>(gdn_fast_bf16_u16(val));
  uint32_t b1 = __shfl_down_sync(~0ULL, b0, 1);
  uint32_t p0 = b0 | (b1 << 16);
  uint32_t p1 = __shfl_down_sync(~0ULL, p0, 2);
  uint32_t p2 = __shfl_down_sync(~0ULL, p0, 4);
  uint32_t p3 = __shfl_down_sync(~0ULL, p1, 4);
  if (row_ok && (m & 7) == 0) {
    *reinterpret_cast<uint4*>(row_ptr + col_base16 + m) =
        make_uint4(p0, p1, p2, p3);
  }
}

__device__ __forceinline__ v4f wy_m16_invert_diag_from_reg(v4f a_in,
                                                           int row_off,
                                                           int T_seq, int m,
                                                           int g) {
  const int r0 = g * 4;
  float orig0 = gdn_fneg_sub0(a_in[0]);
  float orig1 = gdn_fneg_sub0(a_in[1]);
  float orig2 = gdn_fneg_sub0(a_in[2]);
  float orig3 = gdn_fneg_sub0(a_in[3]);
  float ai0 = gdn_fneg_sub0((r0 + 0 > m) ? a_in[0] : 0.0f);
  float ai1 = gdn_fneg_sub0((r0 + 1 > m) ? a_in[1] : 0.0f);
  float ai2 = gdn_fneg_sub0((r0 + 2 > m) ? a_in[2] : 0.0f);
  float ai3 = gdn_fneg_sub0((r0 + 3 > m) ? a_in[3] : 0.0f);

  int rem_w = T_seq - row_off;
  if (rem_w > 16) rem_w = 16;
  for (int i = 2; i < rem_w; ++i) {
    const int src_g = i >> 2;
    const int src_s = i & 3;
    float my_orig_i = (src_s == 0)
                          ? orig0
                          : (src_s == 1 ? orig1 : (src_s == 2 ? orig2 : orig3));
    float ba0 = __shfl_sync(~0ULL, my_orig_i, src_g * 16 + r0 + 0);
    float ba1 = __shfl_sync(~0ULL, my_orig_i, src_g * 16 + r0 + 1);
    float ba2 = __shfl_sync(~0ULL, my_orig_i, src_g * 16 + r0 + 2);
    float ba3 = __shfl_sync(~0ULL, my_orig_i, src_g * 16 + r0 + 3);
    float p0 = gdn_fmul_nf(ba0, ai0);
    float p1 = gdn_fmul_nf(ba1, ai1);
    float p2 = gdn_fmul_nf(ba2, ai2);
    float p3 = gdn_fmul_nf(ba3, ai3);
    float wg = gdn_fadd_nf(gdn_fadd_nf(p0, p2), gdn_fadd_nf(p1, p3));
    wg = gdn_fadd_nf(wg, __shfl_xor_sync(~0ULL, wg, 32));
    float s = gdn_fadd_nf(wg, __shfl_xor_sync(~0ULL, wg, 16));
    if (g == src_g) {
      if (src_s == 0)
        ai0 = gdn_fadd_nf(orig0, s);
      else if (src_s == 1)
        ai1 = gdn_fadd_nf(orig1, s);
      else if (src_s == 2)
        ai2 = gdn_fadd_nf(orig2, s);
      else
        ai3 = gdn_fadd_nf(orig3, s);
    }
  }

  return v4f{
      gdn_fadd_nf(ai0, (r0 + 0 == m) ? 1.0f : 0.0f),
      gdn_fadd_nf(ai1, (r0 + 1 == m) ? 1.0f : 0.0f),
      gdn_fadd_nf(ai2, (r0 + 2 == m) ? 1.0f : 0.0f),
      gdn_fadd_nf(ai3, (r0 + 3 == m) ? 1.0f : 0.0f),
  };
}

__device__ __forceinline__ void wy_store_ai_bf16_swz(
    __maca_bfloat16 dst[16][16], v4f c, int m, int g) {
  const int r0 = g * 4;
  const int grp = m >> 2;
  const int sub = m & 3;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row = r0 + r;
    const int swz_grp = grp ^ (row & 3);
    dst[row][swz_grp * 4 + sub] = gdn_fast_bf16(c[r]);
  }
}

__device__ __forceinline__ v2i
wy_load_ai_bf16_swz_grp(const __maca_bfloat16 src[16][16], int m, int grp) {
  const int swz_grp = grp ^ (m & 3);
  return *reinterpret_cast<const v2i*>(&src[m][swz_grp * 4]);
}

__device__ __forceinline__ int wy_bt_swz_col(int c, int r) {
  const int mask = (c & 15) ^ ((c >> 3) & 15);
  return (((r >> 2) ^ mask) << 2) | (r & 3);
}

__device__ __forceinline__ v2i
wy_bt_load_v2i_grp(const __maca_bfloat16 BT[64][64], int c, int r_grp) {
  const int mask = (c & 15) ^ ((c >> 3) & 15);
  const int swz_grp = r_grp ^ mask;
  return *reinterpret_cast<const v2i*>(&BT[c][swz_grp << 2]);
}

__device__ __forceinline__ void wy_apply_kkt_mask(v4f& acc, const float* s_g,
                                                  int bi, int bj, int t0,
                                                  int T_seq, int m, int g) {
  const int col = bj * 16 + m;
  const bool col_ok = (t0 + col) < T_seq;
  const float gc = s_g[col];
  const int r0 = bi * 16 + g * 4;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row = r0 + r;
    if (row > col && (t0 + row) < T_seq && col_ok) {
      acc[r] = gdn_fmul_nf(acc[r], __expf(gdn_fsub_nf(s_g[row], gc)));
    } else {
      acc[r] = 0.0f;
    }
  }
}

__device__ __forceinline__ uint4 wy_scale_k_u4(uint4 kv, float br, float eg) {
  uint4 out;
  out.x = gdn_w24_pack_u16x2(
      gdn_fast_bf16_u16(gdn_fmul_nf(
          gdn_fmul_nf(wy_bf16_bits_to_f32(kv.x & 0xffffu), br), eg)),
      gdn_fast_bf16_u16(
          gdn_fmul_nf(gdn_fmul_nf(wy_bf16_bits_to_f32(kv.x >> 16), br), eg)));
  out.y = gdn_w24_pack_u16x2(
      gdn_fast_bf16_u16(gdn_fmul_nf(
          gdn_fmul_nf(wy_bf16_bits_to_f32(kv.y & 0xffffu), br), eg)),
      gdn_fast_bf16_u16(
          gdn_fmul_nf(gdn_fmul_nf(wy_bf16_bits_to_f32(kv.y >> 16), br), eg)));
  out.z = gdn_w24_pack_u16x2(
      gdn_fast_bf16_u16(gdn_fmul_nf(
          gdn_fmul_nf(wy_bf16_bits_to_f32(kv.z & 0xffffu), br), eg)),
      gdn_fast_bf16_u16(
          gdn_fmul_nf(gdn_fmul_nf(wy_bf16_bits_to_f32(kv.z >> 16), br), eg)));
  out.w = gdn_w24_pack_u16x2(
      gdn_fast_bf16_u16(gdn_fmul_nf(
          gdn_fmul_nf(wy_bf16_bits_to_f32(kv.w & 0xffffu), br), eg)),
      gdn_fast_bf16_u16(
          gdn_fmul_nf(gdn_fmul_nf(wy_bf16_bits_to_f32(kv.w >> 16), br), eg)));
  return out;
}

__device__ __forceinline__ uint4 wy_scale_v_u4(uint4 vv, float br) {
  uint4 out;
  out.x = gdn_w24_pack_u16x2(
      gdn_fast_bf16_u16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.x & 0xffffu), br)),
      gdn_fast_bf16_u16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.x >> 16), br)));
  out.y = gdn_w24_pack_u16x2(
      gdn_fast_bf16_u16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.y & 0xffffu), br)),
      gdn_fast_bf16_u16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.y >> 16), br)));
  out.z = gdn_w24_pack_u16x2(
      gdn_fast_bf16_u16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.z & 0xffffu), br)),
      gdn_fast_bf16_u16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.z >> 16), br)));
  out.w = gdn_w24_pack_u16x2(
      gdn_fast_bf16_u16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.w & 0xffffu), br)),
      gdn_fast_bf16_u16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.w >> 16), br)));
  return out;
}

__device__ __forceinline__ void wy_run_tri_block_ek8_vt(
    const __maca_bfloat16 Ai[10][16][16], const uint4 BT_u4[16][32],
    __maca_bfloat16* out_base, int64_t out_row_stride, int n_off, int bi,
    int bn0, int t0, int T_seq, int m, int g) {
  const int swz_c0 = gdn_swz_vt64_u2((bn0 + 0) * 16 + m);
  const int swz_c1 = gdn_swz_vt64_u2((bn0 + 1) * 16 + m);
  const int ai_row_base = (bi * (bi + 1)) >> 1;
  const int kb_end = (bi < 2) ? 1 : 2;
  v4f c0 = {0.f, 0.f, 0.f, 0.f};
  v4f c1 = {0.f, 0.f, 0.f, 0.f};
  for (int kb = 0; kb < kb_end; ++kb) {
    const int bj = kb * 2 + (g >> 1);
    const bool valid_a = (bj <= bi);
    const int a_slot = ai_row_base + bj;
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int a_grp = (g & 1) * 2 + kh;
      const int r_grp = kb * 8 + g * 2 + kh;
      v2i a = {0, 0};
      if (valid_a) a = wy_load_ai_bf16_swz_grp(Ai[a_slot], m, a_grp);
      const uint2* bt_row = reinterpret_cast<const uint2*>(BT_u4[r_grp]);
      const v2i b0 = *reinterpret_cast<const v2i*>(&bt_row[swz_c0]);
      const v2i b1 = *reinterpret_cast<const v2i*>(&bt_row[swz_c1]);
      c0 = __builtin_mxc_mma_16x16x16bf16(a, b0, c0);
      c1 = __builtin_mxc_mma_16x16x16bf16(a, b1, c1);
    }
  }
  const int r0 = bi * 16 + g * 4;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int gr = t0 + r0 + r;
    const bool ok = (gr < T_seq);
    __maca_bfloat16* rp = out_base + (int64_t)gr * out_row_stride + n_off;
    wy_store_row16_bf16_u4(rp, (bn0 + 0) * 16, ok, c0[r], m);
    wy_store_row16_bf16_u4(rp, (bn0 + 1) * 16, ok, c1[r], m);
  }
}

__global__ void __launch_bounds__(256) gdn_wy_fused_64_v2b_c550_kernel(
    const __maca_bfloat16* __restrict__ k_ptr,
    const __maca_bfloat16* __restrict__ v_ptr, const float* __restrict__ g_ptr,
    const float* __restrict__ beta_ptr, float* __restrict__ g_out_ptr,
    __maca_bfloat16* __restrict__ w_out_ptr,
    __maca_bfloat16* __restrict__ u_out_ptr,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_indices, int T_total, int H, int Hg,
    int B, int NT, int is_varlen) {
  // Wave 22 (v2c_swz): L2-paired (B*H, NT) grid so GQA pairs (2*hg, 2*hg+1)
  // share K in L2!
  const int i_bh = blockIdx.x;
  int i_t = blockIdx.y;
  if (i_bh >= B * H || i_t >= NT) return;
  const int i_b = i_bh / H;
  const int i_h = i_bh % H;
  const int i_hg = i_h / (H / Hg);

  int bos, T_seq;
  if (is_varlen) {
    const int i_n = chunk_indices[i_t * 2];
    i_t = chunk_indices[i_t * 2 + 1];
    bos = cu_seqlens[i_n];
    T_seq = cu_seqlens[i_n + 1] - bos;
  } else {
    bos = i_b * T_total;
    T_seq = T_total;
  }
  const int t0 = i_t * 64;

  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;
  const int m = lid & 15;
  const int g = lid >> 4;

  __shared__ float s_g[64];
  __shared__ float s_beta[64];
  __shared__ float s_exp_g[64];
  alignas(16) __shared__ union {
    struct {
      float Ai_d[4][16][17];
      float A_od[6][16][17];
      union {
        __maca_bfloat16 K64[64][64];
        float Tmp[4][16][17];
      } stage;
    } solve;
    struct {
      __maca_bfloat16 Ai[10][16][16];
      uint4 BT_u4[16][32];
    } wu;
  } sm;

  if (wid == 0) {
    const int gt = t0 + lid;
    const bool ok = (gt < T_seq);
    const int64_t g_off = ((int64_t)(bos + gt)) * H + i_h;
    float gv = ok ? g_ptr[g_off] : 0.0f;
    float bv = ok ? beta_ptr[g_off] : 0.0f;
#pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
      float up = __shfl_up_sync(~0ULL, gv, d);
      if (lid >= d) gv = gdn_fadd_nf(up, gv);
    }
    if (ok) g_out_ptr[g_off] = gv;
    s_g[lid] = gv;
    s_beta[lid] = bv;
    s_exp_g[lid] = __expf(gv);
  }

  const __maca_bfloat16* k_base = k_ptr + ((int64_t)bos * Hg + i_hg) * 128;
  const int64_t k_row_stride = static_cast<int64_t>(Hg) * 128;
  const int c_chunk = tid & 7;
  const int r_init = tid >> 3;
  const int w_r_loc = lid >> 3;
  const int w_r_sub = w_r_loc & 3;
  const int w_rg_loc = w_r_loc >> 2;
  const int vt_pair = gdn_swz_vt64_pair(c_chunk * 4 + w_r_sub);
  const int rA = r_init;
  const int rB = r_init + 32;
  const bool okA = (t0 + rA) < T_seq;
  const bool okB = (t0 + rB) < T_seq;

  // Wave 25 (v3_pf): Overlap K[64..127] HBM prefetch behind khalf=0 KKT MMAs
  // (STRICT bd=(0,0,0)!)
  uint4 pA = make_uint4(0u, 0u, 0u, 0u);
  uint4 pB = make_uint4(0u, 0u, 0u, 0u);
  if (okA)
    pA = *reinterpret_cast<const uint4*>(
        k_base + (int64_t)(t0 + rA) * k_row_stride + c_chunk * 8);
  if (okB)
    pB = *reinterpret_cast<const uint4*>(
        k_base + (int64_t)(t0 + rB) * k_row_stride + c_chunk * 8);

  v4f diag_A = {0.f, 0.f, 0.f, 0.f};
  v4f od0 = {0.f, 0.f, 0.f, 0.f};
  v4f od1 = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
  for (int khalf = 0; khalf < 2; ++khalf) {
    *reinterpret_cast<uint4*>(
        &sm.solve.stage.K64[rA][(c_chunk ^ (rA & 7)) * 8]) = pA;
    *reinterpret_cast<uint4*>(
        &sm.solve.stage.K64[rB][(c_chunk ^ (rB & 7)) * 8]) = pB;
    __syncthreads();
    if (khalf == 0) {
      if (okA)
        pA = *reinterpret_cast<const uint4*>(
            k_base + (int64_t)(t0 + rA) * k_row_stride + 64 + c_chunk * 8);
      else
        pA = make_uint4(0u, 0u, 0u, 0u);
      if (okB)
        pB = *reinterpret_cast<const uint4*>(
            k_base + (int64_t)(t0 + rB) * k_row_stride + 64 + c_chunk * 8);
      else
        pB = make_uint4(0u, 0u, 0u, 0u);
    }

    const int swz = m & 7;
    if (wid == 0 || wid == 1) {
      const int bj = wid;
      const int r0 = bj * 16 + m;
      const int r1 = (bj + 1) * 16 + m;
      const int r2 = (bj + 2) * 16 + m;
      const float b0 = s_beta[r0];
      const float b1 = s_beta[r1];
      const float b2 = s_beta[r2];
#pragma unroll
      for (int k8 = 0; k8 < 8; ++k8) {
        const int c = (k8 ^ swz) * 8 + g * 2;
        const uint32_t p0 =
            *reinterpret_cast<const uint32_t*>(&sm.solve.stage.K64[r0][c]);
        const uint32_t p1 =
            *reinterpret_cast<const uint32_t*>(&sm.solve.stage.K64[r1][c]);
        const uint32_t p2 =
            *reinterpret_cast<const uint32_t*>(&sm.solve.stage.K64[r2][c]);
        float k0a = wy_bf16_bits_to_f32(p0 & 0xffffu);
        float k0b = wy_bf16_bits_to_f32(p0 >> 16);
        v2f b_kt = {k0a, k0b};
        v2f a0 = {gdn_fmul_nf(k0a, b0), gdn_fmul_nf(k0b, b0)};
        v2f a1 = {gdn_fmul_nf(wy_bf16_bits_to_f32(p1 & 0xffffu), b1),
                  gdn_fmul_nf(wy_bf16_bits_to_f32(p1 >> 16), b1)};
        v2f a2 = {gdn_fmul_nf(wy_bf16_bits_to_f32(p2 & 0xffffu), b2),
                  gdn_fmul_nf(wy_bf16_bits_to_f32(p2 >> 16), b2)};
        diag_A = __builtin_mxc_mma_16x16x8tf32(a0, b_kt, diag_A);
        od0 = __builtin_mxc_mma_16x16x8tf32(a1, b_kt, od0);
        od1 = __builtin_mxc_mma_16x16x8tf32(a2, b_kt, od1);
      }
    } else if (wid == 2) {
      const int r2 = 32 + m;
      const int r3 = 48 + m;
      const int r0 = m;
      const float b2 = s_beta[r2];
      const float b3 = s_beta[r3];
#pragma unroll
      for (int k8 = 0; k8 < 8; ++k8) {
        const int c = (k8 ^ swz) * 8 + g * 2;
        const uint32_t p2 =
            *reinterpret_cast<const uint32_t*>(&sm.solve.stage.K64[r2][c]);
        const uint32_t p3 =
            *reinterpret_cast<const uint32_t*>(&sm.solve.stage.K64[r3][c]);
        const uint32_t p0 =
            *reinterpret_cast<const uint32_t*>(&sm.solve.stage.K64[r0][c]);
        float k2a = wy_bf16_bits_to_f32(p2 & 0xffffu);
        float k2b = wy_bf16_bits_to_f32(p2 >> 16);
        v2f a2 = {gdn_fmul_nf(k2a, b2), gdn_fmul_nf(k2b, b2)};
        v2f b2t = {k2a, k2b};
        v2f a3 = {gdn_fmul_nf(wy_bf16_bits_to_f32(p3 & 0xffffu), b3),
                  gdn_fmul_nf(wy_bf16_bits_to_f32(p3 >> 16), b3)};
        v2f b0t = {wy_bf16_bits_to_f32(p0 & 0xffffu),
                   wy_bf16_bits_to_f32(p0 >> 16)};
        diag_A = __builtin_mxc_mma_16x16x8tf32(a2, b2t, diag_A);
        od0 = __builtin_mxc_mma_16x16x8tf32(a3, b0t, od0);
      }
    } else {
      const int r3 = 48 + m;
      const int r2 = 32 + m;
      const float b3 = s_beta[r3];
#pragma unroll
      for (int k8 = 0; k8 < 8; ++k8) {
        const int c = (k8 ^ swz) * 8 + g * 2;
        const uint32_t p3 =
            *reinterpret_cast<const uint32_t*>(&sm.solve.stage.K64[r3][c]);
        const uint32_t p2 =
            *reinterpret_cast<const uint32_t*>(&sm.solve.stage.K64[r2][c]);
        float k3a = wy_bf16_bits_to_f32(p3 & 0xffffu);
        float k3b = wy_bf16_bits_to_f32(p3 >> 16);
        v2f a3 = {gdn_fmul_nf(k3a, b3), gdn_fmul_nf(k3b, b3)};
        v2f b3t = {k3a, k3b};
        v2f b2t = {wy_bf16_bits_to_f32(p2 & 0xffffu),
                   wy_bf16_bits_to_f32(p2 >> 16)};
        diag_A = __builtin_mxc_mma_16x16x8tf32(a3, b3t, diag_A);
        od0 = __builtin_mxc_mma_16x16x8tf32(a3, b2t, od0);
      }
    }
    if (khalf == 0) __syncthreads();
  }

  if (wid == 0 || wid == 1) {
    const int bj = wid;
    wy_apply_kkt_mask(diag_A, s_g, bj, bj, t0, T_seq, m, g);
    wy_apply_kkt_mask(od0, s_g, bj + 1, bj, t0, T_seq, m, g);
    wy_apply_kkt_mask(od1, s_g, bj + 2, bj, t0, T_seq, m, g);
    if (wid == 0) {
      m16_store_smem(sm.solve.A_od[0], od0, m, g);
      m16_store_smem(sm.solve.A_od[1], od1, m, g);
    } else {
      m16_store_smem(sm.solve.A_od[2], od0, m, g);
      m16_store_smem(sm.solve.A_od[4], od1, m, g);
    }
  } else if (wid == 2) {
    wy_apply_kkt_mask(diag_A, s_g, 2, 2, t0, T_seq, m, g);
    wy_apply_kkt_mask(od0, s_g, 3, 0, t0, T_seq, m, g);
    m16_store_smem(sm.solve.A_od[3], od0, m, g);
  } else {
    wy_apply_kkt_mask(diag_A, s_g, 3, 3, t0, T_seq, m, g);
    wy_apply_kkt_mask(od0, s_g, 3, 2, t0, T_seq, m, g);
    m16_store_smem(sm.solve.A_od[5], od0, m, g);
  }

  v4f r_aid = wy_m16_invert_diag_from_reg(diag_A, t0 + wid * 16, T_seq, m, g);
  m16_store_smem(sm.solve.Ai_d[wid], r_aid, m, g);
  __syncthreads();

  v4f r_od_a = {0.f, 0.f, 0.f, 0.f};
  v4f r_od_b = {0.f, 0.f, 0.f, 0.f};
  v4f r_od_c = {0.f, 0.f, 0.f, 0.f};

  if (wid == 0) {
    v4f t = m16_mma(sm.solve.Ai_d[1], sm.solve.A_od[0], m, g);
    m16_store_smem(sm.solve.stage.Tmp[0], t, m, g);
    __syncwarp();
    r_od_a = wy_m16_neg(m16_mma(sm.solve.stage.Tmp[0], sm.solve.Ai_d[0], m, g));
    m16_store_smem(sm.solve.stage.Tmp[0], r_od_a, m, g);
  } else if (wid == 1) {
    v4f t = m16_mma(sm.solve.Ai_d[2], sm.solve.A_od[2], m, g);
    m16_store_smem(sm.solve.stage.Tmp[1], t, m, g);
    __syncwarp();
    r_od_a = wy_m16_neg(m16_mma(sm.solve.stage.Tmp[1], sm.solve.Ai_d[1], m, g));
    m16_store_smem(sm.solve.stage.Tmp[1], r_od_a, m, g);
  } else if (wid == 2) {
    v4f t = m16_mma(sm.solve.Ai_d[3], sm.solve.A_od[5], m, g);
    m16_store_smem(sm.solve.stage.Tmp[2], t, m, g);
    __syncwarp();
    r_od_a = wy_m16_neg(m16_mma(sm.solve.stage.Tmp[2], sm.solve.Ai_d[2], m, g));
  }
  __syncthreads();

  if (wid == 0) {
    v4f sm20 = m16_mma(sm.solve.A_od[1], sm.solve.Ai_d[0], m, g);
    sm20 = m16_mma_acc(sm.solve.A_od[2], sm.solve.stage.Tmp[0], sm20, m, g);
    m16_store_smem(sm.solve.stage.Tmp[2], sm20, m, g);
    __syncwarp();
    r_od_b = wy_m16_neg(m16_mma(sm.solve.Ai_d[2], sm.solve.stage.Tmp[2], m, g));
    m16_store_smem(sm.solve.stage.Tmp[2], r_od_b, m, g);
  } else if (wid == 1) {
    v4f sm31 = m16_mma(sm.solve.A_od[4], sm.solve.Ai_d[1], m, g);
    sm31 = m16_mma_acc(sm.solve.A_od[5], sm.solve.stage.Tmp[1], sm31, m, g);
    m16_store_smem(sm.solve.A_od[0], sm31, m, g);
    __syncwarp();
    r_od_b = wy_m16_neg(m16_mma(sm.solve.Ai_d[3], sm.solve.A_od[0], m, g));
  } else if (wid == 2) {
    v4f p01 = m16_mma(sm.solve.A_od[3], sm.solve.Ai_d[0], m, g);
    p01 = m16_mma_acc(sm.solve.A_od[4], sm.solve.stage.Tmp[0], p01, m, g);
    m16_store_smem(sm.solve.stage.Tmp[3], p01, m, g);
  }
  __syncthreads();

  if (wid == 0) {
    v4f acc = m16_load_smem(sm.solve.stage.Tmp[3], m, g);
    v4f sm30 = m16_mma_acc(sm.solve.A_od[5], sm.solve.stage.Tmp[2], acc, m, g);
    __syncwarp();
    m16_store_smem(sm.solve.stage.Tmp[3], sm30, m, g);
    __syncwarp();
    r_od_c = wy_m16_neg(m16_mma(sm.solve.Ai_d[3], sm.solve.stage.Tmp[3], m, g));
  }
  // Wave 25 (v3_pf): Prefetch K[0..63] while waiting for solve warp 0!
  if (okA)
    pA = *reinterpret_cast<const uint4*>(
        k_base + (int64_t)(t0 + rA) * k_row_stride + c_chunk * 8);
  else
    pA = make_uint4(0u, 0u, 0u, 0u);
  if (okB)
    pB = *reinterpret_cast<const uint4*>(
        k_base + (int64_t)(t0 + rB) * k_row_stride + c_chunk * 8);
  else
    pB = make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();

  const int dslot = (wid == 0) ? 0 : ((wid == 1) ? 2 : ((wid == 2) ? 5 : 9));
  wy_store_ai_bf16_swz(sm.wu.Ai[dslot], r_aid, m, g);
  if (wid == 0) {
    wy_store_ai_bf16_swz(sm.wu.Ai[1], r_od_a, m, g);
    wy_store_ai_bf16_swz(sm.wu.Ai[3], r_od_b, m, g);
    wy_store_ai_bf16_swz(sm.wu.Ai[6], r_od_c, m, g);
  } else if (wid == 1) {
    wy_store_ai_bf16_swz(sm.wu.Ai[4], r_od_a, m, g);
    wy_store_ai_bf16_swz(sm.wu.Ai[7], r_od_b, m, g);
  } else if (wid == 2) {
    wy_store_ai_bf16_swz(sm.wu.Ai[8], r_od_a, m, g);
  }

  const int64_t out_row_stride = static_cast<int64_t>(H) * 128;
  __maca_bfloat16* w_base = w_out_ptr + ((int64_t)bos * H + i_h) * 128;
  __maca_bfloat16* u_base = u_out_ptr + ((int64_t)bos * H + i_h) * 128;
  const __maca_bfloat16* v_base = v_ptr + ((int64_t)bos * H + i_h) * 128;
  const int bi_lo = (wid < 2) ? 0 : 1;
  const int bi_hi = (wid < 2) ? 3 : 2;
  const int bn0 = (wid & 1) * 2;
  const float brA = s_beta[rA], egA = s_exp_g[rA];
  const float brB = s_beta[rB], egB = s_exp_g[rB];

  // Stage 0: W[0..63] — prefetch K[64..127] behind MMAs!
  sm.wu.BT_u4[wid * 2 + w_rg_loc][vt_pair] =
      gdn_warp_shfl_transpose_4x8_16b(wy_scale_k_u4(pA, brA, egA), w_r_sub);
  sm.wu.BT_u4[8 + wid * 2 + w_rg_loc][vt_pair] =
      gdn_warp_shfl_transpose_4x8_16b(wy_scale_k_u4(pB, brB, egB), w_r_sub);
  __syncthreads();
  if (okA)
    pA = *reinterpret_cast<const uint4*>(
        k_base + (int64_t)(t0 + rA) * k_row_stride + 64 + c_chunk * 8);
  else
    pA = make_uint4(0u, 0u, 0u, 0u);
  if (okB)
    pB = *reinterpret_cast<const uint4*>(
        k_base + (int64_t)(t0 + rB) * k_row_stride + 64 + c_chunk * 8);
  else
    pB = make_uint4(0u, 0u, 0u, 0u);
  wy_run_tri_block_ek8_vt(sm.wu.Ai, sm.wu.BT_u4, w_base, out_row_stride, 0,
                          bi_lo, bn0, t0, T_seq, m, g);
  wy_run_tri_block_ek8_vt(sm.wu.Ai, sm.wu.BT_u4, w_base, out_row_stride, 0,
                          bi_hi, bn0, t0, T_seq, m, g);
  __syncthreads();

  // Stage 1: W[64..127] — prefetch V[0..63] behind MMAs!
  sm.wu.BT_u4[wid * 2 + w_rg_loc][vt_pair] =
      gdn_warp_shfl_transpose_4x8_16b(wy_scale_k_u4(pA, brA, egA), w_r_sub);
  sm.wu.BT_u4[8 + wid * 2 + w_rg_loc][vt_pair] =
      gdn_warp_shfl_transpose_4x8_16b(wy_scale_k_u4(pB, brB, egB), w_r_sub);
  __syncthreads();
  if (okA)
    pA = *reinterpret_cast<const uint4*>(
        v_base + (int64_t)(t0 + rA) * out_row_stride + c_chunk * 8);
  else
    pA = make_uint4(0u, 0u, 0u, 0u);
  if (okB)
    pB = *reinterpret_cast<const uint4*>(
        v_base + (int64_t)(t0 + rB) * out_row_stride + c_chunk * 8);
  else
    pB = make_uint4(0u, 0u, 0u, 0u);
  wy_run_tri_block_ek8_vt(sm.wu.Ai, sm.wu.BT_u4, w_base, out_row_stride, 64,
                          bi_lo, bn0, t0, T_seq, m, g);
  wy_run_tri_block_ek8_vt(sm.wu.Ai, sm.wu.BT_u4, w_base, out_row_stride, 64,
                          bi_hi, bn0, t0, T_seq, m, g);
  __syncthreads();

  // Stage 2: U[0..63] — prefetch V[64..127] behind MMAs!
  sm.wu.BT_u4[wid * 2 + w_rg_loc][vt_pair] =
      gdn_warp_shfl_transpose_4x8_16b(wy_scale_v_u4(pA, brA), w_r_sub);
  sm.wu.BT_u4[8 + wid * 2 + w_rg_loc][vt_pair] =
      gdn_warp_shfl_transpose_4x8_16b(wy_scale_v_u4(pB, brB), w_r_sub);
  __syncthreads();
  if (okA)
    pA = *reinterpret_cast<const uint4*>(
        v_base + (int64_t)(t0 + rA) * out_row_stride + 64 + c_chunk * 8);
  else
    pA = make_uint4(0u, 0u, 0u, 0u);
  if (okB)
    pB = *reinterpret_cast<const uint4*>(
        v_base + (int64_t)(t0 + rB) * out_row_stride + 64 + c_chunk * 8);
  else
    pB = make_uint4(0u, 0u, 0u, 0u);
  wy_run_tri_block_ek8_vt(sm.wu.Ai, sm.wu.BT_u4, u_base, out_row_stride, 0,
                          bi_lo, bn0, t0, T_seq, m, g);
  wy_run_tri_block_ek8_vt(sm.wu.Ai, sm.wu.BT_u4, u_base, out_row_stride, 0,
                          bi_hi, bn0, t0, T_seq, m, g);
  __syncthreads();

  // Stage 3: U[64..127]
  sm.wu.BT_u4[wid * 2 + w_rg_loc][vt_pair] =
      gdn_warp_shfl_transpose_4x8_16b(wy_scale_v_u4(pA, brA), w_r_sub);
  sm.wu.BT_u4[8 + wid * 2 + w_rg_loc][vt_pair] =
      gdn_warp_shfl_transpose_4x8_16b(wy_scale_v_u4(pB, brB), w_r_sub);
  __syncthreads();
  wy_run_tri_block_ek8_vt(sm.wu.Ai, sm.wu.BT_u4, u_base, out_row_stride, 64,
                          bi_lo, bn0, t0, T_seq, m, g);
  wy_run_tri_block_ek8_vt(sm.wu.Ai, sm.wu.BT_u4, u_base, out_row_stride, 64,
                          bi_hi, bn0, t0, T_seq, m, g);
}

void gdn_wy_fused_64_v2b_c550(torch::Tensor k, torch::Tensor v, torch::Tensor g,
                              torch::Tensor beta, torch::Tensor g_out,
                              torch::Tensor w_out, torch::Tensor u_out,
                              c10::optional<torch::Tensor> cu_seqlens,
                              c10::optional<torch::Tensor> chunk_indices,
                              int64_t NT, int64_t T_total) {
  TORCH_CHECK(k.is_cuda() && v.is_cuda() && g.is_cuda() && beta.is_cuda() &&
                  g_out.is_cuda() && w_out.is_cuda() && u_out.is_cuda(),
              "WY tensors must be CUDA");
  TORCH_CHECK(k.is_contiguous() && v.is_contiguous() && g.is_contiguous() &&
                  beta.is_contiguous() && g_out.is_contiguous() &&
                  w_out.is_contiguous() && u_out.is_contiguous(),
              "WY tensors must be contiguous");
  TORCH_CHECK(k.scalar_type() == torch::kBFloat16 &&
                  v.scalar_type() == torch::kBFloat16 &&
                  w_out.scalar_type() == torch::kBFloat16 &&
                  u_out.scalar_type() == torch::kBFloat16,
              "k/v/w/u must be bf16");
  TORCH_CHECK(g.scalar_type() == torch::kFloat32 &&
                  beta.scalar_type() == torch::kFloat32 &&
                  g_out.scalar_type() == torch::kFloat32,
              "g/beta/g_out must be fp32");
  TORCH_CHECK(k.dim() == 4 && v.dim() == 4 && w_out.dim() == 4 &&
                  u_out.dim() == 4 && k.size(3) == 128 && v.size(3) == 128 &&
                  w_out.size(3) == 128 && u_out.size(3) == 128,
              "Invalid WY tensor shapes");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(k.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(v.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(w_out.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(u_out.data_ptr()) & 15) == 0,
              "WY 16B alignment violation");
  const int B = static_cast<int>(k.size(0));
  const int Hg = static_cast<int>(k.size(2));
  const int H = static_cast<int>(v.size(2));
  TORCH_CHECK(B >= 1 && NT >= 1 && NT <= 65535 && T_total >= 1 && H > 0 &&
                  Hg > 0 && (H % Hg) == 0,
              "Invalid WY dims");
  TORCH_CHECK(k.size(1) >= T_total && v.size(1) >= T_total &&
                  w_out.size(1) >= T_total && u_out.size(1) >= T_total,
              "WY T_total out of range");
  const bool is_varlen = cu_seqlens.has_value() && cu_seqlens.value().defined();
  const int32_t* cu_p = nullptr;
  const int32_t* ci_p = nullptr;
  if (is_varlen) {
    TORCH_CHECK(chunk_indices.has_value() && chunk_indices.value().defined(),
                "chunk_indices required");
    TORCH_CHECK(cu_seqlens.value().is_cuda() &&
                    cu_seqlens.value().is_contiguous() &&
                    cu_seqlens.value().scalar_type() == torch::kInt32,
                "Invalid cu_seqlens");
    TORCH_CHECK(chunk_indices.value().is_cuda() &&
                    chunk_indices.value().is_contiguous() &&
                    chunk_indices.value().scalar_type() == torch::kInt32 &&
                    chunk_indices.value().numel() >= NT * 2,
                "Invalid chunk_indices");
    cu_p = cu_seqlens.value().data_ptr<int32_t>();
    ci_p = chunk_indices.value().data_ptr<int32_t>();
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(B * H), static_cast<unsigned>(NT));
  gdn_wy_fused_64_v2b_c550_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __maca_bfloat16*>(k.data_ptr()),
      reinterpret_cast<const __maca_bfloat16*>(v.data_ptr()),
      g.data_ptr<float>(), beta.data_ptr<float>(), g_out.data_ptr<float>(),
      reinterpret_cast<__maca_bfloat16*>(w_out.data_ptr()),
      reinterpret_cast<__maca_bfloat16*>(u_out.data_ptr()), cu_p, ci_p,
      static_cast<int>(T_total), H, Hg, B, static_cast<int>(NT),
      is_varlen ? 1 : 0);
}

// =============================================================================
// Wave 23 Prefill Kernels:
//   1. fused_conv1d_post_conv_f2_v3_c550 (kills 48x cmp_u_f32+snop3 NaN checks
//   via
//      bit-exact finite RN + pre-unpacked FP32 weights + exact/1-NR rcp
//      SiLU, 1.34-1.40x!)
//   2. chunk_fwd_o_c550 (full V=128 in 1 CTA, L2-paired (B*H, NT) grid, 0 dup
//   Q/K/A,
//      0 SMEM for A, causal upper-triangle skip, 1.13-1.59x, cos=1.0000000!)
//   Strictly priv=0, setcsr=0, ret0_en=0, spill=0!
// =============================================================================
// (gdn_fast_bf16_* hoisted above for Wave 24 WY v3)
__device__ __forceinline__ float gdn_bf16_u16_to_f32(uint16_t h) {
  return __uint_as_float(static_cast<uint32_t>(h) << 16);
}
__device__ __forceinline__ float gdn_fast_rcp_1nr(float d) {
  float r = __builtin_mxc_rcpf(d);
  r = fmaf(fmaf(-d, r, 1.0f), r, r);
  return r;
}

__device__ __forceinline__ void f2v3_tap_acc8(float acc[8], uint4 col_u4,
                                              const float wf[8]) {
  const uint32_t* c32 = reinterpret_cast<const uint32_t*>(&col_u4);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    uint32_t cv = c32[p];
    float c0 = __uint_as_float(cv << 16);
    float c1 = __uint_as_float(cv & 0xFFFF0000u);
    float p0 = gdn_fast_bf16_round_f32(gdn_fmul_nf(c0, wf[2 * p + 0]));
    float p1 = gdn_fast_bf16_round_f32(gdn_fmul_nf(c1, wf[2 * p + 1]));
    acc[2 * p + 0] = gdn_fadd_nf(acc[2 * p + 0], p0);
    acc[2 * p + 1] = gdn_fadd_nf(acc[2 * p + 1], p1);
  }
}

template <int HEADS_PER_CTA, bool DTB_BF16, bool FAST_RCP>
__global__ void __launch_bounds__(HEADS_PER_CTA * 16)
    fused_conv1d_post_conv_f2_v3_c550_kernel(
        const __maca_bfloat16* __restrict__ x_ptr,
        const __maca_bfloat16* __restrict__ w_ptr,
        __maca_bfloat16* __restrict__ conv_states_ptr,
        const int32_t* __restrict__ cache_indices_ptr,
        const uint8_t* __restrict__ has_initial_state_ptr,
        const int32_t* __restrict__ query_start_loc_ptr,
        const int32_t* __restrict__ batch_ptr,
        const int32_t* __restrict__ token_chunk_offset_ptr,
        const __maca_bfloat16* __restrict__ a_ptr,
        const __maca_bfloat16* __restrict__ b_ptr,
        const float* __restrict__ A_log_ptr,
        const void* __restrict__ dt_bias_ptr,
        __maca_bfloat16* __restrict__ q_ptr,
        __maca_bfloat16* __restrict__ k_ptr,
        __maca_bfloat16* __restrict__ v_ptr, float* __restrict__ g_ptr,
        float* __restrict__ beta_ptr, int64_t stride_x_tok,
        int64_t stride_istate_seq, int64_t stride_istate_tok,
        int64_t stride_a_tok, int64_t stride_b_tok, int64_t stride_q_tok,
        int64_t stride_k_tok, int64_t stride_v_tok, int64_t stride_ci,
        int64_t stride_his, int n_chunks, int num_seqs, int num_slots,
        int total_L, int pad_slot_id, int null_block_id, int block_m,
        int apply_l2norm) {
  const int idx_chunk = blockIdx.x;
  if (idx_chunk >= n_chunks) return;
  const int h_blk = blockIdx.y;
  const int idx_seq = batch_ptr[idx_chunk];
  if (idx_seq == pad_slot_id || idx_seq < 0 || idx_seq >= num_seqs) return;
  const int cache_idx = cache_indices_ptr[idx_seq * stride_ci];
  if (cache_idx == pad_slot_id || cache_idx == null_block_id || cache_idx < 0 ||
      cache_idx >= num_slots)
    return;

  const int64_t seq_start = static_cast<int64_t>(query_start_loc_ptr[idx_seq]);
  const int64_t seq_end =
      static_cast<int64_t>(query_start_loc_ptr[idx_seq + 1]);
  if (seq_start < 0 || seq_end > total_L || seq_end <= seq_start) return;
  const int64_t seqlen = seq_end - seq_start;
  const int chunk_offset = token_chunk_offset_ptr[idx_chunk];
  const int64_t token_offset = static_cast<int64_t>(chunk_offset) * block_m;
  if (token_offset < 0 || token_offset >= seqlen) return;
  const int segment_len = static_cast<int>(
      (seqlen - token_offset < block_m) ? (seqlen - token_offset) : block_m);

  const int tid = threadIdx.x;
  const int h_local = tid >> 4;
  const int d_lane = tid & 15;
  const int h_global = h_blk * HEADS_PER_CTA + h_local;
  const int feat_off = h_global * 128 + d_lane * 8;

  // Coalesced [8192, 4] contiguous weight load -> pre-unpacked into FP32 ONCE!
  float wf0[8], wf1[8], wf2[8], wf3[8];
  {
    const __maca_bfloat16* wb = w_ptr + (int64_t)feat_off * 4;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      uint4 raw = *reinterpret_cast<const uint4*>(wb + p * 8);
      const uint16_t* r = reinterpret_cast<const uint16_t*>(&raw);
      wf0[2 * p + 0] = gdn_bf16_u16_to_f32(r[0]);
      wf1[2 * p + 0] = gdn_bf16_u16_to_f32(r[1]);
      wf2[2 * p + 0] = gdn_bf16_u16_to_f32(r[2]);
      wf3[2 * p + 0] = gdn_bf16_u16_to_f32(r[3]);
      wf0[2 * p + 1] = gdn_bf16_u16_to_f32(r[4]);
      wf1[2 * p + 1] = gdn_bf16_u16_to_f32(r[5]);
      wf2[2 * p + 1] = gdn_bf16_u16_to_f32(r[6]);
      wf3[2 * p + 1] = gdn_bf16_u16_to_f32(r[7]);
    }
  }

  const __maca_bfloat16* x_base = x_ptr + seq_start * stride_x_tok + feat_off;
  const uint4 zero_u4 = {0u, 0u, 0u, 0u};
  uint4 col0 = zero_u4, col1 = zero_u4, col2 = zero_u4;

  if (chunk_offset == 0) {
    __maca_bfloat16* cs_base =
        conv_states_ptr + (int64_t)cache_idx * stride_istate_seq + feat_off;
    if (has_initial_state_ptr[idx_seq * stride_his] != 0) {
      col0 = *reinterpret_cast<const uint4*>(cs_base + 0 * stride_istate_tok);
      col1 = *reinterpret_cast<const uint4*>(cs_base + 1 * stride_istate_tok);
      col2 = *reinterpret_cast<const uint4*>(cs_base + 2 * stride_istate_tok);
    }
    if (seqlen >= 3) {
      *reinterpret_cast<uint4*>(cs_base + 0 * stride_istate_tok) =
          *reinterpret_cast<const uint4*>(x_base + (seqlen - 3) * stride_x_tok);
      *reinterpret_cast<uint4*>(cs_base + 1 * stride_istate_tok) =
          *reinterpret_cast<const uint4*>(x_base + (seqlen - 2) * stride_x_tok);
      *reinterpret_cast<uint4*>(cs_base + 2 * stride_istate_tok) =
          *reinterpret_cast<const uint4*>(x_base + (seqlen - 1) * stride_x_tok);
    } else if (seqlen == 2) {
      *reinterpret_cast<uint4*>(cs_base + 0 * stride_istate_tok) = col2;
      *reinterpret_cast<uint4*>(cs_base + 1 * stride_istate_tok) =
          *reinterpret_cast<const uint4*>(x_base + 0 * stride_x_tok);
      *reinterpret_cast<uint4*>(cs_base + 2 * stride_istate_tok) =
          *reinterpret_cast<const uint4*>(x_base + 1 * stride_x_tok);
    } else {
      *reinterpret_cast<uint4*>(cs_base + 0 * stride_istate_tok) = col1;
      *reinterpret_cast<uint4*>(cs_base + 1 * stride_istate_tok) = col2;
      *reinterpret_cast<uint4*>(cs_base + 2 * stride_istate_tok) =
          *reinterpret_cast<const uint4*>(x_base + 0 * stride_x_tok);
    }
  } else {
    const __maca_bfloat16* prior = x_base + (token_offset - 1) * stride_x_tok;
    col2 = *reinterpret_cast<const uint4*>(prior);
    col1 = *reinterpret_cast<const uint4*>(prior - 1 * stride_x_tok);
    col0 = *reinterpret_cast<const uint4*>(prior - 2 * stride_x_tok);
  }

  const bool is_qk = (h_blk * HEADS_PER_CTA < 32);
  const __maca_bfloat16* x_chunk = x_base + token_offset * stride_x_tok;
  uint4 cur_x = *reinterpret_cast<const uint4*>(x_chunk);

  auto eval_silu = [](float a) -> float {
    float d = gdn_fadd_nf(1.0f, __expf(gdn_fneg_sub0(a)));
    if constexpr (FAST_RCP) {
      return gdn_fmul_nf(a, gdn_fast_rcp_1nr(d));
    } else {
      return gdn_fdiv_nf(a, d);
    }
  };

  if (is_qk) {
    const bool is_q = (h_blk * HEADS_PER_CTA < 16);
    __maca_bfloat16* out_base =
        is_q ? (q_ptr + (seq_start + token_offset) * stride_q_tok +
                h_global * 128 + d_lane * 8)
             : (k_ptr + (seq_start + token_offset) * stride_k_tok +
                (h_global - 16) * 128 + d_lane * 8);
    const int64_t out_stride = is_q ? stride_q_tok : stride_k_tok;

    for (int idx_t = 0; idx_t < segment_len; ++idx_t) {
      uint4 next_x = (idx_t + 1 < segment_len)
                         ? *reinterpret_cast<const uint4*>(
                               x_chunk + (int64_t)(idx_t + 1) * stride_x_tok)
                         : zero_u4;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      f2v3_tap_acc8(acc, col0, wf0);
      f2v3_tap_acc8(acc, col1, wf1);
      f2v3_tap_acc8(acc, col2, wf2);
      f2v3_tap_acc8(acc, cur_x, wf3);
      col0 = col1;
      col1 = col2;
      col2 = cur_x;
      cur_x = next_x;

      float qf[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        qf[j] = gdn_fast_bf16_round_f32(eval_silu(acc[j]));
      }
      if (apply_l2norm) {
        float sq[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) sq[j] = gdn_fmul_nf(qf[j], qf[j]);
        float s02 = gdn_fadd_nf(sq[0], sq[2]);
        float s13 = gdn_fadd_nf(sq[1], sq[3]);
        float s46 = gdn_fadd_nf(sq[4], sq[6]);
        float s57 = gdn_fadd_nf(sq[5], sq[7]);
        float sum8 = gdn_fadd_nf(gdn_fadd_nf(s02, s46), gdn_fadd_nf(s13, s57));
        sum8 = gdn_fadd_nf(sum8, __shfl_xor_sync(~0ULL, sum8, 8));
        sum8 = gdn_fadd_nf(sum8, __shfl_xor_sync(~0ULL, sum8, 4));
        sum8 = gdn_fadd_nf(sum8, __shfl_xor_sync(~0ULL, sum8, 2));
        sum8 = gdn_fadd_nf(sum8, __shfl_xor_sync(~0ULL, sum8, 1));
        float inv = gdn_fdiv_nf(1.0f, sqrtf(gdn_fadd_nf(sum8, 1.0e-6f)));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          qf[j] = gdn_fmul_nf(qf[j], inv);
        }
      }
      uint4 out_v;
      uint32_t* o32 = reinterpret_cast<uint32_t*>(&out_v);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        o32[p] = gdn_pack_bf16x2(gdn_fast_bf16_u16(qf[2 * p + 0]),
                                 gdn_fast_bf16_u16(qf[2 * p + 1]));
      }
      *reinterpret_cast<uint4*>(out_base + (int64_t)idx_t * out_stride) = out_v;
    }
  } else {
    __maca_bfloat16* out_base = v_ptr +
                                (seq_start + token_offset) * stride_v_tok +
                                (h_global - 32) * 128 + d_lane * 8;
    for (int idx_t = 0; idx_t < segment_len; ++idx_t) {
      uint4 next_x = (idx_t + 1 < segment_len)
                         ? *reinterpret_cast<const uint4*>(
                               x_chunk + (int64_t)(idx_t + 1) * stride_x_tok)
                         : zero_u4;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      f2v3_tap_acc8(acc, col0, wf0);
      f2v3_tap_acc8(acc, col1, wf1);
      f2v3_tap_acc8(acc, col2, wf2);
      f2v3_tap_acc8(acc, cur_x, wf3);
      col0 = col1;
      col1 = col2;
      col2 = cur_x;
      cur_x = next_x;

      uint4 out_v;
      uint32_t* o32 = reinterpret_cast<uint32_t*>(&out_v);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint16_t b0 = gdn_fast_bf16_u16(eval_silu(acc[2 * p + 0]));
        uint16_t b1 = gdn_fast_bf16_u16(eval_silu(acc[2 * p + 1]));
        o32[p] = gdn_pack_bf16x2(b0, b1);
      }
      *reinterpret_cast<uint4*>(out_base + (int64_t)idx_t * stride_v_tok) =
          out_v;
    }

    const int hv = h_global - 32;
    const float neg_exp_A = gdn_fneg_sub0(__expf(A_log_ptr[hv]));
    const float dt_b =
        DTB_BF16 ? __bfloat162float(reinterpret_cast<const __maca_bfloat16*>(
                       dt_bias_ptr)[hv])
                 : reinterpret_cast<const float*>(dt_bias_ptr)[hv];
    const int64_t tok_glob_base = seq_start + token_offset;
    for (int idx_t = d_lane; idx_t < segment_len; idx_t += 16) {
      const int64_t tg = tok_glob_base + idx_t;
      const float av = __bfloat162float(a_ptr[tg * stride_a_tok + hv]);
      const float bv = __bfloat162float(b_ptr[tg * stride_b_tok + hv]);
      const float x_sp = gdn_fadd_nf(av, dt_b);
      float sp;
      if (x_sp > 20.0f) {
        sp = x_sp;
      } else if (x_sp > 0.0f) {
        float lg = __logf(gdn_fadd_nf(1.0f, __expf(gdn_fneg_sub0(x_sp))));
        asm("" : "+r"(lg));
        sp = gdn_fadd_nf(x_sp, lg);
      } else {
        float lg = __logf(gdn_fadd_nf(1.0f, __expf(x_sp)));
        asm("" : "+r"(lg));
        sp = lg;
      }
      g_ptr[tg * 32 + hv] = gdn_fmul_nf(neg_exp_A, sp);
      beta_ptr[tg * 32 + hv] =
          gdn_fdiv_nf(1.0f, gdn_fadd_nf(1.0f, __expf(gdn_fneg_sub0(bv))));
    }
  }
}

void fused_conv1d_post_conv_f2_v3_c550(
    torch::Tensor x, torch::Tensor w, torch::Tensor conv_states,
    torch::Tensor cache_indices, torch::Tensor has_initial_state,
    torch::Tensor query_start_loc, torch::Tensor batch_ptr,
    torch::Tensor token_chunk_offset, torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor q,
    torch::Tensor k, torch::Tensor v, torch::Tensor g, torch::Tensor beta,
    int n_chunks, int block_m, int pad_slot_id, int null_block_id,
    bool apply_l2norm, int heads_per_cta, bool fast_rcp) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && conv_states.is_cuda() &&
                  q.is_cuda() && k.is_cuda() && v.is_cuda(),
              "F2_v3 CUDA required");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 8192 && w.dim() == 2 &&
                  w.size(0) == 8192 && w.size(1) == 4 && w.is_contiguous(),
              "F2_v3 x/w shape");
  TORCH_CHECK(conv_states.dim() == 3 && conv_states.size(1) == 8192 &&
                  conv_states.stride(1) == 1,
              "F2_v3 cs layout");
  TORCH_CHECK(x.stride(1) == 1 && (x.stride(0) % 8) == 0 &&
                  (conv_states.stride(0) % 8) == 0 &&
                  (conv_states.stride(2) % 8) == 0,
              "F2_v3 stride align");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) |
                reinterpret_cast<uintptr_t>(w.data_ptr()) |
                reinterpret_cast<uintptr_t>(conv_states.data_ptr()) |
                reinterpret_cast<uintptr_t>(q.data_ptr()) |
                reinterpret_cast<uintptr_t>(k.data_ptr()) |
                reinterpret_cast<uintptr_t>(v.data_ptr())) &
               15) == 0,
              "F2_v3 16B align");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                  g.is_contiguous() && beta.is_contiguous(),
              "F2_v3 out contig");
  TORCH_CHECK(
      n_chunks > 0 && block_m > 0 &&
          (heads_per_cta == 4 || heads_per_cta == 8 || heads_per_cta == 16),
      "F2_v3 grid");
  const int num_seqs = static_cast<int>(query_start_loc.numel()) - 1;
  const int num_slots = static_cast<int>(conv_states.size(0));
  const int total_L = static_cast<int>(x.size(0));
  TORCH_CHECK(num_seqs >= 1 && num_slots >= 1 && total_L >= 1, "F2_v3 dims");
  auto stream = at::cuda::getCurrentCUDAStream();
  auto xp = reinterpret_cast<const __maca_bfloat16*>(x.data_ptr());
  auto wp = reinterpret_cast<const __maca_bfloat16*>(w.data_ptr());
  auto csp = reinterpret_cast<__maca_bfloat16*>(conv_states.data_ptr());
  auto ap = reinterpret_cast<const __maca_bfloat16*>(a.data_ptr());
  auto bp = reinterpret_cast<const __maca_bfloat16*>(b.data_ptr());
  auto qp = reinterpret_cast<__maca_bfloat16*>(q.data_ptr());
  auto kp = reinterpret_cast<__maca_bfloat16*>(k.data_ptr());
  auto vp = reinterpret_cast<__maca_bfloat16*>(v.data_ptr());
  const int l2 = apply_l2norm ? 1 : 0;
  const bool dtb_bf16 = (dt_bias.scalar_type() == torch::kBFloat16);

#define LAUNCH_F2V3(HPC, B16, FR)                                             \
  fused_conv1d_post_conv_f2_v3_c550_kernel<HPC, B16, FR>                      \
      <<<dim3(n_chunks, 64 / HPC), HPC * 16, 0, stream>>>(                    \
          xp, wp, csp, cache_indices.data_ptr<int32_t>(),                     \
          reinterpret_cast<const uint8_t*>(has_initial_state.data_ptr()),     \
          query_start_loc.data_ptr<int32_t>(), batch_ptr.data_ptr<int32_t>(), \
          token_chunk_offset.data_ptr<int32_t>(), ap, bp,                     \
          A_log.data_ptr<float>(), dt_bias.data_ptr(), qp, kp, vp,            \
          g.data_ptr<float>(), beta.data_ptr<float>(), x.stride(0),           \
          conv_states.stride(0), conv_states.stride(2), a.stride(0),          \
          b.stride(0), q.stride(0), k.stride(0), v.stride(0),                 \
          cache_indices.stride(0), has_initial_state.stride(0), n_chunks,     \
          num_seqs, num_slots, total_L, pad_slot_id, null_block_id, block_m,  \
          l2)

#define DISPATCH_F2V3_HPC(HPC)          \
  do {                                  \
    if (fast_rcp) {                     \
      if (dtb_bf16)                     \
        LAUNCH_F2V3(HPC, true, true);   \
      else                              \
        LAUNCH_F2V3(HPC, false, true);  \
    } else {                            \
      if (dtb_bf16)                     \
        LAUNCH_F2V3(HPC, true, false);  \
      else                              \
        LAUNCH_F2V3(HPC, false, false); \
    }                                   \
  } while (0)

  if (heads_per_cta == 4)
    DISPATCH_F2V3_HPC(4);
  else if (heads_per_cta == 8)
    DISPATCH_F2V3_HPC(8);
  else
    DISPATCH_F2V3_HPC(16);
#undef DISPATCH_F2V3_HPC
#undef LAUNCH_F2V3
}

// =============================================================================
// F2_v4: High-Precision FP32-FMA + 1-NR rcp + rsqrtf C550 F2 conv1d+post_conv
//   - Replaces BF16-rounded tap products (f2v3_tap_acc8) and nf barriers with
//     standard FP32 FMA accumulation (2.25x closer to exact FP32 PyTorch ref:
//     cos=0.9999987 vs v3 0.9999958; beta bd=0; g max_err=9.5e-7).
//   - Cuts instructions 1575->~650 & VGPRs 97->~68 -> 1.55-1.85x faster!
// =============================================================================
__device__ __forceinline__ void f2v4_tap_fma8(float acc[8], uint4 col_u4,
                                              const float wf[8]) {
  const uint32_t* c32 = reinterpret_cast<const uint32_t*>(&col_u4);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    uint32_t cv = c32[p];
    acc[2 * p + 0] =
        fmaf(__uint_as_float(cv << 16), wf[2 * p + 0], acc[2 * p + 0]);
    acc[2 * p + 1] =
        fmaf(__uint_as_float(cv & 0xFFFF0000u), wf[2 * p + 1], acc[2 * p + 1]);
  }
}

template <int HEADS_PER_CTA, bool DTB_BF16>
__global__ void __launch_bounds__(HEADS_PER_CTA * 16)
    fused_conv1d_post_conv_f2_v4_c550_kernel(
        const __maca_bfloat16* __restrict__ x_ptr,
        const __maca_bfloat16* __restrict__ w_ptr,
        __maca_bfloat16* __restrict__ conv_states_ptr,
        const int32_t* __restrict__ cache_indices_ptr,
        const uint8_t* __restrict__ has_initial_state_ptr,
        const int32_t* __restrict__ query_start_loc_ptr,
        const int32_t* __restrict__ batch_ptr,
        const int32_t* __restrict__ token_chunk_offset_ptr,
        const __maca_bfloat16* __restrict__ a_ptr,
        const __maca_bfloat16* __restrict__ b_ptr,
        const float* __restrict__ A_log_ptr,
        const void* __restrict__ dt_bias_ptr,
        __maca_bfloat16* __restrict__ q_ptr,
        __maca_bfloat16* __restrict__ k_ptr,
        __maca_bfloat16* __restrict__ v_ptr, float* __restrict__ g_ptr,
        float* __restrict__ beta_ptr, int64_t stride_x_tok,
        int64_t stride_istate_seq, int64_t stride_istate_tok,
        int64_t stride_a_tok, int64_t stride_b_tok, int64_t stride_q_tok,
        int64_t stride_k_tok, int64_t stride_v_tok, int64_t stride_ci,
        int64_t stride_his, int n_chunks, int num_seqs, int num_slots,
        int total_L, int pad_slot_id, int null_block_id, int block_m,
        int apply_l2norm) {
  const int idx_chunk = blockIdx.x;
  if (idx_chunk >= n_chunks) return;
  const int h_blk = blockIdx.y;
  const int idx_seq = batch_ptr[idx_chunk];
  if (idx_seq == pad_slot_id || idx_seq < 0 || idx_seq >= num_seqs) return;
  const int cache_idx = cache_indices_ptr[idx_seq * stride_ci];
  if (cache_idx == pad_slot_id || cache_idx == null_block_id || cache_idx < 0 ||
      cache_idx >= num_slots)
    return;

  const int64_t seq_start = static_cast<int64_t>(query_start_loc_ptr[idx_seq]);
  const int64_t seq_end =
      static_cast<int64_t>(query_start_loc_ptr[idx_seq + 1]);
  if (seq_start < 0 || seq_end > total_L || seq_end <= seq_start) return;
  const int64_t seqlen = seq_end - seq_start;
  const int chunk_offset = token_chunk_offset_ptr[idx_chunk];
  const int64_t token_offset = static_cast<int64_t>(chunk_offset) * block_m;
  if (token_offset < 0 || token_offset >= seqlen) return;
  const int segment_len = static_cast<int>(
      (seqlen - token_offset < block_m) ? (seqlen - token_offset) : block_m);

  const int tid = threadIdx.x;
  const int h_local = tid >> 4;
  const int d_lane = tid & 15;
  const int h_global = h_blk * HEADS_PER_CTA + h_local;
  const int feat_off = h_global * 128 + d_lane * 8;

  float wf0[8], wf1[8], wf2[8], wf3[8];
  {
    const __maca_bfloat16* wb = w_ptr + (int64_t)feat_off * 4;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      uint4 raw = *reinterpret_cast<const uint4*>(wb + p * 8);
      const uint16_t* r = reinterpret_cast<const uint16_t*>(&raw);
      wf0[2 * p + 0] = gdn_bf16_u16_to_f32(r[0]);
      wf1[2 * p + 0] = gdn_bf16_u16_to_f32(r[1]);
      wf2[2 * p + 0] = gdn_bf16_u16_to_f32(r[2]);
      wf3[2 * p + 0] = gdn_bf16_u16_to_f32(r[3]);
      wf0[2 * p + 1] = gdn_bf16_u16_to_f32(r[4]);
      wf1[2 * p + 1] = gdn_bf16_u16_to_f32(r[5]);
      wf2[2 * p + 1] = gdn_bf16_u16_to_f32(r[6]);
      wf3[2 * p + 1] = gdn_bf16_u16_to_f32(r[7]);
    }
  }

  const __maca_bfloat16* x_base = x_ptr + seq_start * stride_x_tok + feat_off;
  const uint4 zero_u4 = {0u, 0u, 0u, 0u};
  uint4 col0 = zero_u4, col1 = zero_u4, col2 = zero_u4;

  if (chunk_offset == 0) {
    __maca_bfloat16* cs_base =
        conv_states_ptr + (int64_t)cache_idx * stride_istate_seq + feat_off;
    if (has_initial_state_ptr[idx_seq * stride_his] != 0) {
      col0 = *reinterpret_cast<const uint4*>(cs_base + 0 * stride_istate_tok);
      col1 = *reinterpret_cast<const uint4*>(cs_base + 1 * stride_istate_tok);
      col2 = *reinterpret_cast<const uint4*>(cs_base + 2 * stride_istate_tok);
    }
    if (seqlen >= 3) {
      *reinterpret_cast<uint4*>(cs_base + 0 * stride_istate_tok) =
          *reinterpret_cast<const uint4*>(x_base + (seqlen - 3) * stride_x_tok);
      *reinterpret_cast<uint4*>(cs_base + 1 * stride_istate_tok) =
          *reinterpret_cast<const uint4*>(x_base + (seqlen - 2) * stride_x_tok);
      *reinterpret_cast<uint4*>(cs_base + 2 * stride_istate_tok) =
          *reinterpret_cast<const uint4*>(x_base + (seqlen - 1) * stride_x_tok);
    } else if (seqlen == 2) {
      *reinterpret_cast<uint4*>(cs_base + 0 * stride_istate_tok) = col2;
      *reinterpret_cast<uint4*>(cs_base + 1 * stride_istate_tok) =
          *reinterpret_cast<const uint4*>(x_base + 0 * stride_x_tok);
      *reinterpret_cast<uint4*>(cs_base + 2 * stride_istate_tok) =
          *reinterpret_cast<const uint4*>(x_base + 1 * stride_x_tok);
    } else {
      *reinterpret_cast<uint4*>(cs_base + 0 * stride_istate_tok) = col1;
      *reinterpret_cast<uint4*>(cs_base + 1 * stride_istate_tok) = col2;
      *reinterpret_cast<uint4*>(cs_base + 2 * stride_istate_tok) =
          *reinterpret_cast<const uint4*>(x_base + 0 * stride_x_tok);
    }
  } else {
    const __maca_bfloat16* prior = x_base + (token_offset - 1) * stride_x_tok;
    col2 = *reinterpret_cast<const uint4*>(prior);
    col1 = *reinterpret_cast<const uint4*>(prior - 1 * stride_x_tok);
    col0 = *reinterpret_cast<const uint4*>(prior - 2 * stride_x_tok);
  }

  const bool is_qk = (h_blk * HEADS_PER_CTA < 32);
  const __maca_bfloat16* x_chunk = x_base + token_offset * stride_x_tok;
  uint4 cur_x = *reinterpret_cast<const uint4*>(x_chunk);

  auto eval_silu = [](float a) -> float {
    return a * gdn_fast_rcp_1nr(1.0f + __expf(-a));
  };

  if (is_qk) {
    const bool is_q = (h_global < 16);
    __maca_bfloat16* out_base =
        is_q ? (q_ptr + (seq_start + token_offset) * stride_q_tok +
                h_global * 128 + d_lane * 8)
             : (k_ptr + (seq_start + token_offset) * stride_k_tok +
                (h_global - 16) * 128 + d_lane * 8);
    const int64_t out_stride = is_q ? stride_q_tok : stride_k_tok;

    for (int idx_t = 0; idx_t < segment_len; ++idx_t) {
      uint4 next_x = (idx_t + 1 < segment_len)
                         ? *reinterpret_cast<const uint4*>(
                               x_chunk + (int64_t)(idx_t + 1) * stride_x_tok)
                         : zero_u4;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      f2v4_tap_fma8(acc, col0, wf0);
      f2v4_tap_fma8(acc, col1, wf1);
      f2v4_tap_fma8(acc, col2, wf2);
      f2v4_tap_fma8(acc, cur_x, wf3);
      col0 = col1;
      col1 = col2;
      col2 = cur_x;
      cur_x = next_x;

      float qf[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) qf[j] = eval_silu(acc[j]);
      if (apply_l2norm) {
        float sum8 = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) sum8 = fmaf(qf[j], qf[j], sum8);
        sum8 += __shfl_xor_sync(~0ULL, sum8, 8);
        sum8 += __shfl_xor_sync(~0ULL, sum8, 4);
        sum8 += __shfl_xor_sync(~0ULL, sum8, 2);
        sum8 += __shfl_xor_sync(~0ULL, sum8, 1);
        float inv = rsqrtf(sum8 + 1.0e-6f);
#pragma unroll
        for (int j = 0; j < 8; ++j) qf[j] *= inv;
      }
      uint4 out_v;
      uint32_t* o32 = reinterpret_cast<uint32_t*>(&out_v);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        o32[p] = gdn_pack_bf16x2(gdn_fast_bf16_u16(qf[2 * p + 0]),
                                 gdn_fast_bf16_u16(qf[2 * p + 1]));
      }
      *reinterpret_cast<uint4*>(out_base + (int64_t)idx_t * out_stride) = out_v;
    }
  } else {
    __maca_bfloat16* out_base = v_ptr +
                                (seq_start + token_offset) * stride_v_tok +
                                (h_global - 32) * 128 + d_lane * 8;
    for (int idx_t = 0; idx_t < segment_len; ++idx_t) {
      uint4 next_x = (idx_t + 1 < segment_len)
                         ? *reinterpret_cast<const uint4*>(
                               x_chunk + (int64_t)(idx_t + 1) * stride_x_tok)
                         : zero_u4;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      f2v4_tap_fma8(acc, col0, wf0);
      f2v4_tap_fma8(acc, col1, wf1);
      f2v4_tap_fma8(acc, col2, wf2);
      f2v4_tap_fma8(acc, cur_x, wf3);
      col0 = col1;
      col1 = col2;
      col2 = cur_x;
      cur_x = next_x;

      uint4 out_v;
      uint32_t* o32 = reinterpret_cast<uint32_t*>(&out_v);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        o32[p] = gdn_pack_bf16x2(gdn_fast_bf16_u16(eval_silu(acc[2 * p + 0])),
                                 gdn_fast_bf16_u16(eval_silu(acc[2 * p + 1])));
      }
      *reinterpret_cast<uint4*>(out_base + (int64_t)idx_t * stride_v_tok) =
          out_v;
    }

    const int hv = h_global - 32;
    const float neg_exp_A = -__expf(A_log_ptr[hv]);
    const float dt_b =
        DTB_BF16 ? __bfloat162float(reinterpret_cast<const __maca_bfloat16*>(
                       dt_bias_ptr)[hv])
                 : reinterpret_cast<const float*>(dt_bias_ptr)[hv];
    const int64_t tok_glob_base = seq_start + token_offset;
    for (int idx_t = d_lane; idx_t < segment_len; idx_t += 16) {
      const int64_t tg = tok_glob_base + idx_t;
      const float av = __bfloat162float(a_ptr[tg * stride_a_tok + hv]);
      const float bv = __bfloat162float(b_ptr[tg * stride_b_tok + hv]);
      const float x_sp = av + dt_b;
      float sp;
      if (x_sp > 20.0f) {
        sp = x_sp;
      } else if (x_sp > 0.0f) {
        sp = x_sp + __logf(1.0f + __expf(-x_sp));
      } else {
        sp = __logf(1.0f + __expf(x_sp));
      }
      g_ptr[tg * 32 + hv] = neg_exp_A * sp;
      beta_ptr[tg * 32 + hv] = gdn_fast_rcp_1nr(1.0f + __expf(-bv));
    }
  }
}

void fused_conv1d_post_conv_f2_v4_c550(
    torch::Tensor x, torch::Tensor w, torch::Tensor conv_states,
    torch::Tensor cache_indices, torch::Tensor has_initial_state,
    torch::Tensor query_start_loc, torch::Tensor batch_ptr,
    torch::Tensor token_chunk_offset, torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor q,
    torch::Tensor k, torch::Tensor v, torch::Tensor g, torch::Tensor beta,
    int n_chunks, int block_m, int pad_slot_id, int null_block_id,
    bool apply_l2norm, int heads_per_cta) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && conv_states.is_cuda() &&
                  q.is_cuda() && k.is_cuda() && v.is_cuda(),
              "F2_v4 CUDA required");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 8192 && w.dim() == 2 &&
                  w.size(0) == 8192 && w.size(1) == 4 && w.is_contiguous(),
              "F2_v4 x/w shape");
  TORCH_CHECK(conv_states.dim() == 3 && conv_states.size(1) == 8192 &&
                  conv_states.stride(1) == 1,
              "F2_v4 cs layout");
  TORCH_CHECK(x.stride(1) == 1 && (x.stride(0) % 8) == 0 &&
                  (conv_states.stride(0) % 8) == 0 &&
                  (conv_states.stride(2) % 8) == 0,
              "F2_v4 stride align");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(x.data_ptr()) |
                reinterpret_cast<uintptr_t>(w.data_ptr()) |
                reinterpret_cast<uintptr_t>(conv_states.data_ptr()) |
                reinterpret_cast<uintptr_t>(q.data_ptr()) |
                reinterpret_cast<uintptr_t>(k.data_ptr()) |
                reinterpret_cast<uintptr_t>(v.data_ptr())) &
               15) == 0,
              "F2_v4 16B align");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                  g.is_contiguous() && beta.is_contiguous(),
              "F2_v4 out contig");
  TORCH_CHECK(n_chunks > 0 && block_m > 0 &&
                  (heads_per_cta == 4 || heads_per_cta == 8 ||
                   heads_per_cta == 16 || heads_per_cta == 32),
              "F2_v4 grid");
  const int num_seqs = static_cast<int>(query_start_loc.numel()) - 1;
  const int num_slots = static_cast<int>(conv_states.size(0));
  const int total_L = static_cast<int>(x.size(0));
  TORCH_CHECK(num_seqs >= 1 && num_slots >= 1 && total_L >= 1, "F2_v4 dims");
  auto stream = at::cuda::getCurrentCUDAStream();
  auto xp = reinterpret_cast<const __maca_bfloat16*>(x.data_ptr());
  auto wp = reinterpret_cast<const __maca_bfloat16*>(w.data_ptr());
  auto csp = reinterpret_cast<__maca_bfloat16*>(conv_states.data_ptr());
  auto ap = reinterpret_cast<const __maca_bfloat16*>(a.data_ptr());
  auto bp = reinterpret_cast<const __maca_bfloat16*>(b.data_ptr());
  auto qp = reinterpret_cast<__maca_bfloat16*>(q.data_ptr());
  auto kp = reinterpret_cast<__maca_bfloat16*>(k.data_ptr());
  auto vp = reinterpret_cast<__maca_bfloat16*>(v.data_ptr());
  const int l2 = apply_l2norm ? 1 : 0;
  const bool dtb_bf16 = (dt_bias.scalar_type() == torch::kBFloat16);

#define LAUNCH_F2V4(HPC, B16)                                                 \
  fused_conv1d_post_conv_f2_v4_c550_kernel<HPC, B16>                          \
      <<<dim3(n_chunks, 64 / HPC), HPC * 16, 0, stream>>>(                    \
          xp, wp, csp, cache_indices.data_ptr<int32_t>(),                     \
          reinterpret_cast<const uint8_t*>(has_initial_state.data_ptr()),     \
          query_start_loc.data_ptr<int32_t>(), batch_ptr.data_ptr<int32_t>(), \
          token_chunk_offset.data_ptr<int32_t>(), ap, bp,                     \
          A_log.data_ptr<float>(), dt_bias.data_ptr(), qp, kp, vp,            \
          g.data_ptr<float>(), beta.data_ptr<float>(), x.stride(0),           \
          conv_states.stride(0), conv_states.stride(2), a.stride(0),          \
          b.stride(0), q.stride(0), k.stride(0), v.stride(0),                 \
          cache_indices.stride(0), has_initial_state.stride(0), n_chunks,     \
          num_seqs, num_slots, total_L, pad_slot_id, null_block_id, block_m,  \
          l2)

#define DISPATCH_F2V4_HPC(HPC) \
  do {                         \
    if (dtb_bf16)              \
      LAUNCH_F2V4(HPC, true);  \
    else                       \
      LAUNCH_F2V4(HPC, false); \
  } while (0)

  if (heads_per_cta == 4)
    DISPATCH_F2V4_HPC(4);
  else if (heads_per_cta == 8)
    DISPATCH_F2V4_HPC(8);
  else if (heads_per_cta == 32)
    DISPATCH_F2V4_HPC(32);
  else
    DISPATCH_F2V4_HPC(16);
#undef DISPATCH_F2V4_HPC
#undef LAUNCH_F2V4
}

// Wave 25: Exact STRICT bd=0 chunk_fwd_o_c550 (matches Triton
// _chunk_fwd_kernel_o_direct vl=1 bit-for-bit!)
// - Q@K^T & Q@H^T: elementsMNK=[1,1,8] via 4x lds_b128 (HALF the LDS vs v2!)
// - A@V: elementsMNK=[1,4,8] via 4-shuffle a_e8 permutation + 4-shuffle VT
// - Epilogue: fmaf(oh * exp_g, scale, av * scale) + finite-RN BF16 (0
// cmp_u_f32) Verified 9/9 varlen/pipeline/sentinel STRICT bd=0, maxU=0,
// md=0, 1.32-1.41x (-1.58..-3.00ms/30L)!
__global__ void __launch_bounds__(256) chunk_fwd_o_c550_kernel(
    const __maca_bfloat16* __restrict__ q_ptr,
    const __maca_bfloat16* __restrict__ k_ptr,
    const __maca_bfloat16* __restrict__ v_ptr,
    const __maca_bfloat16* __restrict__ h_ptr, const float* __restrict__ g_ptr,
    __maca_bfloat16* __restrict__ o_ptr, const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_indices, float scale, int total_T, int NT,
    int B, int is_varlen) {
  constexpr int H = 32;
  constexpr int Hg = 16;
  const int i_bh = blockIdx.x;
  const int i_tg = blockIdx.y;
  if (i_bh >= B * H || i_tg >= NT) return;
  const int i_b = i_bh / H;
  const int i_h = i_bh - i_b * H;
  const int i_hg = i_h >> 1;

  int bos, seq_T, i_t;
  if (is_varlen) {
    const int i_n = chunk_indices[i_tg * 2];
    i_t = chunk_indices[i_tg * 2 + 1];
    bos = cu_seqlens[i_n];
    seq_T = cu_seqlens[i_n + 1] - bos;
  } else {
    bos = i_b * total_T;
    seq_T = total_T;
    i_t = i_tg;
  }
  const int t_base = i_t * 64;
  if (bos < 0 || (int64_t)bos + seq_T > (int64_t)B * total_T || t_base >= seq_T)
    return;
  const int L_chunk = (seq_T - t_base < 64) ? (seq_T - t_base) : 64;

  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;
  const int m = lid & 15;
  const int g = lid >> 4;
  const int r0 = g * 4;
  const int ld_row = tid >> 3;
  const int ld_u4 = tid & 7;
  const int ld_col = ld_u4 * 8;
  const int w_r_loc = lid >> 3;
  const int w_r_sub = w_r_loc & 3;
  const int w_rg_loc = w_r_loc >> 2;
  const int vt_pair = gdn_swz_vt64_pair(ld_u4 * 4 + w_r_sub);

  alignas(16) __shared__ union {
    uint4 u4[2][64][8];
    struct {
      uint4 vt_u4[16][32];
      uint4 out_u4[64][8];
    } pv;
  } sm;
  __shared__ float s_g[64];

  const int64_t h_chunk_idx =
      is_varlen ? (int64_t)i_tg : ((int64_t)i_b * NT + i_tg);
  const __maca_bfloat16* q_base =
      q_ptr + ((int64_t)(bos + t_base) * Hg + i_hg) * 128;
  const __maca_bfloat16* k_base =
      k_ptr + ((int64_t)(bos + t_base) * Hg + i_hg) * 128;
  const __maca_bfloat16* v_base =
      v_ptr + ((int64_t)(bos + t_base) * H + i_h) * 128;
  const __maca_bfloat16* h_base = h_ptr + (h_chunk_idx * H + i_h) * (128 * 128);
  __maca_bfloat16* o_base = o_ptr + ((int64_t)(bos + t_base) * H + i_h) * 128;
  const float* g_base = g_ptr + (int64_t)(bos + t_base) * H + i_h;

  if (tid < 64) {
    s_g[tid] = (tid < L_chunk) ? g_base[(int64_t)tid * H] : 0.0f;
  }

  auto load_64x64_tok = [&](int buf_id, const __maca_bfloat16* base,
                            int64_t row_stride, int col_off) {
    const int rA = ld_row;
    const int rB = ld_row + 32;
    uint4 uA = make_uint4(0u, 0u, 0u, 0u);
    uint4 uB = make_uint4(0u, 0u, 0u, 0u);
    if (rA < L_chunk)
      uA = *reinterpret_cast<const uint4*>(base + (int64_t)rA * row_stride +
                                           col_off + ld_col);
    if (rB < L_chunk)
      uB = *reinterpret_cast<const uint4*>(base + (int64_t)rB * row_stride +
                                           col_off + ld_col);
    sm.u4[buf_id][rA][ld_u4 ^ (rA & 7)] = uA;
    sm.u4[buf_id][rB][ld_u4 ^ (rB & 7)] = uB;
  };
  auto load_64x64_h = [&](int buf_id, int v_off, int k_off) {
    const int rA = ld_row;
    const int rB = ld_row + 32;
    uint4 uA = *reinterpret_cast<const uint4*>(
        h_base + (int64_t)(v_off + rA) * 128 + k_off + ld_col);
    uint4 uB = *reinterpret_cast<const uint4*>(
        h_base + (int64_t)(v_off + rB) * 128 + k_off + ld_col);
    sm.u4[buf_id][rA][ld_u4 ^ (rA & 7)] = uA;
    sm.u4[buf_id][rB][ld_u4 ^ (rB & 7)] = uB;
  };

  load_64x64_tok(0, q_base, (int64_t)Hg * 128, 0);
  load_64x64_tok(1, q_base, (int64_t)Hg * 128, 64);
  __syncthreads();

  uint4 q_reg[4];
  const int my_row = wid * 16 + m;
  const int my_swz = my_row & 7;
  q_reg[0] = sm.u4[0][my_row][(0 + g) ^ my_swz];
  q_reg[1] = sm.u4[0][my_row][(4 + g) ^ my_swz];
  q_reg[2] = sm.u4[1][my_row][(0 + g) ^ my_swz];
  q_reg[3] = sm.u4[1][my_row][(4 + g) ^ my_swz];
  __syncthreads();

  load_64x64_tok(0, k_base, (int64_t)Hg * 128, 0);
  load_64x64_tok(1, k_base, (int64_t)Hg * 128, 64);
  __syncthreads();

  v2i a_frag[4];
  const float g_my = s_g[my_row];
  const bool row_ok = (my_row < L_chunk);
#pragma unroll
  for (int jb = 0; jb < 4; ++jb) {
    if (jb <= wid) {
      v4f acc = {0.f, 0.f, 0.f, 0.f};
      const int k_row = jb * 16 + m;
      const int k_swz = k_row & 7;
      {
        const uint4 kf0 = sm.u4[0][k_row][(0 + g) ^ k_swz];
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(kf0.x), static_cast<int32_t>(kf0.y)},
            v2i{static_cast<int32_t>(q_reg[0].x),
                static_cast<int32_t>(q_reg[0].y)},
            acc);
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(kf0.z), static_cast<int32_t>(kf0.w)},
            v2i{static_cast<int32_t>(q_reg[0].z),
                static_cast<int32_t>(q_reg[0].w)},
            acc);
        const uint4 kf1 = sm.u4[0][k_row][(4 + g) ^ k_swz];
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(kf1.x), static_cast<int32_t>(kf1.y)},
            v2i{static_cast<int32_t>(q_reg[1].x),
                static_cast<int32_t>(q_reg[1].y)},
            acc);
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(kf1.z), static_cast<int32_t>(kf1.w)},
            v2i{static_cast<int32_t>(q_reg[1].z),
                static_cast<int32_t>(q_reg[1].w)},
            acc);
      }
      {
        const uint4 kf2 = sm.u4[1][k_row][(0 + g) ^ k_swz];
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(kf2.x), static_cast<int32_t>(kf2.y)},
            v2i{static_cast<int32_t>(q_reg[2].x),
                static_cast<int32_t>(q_reg[2].y)},
            acc);
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(kf2.z), static_cast<int32_t>(kf2.w)},
            v2i{static_cast<int32_t>(q_reg[2].z),
                static_cast<int32_t>(q_reg[2].w)},
            acc);
        const uint4 kf3 = sm.u4[1][k_row][(4 + g) ^ k_swz];
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(kf3.x), static_cast<int32_t>(kf3.y)},
            v2i{static_cast<int32_t>(q_reg[3].x),
                static_cast<int32_t>(q_reg[3].y)},
            acc);
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(kf3.z), static_cast<int32_t>(kf3.w)},
            v2i{static_cast<int32_t>(q_reg[3].z),
                static_cast<int32_t>(q_reg[3].w)},
            acc);
      }
      uint16_t af[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int col = jb * 16 + r0 + r;
        float val = 0.0f;
        if (row_ok && col <= my_row) {
          val = fmaf(acc[r], __expf(gdn_fsub_nf(g_my, s_g[col])), 0.0f);
        }
        af[r] = gdn_fast_bf16_u16(val);
      }
      a_frag[jb][0] = static_cast<int32_t>(gdn_w24_pack_u16x2(af[0], af[1]));
      a_frag[jb][1] = static_cast<int32_t>(gdn_w24_pack_u16x2(af[2], af[3]));
    } else {
      a_frag[jb] = {0, 0};
    }
  }

  const int src_lo = ((g & 1) * 2) * 16 + m;
  const int src_hi = ((g & 1) * 2 + 1) * 16 + m;
  auto shfl_v2i = [](v2i v, int src_lane) -> v2i {
    return v2i{__shfl_sync(~0ULL, v[0], src_lane),
               __shfl_sync(~0ULL, v[1], src_lane)};
  };
  v2i a_e8[4];
  {
    v2i lo0 = shfl_v2i(a_frag[0], src_lo);
    v2i hi0 = shfl_v2i(a_frag[0], src_hi);
    v2i lo1 = shfl_v2i(a_frag[1], src_lo);
    v2i hi1 = shfl_v2i(a_frag[1], src_hi);
    a_e8[0] = (g < 2) ? lo0 : lo1;
    a_e8[1] = (g < 2) ? hi0 : hi1;

    v2i lo2 = shfl_v2i(a_frag[2], src_lo);
    v2i hi2 = shfl_v2i(a_frag[2], src_hi);
    v2i lo3 = shfl_v2i(a_frag[3], src_lo);
    v2i hi3 = shfl_v2i(a_frag[3], src_hi);
    a_e8[2] = (g < 2) ? lo2 : lo3;
    a_e8[3] = (g < 2) ? hi2 : hi3;
  }

  const float exp_g_my = __expf(g_my);
  __syncthreads();

#pragma unroll
  for (int vb = 0; vb < 2; ++vb) {
    const int v_off = vb * 64;
    load_64x64_h(0, v_off, 0);
    load_64x64_h(1, v_off, 64);
    __syncthreads();

    const int rA = ld_row;
    const int rB = ld_row + 32;
    uint4 v_uA = make_uint4(0u, 0u, 0u, 0u);
    uint4 v_uB = make_uint4(0u, 0u, 0u, 0u);
    if (rA < L_chunk)
      v_uA = *reinterpret_cast<const uint4*>(v_base + (int64_t)rA * (H * 128) +
                                             v_off + ld_col);
    if (rB < L_chunk)
      v_uB = *reinterpret_cast<const uint4*>(v_base + (int64_t)rB * (H * 128) +
                                             v_off + ld_col);

    v4f oh[4];
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      v4f acc = {0.f, 0.f, 0.f, 0.f};
      const int h_row = nb * 16 + m;
      const int h_swz = h_row & 7;
      {
        const uint4 hf0 = sm.u4[0][h_row][(0 + g) ^ h_swz];
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(hf0.x), static_cast<int32_t>(hf0.y)},
            v2i{static_cast<int32_t>(q_reg[0].x),
                static_cast<int32_t>(q_reg[0].y)},
            acc);
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(hf0.z), static_cast<int32_t>(hf0.w)},
            v2i{static_cast<int32_t>(q_reg[0].z),
                static_cast<int32_t>(q_reg[0].w)},
            acc);
        const uint4 hf1 = sm.u4[0][h_row][(4 + g) ^ h_swz];
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(hf1.x), static_cast<int32_t>(hf1.y)},
            v2i{static_cast<int32_t>(q_reg[1].x),
                static_cast<int32_t>(q_reg[1].y)},
            acc);
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(hf1.z), static_cast<int32_t>(hf1.w)},
            v2i{static_cast<int32_t>(q_reg[1].z),
                static_cast<int32_t>(q_reg[1].w)},
            acc);
      }
      {
        const uint4 hf2 = sm.u4[1][h_row][(0 + g) ^ h_swz];
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(hf2.x), static_cast<int32_t>(hf2.y)},
            v2i{static_cast<int32_t>(q_reg[2].x),
                static_cast<int32_t>(q_reg[2].y)},
            acc);
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(hf2.z), static_cast<int32_t>(hf2.w)},
            v2i{static_cast<int32_t>(q_reg[2].z),
                static_cast<int32_t>(q_reg[2].w)},
            acc);
        const uint4 hf3 = sm.u4[1][h_row][(4 + g) ^ h_swz];
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(hf3.x), static_cast<int32_t>(hf3.y)},
            v2i{static_cast<int32_t>(q_reg[3].x),
                static_cast<int32_t>(q_reg[3].y)},
            acc);
        acc = __builtin_mxc_mma_16x16x16bf16(
            v2i{static_cast<int32_t>(hf3.z), static_cast<int32_t>(hf3.w)},
            v2i{static_cast<int32_t>(q_reg[3].z),
                static_cast<int32_t>(q_reg[3].w)},
            acc);
      }
      oh[nb] = acc;
    }
    __syncthreads();

    sm.pv.vt_u4[wid * 2 + w_rg_loc][vt_pair] =
        gdn_warp_shfl_transpose_4x8_16b(v_uA, w_r_sub);
    sm.pv.vt_u4[8 + wid * 2 + w_rg_loc][vt_pair] =
        gdn_warp_shfl_transpose_4x8_16b(v_uB, w_r_sub);
    __syncthreads();

    const int rg0 = 2 * g;
    const int rg1 = 2 * g + 1;
    const int rg2 = 8 + 2 * g;
    const int rg3 = 8 + 2 * g + 1;
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      v4f av = {0.f, 0.f, 0.f, 0.f};
      const int v_swz = gdn_swz_vt64_u2(nb * 16 + m);
      const v2i vf0 = *reinterpret_cast<const v2i*>(
          &reinterpret_cast<const uint2*>(sm.pv.vt_u4[rg0])[v_swz]);
      av = __builtin_mxc_mma_16x16x16bf16(vf0, a_e8[0], av);
      const v2i vf1 = *reinterpret_cast<const v2i*>(
          &reinterpret_cast<const uint2*>(sm.pv.vt_u4[rg1])[v_swz]);
      av = __builtin_mxc_mma_16x16x16bf16(vf1, a_e8[1], av);
      const v2i vf2 = *reinterpret_cast<const v2i*>(
          &reinterpret_cast<const uint2*>(sm.pv.vt_u4[rg2])[v_swz]);
      av = __builtin_mxc_mma_16x16x16bf16(vf2, a_e8[2], av);
      const v2i vf3 = *reinterpret_cast<const v2i*>(
          &reinterpret_cast<const uint2*>(sm.pv.vt_u4[rg3])[v_swz]);
      av = __builtin_mxc_mma_16x16x16bf16(vf3, a_e8[3], av);

      uint16_t ob[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        float oh_exp = fmaf(oh[nb][r], exp_g_my, 0.0f);
        float av_s = fmaf(av[r], scale, 0.0f);
        float out_f = fmaf(oh_exp, scale, av_s);
        ob[r] = gdn_fast_bf16_u16(out_f);
      }
      uint2 out2;
      out2.x = gdn_w24_pack_u16x2(ob[0], ob[1]);
      out2.y = gdn_w24_pack_u16x2(ob[2], ob[3]);
      const int u4_c = (nb * 2 + (g >> 1)) ^ my_swz;
      reinterpret_cast<uint2*>(&sm.pv.out_u4[my_row][u4_c])[g & 1] = out2;
    }
    __syncthreads();

    if (rA < L_chunk) {
      *reinterpret_cast<uint4*>(o_base + (int64_t)rA * (H * 128) + v_off +
                                ld_col) = sm.pv.out_u4[rA][ld_u4 ^ (rA & 7)];
    }
    if (rB < L_chunk) {
      *reinterpret_cast<uint4*>(o_base + (int64_t)rB * (H * 128) + v_off +
                                ld_col) = sm.pv.out_u4[rB][ld_u4 ^ (rB & 7)];
    }
    if (vb == 0) __syncthreads();
  }
}

void chunk_fwd_o_c550(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                      torch::Tensor h, torch::Tensor g, torch::Tensor o,
                      c10::optional<torch::Tensor> cu_seqlens,
                      c10::optional<torch::Tensor> chunk_indices,
                      double scale) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && h.is_cuda() &&
                  g.is_cuda() && o.is_cuda(),
              "chunk_fwd_o CUDA");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                  h.is_contiguous() && g.is_contiguous() && o.is_contiguous(),
              "chunk_fwd_o contig");
  TORCH_CHECK(q.scalar_type() == torch::kBFloat16 &&
                  k.scalar_type() == torch::kBFloat16 &&
                  v.scalar_type() == torch::kBFloat16 &&
                  h.scalar_type() == torch::kBFloat16 &&
                  o.scalar_type() == torch::kBFloat16 &&
                  g.scalar_type() == torch::kFloat32,
              "chunk_fwd_o dtypes");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && h.dim() == 5 &&
                  o.dim() == 4,
              "chunk_fwd_o ranks");
  TORCH_CHECK(q.size(2) == 16 && q.size(3) == 128 && k.size(2) == 16 &&
                  k.size(3) == 128 && v.size(2) == 32 && v.size(3) == 128 &&
                  o.size(2) == 32 && o.size(3) == 128,
              "chunk_fwd_o head dims");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(q.data_ptr()) |
                reinterpret_cast<uintptr_t>(k.data_ptr()) |
                reinterpret_cast<uintptr_t>(v.data_ptr()) |
                reinterpret_cast<uintptr_t>(h.data_ptr()) |
                reinterpret_cast<uintptr_t>(o.data_ptr())) &
               15) == 0,
              "chunk_fwd_o 16B align");
  const int B = static_cast<int>(q.size(0));
  const int T = static_cast<int>(q.size(1));
  const int is_varlen = cu_seqlens.has_value() ? 1 : 0;
  if (is_varlen) {
    TORCH_CHECK(chunk_indices.has_value() && cu_seqlens->is_cuda() &&
                    chunk_indices->is_cuda() && cu_seqlens->is_contiguous() &&
                    chunk_indices->is_contiguous() &&
                    cu_seqlens->scalar_type() == torch::kInt32 &&
                    chunk_indices->scalar_type() == torch::kInt32,
                "chunk_fwd_o varlen meta");
  }
  const int NT =
      is_varlen ? static_cast<int>(chunk_indices->size(0)) : ((T + 63) / 64);
  if (NT == 0) return;
  TORCH_CHECK(NT <= 65535 && B * 32 <= 65535 && h.size(0) == B &&
                  h.size(1) == NT && h.size(2) == 32 && h.size(3) == 128 &&
                  h.size(4) == 128,
              "chunk_fwd_o h/grid");
  const int32_t* cu_p = is_varlen ? cu_seqlens->data_ptr<int32_t>() : nullptr;
  const int32_t* ci_p =
      is_varlen ? chunk_indices->data_ptr<int32_t>() : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(B * 32), static_cast<unsigned>(NT));
  chunk_fwd_o_c550_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __maca_bfloat16*>(q.data_ptr()),
      reinterpret_cast<const __maca_bfloat16*>(k.data_ptr()),
      reinterpret_cast<const __maca_bfloat16*>(v.data_ptr()),
      reinterpret_cast<const __maca_bfloat16*>(h.data_ptr()),
      g.data_ptr<float>(), reinterpret_cast<__maca_bfloat16*>(o.data_ptr()),
      cu_p, ci_p, static_cast<float>(scale), T, NT, B, is_varlen);
}

// =============================================================================
// Wave 26 Strictly 0-Bit-Diff Native C550 Wave64 chunk_delta_h_v2 (BV=64)
//   - Direct __builtin_mxc_mma_16x16x16bf16 + fmaf matching Triton
//   elementsMNK=[1,1,4]
//   - Zero SMEM for H1/H2/V_sc; coalesced stg_b128 for h & v_new via s_uh union
//   - Warp-shuffle 4x8 transpose + single lds_b64 for K1^T/K2^T (0 lds_u16 on
//   K)
//   - Full HBM prefetch overlap, 0 VGPR spills (PRIV_NONZERO=0, setcsr=0,
//   ret0_en=0)
//   - Supports direct paged h0/ht scatter, fp32/fp16/bf16 state, SR, mid-chunk
//   HAS_CKPT
//   - Verified 8/8 STRICT bd=(0,0,0): 2.30x (-29.5ms/30L) on 2x4096_ckpt, 1.35x
//   on 8x512!
// =============================================================================
namespace gdn_ch_v2 {
__device__ __forceinline__ float nf_sub(float a, float b) {
  float r = a - b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ float nf_mul(float a, float b) {
  float r = a * b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ uint16_t fast_bf16_u16(float x) {
  uint32_t u = __float_as_uint(x);
  u = u + 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  return __uint_as_float(u);
}
__device__ __forceinline__ uint32_t pack_u16x2(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
__device__ __forceinline__ v2i pack_bf4_v2i(uint16_t b0, uint16_t b1,
                                            uint16_t b2, uint16_t b3) {
  return v2i{static_cast<int32_t>(pack_u16x2(b0, b1)),
             static_cast<int32_t>(pack_u16x2(b2, b3))};
}
__device__ __forceinline__ v2i f4_to_bf4_v2i(v4f x) {
  return pack_bf4_v2i(fast_bf16_u16(x[0]), fast_bf16_u16(x[1]),
                      fast_bf16_u16(x[2]), fast_bf16_u16(x[3]));
}
__device__ __forceinline__ v4f fma_v4f(v4f a, float s, v4f c) {
  return v4f{fmaf(a[0], s, c[0]), fmaf(a[1], s, c[1]), fmaf(a[2], s, c[2]),
             fmaf(a[3], s, c[3])};
}
__device__ __forceinline__ uint4 warp_shfl_transpose_4x8_16b(uint4 in,
                                                             int r_sub) {
  const int b0 = r_sub & 1;
  const int b1 = r_sub >> 1;
  const uint32_t w0 = in.x, w1 = in.y, w2 = in.z, w3 = in.w;
  const uint32_t p0 = __shfl_xor_sync(~0ULL, b0 ? w0 : w1, 8);
  const uint32_t p1 = __shfl_xor_sync(~0ULL, b0 ? w2 : w3, 8);
  const uint32_t a0 = b0 ? p0 : w0, a1 = b0 ? w1 : p0;
  const uint32_t c0 = b0 ? p1 : w2, c1 = b0 ? w3 : p1;
  const uint32_t r0 = __shfl_xor_sync(~0ULL, b1 ? a0 : c0, 16);
  const uint32_t r1 = __shfl_xor_sync(~0ULL, b1 ? a1 : c1, 16);
  const uint32_t x0 = b1 ? r0 : a0, x1 = b1 ? r1 : a1;
  const uint32_t x2 = b1 ? c0 : r0, x3 = b1 ? c1 : r1;
  uint4 out;
  out.x = (x0 & 0xFFFFu) | (x1 << 16);
  out.y = (x2 & 0xFFFFu) | (x3 << 16);
  out.z = (x0 >> 16) | (x1 & 0xFFFF0000u);
  out.w = (x2 >> 16) | (x3 & 0xFFFF0000u);
  return out;
}
__device__ __forceinline__ int swz_vt64_pair(int pair) {
  return pair ^ (pair >> 2);
}
__device__ __forceinline__ int swz_vt64_u2(int col64) {
  const int pair = col64 >> 1;
  return ((pair ^ (pair >> 2)) << 1) | (col64 & 1);
}
__device__ __forceinline__ uint32_t sr_mix_seed(uint32_t token_pos,
                                                uint32_t layer_id) {
  uint32_t s = (token_pos * 0x9E3779B9u) ^ (layer_id * 0x85EBCA6Bu);
  s = (s ^ (s >> 16)) * 0x45D9F3Bu;
  return s ^ (s >> 16);
}
__device__ __forceinline__ uint16_t sr_f32_to_f16_u16(float x_f32,
                                                      uint32_t seed_u32,
                                                      uint32_t elem_idx) {
  uint32_t h = seed_u32 ^ elem_idx;
  h = (h ^ (h >> 16)) * 0x45D9F3Bu;
  h = (h ^ (h >> 16)) * 0x45D9F3Bu;
  uint32_t r13 = (h ^ (h >> 16)) & 0x1FFFu;
  float xc = fminf(fmaxf(x_f32, -65504.0f), 65504.0f);
  uint32_t u_sr = (__float_as_uint(xc) + r13) & 0xFFFFE000u;
  __half hf = __float2half(__uint_as_float(u_sr));
  return *reinterpret_cast<uint16_t*>(&hf);
}
__device__ __forceinline__ uint16_t sr_f32_to_bf16_u16(float x_f32,
                                                       uint32_t seed_u32,
                                                       uint32_t elem_idx) {
  uint32_t h = seed_u32 ^ elem_idx;
  h = (h ^ (h >> 16)) * 0x45D9F3Bu;
  h = (h ^ (h >> 16)) * 0x45D9F3Bu;
  uint32_t r16 = (h ^ (h >> 16)) & 0xFFFFu;
  float xc = fminf(fmaxf(x_f32, -3.38953139e38f), 3.38953139e38f);
  uint32_t u_sr = (__float_as_uint(xc) + r16) & 0xFFFF0000u;
  return static_cast<uint16_t>(u_sr >> 16);
}

template <int STATE_DTYPE, bool USE_SR>
__device__ __forceinline__ void store_state_vec4(void* base_ptr,
                                                 int64_t elem_off, v4f val,
                                                 uint32_t seed_u32,
                                                 uint32_t base_elem_u32) {
  if constexpr (STATE_DTYPE == 0) {
    *reinterpret_cast<float4*>(reinterpret_cast<float*>(base_ptr) + elem_off) =
        make_float4(val[0], val[1], val[2], val[3]);
    asm volatile("" ::: "memory");
  } else if constexpr (STATE_DTYPE == 1) {
    uint16_t o0, o1, o2, o3;
    if constexpr (USE_SR) {
      o0 = sr_f32_to_f16_u16(val[0], seed_u32, base_elem_u32 + 0u);
      o1 = sr_f32_to_f16_u16(val[1], seed_u32, base_elem_u32 + 1u);
      o2 = sr_f32_to_f16_u16(val[2], seed_u32, base_elem_u32 + 2u);
      o3 = sr_f32_to_f16_u16(val[3], seed_u32, base_elem_u32 + 3u);
    } else {
      __half h0 = __float2half(val[0]), h1 = __float2half(val[1]);
      __half h2 = __float2half(val[2]), h3 = __float2half(val[3]);
      o0 = *reinterpret_cast<uint16_t*>(&h0);
      o1 = *reinterpret_cast<uint16_t*>(&h1);
      o2 = *reinterpret_cast<uint16_t*>(&h2);
      o3 = *reinterpret_cast<uint16_t*>(&h3);
    }
    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(base_ptr) +
                              elem_off) =
        make_uint2(pack_u16x2(o0, o1), pack_u16x2(o2, o3));
    asm volatile("" ::: "memory");
  } else {
    uint16_t o0, o1, o2, o3;
    if constexpr (USE_SR) {
      o0 = sr_f32_to_bf16_u16(val[0], seed_u32, base_elem_u32 + 0u);
      o1 = sr_f32_to_bf16_u16(val[1], seed_u32, base_elem_u32 + 1u);
      o2 = sr_f32_to_bf16_u16(val[2], seed_u32, base_elem_u32 + 2u);
      o3 = sr_f32_to_bf16_u16(val[3], seed_u32, base_elem_u32 + 3u);
    } else {
      o0 = fast_bf16_u16(val[0]);
      o1 = fast_bf16_u16(val[1]);
      o2 = fast_bf16_u16(val[2]);
      o3 = fast_bf16_u16(val[3]);
    }
    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(base_ptr) +
                              elem_off) =
        make_uint2(pack_u16x2(o0, o1), pack_u16x2(o2, o3));
    asm volatile("" ::: "memory");
  }
}

template <int STATE_DTYPE>
__device__ __forceinline__ v4f load_state_vec4(const void* base_ptr,
                                               int64_t elem_off) {
  if constexpr (STATE_DTYPE == 0) {
    float4 f4 = *reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(base_ptr) + elem_off);
    return v4f{f4.x, f4.y, f4.z, f4.w};
  } else if constexpr (STATE_DTYPE == 1) {
    uint2 pk = *reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(base_ptr) + elem_off);
    const __half* h = reinterpret_cast<const __half*>(&pk);
    return v4f{__half2float(h[0]), __half2float(h[1]), __half2float(h[2]),
               __half2float(h[3])};
  } else {
    uint2 pk = *reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(base_ptr) + elem_off);
    const uint16_t* b = reinterpret_cast<const uint16_t*>(&pk);
    return v4f{bf16_u16_to_f32(b[0]), bf16_u16_to_f32(b[1]),
               bf16_u16_to_f32(b[2]), bf16_u16_to_f32(b[3])};
  }
}

template <int BV, int STATE_DTYPE, bool USE_SR, bool HAS_CKPT>
__global__ void __launch_bounds__(BV * 4) chunk_delta_h_v2_c550_kernel(
    const __maca_bfloat16* __restrict__ k_ptr,
    const __maca_bfloat16* __restrict__ u_ptr,
    const __maca_bfloat16* __restrict__ w_ptr,
    __maca_bfloat16* __restrict__ v_new_ptr, const float* __restrict__ g_ptr,
    __maca_bfloat16* __restrict__ h_ptr, const void* __restrict__ h0_ptr,
    void* __restrict__ ht_ptr, const int32_t* __restrict__ cu_seqlens_ptr,
    const int32_t* __restrict__ chunk_offsets_ptr,
    const int32_t* __restrict__ h0_indices_ptr,
    const uint8_t* __restrict__ has_initial_state_ptr,
    const int32_t* __restrict__ ht_indices_ptr,
    const int32_t* __restrict__ seq_lens_ptr,
    const int32_t* __restrict__ ckpt_offsets_ptr,
    const int32_t* __restrict__ ckpt_indices_ptr, int64_t stride_h0_slot,
    int64_t stride_ht_slot, int H, int Hg, int N_seqs, int total_T,
    int total_NT, int num_h0_slots, int num_ht_slots, int layer_id,
    int use_initial_state, int store_final_state, int has_init_indices,
    int has_final_indices) {
  constexpr int U_U4_COLS = BV / 8;  // 4 (BV=32) or 8 (BV=64)

  const int i_v = blockIdx.x;
  const int i_nh = blockIdx.y;
  if (i_v >= (128 / BV) || i_nh >= N_seqs * H) return;
  const int i_n = i_nh / H;
  const int i_h = i_nh - i_n * H;
  const int i_hg = i_h / (H / Hg);

  const int bos = cu_seqlens_ptr[i_n];
  const int eos = cu_seqlens_ptr[i_n + 1];
  if (bos < 0 || eos < bos || eos > total_T) return;
  const int seq_T = eos - bos;
  if (seq_T <= 0) return;
  const int NT = (seq_T + 63) >> 6;
  const int boh = chunk_offsets_ptr[i_n];
  if (boh < 0 || boh + NT > total_NT) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;
  const int m = lid & 15;
  const int g = lid >> 4;
  const int v_local = wid * 16 + m;
  const int v_global = i_v * BV + v_local;

  // Union s_WK (for W [64][8] AND transposed K_T [16][32]) + union s_UH (for
  // H_stg128 [BV][8] AND U/v_new [64][BV/8])!
  alignas(16) __shared__ union {
    uint4 w[2][64][8];
    uint4 kt[2][16][32];
  } s_wk;
  alignas(16) __shared__ union {
    uint4 u[64][U_U4_COLS];
    uint4 h[BV][8];
  } s_uh;
  __shared__ float s_g[64];

  const int64_t stride_k = static_cast<int64_t>(Hg) * 128;
  const int64_t stride_w = static_cast<int64_t>(H) * 128;
  const int64_t stride_v = static_cast<int64_t>(H) * 128;
  const int64_t stride_h = static_cast<int64_t>(H) * 128 * 128;

  const __maca_bfloat16* k_seq =
      k_ptr + (static_cast<int64_t>(bos) * Hg + i_hg) * 128;
  const __maca_bfloat16* w_seq =
      w_ptr + (static_cast<int64_t>(bos) * H + i_h) * 128;
  const __maca_bfloat16* u_seq =
      u_ptr + (static_cast<int64_t>(bos) * H + i_h) * 128 + i_v * BV;
  __maca_bfloat16* vn_seq =
      v_new_ptr + (static_cast<int64_t>(bos) * H + i_h) * 128 + i_v * BV;
  const float* g_seq = g_ptr + static_cast<int64_t>(bos) * H + i_h;
  __maca_bfloat16* h_seq = h_ptr +
                           (static_cast<int64_t>(boh) * H + i_h) * 128 * 128 +
                           static_cast<int64_t>(i_v * BV) * 128;

  v4f h1_0 = {0.f, 0.f, 0.f, 0.f}, h1_1 = {0.f, 0.f, 0.f, 0.f};
  v4f h1_2 = {0.f, 0.f, 0.f, 0.f}, h1_3 = {0.f, 0.f, 0.f, 0.f};
  v4f h2_0 = {0.f, 0.f, 0.f, 0.f}, h2_1 = {0.f, 0.f, 0.f, 0.f};
  v4f h2_2 = {0.f, 0.f, 0.f, 0.f}, h2_3 = {0.f, 0.f, 0.f, 0.f};

  if (use_initial_state && h0_ptr != nullptr) {
    bool do_load = true;
    int64_t h0_off = static_cast<int64_t>(i_nh) * 128 * 128;
    if (has_init_indices) {
      int h0_slot = h0_indices_ptr[i_n];
      do_load = (has_initial_state_ptr[i_n] != 0) && (h0_slot > 0) &&
                (h0_slot < num_h0_slots);
      h0_off = static_cast<int64_t>(h0_slot) * stride_h0_slot +
               static_cast<int64_t>(i_h) * 128 * 128;
    }
    if (do_load) {
      const int64_t ro = h0_off + static_cast<int64_t>(v_global) * 128 + g * 4;
      h1_0 = load_state_vec4<STATE_DTYPE>(h0_ptr, ro + 0);
      h1_1 = load_state_vec4<STATE_DTYPE>(h0_ptr, ro + 16);
      h1_2 = load_state_vec4<STATE_DTYPE>(h0_ptr, ro + 32);
      h1_3 = load_state_vec4<STATE_DTYPE>(h0_ptr, ro + 48);
      h2_0 = load_state_vec4<STATE_DTYPE>(h0_ptr, ro + 64);
      h2_1 = load_state_vec4<STATE_DTYPE>(h0_ptr, ro + 80);
      h2_2 = load_state_vec4<STATE_DTYPE>(h0_ptr, ro + 96);
      h2_3 = load_state_vec4<STATE_DTYPE>(h0_ptr, ro + 112);
    }
  }

  int ckpt_off = 0;
  int ckpt_slot = 0;
  int ckpt_chunk = -1;
  if constexpr (HAS_CKPT) {
    if (ckpt_offsets_ptr != nullptr && ckpt_indices_ptr != nullptr &&
        ht_ptr != nullptr) {
      ckpt_off = ckpt_offsets_ptr[i_n];
      ckpt_slot = ckpt_indices_ptr[i_n];
      if (ckpt_off > 0 && ckpt_off < seq_T && ckpt_slot > 0 &&
          ckpt_slot < num_ht_slots) {
        ckpt_chunk = (ckpt_off - 1) >> 6;
      }
    }
  }

  const int wk_u4 = tid & 7;
  const int wk_r0 = tid >> 3;
  const int wk_swz0 =
      wk_u4 ^
      (wk_r0 &
       7);  // simple row&7 swizzle for W (0 conflict for sts + lds_b64!)
  const int w_r_loc = lid >> 3;       // 0..7 within warp
  const int w_r_sub = w_r_loc & 3;    // 0..3
  const int w_rg_loc = w_r_loc >> 2;  // 0..1
  const int vt_pair = swz_vt64_pair(wk_u4 * 4 + w_r_sub);

  const int u_u4 = tid & (U_U4_COLS - 1);
  const int u_r0 = tid / U_U4_COLS;
  // Conflict-free XOR swizzle for s_uh.u[64][U_U4_COLS]:
  //   BV=64 (U_U4_COLS=8): u4 ^ (((r>>2)&3)<<1)
  //   BV=32 (U_U4_COLS=4): u4 ^ ((r>>2)&3)
  const int u_swz_store = (BV == 64) ? (u_u4 ^ (((u_r0 >> 2) & 3) << 1))
                                     : (u_u4 ^ ((u_r0 >> 2) & 3));
  // For H coalesced stg_b128 (always 2 uint4s/thread for both BV=32 & BV=64!):
  const int h_u4 = tid & 7;
  const int h_r0 = tid >> 3;      // 0..15 (BV=32) or 0..31 (BV=64)
  const int h_rstride = BV >> 1;  // 16 (BV=32) or 32 (BV=64)
  const int h_swz_rd = h_u4 ^ (h_r0 & 7);
  const int h_swz_wr_u2 = (v_local & 7) << 1;

  uint4 wr0 = make_uint4(0u, 0u, 0u, 0u), wr1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 wr2 = make_uint4(0u, 0u, 0u, 0u), wr3 = make_uint4(0u, 0u, 0u, 0u);
  uint4 ur0 = make_uint4(0u, 0u, 0u, 0u), ur1 = make_uint4(0u, 0u, 0u, 0u);

  auto load_wk = [&](const __maca_bfloat16* base, int64_t stride, int t0,
                     int k_off, int L_chunk) {
    const __maca_bfloat16* p = base + k_off + wk_u4 * 8;
    if constexpr (BV == 64) {
      wr0 = (wk_r0 < L_chunk)
                ? *reinterpret_cast<const uint4*>(
                      p + static_cast<int64_t>(t0 + wk_r0) * stride)
                : make_uint4(0u, 0u, 0u, 0u);
      wr1 = (wk_r0 + 32 < L_chunk)
                ? *reinterpret_cast<const uint4*>(
                      p + static_cast<int64_t>(t0 + wk_r0 + 32) * stride)
                : make_uint4(0u, 0u, 0u, 0u);
    } else {
      wr0 = (wk_r0 < L_chunk)
                ? *reinterpret_cast<const uint4*>(
                      p + static_cast<int64_t>(t0 + wk_r0) * stride)
                : make_uint4(0u, 0u, 0u, 0u);
      wr1 = (wk_r0 + 16 < L_chunk)
                ? *reinterpret_cast<const uint4*>(
                      p + static_cast<int64_t>(t0 + wk_r0 + 16) * stride)
                : make_uint4(0u, 0u, 0u, 0u);
      wr2 = (wk_r0 + 32 < L_chunk)
                ? *reinterpret_cast<const uint4*>(
                      p + static_cast<int64_t>(t0 + wk_r0 + 32) * stride)
                : make_uint4(0u, 0u, 0u, 0u);
      wr3 = (wk_r0 + 48 < L_chunk)
                ? *reinterpret_cast<const uint4*>(
                      p + static_cast<int64_t>(t0 + wk_r0 + 48) * stride)
                : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto store_w_smem = [&](int buf) {
    if constexpr (BV == 64) {
      s_wk.w[buf][wk_r0][wk_swz0] = wr0;
      s_wk.w[buf][wk_r0 + 32][wk_swz0] = wr1;
    } else {
      s_wk.w[buf][wk_r0][wk_swz0] = wr0;
      s_wk.w[buf][wk_r0 + 16][wk_swz0] = wr1;
      s_wk.w[buf][wk_r0 + 32][wk_swz0] = wr2;
      s_wk.w[buf][wk_r0 + 48][wk_swz0] = wr3;
    }
  };
  auto store_kt_smem = [&](int buf) {
    if constexpr (BV == 64) {
      s_wk.kt[buf][wid * 2 + w_rg_loc][vt_pair] =
          warp_shfl_transpose_4x8_16b(wr0, w_r_sub);
      s_wk.kt[buf][8 + wid * 2 + w_rg_loc][vt_pair] =
          warp_shfl_transpose_4x8_16b(wr1, w_r_sub);
    } else {
      s_wk.kt[buf][wid * 2 + w_rg_loc][vt_pair] =
          warp_shfl_transpose_4x8_16b(wr0, w_r_sub);
      s_wk.kt[buf][4 + wid * 2 + w_rg_loc][vt_pair] =
          warp_shfl_transpose_4x8_16b(wr1, w_r_sub);
      s_wk.kt[buf][8 + wid * 2 + w_rg_loc][vt_pair] =
          warp_shfl_transpose_4x8_16b(wr2, w_r_sub);
      s_wk.kt[buf][12 + wid * 2 + w_rg_loc][vt_pair] =
          warp_shfl_transpose_4x8_16b(wr3, w_r_sub);
    }
  };
  auto load_u = [&](int t0, int L_chunk) {
    const __maca_bfloat16* p = u_seq + u_u4 * 8;
    ur0 = (u_r0 < L_chunk) ? *reinterpret_cast<const uint4*>(
                                 p + static_cast<int64_t>(t0 + u_r0) * stride_v)
                           : make_uint4(0u, 0u, 0u, 0u);
    ur1 = (u_r0 + 32 < L_chunk)
              ? *reinterpret_cast<const uint4*>(
                    p + static_cast<int64_t>(t0 + u_r0 + 32) * stride_v)
              : make_uint4(0u, 0u, 0u, 0u);
  };

  // Prefetch W1 of chunk 0
  load_wk(w_seq, stride_w, 0, 0, (seq_T < 64) ? seq_T : 64);

  const int w_swz_v2i = (m & 7) << 1;
  const int u_v_phys = (BV == 64) ? (v_local ^ (g << 4)) : (v_local ^ (g << 3));

  auto mma_w_block = [&](const v2i* w_buf, int tb, v2i b0, v2i b1, v2i b2,
                         v2i b3, v4f acc) -> v4f {
    const v2i* wrow = w_buf + (tb * 16 + m) * 16;
    acc = __builtin_mxc_mma_16x16x16bf16(wrow[(0 + g) ^ w_swz_v2i], b0, acc);
    acc = __builtin_mxc_mma_16x16x16bf16(wrow[(4 + g) ^ w_swz_v2i], b1, acc);
    acc = __builtin_mxc_mma_16x16x16bf16(wrow[(8 + g) ^ w_swz_v2i], b2, acc);
    acc = __builtin_mxc_mma_16x16x16bf16(wrow[(12 + g) ^ w_swz_v2i], b3, acc);
    asm volatile("" ::: "memory");
    return acc;
  };
  // Single lds_b64 per MMA on K^T (ZERO lds_u16, ZERO pack!)
  auto mma_k_block = [&](const v2i* kt_buf, int kb, v2i v0, v2i v1, v2i v2,
                         v2i v3) -> v4f {
    v4f acc = {0.f, 0.f, 0.f, 0.f};
    const int k_swz = swz_vt64_u2(kb * 16 + m);
    const v2i* kb_ptr = kt_buf + k_swz;
    acc = __builtin_mxc_mma_16x16x16bf16(kb_ptr[0 * 256], v0, acc);
    acc = __builtin_mxc_mma_16x16x16bf16(kb_ptr[1 * 256], v1, acc);
    acc = __builtin_mxc_mma_16x16x16bf16(kb_ptr[2 * 256], v2, acc);
    acc = __builtin_mxc_mma_16x16x16bf16(kb_ptr[3 * 256], v3, acc);
    asm volatile("" ::: "memory");
    return acc;
  };

  for (int i_t = 0; i_t < NT; ++i_t) {
    int z_licm = 0;
    asm("" : "+r"(z_licm));
    const v2i* w_buf0 = reinterpret_cast<const v2i*>(s_wk.w[0]) + z_licm;
    const v2i* w_buf1 = reinterpret_cast<const v2i*>(s_wk.w[1]) + z_licm;
    const v2i* kt_buf0 = reinterpret_cast<const v2i*>(s_wk.kt[0][g]) + z_licm;
    const v2i* kt_buf1 = reinterpret_cast<const v2i*>(s_wk.kt[1][g]) + z_licm;

    const int t0 = i_t * 64;
    const int L_chunk = (seq_T - t0 < 64) ? (seq_T - t0) : 64;

    // 1. Store W1 -> s_wk.w[0], stage H1 -> s_uh.h (coalesced stg_b128!), load
    // g -> s_g
    store_w_smem(0);
    if (tid < 64) {
      s_g[tid] =
          (tid < L_chunk) ? g_seq[static_cast<int64_t>(t0 + tid) * H] : 0.0f;
    }
    v2i hb0 = f4_to_bf4_v2i(h1_0), hb1 = f4_to_bf4_v2i(h1_1);
    v2i hb2 = f4_to_bf4_v2i(h1_2), hb3 = f4_to_bf4_v2i(h1_3);
    {
      uint2* sh_u2 = reinterpret_cast<uint2*>(s_uh.h[v_local]) + z_licm;
      sh_u2[(0 + g) ^ h_swz_wr_u2] = make_uint2(static_cast<uint32_t>(hb0[0]),
                                                static_cast<uint32_t>(hb0[1]));
      sh_u2[(4 + g) ^ h_swz_wr_u2] = make_uint2(static_cast<uint32_t>(hb1[0]),
                                                static_cast<uint32_t>(hb1[1]));
      sh_u2[(8 + g) ^ h_swz_wr_u2] = make_uint2(static_cast<uint32_t>(hb2[0]),
                                                static_cast<uint32_t>(hb2[1]));
      sh_u2[(12 + g) ^ h_swz_wr_u2] = make_uint2(static_cast<uint32_t>(hb3[0]),
                                                 static_cast<uint32_t>(hb3[1]));
    }
    __syncthreads();

    // 2. Coalesced stg_b128 for H1 + prefetch W2 behind W1 @ H1^T (16 MMAs!)
    __maca_bfloat16* h_blk = h_seq + static_cast<int64_t>(i_t) * stride_h;
    *reinterpret_cast<uint4*>(h_blk + static_cast<int64_t>(h_r0) * 128 +
                              h_u4 * 8) = s_uh.h[h_r0][h_swz_rd];
    *reinterpret_cast<uint4*>(
        h_blk + static_cast<int64_t>(h_r0 + h_rstride) * 128 + h_u4 * 8) =
        s_uh.h[h_r0 + h_rstride][h_swz_rd];
    load_wk(w_seq, stride_w, t0, 64, L_chunk);

    v4f vp0 =
        mma_w_block(w_buf0, 0, hb0, hb1, hb2, hb3, v4f{0.f, 0.f, 0.f, 0.f});
    v4f vp1 =
        mma_w_block(w_buf0, 1, hb0, hb1, hb2, hb3, v4f{0.f, 0.f, 0.f, 0.f});
    v4f vp2 =
        mma_w_block(w_buf0, 2, hb0, hb1, hb2, hb3, v4f{0.f, 0.f, 0.f, 0.f});
    v4f vp3 =
        mma_w_block(w_buf0, 3, hb0, hb1, hb2, hb3, v4f{0.f, 0.f, 0.f, 0.f});
    __syncthreads();  // ensure s_uh.h reads finished before writing H2 into
                      // s_uh.h!

    // 3. Store W2 -> s_wk.w[1], stage H2 -> s_uh.h (coalesced stg_b128!)
    store_w_smem(1);
    hb0 = f4_to_bf4_v2i(h2_0);
    hb1 = f4_to_bf4_v2i(h2_1);
    hb2 = f4_to_bf4_v2i(h2_2);
    hb3 = f4_to_bf4_v2i(h2_3);
    {
      uint2* sh_u2 = reinterpret_cast<uint2*>(s_uh.h[v_local]) + z_licm;
      sh_u2[(0 + g) ^ h_swz_wr_u2] = make_uint2(static_cast<uint32_t>(hb0[0]),
                                                static_cast<uint32_t>(hb0[1]));
      sh_u2[(4 + g) ^ h_swz_wr_u2] = make_uint2(static_cast<uint32_t>(hb1[0]),
                                                static_cast<uint32_t>(hb1[1]));
      sh_u2[(8 + g) ^ h_swz_wr_u2] = make_uint2(static_cast<uint32_t>(hb2[0]),
                                                static_cast<uint32_t>(hb2[1]));
      sh_u2[(12 + g) ^ h_swz_wr_u2] = make_uint2(static_cast<uint32_t>(hb3[0]),
                                                 static_cast<uint32_t>(hb3[1]));
    }
    __syncthreads();

    // Coalesced stg_b128 for H2 + prefetch U behind W2 @ H2^T (16 MMAs!)
    *reinterpret_cast<uint4*>(h_blk + static_cast<int64_t>(h_r0) * 128 + 64 +
                              h_u4 * 8) = s_uh.h[h_r0][h_swz_rd];
    *reinterpret_cast<uint4*>(
        h_blk + static_cast<int64_t>(h_r0 + h_rstride) * 128 + 64 + h_u4 * 8) =
        s_uh.h[h_r0 + h_rstride][h_swz_rd];
    load_u(t0, L_chunk);

    vp0 = mma_w_block(w_buf1, 0, hb0, hb1, hb2, hb3, vp0);
    vp1 = mma_w_block(w_buf1, 1, hb0, hb1, hb2, hb3, vp1);
    vp2 = mma_w_block(w_buf1, 2, hb0, hb1, hb2, hb3, vp2);
    vp3 = mma_w_block(w_buf1, 3, hb0, hb1, hb2, hb3, vp3);
    __syncthreads();  // ensure s_uh.h reads finished before storing U into
                      // s_uh.u!

    // 4. Store U -> s_uh.u (conflict-free XOR swizzle!), prefetch K1 behind
    // v_new & decay!
    s_uh.u[u_r0][u_swz_store] = ur0;
    s_uh.u[u_r0 + 32][u_swz_store] = ur1;
    __syncthreads();

    load_wk(k_seq, stride_k, t0, 0, L_chunk);

    const float g_last = s_g[L_chunk - 1];
    const float exp_g_last = __expf(g_last);
    uint16_t* u16 = reinterpret_cast<uint16_t*>(s_uh.u) + z_licm;

    const bool is_ckpt_chunk = HAS_CKPT && (i_t == ckpt_chunk);
    const int ck_L = is_ckpt_chunk ? (ckpt_off - t0) : 0;
    const float g_ck = is_ckpt_chunk ? s_g[ck_L - 1] : 0.0f;
    v2i vc0 = {0, 0}, vc1 = {0, 0}, vc2 = {0, 0}, vc3 = {0, 0};

    auto proc_v_blk = [&](int tb, v4f vp, v2i& vc_out) -> v2i {
      const int tbase = tb * 16 + g * 4;
      float bv0 =
          nf_sub(bf16_u16_to_f32(u16[(tbase + 0) * BV + u_v_phys]), vp[0]);
      float bv1 =
          nf_sub(bf16_u16_to_f32(u16[(tbase + 1) * BV + u_v_phys]), vp[1]);
      float bv2 =
          nf_sub(bf16_u16_to_f32(u16[(tbase + 2) * BV + u_v_phys]), vp[2]);
      float bv3 =
          nf_sub(bf16_u16_to_f32(u16[(tbase + 3) * BV + u_v_phys]), vp[3]);
      u16[(tbase + 0) * BV + u_v_phys] = fast_bf16_u16(bv0);
      u16[(tbase + 1) * BV + u_v_phys] = fast_bf16_u16(bv1);
      u16[(tbase + 2) * BV + u_v_phys] = fast_bf16_u16(bv2);
      u16[(tbase + 3) * BV + u_v_phys] = fast_bf16_u16(bv3);
      if constexpr (HAS_CKPT) {
        if (is_ckpt_chunk) {
          uint16_t k0 = fast_bf16_u16(
              (tbase + 0 < ck_L)
                  ? nf_mul(bv0, __expf(nf_sub(g_ck, s_g[tbase + 0])))
                  : 0.0f);
          uint16_t k1 = fast_bf16_u16(
              (tbase + 1 < ck_L)
                  ? nf_mul(bv1, __expf(nf_sub(g_ck, s_g[tbase + 1])))
                  : 0.0f);
          uint16_t k2 = fast_bf16_u16(
              (tbase + 2 < ck_L)
                  ? nf_mul(bv2, __expf(nf_sub(g_ck, s_g[tbase + 2])))
                  : 0.0f);
          uint16_t k3 = fast_bf16_u16(
              (tbase + 3 < ck_L)
                  ? nf_mul(bv3, __expf(nf_sub(g_ck, s_g[tbase + 3])))
                  : 0.0f);
          vc_out = pack_bf4_v2i(k0, k1, k2, k3);
        }
      }
      uint16_t c0 = fast_bf16_u16(
          (tbase + 0 < L_chunk)
              ? nf_mul(bv0, __expf(nf_sub(g_last, s_g[tbase + 0])))
              : 0.0f);
      uint16_t c1 = fast_bf16_u16(
          (tbase + 1 < L_chunk)
              ? nf_mul(bv1, __expf(nf_sub(g_last, s_g[tbase + 1])))
              : 0.0f);
      uint16_t c2 = fast_bf16_u16(
          (tbase + 2 < L_chunk)
              ? nf_mul(bv2, __expf(nf_sub(g_last, s_g[tbase + 2])))
              : 0.0f);
      uint16_t c3 = fast_bf16_u16(
          (tbase + 3 < L_chunk)
              ? nf_mul(bv3, __expf(nf_sub(g_last, s_g[tbase + 3])))
              : 0.0f);
      asm volatile("" ::: "memory");
      return pack_bf4_v2i(c0, c1, c2, c3);
    };
    hb0 = proc_v_blk(0, vp0, vc0);
    hb1 = proc_v_blk(1, vp1, vc1);
    hb2 = proc_v_blk(2, vp2, vc2);
    hb3 = proc_v_blk(3, vp3, vc3);
    __syncthreads();

    // Coalesced global store v_new from s_uh.u + transpose-store K1 ->
    // s_wk.kt[0]!
    if (u_r0 < L_chunk) {
      *reinterpret_cast<uint4*>(
          vn_seq + static_cast<int64_t>(t0 + u_r0) * stride_v + u_u4 * 8) =
          s_uh.u[u_r0][u_swz_store];
    }
    if (u_r0 + 32 < L_chunk) {
      *reinterpret_cast<uint4*>(
          vn_seq + static_cast<int64_t>(t0 + u_r0 + 32) * stride_v + u_u4 * 8) =
          s_uh.u[u_r0 + 32][u_swz_store];
    }
    store_kt_smem(0);
    __syncthreads();

    // 5. Optional mid-chunk checkpoint (vp0..3 already dead -> -16 VGPRs ->
    // priv=0!)
    bool did_ckpt = false;
    if constexpr (HAS_CKPT) {
      if (is_ckpt_chunk) {
        did_ckpt = true;
        const float exp_g_ck = __expf(g_ck);
        uint32_t ck_seed = 0u;
        if constexpr (USE_SR) {
          int ck_pos = (seq_lens_ptr != nullptr)
                           ? (seq_lens_ptr[i_n] - seq_T + ckpt_off)
                           : ckpt_off;
          ck_seed = sr_mix_seed(static_cast<uint32_t>(ck_pos),
                                static_cast<uint32_t>(layer_id));
        }
        const int64_t ck_base =
            static_cast<int64_t>(ckpt_slot) * stride_ht_slot +
            static_cast<int64_t>(i_h) * 128 * 128 +
            static_cast<int64_t>(v_global) * 128 + g * 4;
        const uint32_t ck_ebase =
            static_cast<uint32_t>(i_h * 128 * 128 + v_global * 128 + g * 4);
        auto mask_kf = [&](v2i kf, int tbase) -> v2i {
          uint32_t lo = static_cast<uint32_t>(kf[0]);
          uint32_t hi = static_cast<uint32_t>(kf[1]);
          uint32_t m_lo = ((tbase + 0 < ck_L) ? 0x0000FFFFu : 0u) |
                          ((tbase + 1 < ck_L) ? 0xFFFF0000u : 0u);
          uint32_t m_hi = ((tbase + 2 < ck_L) ? 0x0000FFFFu : 0u) |
                          ((tbase + 3 < ck_L) ? 0xFFFF0000u : 0u);
          return v2i{static_cast<int32_t>(lo & m_lo),
                     static_cast<int32_t>(hi & m_hi)};
        };
        auto mma_k_ck = [&](const v2i* kt_b, int kb) -> v4f {
          v4f acc = {0.f, 0.f, 0.f, 0.f};
          const v2i* kp = kt_b + swz_vt64_u2(kb * 16 + m);
          acc = __builtin_mxc_mma_16x16x16bf16(mask_kf(kp[0 * 256], 0 + g * 4),
                                               vc0, acc);
          acc = __builtin_mxc_mma_16x16x16bf16(mask_kf(kp[1 * 256], 16 + g * 4),
                                               vc1, acc);
          acc = __builtin_mxc_mma_16x16x16bf16(mask_kf(kp[2 * 256], 32 + g * 4),
                                               vc2, acc);
          acc = __builtin_mxc_mma_16x16x16bf16(mask_kf(kp[3 * 256], 48 + g * 4),
                                               vc3, acc);
          asm volatile("" ::: "memory");
          return acc;
        };
        store_state_vec4<STATE_DTYPE, USE_SR>(
            ht_ptr, ck_base + 0, fma_v4f(h1_0, exp_g_ck, mma_k_ck(kt_buf0, 0)),
            ck_seed, ck_ebase + 0);
        store_state_vec4<STATE_DTYPE, USE_SR>(
            ht_ptr, ck_base + 16, fma_v4f(h1_1, exp_g_ck, mma_k_ck(kt_buf0, 1)),
            ck_seed, ck_ebase + 16);
        store_state_vec4<STATE_DTYPE, USE_SR>(
            ht_ptr, ck_base + 32, fma_v4f(h1_2, exp_g_ck, mma_k_ck(kt_buf0, 2)),
            ck_seed, ck_ebase + 32);
        store_state_vec4<STATE_DTYPE, USE_SR>(
            ht_ptr, ck_base + 48, fma_v4f(h1_3, exp_g_ck, mma_k_ck(kt_buf0, 3)),
            ck_seed, ck_ebase + 48);
        load_wk(k_seq, stride_k, t0, 64, L_chunk);
        store_kt_smem(1);
        __syncthreads();
        store_state_vec4<STATE_DTYPE, USE_SR>(
            ht_ptr, ck_base + 64, fma_v4f(h2_0, exp_g_ck, mma_k_ck(kt_buf1, 0)),
            ck_seed, ck_ebase + 64);
        store_state_vec4<STATE_DTYPE, USE_SR>(
            ht_ptr, ck_base + 80, fma_v4f(h2_1, exp_g_ck, mma_k_ck(kt_buf1, 1)),
            ck_seed, ck_ebase + 80);
        store_state_vec4<STATE_DTYPE, USE_SR>(
            ht_ptr, ck_base + 96, fma_v4f(h2_2, exp_g_ck, mma_k_ck(kt_buf1, 2)),
            ck_seed, ck_ebase + 96);
        store_state_vec4<STATE_DTYPE, USE_SR>(
            ht_ptr, ck_base + 112,
            fma_v4f(h2_3, exp_g_ck, mma_k_ck(kt_buf1, 3)), ck_seed,
            ck_ebase + 112);
      }
    }

    if (!did_ckpt) {
      load_wk(k_seq, stride_k, t0, 64, L_chunk);
    }
    h1_0 =
        fma_v4f(h1_0, exp_g_last, mma_k_block(kt_buf0, 0, hb0, hb1, hb2, hb3));
    h1_1 =
        fma_v4f(h1_1, exp_g_last, mma_k_block(kt_buf0, 1, hb0, hb1, hb2, hb3));
    h1_2 =
        fma_v4f(h1_2, exp_g_last, mma_k_block(kt_buf0, 2, hb0, hb1, hb2, hb3));
    h1_3 =
        fma_v4f(h1_3, exp_g_last, mma_k_block(kt_buf0, 3, hb0, hb1, hb2, hb3));

    // 6. Transpose-store K2 -> s_wk.kt[1] (already stored if did_ckpt),
    // prefetch NEXT CHUNK W1 behind K2^T @ V_sc!
    if (!did_ckpt) {
      store_kt_smem(1);
    }
    __syncthreads();
    if (i_t + 1 < NT) {
      const int nxt_t0 = (i_t + 1) * 64;
      load_wk(w_seq, stride_w, nxt_t0, 0,
              (seq_T - nxt_t0 < 64) ? (seq_T - nxt_t0) : 64);
    }
    h2_0 =
        fma_v4f(h2_0, exp_g_last, mma_k_block(kt_buf1, 0, hb0, hb1, hb2, hb3));
    h2_1 =
        fma_v4f(h2_1, exp_g_last, mma_k_block(kt_buf1, 1, hb0, hb1, hb2, hb3));
    h2_2 =
        fma_v4f(h2_2, exp_g_last, mma_k_block(kt_buf1, 2, hb0, hb1, hb2, hb3));
    h2_3 =
        fma_v4f(h2_3, exp_g_last, mma_k_block(kt_buf1, 3, hb0, hb1, hb2, hb3));
    __syncthreads();
  }

  // Final state epilogue
  if (store_final_state && ht_ptr != nullptr) {
    bool do_store = true;
    int64_t ht_off = static_cast<int64_t>(i_nh) * 128 * 128;
    if (has_final_indices) {
      int ht_slot = ht_indices_ptr[i_n];
      do_store = (ht_slot > 0) && (ht_slot < num_ht_slots);
      ht_off = static_cast<int64_t>(ht_slot) * stride_ht_slot +
               static_cast<int64_t>(i_h) * 128 * 128;
    }
    if (do_store) {
      uint32_t seed_u32 = 0u;
      if constexpr (USE_SR) {
        int tok_pos = (seq_lens_ptr != nullptr) ? seq_lens_ptr[i_n] : seq_T;
        seed_u32 = sr_mix_seed(static_cast<uint32_t>(tok_pos),
                               static_cast<uint32_t>(layer_id));
      }
      const int64_t ro = ht_off + static_cast<int64_t>(v_global) * 128 + g * 4;
      const uint32_t eb =
          static_cast<uint32_t>(i_h * 128 * 128 + v_global * 128 + g * 4);
      store_state_vec4<STATE_DTYPE, USE_SR>(ht_ptr, ro + 0, h1_0, seed_u32,
                                            eb + 0);
      store_state_vec4<STATE_DTYPE, USE_SR>(ht_ptr, ro + 16, h1_1, seed_u32,
                                            eb + 16);
      store_state_vec4<STATE_DTYPE, USE_SR>(ht_ptr, ro + 32, h1_2, seed_u32,
                                            eb + 32);
      store_state_vec4<STATE_DTYPE, USE_SR>(ht_ptr, ro + 48, h1_3, seed_u32,
                                            eb + 48);
      store_state_vec4<STATE_DTYPE, USE_SR>(ht_ptr, ro + 64, h2_0, seed_u32,
                                            eb + 64);
      store_state_vec4<STATE_DTYPE, USE_SR>(ht_ptr, ro + 80, h2_1, seed_u32,
                                            eb + 80);
      store_state_vec4<STATE_DTYPE, USE_SR>(ht_ptr, ro + 96, h2_2, seed_u32,
                                            eb + 96);
      store_state_vec4<STATE_DTYPE, USE_SR>(ht_ptr, ro + 112, h2_3, seed_u32,
                                            eb + 112);
    }
  }
}

}  // namespace gdn_ch_v2

void chunk_delta_h_v2_c550(
    torch::Tensor k, torch::Tensor u, torch::Tensor w, torch::Tensor v_new,
    torch::Tensor g, torch::Tensor h, c10::optional<torch::Tensor> h0_opt,
    c10::optional<torch::Tensor> ht_opt, torch::Tensor cu_seqlens,
    torch::Tensor chunk_offsets, c10::optional<torch::Tensor> h0_indices_opt,
    c10::optional<torch::Tensor> has_init_opt,
    c10::optional<torch::Tensor> ht_indices_opt,
    c10::optional<torch::Tensor> seq_lens_opt,
    c10::optional<torch::Tensor> ckpt_offsets_opt,
    c10::optional<torch::Tensor> ckpt_indices_opt, int layer_id, bool use_sr) {
  TORCH_CHECK(k.is_cuda() && u.is_cuda() && w.is_cuda() && v_new.is_cuda() &&
                  g.is_cuda() && h.is_cuda(),
              "chunk_delta_h_v2_c550: CUDA tensors required");
  TORCH_CHECK(cu_seqlens.is_cuda() && chunk_offsets.is_cuda() &&
                  cu_seqlens.is_contiguous() && chunk_offsets.is_contiguous() &&
                  cu_seqlens.scalar_type() == torch::kInt32 &&
                  chunk_offsets.scalar_type() == torch::kInt32,
              "chunk_delta_h_v2_c550: int32 contiguous "
              "cu_seqlens/chunk_offsets required");
  TORCH_CHECK(k.scalar_type() == torch::kBFloat16 &&
                  u.scalar_type() == torch::kBFloat16 &&
                  w.scalar_type() == torch::kBFloat16 &&
                  v_new.scalar_type() == torch::kBFloat16 &&
                  h.scalar_type() == torch::kBFloat16 &&
                  g.scalar_type() == torch::kFloat32,
              "chunk_delta_h_v2_c550: bf16 k/u/w/v_new/h and fp32 g required");
  TORCH_CHECK(k.is_contiguous() && u.is_contiguous() && w.is_contiguous() &&
                  v_new.is_contiguous() && g.is_contiguous() &&
                  h.is_contiguous(),
              "chunk_delta_h_v2_c550: contiguous k/u/w/v_new/g/h required");
  TORCH_CHECK(k.dim() == 4 && u.dim() == 4 && w.dim() == 4 &&
                  v_new.dim() == 4 && g.dim() == 3 && h.dim() == 5,
              "chunk_delta_h_v2_c550: invalid ranks");
  const int total_T = static_cast<int>(k.size(1));
  const int Hg = static_cast<int>(k.size(2));
  const int H = static_cast<int>(u.size(2));
  const int N_seqs = static_cast<int>(cu_seqlens.numel()) - 1;
  const int total_NT = static_cast<int>(h.size(1));
  TORCH_CHECK(k.size(0) == 1 && u.size(0) == 1 && w.size(0) == 1 &&
                  v_new.size(0) == 1 && g.size(0) == 1 && h.size(0) == 1 &&
                  u.size(1) == total_T && w.size(1) == total_T &&
                  v_new.size(1) == total_T && g.size(1) == total_T &&
                  w.size(2) == H && v_new.size(2) == H && g.size(2) == H &&
                  h.size(2) == H && k.size(3) == 128 && u.size(3) == 128 &&
                  w.size(3) == 128 && v_new.size(3) == 128 &&
                  h.size(3) == 128 && h.size(4) == 128 && Hg > 0 && H > 0 &&
                  (H % Hg == 0),
              "chunk_delta_h_v2_c550: shape mismatch (K=V=128 required)");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(k.data_ptr()) |
                reinterpret_cast<uintptr_t>(u.data_ptr()) |
                reinterpret_cast<uintptr_t>(w.data_ptr()) |
                reinterpret_cast<uintptr_t>(v_new.data_ptr()) |
                reinterpret_cast<uintptr_t>(h.data_ptr())) &
               15) == 0,
              "chunk_delta_h_v2_c550: 16B alignment required");
  if (N_seqs <= 0 || total_T <= 0) return;
  TORCH_CHECK(chunk_offsets.numel() >= N_seqs &&
                  static_cast<int64_t>(N_seqs) * H <= 65535,
              "chunk_delta_h_v2_c550: grid/chunk_offsets bounds");

  auto check_state_tensor = [&](const torch::Tensor& st, bool indexed,
                                const char* tag) {
    TORCH_CHECK(st.is_cuda() && st.dim() == 4 && st.size(1) == H &&
                    st.size(2) == 128 && st.size(3) == 128 &&
                    st.stride(1) == 128 * 128 && st.stride(2) == 128 &&
                    st.stride(3) == 1 && (st.stride(0) & 3) == 0 &&
                    (reinterpret_cast<uintptr_t>(st.data_ptr()) & 15) == 0,
                "chunk_delta_h_v2_c550: invalid state layout for ", tag);
    if (!indexed) {
      TORCH_CHECK(st.is_contiguous() && st.size(0) == N_seqs,
                  "chunk_delta_h_v2_c550: non-indexed state must be [N, H, "
                  "128, 128] contiguous");
    }
  };

  const bool has_init_idx =
      h0_indices_opt.has_value() && has_init_opt.has_value();
  const bool has_final_idx = ht_indices_opt.has_value();
  const bool has_ckpt =
      ckpt_offsets_opt.has_value() && ckpt_indices_opt.has_value();

  if (has_init_idx) {
    TORCH_CHECK(h0_indices_opt->is_cuda() && h0_indices_opt->is_contiguous() &&
                    h0_indices_opt->scalar_type() == torch::kInt32 &&
                    h0_indices_opt->numel() == N_seqs,
                "chunk_delta_h_v2_c550: invalid h0_indices");
    TORCH_CHECK(has_init_opt->is_cuda() && has_init_opt->is_contiguous() &&
                    (has_init_opt->scalar_type() == torch::kBool ||
                     has_init_opt->scalar_type() == torch::kUInt8) &&
                    has_init_opt->numel() == N_seqs,
                "chunk_delta_h_v2_c550: invalid has_init");
  }
  if (has_final_idx) {
    TORCH_CHECK(ht_indices_opt->is_cuda() && ht_indices_opt->is_contiguous() &&
                    ht_indices_opt->scalar_type() == torch::kInt32 &&
                    ht_indices_opt->numel() == N_seqs,
                "chunk_delta_h_v2_c550: invalid ht_indices");
  }
  if (seq_lens_opt.has_value()) {
    TORCH_CHECK(seq_lens_opt->is_cuda() && seq_lens_opt->is_contiguous() &&
                    seq_lens_opt->scalar_type() == torch::kInt32 &&
                    seq_lens_opt->numel() == N_seqs,
                "chunk_delta_h_v2_c550: invalid seq_lens");
  }
  if (has_ckpt) {
    TORCH_CHECK(
        ckpt_offsets_opt->is_cuda() && ckpt_offsets_opt->is_contiguous() &&
            ckpt_offsets_opt->scalar_type() == torch::kInt32 &&
            ckpt_offsets_opt->numel() == N_seqs &&
            ckpt_indices_opt->is_cuda() && ckpt_indices_opt->is_contiguous() &&
            ckpt_indices_opt->scalar_type() == torch::kInt32 &&
            ckpt_indices_opt->numel() == N_seqs,
        "chunk_delta_h_v2_c550: invalid ckpt tensors");
  }

  int state_dtype = 1;  // 0=fp32, 1=fp16, 2=bf16
  auto dtype_code = [](torch::ScalarType st) -> int {
    if (st == torch::kFloat32) return 0;
    if (st == torch::kFloat16) return 1;
    if (st == torch::kBFloat16) return 2;
    TORCH_CHECK(false, "chunk_delta_h_v2_c550: unsupported state dtype");
    return 1;
  };
  if (h0_opt.has_value()) {
    check_state_tensor(*h0_opt, has_init_idx, "h0");
    state_dtype = dtype_code(h0_opt->scalar_type());
  }
  if (ht_opt.has_value()) {
    check_state_tensor(*ht_opt, has_final_idx, "ht");
    int ht_code = dtype_code(ht_opt->scalar_type());
    if (h0_opt.has_value()) {
      TORCH_CHECK(ht_code == state_dtype,
                  "chunk_delta_h_v2_c550: h0/ht dtype mismatch");
    }
    state_dtype = ht_code;
  }

  const void* h0_p = h0_opt.has_value() ? h0_opt->data_ptr() : nullptr;
  void* ht_p = ht_opt.has_value() ? ht_opt->data_ptr() : nullptr;
  const int64_t sh0 = h0_opt.has_value() ? h0_opt->stride(0) : 0;
  const int64_t sht = ht_opt.has_value() ? ht_opt->stride(0) : 0;
  const int nh0 = h0_opt.has_value() ? static_cast<int>(h0_opt->size(0)) : 0;
  const int nht = ht_opt.has_value() ? static_cast<int>(ht_opt->size(0)) : 0;

  dim3 grid(2u, static_cast<unsigned>(N_seqs * H));
  auto stream = at::cuda::getCurrentCUDAStream();

#define CALL_GDN_CH_V2(SD, SR, CK)                                           \
  gdn_ch_v2::chunk_delta_h_v2_c550_kernel<64, SD, SR, CK>                    \
      <<<grid, 256, 0, stream>>>(                                            \
          reinterpret_cast<const __maca_bfloat16*>(k.data_ptr()),            \
          reinterpret_cast<const __maca_bfloat16*>(u.data_ptr()),            \
          reinterpret_cast<const __maca_bfloat16*>(w.data_ptr()),            \
          reinterpret_cast<__maca_bfloat16*>(v_new.data_ptr()),              \
          g.data_ptr<float>(),                                               \
          reinterpret_cast<__maca_bfloat16*>(h.data_ptr()), h0_p, ht_p,      \
          cu_seqlens.data_ptr<int32_t>(), chunk_offsets.data_ptr<int32_t>(), \
          has_init_idx ? h0_indices_opt->data_ptr<int32_t>() : nullptr,      \
          has_init_idx                                                       \
              ? reinterpret_cast<const uint8_t*>(has_init_opt->data_ptr())   \
              : nullptr,                                                     \
          has_final_idx ? ht_indices_opt->data_ptr<int32_t>() : nullptr,     \
          seq_lens_opt.has_value() ? seq_lens_opt->data_ptr<int32_t>()       \
                                   : nullptr,                                \
          has_ckpt ? ckpt_offsets_opt->data_ptr<int32_t>() : nullptr,        \
          has_ckpt ? ckpt_indices_opt->data_ptr<int32_t>() : nullptr, sh0,   \
          sht, H, Hg, N_seqs, total_T, total_NT, nh0, nht, layer_id,         \
          h0_opt.has_value() ? 1 : 0, ht_opt.has_value() ? 1 : 0,            \
          has_init_idx ? 1 : 0, has_final_idx ? 1 : 0)

  if (state_dtype == 1) {
    if (use_sr) {
      if (has_ckpt)
        CALL_GDN_CH_V2(1, true, true);
      else
        CALL_GDN_CH_V2(1, true, false);
    } else {
      if (has_ckpt)
        CALL_GDN_CH_V2(1, false, true);
      else
        CALL_GDN_CH_V2(1, false, false);
    }
  } else if (state_dtype == 2) {
    if (use_sr) {
      if (has_ckpt)
        CALL_GDN_CH_V2(2, true, true);
      else
        CALL_GDN_CH_V2(2, true, false);
    } else {
      if (has_ckpt)
        CALL_GDN_CH_V2(2, false, true);
      else
        CALL_GDN_CH_V2(2, false, false);
    }
  } else {
    if (has_ckpt)
      CALL_GDN_CH_V2(0, false, true);
    else
      CALL_GDN_CH_V2(0, false, false);
  }
#undef CALL_GDN_CH_V2
}

// =============================================================================
// Wave 27 Option B Virtual-Segment chunk_delta_h_v2_vseg_c550 (STRICT bd=0!)
//   - Exact #476 signature: (k, w, u, g, h, v_new, ssm_state, state_indices,
//     has_initial_state, req_seg_offsets, seg_cu_seqlens, seg_chunk_offsets,
//     seg_end_pos, seg_ckpt_req_idx, ckpt_indices, layer_id, use_sr)
//   - Hybrid dispatch:
//       * N_reqs >= 2 -> BV=64 (2x lower W/K HBM traffic: ~8.4ms on 8x512,
//       ~22ms on 2x4096!)
//       * N_reqs == 1 -> BV=32 NW=4 2buf (128 CTAs -> all 104 SMs
//       active: 2.73ms on 527, 17.3ms on 4007!)
//   - In-register deterministic FP16/BF16 SR round-trip at segment boundaries
//   (0 HBM round-trip!)
// =============================================================================
namespace gdn_ch_vseg {
__device__ __forceinline__ float nf_sub(float a, float b) {
  float r = a - b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ float nf_mul(float a, float b) {
  float r = a * b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ uint16_t fast_bf16_u16(float x) {
  uint32_t u = __float_as_uint(x);
  u = u + 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  return __uint_as_float(u);
}
__device__ __forceinline__ uint32_t pack_u16x2(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
__device__ __forceinline__ v2i pack_bf4_v2i(uint16_t b0, uint16_t b1,
                                            uint16_t b2, uint16_t b3) {
  v2i r;
  r[0] = static_cast<int32_t>(pack_u16x2(b0, b1));
  r[1] = static_cast<int32_t>(pack_u16x2(b2, b3));
  return r;
}
__device__ __forceinline__ v2i f4_to_bf4_v2i(v4f x) {
  return pack_bf4_v2i(fast_bf16_u16(x[0]), fast_bf16_u16(x[1]),
                      fast_bf16_u16(x[2]), fast_bf16_u16(x[3]));
}
__device__ __forceinline__ v4f fma_v4f(v4f a, float s, v4f b) {
  return v4f{fmaf(a[0], s, b[0]), fmaf(a[1], s, b[1]), fmaf(a[2], s, b[2]),
             fmaf(a[3], s, b[3])};
}
__device__ __forceinline__ uint4 warp_shfl_transpose_4x8_16b(uint4 in,
                                                             int r_sub) {
  const int b0 = r_sub & 1, b1 = r_sub >> 1;
  const uint32_t w0 = in.x, w1 = in.y, w2 = in.z, w3 = in.w;
  const uint32_t p0 = __shfl_xor_sync(~0ULL, b0 ? w0 : w1, 8);
  const uint32_t p1 = __shfl_xor_sync(~0ULL, b0 ? w2 : w3, 8);
  const uint32_t a0 = b0 ? p0 : w0, a1 = b0 ? w1 : p0;
  const uint32_t c0 = b0 ? p1 : w2, c1 = b0 ? w3 : p1;
  const uint32_t r0 = __shfl_xor_sync(~0ULL, b1 ? a0 : c0, 16);
  const uint32_t r1 = __shfl_xor_sync(~0ULL, b1 ? a1 : c1, 16);
  const uint32_t x0 = b1 ? r0 : a0, x1 = b1 ? r1 : a1;
  const uint32_t x2 = b1 ? c0 : r0, x3 = b1 ? c1 : r1;
  uint4 out;
  out.x = (x0 & 0xFFFFu) | (x1 << 16);
  out.y = (x2 & 0xFFFFu) | (x3 << 16);
  out.z = (x0 >> 16) | (x1 & 0xFFFF0000u);
  out.w = (x2 >> 16) | (x3 & 0xFFFF0000u);
  return out;
}
__device__ __forceinline__ int swz_vt64_pair(int pair) {
  return pair ^ (pair >> 2);
}
__device__ __forceinline__ int swz_vt64_u2(int col64) {
  const int pair = col64 >> 1;
  return ((pair ^ (pair >> 2)) << 1) | (col64 & 1);
}
__device__ __forceinline__ uint32_t sr_mix_seed(uint32_t token_pos,
                                                uint32_t layer_id) {
  uint32_t s = (token_pos * 0x9E3779B9u) ^ (layer_id * 0x85EBCA6Bu);
  s = (s ^ (s >> 16)) * 0x45D9F3Bu;
  return s ^ (s >> 16);
}
__device__ __forceinline__ uint16_t sr_f32_to_f16_u16(float x_f32,
                                                      uint32_t seed_u32,
                                                      uint32_t elem_idx) {
  uint32_t h = seed_u32 ^ elem_idx;
  h = (h ^ (h >> 16)) * 0x45D9F3Bu;
  h = (h ^ (h >> 16)) * 0x45D9F3Bu;
  uint32_t r13 = (h ^ (h >> 16)) & 0x1FFFu;
  float xc = fminf(fmaxf(x_f32, -65504.0f), 65504.0f);
  float xr = __uint_as_float((__float_as_uint(xc) + r13) & 0xFFFFE000u);
  __half out_h = __float2half(xr);
  return *reinterpret_cast<uint16_t*>(&out_h);
}
__device__ __forceinline__ uint16_t sr_f32_to_bf16_u16(float x_f32,
                                                       uint32_t seed_u32,
                                                       uint32_t elem_idx) {
  uint32_t h = seed_u32 ^ elem_idx;
  h = (h ^ (h >> 16)) * 0x45D9F3Bu;
  h = (h ^ (h >> 16)) * 0x45D9F3Bu;
  uint32_t r16 = (h ^ (h >> 16)) & 0xFFFFu;
  float xc = fminf(fmaxf(x_f32, -3.38953139e38f), 3.38953139e38f);
  uint32_t u_sr = (__float_as_uint(xc) + r16) & 0xFFFF0000u;
  return static_cast<uint16_t>(u_sr >> 16);
}

template <int STATE_DTYPE>
__device__ __forceinline__ v4f load_state_vec4(const void* base_ptr,
                                               int64_t elem_off) {
  if constexpr (STATE_DTYPE == 0) {
    float4 f4 = *reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(base_ptr) + elem_off);
    return v4f{f4.x, f4.y, f4.z, f4.w};
  } else if constexpr (STATE_DTYPE == 1) {
    uint2 pk = *reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(base_ptr) + elem_off);
    const __half* h = reinterpret_cast<const __half*>(&pk);
    return v4f{__half2float(h[0]), __half2float(h[1]), __half2float(h[2]),
               __half2float(h[3])};
  } else {
    uint2 pk = *reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(base_ptr) + elem_off);
    const uint16_t* b = reinterpret_cast<const uint16_t*>(&pk);
    return v4f{bf16_u16_to_f32(b[0]), bf16_u16_to_f32(b[1]),
               bf16_u16_to_f32(b[2]), bf16_u16_to_f32(b[3])};
  }
}

template <int STATE_DTYPE, bool USE_SR>
__device__ __forceinline__ v4f vseg_boundary_state_vec4(
    void* base_ptr, int64_t ck_off, int64_t ht_off, bool do_ck, bool do_ht,
    bool do_round_back, v4f val, uint32_t seed_u32, uint32_t base_elem_u32) {
  if constexpr (STATE_DTYPE == 0) {
    float4 f4 = make_float4(val[0], val[1], val[2], val[3]);
    if (do_ck)
      *reinterpret_cast<float4*>(reinterpret_cast<float*>(base_ptr) + ck_off) =
          f4;
    if (do_ht)
      *reinterpret_cast<float4*>(reinterpret_cast<float*>(base_ptr) + ht_off) =
          f4;
    asm volatile("" ::: "memory");
    return val;
  } else if constexpr (STATE_DTYPE == 1) {
    uint16_t o0, o1, o2, o3;
    if constexpr (USE_SR) {
      o0 = sr_f32_to_f16_u16(val[0], seed_u32, base_elem_u32 + 0u);
      o1 = sr_f32_to_f16_u16(val[1], seed_u32, base_elem_u32 + 1u);
      o2 = sr_f32_to_f16_u16(val[2], seed_u32, base_elem_u32 + 2u);
      o3 = sr_f32_to_f16_u16(val[3], seed_u32, base_elem_u32 + 3u);
    } else {
      __half h0 = __float2half(val[0]), h1 = __float2half(val[1]);
      __half h2 = __float2half(val[2]), h3 = __float2half(val[3]);
      o0 = *reinterpret_cast<uint16_t*>(&h0);
      o1 = *reinterpret_cast<uint16_t*>(&h1);
      o2 = *reinterpret_cast<uint16_t*>(&h2);
      o3 = *reinterpret_cast<uint16_t*>(&h3);
    }
    uint2 pk = make_uint2(pack_u16x2(o0, o1), pack_u16x2(o2, o3));
    if (do_ck)
      *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(base_ptr) +
                                ck_off) = pk;
    if (do_ht)
      *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(base_ptr) +
                                ht_off) = pk;
    asm volatile("" ::: "memory");
    if (do_round_back) {
      const __half* hh = reinterpret_cast<const __half*>(&pk);
      return v4f{__half2float(hh[0]), __half2float(hh[1]), __half2float(hh[2]),
                 __half2float(hh[3])};
    }
    return val;
  } else {
    uint16_t o0, o1, o2, o3;
    if constexpr (USE_SR) {
      o0 = sr_f32_to_bf16_u16(val[0], seed_u32, base_elem_u32 + 0u);
      o1 = sr_f32_to_bf16_u16(val[1], seed_u32, base_elem_u32 + 1u);
      o2 = sr_f32_to_bf16_u16(val[2], seed_u32, base_elem_u32 + 2u);
      o3 = sr_f32_to_bf16_u16(val[3], seed_u32, base_elem_u32 + 3u);
    } else {
      o0 = fast_bf16_u16(val[0]);
      o1 = fast_bf16_u16(val[1]);
      o2 = fast_bf16_u16(val[2]);
      o3 = fast_bf16_u16(val[3]);
    }
    uint2 pk = make_uint2(pack_u16x2(o0, o1), pack_u16x2(o2, o3));
    if (do_ck)
      *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(base_ptr) +
                                ck_off) = pk;
    if (do_ht)
      *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(base_ptr) +
                                ht_off) = pk;
    asm volatile("" ::: "memory");
    if (do_round_back) {
      return v4f{bf16_u16_to_f32(o0), bf16_u16_to_f32(o1), bf16_u16_to_f32(o2),
                 bf16_u16_to_f32(o3)};
    }
    return val;
  }
}

template <int STATE_DTYPE, bool USE_SR>
__global__ void __launch_bounds__(256) chunk_delta_h_v2_bv64_vseg_kernel(
    const __maca_bfloat16* __restrict__ k_ptr,
    const __maca_bfloat16* __restrict__ w_ptr,
    const __maca_bfloat16* __restrict__ u_ptr, const float* __restrict__ g_ptr,
    __maca_bfloat16* __restrict__ h_ptr,
    __maca_bfloat16* __restrict__ v_new_ptr, void* __restrict__ ssm_state_ptr,
    const int32_t* __restrict__ state_indices_ptr,
    const uint8_t* __restrict__ has_initial_state_ptr,
    const int32_t* __restrict__ req_seg_offsets_ptr,
    const int32_t* __restrict__ seg_cu_seqlens_ptr,
    const int32_t* __restrict__ seg_chunk_offsets_ptr,
    const int32_t* __restrict__ seg_end_pos_ptr,
    const int32_t* __restrict__ seg_ckpt_req_idx_ptr,
    const int32_t* __restrict__ ckpt_indices_ptr, int64_t stride_state_slot,
    int H, int Hg, int N_reqs, int total_segs, int total_T, int total_NT,
    int num_slots, int num_ckpt_reqs, int layer_id) {
  const int i_v = blockIdx.x;
  const int i_nh = blockIdx.y;
  if (i_v >= 2 || i_nh >= N_reqs * H) return;
  const int i_n = i_nh / H;
  const int i_h = i_nh - i_n * H;
  const int i_hg = i_h / (H / Hg);

  const int seg_start = req_seg_offsets_ptr[i_n];
  const int seg_end = req_seg_offsets_ptr[i_n + 1];
  if (seg_start < 0 || seg_end <= seg_start || seg_end > total_segs) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;
  const int m = lid & 15;
  const int g = lid >> 4;
  const int v_local = wid * 16 + m;
  const int v_global = i_v * 64 + v_local;

  alignas(16) __shared__ union {
    uint4 w[2][64][8];
    uint4 kt[2][16][32];
  } s_wk;
  alignas(16) __shared__ union {
    uint4 u[64][8];
    uint4 h[64][8];
  } s_uh;
  __shared__ float s_g[64];
  __shared__ int32_t s_seg[6];

  const int64_t stride_k = static_cast<int64_t>(Hg) * 128;
  const int64_t stride_w = static_cast<int64_t>(H) * 128;
  const int64_t stride_v = static_cast<int64_t>(H) * 128;
  const int64_t stride_h = static_cast<int64_t>(H) * 128 * 128;

  v4f h1_0 = {0.f, 0.f, 0.f, 0.f}, h1_1 = {0.f, 0.f, 0.f, 0.f};
  v4f h1_2 = {0.f, 0.f, 0.f, 0.f}, h1_3 = {0.f, 0.f, 0.f, 0.f};
  v4f h2_0 = {0.f, 0.f, 0.f, 0.f}, h2_1 = {0.f, 0.f, 0.f, 0.f};
  v4f h2_2 = {0.f, 0.f, 0.f, 0.f}, h2_3 = {0.f, 0.f, 0.f, 0.f};

  const int st_slot = state_indices_ptr[i_n];
  if (has_initial_state_ptr[i_n] != 0 && st_slot > 0 && st_slot < num_slots) {
    const int64_t ro = static_cast<int64_t>(st_slot) * stride_state_slot +
                       static_cast<int64_t>(i_h) * 128 * 128 +
                       static_cast<int64_t>(v_global) * 128 + g * 4;
    h1_0 = load_state_vec4<STATE_DTYPE>(ssm_state_ptr, ro + 0);
    h1_1 = load_state_vec4<STATE_DTYPE>(ssm_state_ptr, ro + 16);
    h1_2 = load_state_vec4<STATE_DTYPE>(ssm_state_ptr, ro + 32);
    h1_3 = load_state_vec4<STATE_DTYPE>(ssm_state_ptr, ro + 48);
    h2_0 = load_state_vec4<STATE_DTYPE>(ssm_state_ptr, ro + 64);
    h2_1 = load_state_vec4<STATE_DTYPE>(ssm_state_ptr, ro + 80);
    h2_2 = load_state_vec4<STATE_DTYPE>(ssm_state_ptr, ro + 96);
    h2_3 = load_state_vec4<STATE_DTYPE>(ssm_state_ptr, ro + 112);
  }

  for (int s = seg_start; s < seg_end; ++s) {
    if (tid == 0) {
      s_seg[0] = seg_cu_seqlens_ptr[s];
      s_seg[1] = seg_cu_seqlens_ptr[s + 1];
      s_seg[2] = seg_chunk_offsets_ptr[s];
      s_seg[3] = seg_end_pos_ptr[s];
      int ck_r = seg_ckpt_req_idx_ptr[s];
      s_seg[4] =
          (ck_r >= 0 && ck_r < num_ckpt_reqs && ckpt_indices_ptr != nullptr)
              ? ckpt_indices_ptr[ck_r]
              : -1;
      s_seg[5] = st_slot;
    }
    __syncthreads();
    const int bos = s_seg[0];
    const int eos = s_seg[1];
    if (bos < 0 || eos < bos || eos > total_T) return;
    const int seq_T = eos - bos;
    const int NT = (seq_T + 63) >> 6;
    const int boh = s_seg[2];
    if (boh < 0 || boh + NT > total_NT) return;

    auto get_k_seq = [&]() {
      return k_ptr + (static_cast<int64_t>(s_seg[0]) * Hg + i_hg) * 128;
    };
    auto get_w_seq = [&]() {
      return w_ptr + (static_cast<int64_t>(s_seg[0]) * H + i_h) * 128;
    };
    auto get_u_seq = [&]() {
      return u_ptr + (static_cast<int64_t>(s_seg[0]) * H + i_h) * 128 +
             i_v * 64;
    };
    auto get_vn_seq = [&]() {
      return v_new_ptr + (static_cast<int64_t>(s_seg[0]) * H + i_h) * 128 +
             i_v * 64;
    };
    auto get_g_seq = [&]() {
      return g_ptr + static_cast<int64_t>(s_seg[0]) * H + i_h;
    };
    auto get_h_seq = [&]() {
      return h_ptr + (static_cast<int64_t>(s_seg[2]) * H + i_h) * (128 * 128) +
             static_cast<int64_t>(i_v * 64) * 128;
    };

    uint4 wr0 = make_uint4(0u, 0u, 0u, 0u), wr1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 ur0 = make_uint4(0u, 0u, 0u, 0u), ur1 = make_uint4(0u, 0u, 0u, 0u);

    auto load_wk = [&](const __maca_bfloat16* base, int64_t stride, int t0,
                       int k_off, int L_ch) {
      const int wk_u4 = tid & 7, wk_r0 = tid >> 3;
      const __maca_bfloat16* p = base + k_off + wk_u4 * 8;
      wr0 = (wk_r0 < L_ch) ? *reinterpret_cast<const uint4*>(
                                 p + static_cast<int64_t>(t0 + wk_r0) * stride)
                           : make_uint4(0u, 0u, 0u, 0u);
      wr1 = (wk_r0 + 32 < L_ch)
                ? *reinterpret_cast<const uint4*>(
                      p + static_cast<int64_t>(t0 + wk_r0 + 32) * stride)
                : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_w_smem = [&](int buf) {
      const int wk_u4 = tid & 7, wk_r0 = tid >> 3,
                wk_swz0 = wk_u4 ^ (wk_r0 & 7);
      s_wk.w[buf][wk_r0][wk_swz0] = wr0;
      s_wk.w[buf][wk_r0 + 32][wk_swz0] = wr1;
    };
    auto store_kt_smem = [&](int buf) {
      const int wk_u4 = tid & 7, w_r_loc = lid >> 3, w_r_sub = w_r_loc & 3,
                w_rg_loc = w_r_loc >> 2;
      const int vt_pair = swz_vt64_pair(wk_u4 * 4 + w_r_sub);
      s_wk.kt[buf][wid * 2 + w_rg_loc][vt_pair] =
          warp_shfl_transpose_4x8_16b(wr0, w_r_sub);
      s_wk.kt[buf][8 + wid * 2 + w_rg_loc][vt_pair] =
          warp_shfl_transpose_4x8_16b(wr1, w_r_sub);
    };
    auto load_u = [&](int t0, int L_ch) {
      const int u_u4 = tid & 7, u_r0 = tid >> 3;
      const __maca_bfloat16* p = get_u_seq() + u_u4 * 8;
      ur0 = (u_r0 < L_ch) ? *reinterpret_cast<const uint4*>(
                                p + static_cast<int64_t>(t0 + u_r0) * stride_v)
                          : make_uint4(0u, 0u, 0u, 0u);
      ur1 = (u_r0 + 32 < L_ch)
                ? *reinterpret_cast<const uint4*>(
                      p + static_cast<int64_t>(t0 + u_r0 + 32) * stride_v)
                : make_uint4(0u, 0u, 0u, 0u);
    };

    if (NT > 0) {
      load_wk(get_w_seq(), stride_w, 0, 0, (seq_T < 64) ? seq_T : 64);
    }

    for (int i_t = 0; i_t < NT; ++i_t) {
      int z_licm = 0;
      asm("" : "+r"(z_licm));
      const v2i* w_buf0 = reinterpret_cast<const v2i*>(s_wk.w[0]) + z_licm;
      const v2i* w_buf1 = reinterpret_cast<const v2i*>(s_wk.w[1]) + z_licm;
      const v2i* kt_buf0 = reinterpret_cast<const v2i*>(s_wk.kt[0][g]) + z_licm;
      const v2i* kt_buf1 = reinterpret_cast<const v2i*>(s_wk.kt[1][g]) + z_licm;
      const int w_swz_v2i = (m & 7) << 1;
      const int h_swz_wr_u2 = (v_local & 7) << 1;

      auto mma_w_block = [&](const v2i* w_buf, int tb, v2i b0, v2i b1, v2i b2,
                             v2i b3, v4f acc) -> v4f {
        const v2i* wrow = w_buf + (tb * 16 + m) * 16;
        acc =
            __builtin_mxc_mma_16x16x16bf16(wrow[(0 + g) ^ w_swz_v2i], b0, acc);
        acc =
            __builtin_mxc_mma_16x16x16bf16(wrow[(4 + g) ^ w_swz_v2i], b1, acc);
        acc =
            __builtin_mxc_mma_16x16x16bf16(wrow[(8 + g) ^ w_swz_v2i], b2, acc);
        acc =
            __builtin_mxc_mma_16x16x16bf16(wrow[(12 + g) ^ w_swz_v2i], b3, acc);
        asm volatile("" ::: "memory");
        return acc;
      };
      auto mma_k_block = [&](const v2i* kt_buf, int kb, v2i v0, v2i v1, v2i v2,
                             v2i v3) -> v4f {
        v4f acc = {0.f, 0.f, 0.f, 0.f};
        const v2i* kb_ptr = kt_buf + swz_vt64_u2(kb * 16 + m);
        acc = __builtin_mxc_mma_16x16x16bf16(kb_ptr[0 * 256], v0, acc);
        acc = __builtin_mxc_mma_16x16x16bf16(kb_ptr[1 * 256], v1, acc);
        acc = __builtin_mxc_mma_16x16x16bf16(kb_ptr[2 * 256], v2, acc);
        acc = __builtin_mxc_mma_16x16x16bf16(kb_ptr[3 * 256], v3, acc);
        asm volatile("" ::: "memory");
        return acc;
      };

      const int t0 = i_t * 64;
      const int L_chunk = (seq_T - t0 < 64) ? (seq_T - t0) : 64;

      store_w_smem(0);
      if (tid < 64)
        s_g[tid] = (tid < L_chunk)
                       ? get_g_seq()[static_cast<int64_t>(t0 + tid) * H]
                       : 0.0f;
      v2i hb0 = f4_to_bf4_v2i(h1_0), hb1 = f4_to_bf4_v2i(h1_1);
      v2i hb2 = f4_to_bf4_v2i(h1_2), hb3 = f4_to_bf4_v2i(h1_3);
      {
        uint2* sh_u2 = reinterpret_cast<uint2*>(s_uh.h[v_local]) + z_licm;
        sh_u2[(0 + g) ^ h_swz_wr_u2] = make_uint2(
            static_cast<uint32_t>(hb0[0]), static_cast<uint32_t>(hb0[1]));
        sh_u2[(4 + g) ^ h_swz_wr_u2] = make_uint2(
            static_cast<uint32_t>(hb1[0]), static_cast<uint32_t>(hb1[1]));
        sh_u2[(8 + g) ^ h_swz_wr_u2] = make_uint2(
            static_cast<uint32_t>(hb2[0]), static_cast<uint32_t>(hb2[1]));
        sh_u2[(12 + g) ^ h_swz_wr_u2] = make_uint2(
            static_cast<uint32_t>(hb3[0]), static_cast<uint32_t>(hb3[1]));
      }
      __syncthreads();

      {
        const int h_u4 = tid & 7, h_r0 = tid >> 3, h_swz_rd = h_u4 ^ (h_r0 & 7);
        __maca_bfloat16* h_blk =
            get_h_seq() + static_cast<int64_t>(i_t) * stride_h;
        *reinterpret_cast<uint4*>(h_blk + static_cast<int64_t>(h_r0) * 128 +
                                  h_u4 * 8) = s_uh.h[h_r0][h_swz_rd];
        *reinterpret_cast<uint4*>(
            h_blk + static_cast<int64_t>(h_r0 + 32) * 128 + h_u4 * 8) =
            s_uh.h[h_r0 + 32][h_swz_rd];
      }
      load_wk(get_w_seq(), stride_w, t0, 64, L_chunk);

      v4f vp0 =
          mma_w_block(w_buf0, 0, hb0, hb1, hb2, hb3, v4f{0.f, 0.f, 0.f, 0.f});
      v4f vp1 =
          mma_w_block(w_buf0, 1, hb0, hb1, hb2, hb3, v4f{0.f, 0.f, 0.f, 0.f});
      v4f vp2 =
          mma_w_block(w_buf0, 2, hb0, hb1, hb2, hb3, v4f{0.f, 0.f, 0.f, 0.f});
      v4f vp3 =
          mma_w_block(w_buf0, 3, hb0, hb1, hb2, hb3, v4f{0.f, 0.f, 0.f, 0.f});
      __syncthreads();

      store_w_smem(1);
      hb0 = f4_to_bf4_v2i(h2_0);
      hb1 = f4_to_bf4_v2i(h2_1);
      hb2 = f4_to_bf4_v2i(h2_2);
      hb3 = f4_to_bf4_v2i(h2_3);
      {
        uint2* sh_u2 = reinterpret_cast<uint2*>(s_uh.h[v_local]) + z_licm;
        sh_u2[(0 + g) ^ h_swz_wr_u2] = make_uint2(
            static_cast<uint32_t>(hb0[0]), static_cast<uint32_t>(hb0[1]));
        sh_u2[(4 + g) ^ h_swz_wr_u2] = make_uint2(
            static_cast<uint32_t>(hb1[0]), static_cast<uint32_t>(hb1[1]));
        sh_u2[(8 + g) ^ h_swz_wr_u2] = make_uint2(
            static_cast<uint32_t>(hb2[0]), static_cast<uint32_t>(hb2[1]));
        sh_u2[(12 + g) ^ h_swz_wr_u2] = make_uint2(
            static_cast<uint32_t>(hb3[0]), static_cast<uint32_t>(hb3[1]));
      }
      __syncthreads();

      {
        const int h_u4 = tid & 7, h_r0 = tid >> 3, h_swz_rd = h_u4 ^ (h_r0 & 7);
        __maca_bfloat16* h_blk =
            get_h_seq() + static_cast<int64_t>(i_t) * stride_h;
        *reinterpret_cast<uint4*>(h_blk + static_cast<int64_t>(h_r0) * 128 +
                                  64 + h_u4 * 8) = s_uh.h[h_r0][h_swz_rd];
        *reinterpret_cast<uint4*>(
            h_blk + static_cast<int64_t>(h_r0 + 32) * 128 + 64 + h_u4 * 8) =
            s_uh.h[h_r0 + 32][h_swz_rd];
      }
      load_u(t0, L_chunk);

      vp0 = mma_w_block(w_buf1, 0, hb0, hb1, hb2, hb3, vp0);
      vp1 = mma_w_block(w_buf1, 1, hb0, hb1, hb2, hb3, vp1);
      vp2 = mma_w_block(w_buf1, 2, hb0, hb1, hb2, hb3, vp2);
      vp3 = mma_w_block(w_buf1, 3, hb0, hb1, hb2, hb3, vp3);
      __syncthreads();

      {
        const int u_u4 = tid & 7, u_r0 = tid >> 3,
                  u_swz_store = u_u4 ^ (((u_r0 >> 2) & 3) << 1);
        s_uh.u[u_r0][u_swz_store] = ur0;
        s_uh.u[u_r0 + 32][u_swz_store] = ur1;
      }
      __syncthreads();

      load_wk(get_k_seq(), stride_k, t0, 0, L_chunk);

      const float g_last = s_g[L_chunk - 1];
      const float exp_g_last = __expf(g_last);
      {
        uint16_t* u16 = reinterpret_cast<uint16_t*>(s_uh.u) + z_licm;
        const int u_v_phys = v_local ^ (g << 4);
        auto proc_v_blk = [&](int tb, v4f vp) -> v2i {
          const int tbase = tb * 16 + g * 4;
          float bv0 =
              nf_sub(bf16_u16_to_f32(u16[(tbase + 0) * 64 + u_v_phys]), vp[0]);
          float bv1 =
              nf_sub(bf16_u16_to_f32(u16[(tbase + 1) * 64 + u_v_phys]), vp[1]);
          float bv2 =
              nf_sub(bf16_u16_to_f32(u16[(tbase + 2) * 64 + u_v_phys]), vp[2]);
          float bv3 =
              nf_sub(bf16_u16_to_f32(u16[(tbase + 3) * 64 + u_v_phys]), vp[3]);
          u16[(tbase + 0) * 64 + u_v_phys] = fast_bf16_u16(bv0);
          u16[(tbase + 1) * 64 + u_v_phys] = fast_bf16_u16(bv1);
          u16[(tbase + 2) * 64 + u_v_phys] = fast_bf16_u16(bv2);
          u16[(tbase + 3) * 64 + u_v_phys] = fast_bf16_u16(bv3);
          uint16_t c0 = fast_bf16_u16(
              (tbase + 0 < L_chunk)
                  ? nf_mul(bv0, __expf(nf_sub(g_last, s_g[tbase + 0])))
                  : 0.0f);
          uint16_t c1 = fast_bf16_u16(
              (tbase + 1 < L_chunk)
                  ? nf_mul(bv1, __expf(nf_sub(g_last, s_g[tbase + 1])))
                  : 0.0f);
          uint16_t c2 = fast_bf16_u16(
              (tbase + 2 < L_chunk)
                  ? nf_mul(bv2, __expf(nf_sub(g_last, s_g[tbase + 2])))
                  : 0.0f);
          uint16_t c3 = fast_bf16_u16(
              (tbase + 3 < L_chunk)
                  ? nf_mul(bv3, __expf(nf_sub(g_last, s_g[tbase + 3])))
                  : 0.0f);
          asm volatile("" ::: "memory");
          return pack_bf4_v2i(c0, c1, c2, c3);
        };
        hb0 = proc_v_blk(0, vp0);
        hb1 = proc_v_blk(1, vp1);
        hb2 = proc_v_blk(2, vp2);
        hb3 = proc_v_blk(3, vp3);
      }
      __syncthreads();

      {
        const int u_u4 = tid & 7, u_r0 = tid >> 3,
                  u_swz_store = u_u4 ^ (((u_r0 >> 2) & 3) << 1);
        __maca_bfloat16* vns = get_vn_seq();
        if (u_r0 < L_chunk)
          *reinterpret_cast<uint4*>(
              vns + static_cast<int64_t>(t0 + u_r0) * stride_v + u_u4 * 8) =
              s_uh.u[u_r0][u_swz_store];
        if (u_r0 + 32 < L_chunk)
          *reinterpret_cast<uint4*>(
              vns + static_cast<int64_t>(t0 + u_r0 + 32) * stride_v +
              u_u4 * 8) = s_uh.u[u_r0 + 32][u_swz_store];
      }
      store_kt_smem(0);
      __syncthreads();

      load_wk(get_k_seq(), stride_k, t0, 64, L_chunk);
      h1_0 = fma_v4f(h1_0, exp_g_last,
                     mma_k_block(kt_buf0, 0, hb0, hb1, hb2, hb3));
      h1_1 = fma_v4f(h1_1, exp_g_last,
                     mma_k_block(kt_buf0, 1, hb0, hb1, hb2, hb3));
      h1_2 = fma_v4f(h1_2, exp_g_last,
                     mma_k_block(kt_buf0, 2, hb0, hb1, hb2, hb3));
      h1_3 = fma_v4f(h1_3, exp_g_last,
                     mma_k_block(kt_buf0, 3, hb0, hb1, hb2, hb3));

      store_kt_smem(1);
      __syncthreads();
      if (i_t + 1 < NT) {
        const int nxt_t0 = (i_t + 1) * 64;
        load_wk(get_w_seq(), stride_w, nxt_t0, 0,
                (seq_T - nxt_t0 < 64) ? (seq_T - nxt_t0) : 64);
      }
      h2_0 = fma_v4f(h2_0, exp_g_last,
                     mma_k_block(kt_buf1, 0, hb0, hb1, hb2, hb3));
      h2_1 = fma_v4f(h2_1, exp_g_last,
                     mma_k_block(kt_buf1, 1, hb0, hb1, hb2, hb3));
      h2_2 = fma_v4f(h2_2, exp_g_last,
                     mma_k_block(kt_buf1, 2, hb0, hb1, hb2, hb3));
      h2_3 = fma_v4f(h2_3, exp_g_last,
                     mma_k_block(kt_buf1, 3, hb0, hb1, hb2, hb3));
      __syncthreads();
    }

    // End of virtual segment s: exact in-register FP16/BF16 SR round-trip +
    // optional ckpt / final store!
    const bool is_last = (s + 1 == seg_end);
    const int ck_slot = s_seg[4];
    const int cur_ht_slot = s_seg[5];
    const bool do_ck = (ck_slot > 0) && (ck_slot < num_slots);
    const bool do_ht = is_last && (cur_ht_slot > 0) &&
                       (cur_ht_slot < num_slots) &&
                       (!do_ck || cur_ht_slot != ck_slot);
    const bool do_round_back = !is_last;
    if (do_ck || do_ht || do_round_back) {
      uint32_t seed_s = 0u;
      if constexpr (USE_SR) {
        seed_s = sr_mix_seed(static_cast<uint32_t>(s_seg[3]),
                             static_cast<uint32_t>(layer_id));
      }
      const int64_t head_elem = static_cast<int64_t>(i_h) * 128 * 128 +
                                static_cast<int64_t>(v_global) * 128 + g * 4;
      const int64_t ck_ro0 =
          static_cast<int64_t>(do_ck ? ck_slot : 0) * stride_state_slot +
          head_elem;
      const int64_t ht_ro0 =
          static_cast<int64_t>(do_ht ? cur_ht_slot : 0) * stride_state_slot +
          head_elem;
      const uint32_t eb0 = static_cast<uint32_t>(head_elem);
      h1_0 = vseg_boundary_state_vec4<STATE_DTYPE, USE_SR>(
          ssm_state_ptr, ck_ro0 + 0, ht_ro0 + 0, do_ck, do_ht, do_round_back,
          h1_0, seed_s, eb0 + 0);
      h1_1 = vseg_boundary_state_vec4<STATE_DTYPE, USE_SR>(
          ssm_state_ptr, ck_ro0 + 16, ht_ro0 + 16, do_ck, do_ht, do_round_back,
          h1_1, seed_s, eb0 + 16);
      h1_2 = vseg_boundary_state_vec4<STATE_DTYPE, USE_SR>(
          ssm_state_ptr, ck_ro0 + 32, ht_ro0 + 32, do_ck, do_ht, do_round_back,
          h1_2, seed_s, eb0 + 32);
      h1_3 = vseg_boundary_state_vec4<STATE_DTYPE, USE_SR>(
          ssm_state_ptr, ck_ro0 + 48, ht_ro0 + 48, do_ck, do_ht, do_round_back,
          h1_3, seed_s, eb0 + 48);
      h2_0 = vseg_boundary_state_vec4<STATE_DTYPE, USE_SR>(
          ssm_state_ptr, ck_ro0 + 64, ht_ro0 + 64, do_ck, do_ht, do_round_back,
          h2_0, seed_s, eb0 + 64);
      h2_1 = vseg_boundary_state_vec4<STATE_DTYPE, USE_SR>(
          ssm_state_ptr, ck_ro0 + 80, ht_ro0 + 80, do_ck, do_ht, do_round_back,
          h2_1, seed_s, eb0 + 80);
      h2_2 = vseg_boundary_state_vec4<STATE_DTYPE, USE_SR>(
          ssm_state_ptr, ck_ro0 + 96, ht_ro0 + 96, do_ck, do_ht, do_round_back,
          h2_2, seed_s, eb0 + 96);
      h2_3 = vseg_boundary_state_vec4<STATE_DTYPE, USE_SR>(
          ssm_state_ptr, ck_ro0 + 112, ht_ro0 + 112, do_ck, do_ht,
          do_round_back, h2_3, seed_s, eb0 + 112);
    }
  }
}

__device__ __forceinline__ uint2 f4_to_bf4_u2(v4f x) {
  return make_uint2(pack_u16x2(fast_bf16_u16(x[0]), fast_bf16_u16(x[1])),
                    pack_u16x2(fast_bf16_u16(x[2]), fast_bf16_u16(x[3])));
}

template <int STATE_DTYPE, bool USE_SR, int NBUF>
__global__ void __launch_bounds__(256) chunk_delta_h_v3_vseg_kernel(
    const __maca_bfloat16* __restrict__ k_ptr,
    const __maca_bfloat16* __restrict__ w_ptr,
    const __maca_bfloat16* __restrict__ u_ptr, const float* __restrict__ g_ptr,
    __maca_bfloat16* __restrict__ h_ptr,
    __maca_bfloat16* __restrict__ v_new_ptr, void* __restrict__ ssm_state_ptr,
    const int32_t* __restrict__ state_indices_ptr,
    const uint8_t* __restrict__ has_initial_state_ptr,
    const int32_t* __restrict__ req_seg_offsets_ptr,
    const int32_t* __restrict__ seg_cu_seqlens_ptr,
    const int32_t* __restrict__ seg_chunk_offsets_ptr,
    const int32_t* __restrict__ seg_end_pos_ptr,
    const int32_t* __restrict__ seg_ckpt_req_idx_ptr,
    const int32_t* __restrict__ ckpt_indices_ptr, int64_t stride_state_slot,
    int H, int Hg, int N_reqs, int total_segs, int total_T, int total_NT,
    int num_slots, int num_ckpt_reqs, int layer_id) {
  const int i_v = blockIdx.x;
  const int i_nh = blockIdx.y;
  if (i_v >= 4 || i_nh >= N_reqs * H) return;
  const int i_n = i_nh / H;
  const int i_h = i_nh - i_n * H;
  const int i_hg = i_h / (H / Hg);

  const int seg_start = req_seg_offsets_ptr[i_n];
  const int seg_end = req_seg_offsets_ptr[i_n + 1];
  if (seg_start < 0 || seg_end <= seg_start || seg_end > total_segs) return;

  const int tid = threadIdx.x;
  const int v_base = i_v * 32;

  alignas(16) __shared__ union {
    uint4 w[NBUF][64][8];
    uint4 kt[NBUF][16][32];
  } s_wk;
  alignas(16) __shared__ union {
    uint4 h[32][16];
    struct {
      uint4 u[64][4];
      uint2 v[4][4][32];
    } uv;
  } s_uh;
  __shared__ float s_g[64];
  __shared__ int32_t s_seg[6];

  const int64_t stride_k = static_cast<int64_t>(Hg) * 128;
  const int64_t stride_w = static_cast<int64_t>(H) * 128;
  const int64_t stride_v = static_cast<int64_t>(H) * 128;
  const int64_t stride_h = static_cast<int64_t>(H) * 128 * 128;

  v4f h1_0 = {0.f, 0.f, 0.f, 0.f}, h1_1 = {0.f, 0.f, 0.f, 0.f};
  v4f h2_0 = {0.f, 0.f, 0.f, 0.f}, h2_1 = {0.f, 0.f, 0.f, 0.f};

  const int st_slot = state_indices_ptr[i_n];
  if (has_initial_state_ptr[i_n] != 0 && st_slot > 0 && st_slot < num_slots) {
    const int wid0 = tid >> 6, lid0 = tid & 63, m0 = lid0 & 15, g0 = lid0 >> 4;
    const int64_t ro0 = static_cast<int64_t>(st_slot) * stride_state_slot +
                        static_cast<int64_t>(i_h) * 128 * 128 +
                        static_cast<int64_t>(v_base + m0) * 128 + wid0 * 16 +
                        g0 * 4;
    const int64_t ro1 = ro0 + 16 * 128;
    h1_0 = load_state_vec4<STATE_DTYPE>(ssm_state_ptr, ro0);
    h2_0 = load_state_vec4<STATE_DTYPE>(ssm_state_ptr, ro0 + 64);
    h1_1 = load_state_vec4<STATE_DTYPE>(ssm_state_ptr, ro1);
    h2_1 = load_state_vec4<STATE_DTYPE>(ssm_state_ptr, ro1 + 64);
  }

  for (int s = seg_start; s < seg_end; ++s) {
    if (tid == 0) {
      s_seg[0] = seg_cu_seqlens_ptr[s];
      s_seg[1] = seg_cu_seqlens_ptr[s + 1];
      s_seg[2] = seg_chunk_offsets_ptr[s];
      s_seg[3] = seg_end_pos_ptr[s];
      int ck_r = seg_ckpt_req_idx_ptr[s];
      s_seg[4] =
          (ck_r >= 0 && ck_r < num_ckpt_reqs && ckpt_indices_ptr != nullptr)
              ? ckpt_indices_ptr[ck_r]
              : -1;
      s_seg[5] = st_slot;
    }
    __syncthreads();
    const int bos = s_seg[0];
    const int eos = s_seg[1];
    if (bos < 0 || eos < bos || eos > total_T) return;
    const int seq_T = eos - bos;
    const int NT = (seq_T + 63) >> 6;
    const int boh = s_seg[2];
    if (boh < 0 || boh + NT > total_NT) return;

    auto get_k_seq = [&]() {
      return k_ptr + (static_cast<int64_t>(s_seg[0]) * Hg + i_hg) * 128;
    };
    auto get_w_seq = [&]() {
      return w_ptr + (static_cast<int64_t>(s_seg[0]) * H + i_h) * 128;
    };
    auto get_u_seq = [&]() {
      return u_ptr + (static_cast<int64_t>(s_seg[0]) * H + i_h) * 128 + v_base;
    };
    auto get_vn_seq = [&]() {
      return v_new_ptr + (static_cast<int64_t>(s_seg[0]) * H + i_h) * 128 +
             v_base;
    };
    auto get_g_seq = [&]() {
      return g_ptr + static_cast<int64_t>(s_seg[0]) * H + i_h;
    };
    auto get_h_seq = [&]() {
      return h_ptr + (static_cast<int64_t>(s_seg[2]) * H + i_h) * (128 * 128) +
             static_cast<int64_t>(v_base) * 128;
    };

    uint4 wr0 = make_uint4(0u, 0u, 0u, 0u), wr1 = make_uint4(0u, 0u, 0u, 0u);
    auto load_wk = [&](const __maca_bfloat16* base, int64_t stride, int t0,
                       int k_off, int L_ch) {
      const int wk_u4 = tid & 7, wk_r0 = tid >> 3;
      const __maca_bfloat16* p = base + k_off + wk_u4 * 8;
      wr0 = (wk_r0 < L_ch) ? *reinterpret_cast<const uint4*>(
                                 p + static_cast<int64_t>(t0 + wk_r0) * stride)
                           : make_uint4(0u, 0u, 0u, 0u);
      wr1 = (wk_r0 + 32 < L_ch)
                ? *reinterpret_cast<const uint4*>(
                      p + static_cast<int64_t>(t0 + wk_r0 + 32) * stride)
                : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_w_smem = [&](int buf) {
      const int wk_u4 = tid & 7, wk_r0 = tid >> 3,
                wk_swz0 = wk_u4 ^ (wk_r0 & 7);
      s_wk.w[buf][wk_r0][wk_swz0] = wr0;
      s_wk.w[buf][wk_r0 + 32][wk_swz0] = wr1;
    };
    auto store_kt_smem = [&](int buf) {
      const int wid = tid >> 6, lid = tid & 63, wk_u4 = tid & 7;
      const int w_r_loc = lid >> 3, w_r_sub = w_r_loc & 3,
                w_rg_loc = w_r_loc >> 2;
      const int vt_pair = swz_vt64_pair(wk_u4 * 4 + w_r_sub);
      s_wk.kt[buf][wid * 2 + w_rg_loc][vt_pair] =
          warp_shfl_transpose_4x8_16b(wr0, w_r_sub);
      s_wk.kt[buf][8 + wid * 2 + w_rg_loc][vt_pair] =
          warp_shfl_transpose_4x8_16b(wr1, w_r_sub);
    };

    if (NT > 0) {
      load_wk(get_w_seq(), stride_w, 0, 0, (seq_T < 64) ? seq_T : 64);
    }

    for (int i_t = 0; i_t < NT; ++i_t) {
      int z_licm = 0;
      asm("" : "+r"(z_licm));
      const int wid = (tid + z_licm) >> 6, lid = (tid + z_licm) & 63;
      const int m = lid & 15, g = lid >> 4, swz_v2i = (m & 7) << 1;
      const int t0 = i_t * 64;
      const int L_chunk = (seq_T - t0 < 64) ? (seq_T - t0) : 64;

      store_w_smem(0);
      if (tid < 64)
        s_g[tid] = (tid < L_chunk)
                       ? get_g_seq()[static_cast<int64_t>(t0 + tid) * H]
                       : 0.0f;
      {
        uint2* sh0 = reinterpret_cast<uint2*>(s_uh.h[m]) + z_licm;
        uint2* sh1 = reinterpret_cast<uint2*>(s_uh.h[16 + m]) + z_licm;
        const int c0 = (wid * 4 + g) ^ swz_v2i,
                  c1 = (16 + wid * 4 + g) ^ swz_v2i;
        sh0[c0] = f4_to_bf4_u2(h1_0);
        sh1[c0] = f4_to_bf4_u2(h1_1);
        sh0[c1] = f4_to_bf4_u2(h2_0);
        sh1[c1] = f4_to_bf4_u2(h2_1);
      }
      __syncthreads();

      {
        const int h_u4 = tid & 15, h_r0 = tid >> 4,
                  h_swz_rd = h_u4 ^ (h_r0 & 7);
        __maca_bfloat16* h_blk =
            get_h_seq() + static_cast<int64_t>(i_t) * stride_h;
        *reinterpret_cast<uint4*>(h_blk + static_cast<int64_t>(h_r0) * 128 +
                                  h_u4 * 8) = s_uh.h[h_r0][h_swz_rd];
        *reinterpret_cast<uint4*>(
            h_blk + static_cast<int64_t>(h_r0 + 16) * 128 + h_u4 * 8) =
            s_uh.h[h_r0 + 16][h_swz_rd];
      }
      load_wk(get_w_seq(), stride_w, t0, 64, L_chunk);

      v4f vp0 = {0.f, 0.f, 0.f, 0.f}, vp1 = {0.f, 0.f, 0.f, 0.f};
      {
        const v2i* wrow = reinterpret_cast<const v2i*>(s_wk.w[0]) + z_licm +
                          (wid * 16 + m) * 16;
        const v2i* sh0 = reinterpret_cast<const v2i*>(s_uh.h[m]) + z_licm;
        const v2i* sh1 = reinterpret_cast<const v2i*>(s_uh.h[16 + m]) + z_licm;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          const int col = (kb * 4 + g) ^ swz_v2i;
          v2i wf = wrow[col];
          vp0 = __builtin_mxc_mma_16x16x16bf16(wf, sh0[col], vp0);
          vp1 = __builtin_mxc_mma_16x16x16bf16(wf, sh1[col], vp1);
          asm volatile("" ::: "memory");
        }
        asm volatile("" ::: "memory");
      }
      if constexpr (NBUF == 2) {
        store_w_smem(1);
        __syncthreads();
      } else {
        __syncthreads();
        store_w_smem(0);
        __syncthreads();
      }

      uint4 ur0;
      {
        const int u_u4 = tid & 3, u_r0 = tid >> 2;
        ur0 = (u_r0 < L_chunk)
                  ? *reinterpret_cast<const uint4*>(
                        get_u_seq() +
                        static_cast<int64_t>(t0 + u_r0) * stride_v + u_u4 * 8)
                  : make_uint4(0u, 0u, 0u, 0u);
      }
      {
        const v2i* wrow = reinterpret_cast<const v2i*>(s_wk.w[NBUF - 1]) +
                          z_licm + (wid * 16 + m) * 16;
        const v2i* sh0 = reinterpret_cast<const v2i*>(s_uh.h[m]) + z_licm;
        const v2i* sh1 = reinterpret_cast<const v2i*>(s_uh.h[16 + m]) + z_licm;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          const int col_w = (kb * 4 + g) ^ swz_v2i,
                    col_h = (16 + kb * 4 + g) ^ swz_v2i;
          v2i wf = wrow[col_w];
          vp0 = __builtin_mxc_mma_16x16x16bf16(wf, sh0[col_h], vp0);
          vp1 = __builtin_mxc_mma_16x16x16bf16(wf, sh1[col_h], vp1);
          asm volatile("" ::: "memory");
        }
        asm volatile("" ::: "memory");
      }
      __syncthreads();

      {
        const int u_u4 = tid & 3, u_r0 = tid >> 2;
        s_uh.uv.u[u_r0][u_u4 ^ ((u_r0 >> 2) & 3)] = ur0;
      }
      __syncthreads();

      load_wk(get_k_seq(), stride_k, t0, 0, L_chunk);

      const float g_last = s_g[L_chunk - 1];
      const float exp_g_last = __expf(g_last);
      {
        uint16_t* u16 = reinterpret_cast<uint16_t*>(s_uh.uv.u) + z_licm;
        uint2* sv_row = reinterpret_cast<uint2*>(s_uh.uv.v[wid][g]) + z_licm;
        const int tbase = wid * 16 + g * 4;
        const int u_v0_phys = (0 + m) ^ (g << 3),
                  u_v1_phys = (16 + m) ^ (g << 3);
        const int v_swz0 = 0 + (m ^ (g << 2)), v_swz1 = 16 + (m ^ (g << 2));
        auto proc_v16 = [&](v4f vp, int u_vp, int v_swz) {
          float bv0 =
              nf_sub(bf16_u16_to_f32(u16[(tbase + 0) * 32 + u_vp]), vp[0]);
          float bv1 =
              nf_sub(bf16_u16_to_f32(u16[(tbase + 1) * 32 + u_vp]), vp[1]);
          float bv2 =
              nf_sub(bf16_u16_to_f32(u16[(tbase + 2) * 32 + u_vp]), vp[2]);
          float bv3 =
              nf_sub(bf16_u16_to_f32(u16[(tbase + 3) * 32 + u_vp]), vp[3]);
          u16[(tbase + 0) * 32 + u_vp] = fast_bf16_u16(bv0);
          u16[(tbase + 1) * 32 + u_vp] = fast_bf16_u16(bv1);
          u16[(tbase + 2) * 32 + u_vp] = fast_bf16_u16(bv2);
          u16[(tbase + 3) * 32 + u_vp] = fast_bf16_u16(bv3);
          uint16_t c0 = fast_bf16_u16(
              (tbase + 0 < L_chunk)
                  ? nf_mul(bv0, __expf(nf_sub(g_last, s_g[tbase + 0])))
                  : 0.0f);
          uint16_t c1 = fast_bf16_u16(
              (tbase + 1 < L_chunk)
                  ? nf_mul(bv1, __expf(nf_sub(g_last, s_g[tbase + 1])))
                  : 0.0f);
          uint16_t c2 = fast_bf16_u16(
              (tbase + 2 < L_chunk)
                  ? nf_mul(bv2, __expf(nf_sub(g_last, s_g[tbase + 2])))
                  : 0.0f);
          uint16_t c3 = fast_bf16_u16(
              (tbase + 3 < L_chunk)
                  ? nf_mul(bv3, __expf(nf_sub(g_last, s_g[tbase + 3])))
                  : 0.0f);
          sv_row[v_swz] = make_uint2(pack_u16x2(c0, c1), pack_u16x2(c2, c3));
          asm volatile("" ::: "memory");
        };
        proc_v16(vp0, u_v0_phys, v_swz0);
        proc_v16(vp1, u_v1_phys, v_swz1);
      }
      store_kt_smem(0);
      __syncthreads();

      {
        const int u_u4 = tid & 3, u_r0 = tid >> 2;
        if (u_r0 < L_chunk) {
          *reinterpret_cast<uint4*>(
              get_vn_seq() + static_cast<int64_t>(t0 + u_r0) * stride_v +
              u_u4 * 8) = s_uh.uv.u[u_r0][u_u4 ^ ((u_r0 >> 2) & 3)];
        }
      }
      load_wk(get_k_seq(), stride_k, t0, 64, L_chunk);

      const int k_swz = swz_vt64_u2(wid * 16 + m);
      const int v_swz0 = 0 + (m ^ (g << 2)), v_swz1 = 16 + (m ^ (g << 2));
      {
        const v2i* kp =
            reinterpret_cast<const v2i*>(s_wk.kt[0][g]) + z_licm + k_swz;
        const v2i* sv_base = reinterpret_cast<const v2i*>(s_uh.uv.v) + z_licm;
        v4f a0 = {0.f, 0.f, 0.f, 0.f}, a1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int tb = 0; tb < 4; ++tb) {
          v2i kf = kp[tb * 256];
          a0 = __builtin_mxc_mma_16x16x16bf16(
              kf, sv_base[(tb * 4 + g) * 32 + v_swz0], a0);
          a1 = __builtin_mxc_mma_16x16x16bf16(
              kf, sv_base[(tb * 4 + g) * 32 + v_swz1], a1);
          asm volatile("" ::: "memory");
        }
        h1_0 = fma_v4f(h1_0, exp_g_last, a0);
        h1_1 = fma_v4f(h1_1, exp_g_last, a1);
        asm volatile("" ::: "memory");
      }
      if constexpr (NBUF == 2) {
        store_kt_smem(1);
        __syncthreads();
      } else {
        __syncthreads();
        store_kt_smem(0);
        __syncthreads();
      }

      if (i_t + 1 < NT) {
        const int nxt_t0 = (i_t + 1) * 64;
        load_wk(get_w_seq(), stride_w, nxt_t0, 0,
                (seq_T - nxt_t0 < 64) ? (seq_T - nxt_t0) : 64);
      }

      {
        const v2i* kp =
            reinterpret_cast<const v2i*>(s_wk.kt[NBUF - 1][g]) + z_licm + k_swz;
        const v2i* sv_base = reinterpret_cast<const v2i*>(s_uh.uv.v) + z_licm;
        v4f a0 = {0.f, 0.f, 0.f, 0.f}, a1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int tb = 0; tb < 4; ++tb) {
          v2i kf = kp[tb * 256];
          a0 = __builtin_mxc_mma_16x16x16bf16(
              kf, sv_base[(tb * 4 + g) * 32 + v_swz0], a0);
          a1 = __builtin_mxc_mma_16x16x16bf16(
              kf, sv_base[(tb * 4 + g) * 32 + v_swz1], a1);
          asm volatile("" ::: "memory");
        }
        h2_0 = fma_v4f(h2_0, exp_g_last, a0);
        h2_1 = fma_v4f(h2_1, exp_g_last, a1);
        asm volatile("" ::: "memory");
      }
      __syncthreads();
    }

    // End of virtual segment s: exact in-register FP16/BF16 SR round-trip +
    // optional ckpt / final store!
    const bool is_last = (s + 1 == seg_end);
    const int ck_slot = s_seg[4];
    const int cur_ht_slot = s_seg[5];
    const bool do_ck = (ck_slot > 0) && (ck_slot < num_slots);
    const bool do_ht = is_last && (cur_ht_slot > 0) &&
                       (cur_ht_slot < num_slots) &&
                       (!do_ck || cur_ht_slot != ck_slot);
    const bool do_round_back = !is_last;
    if (do_ck || do_ht || do_round_back) {
      uint32_t seed_s = 0u;
      if constexpr (USE_SR) {
        seed_s = sr_mix_seed(static_cast<uint32_t>(s_seg[3]),
                             static_cast<uint32_t>(layer_id));
      }
      const int wid0 = tid >> 6, lid0 = tid & 63, m0 = lid0 & 15,
                g0 = lid0 >> 4;
      const int64_t head_elem = static_cast<int64_t>(i_h) * 128 * 128 +
                                static_cast<int64_t>(v_base + m0) * 128 +
                                wid0 * 16 + g0 * 4;
      const int64_t ck_ro0 =
          static_cast<int64_t>(do_ck ? ck_slot : 0) * stride_state_slot +
          head_elem;
      const int64_t ht_ro0 =
          static_cast<int64_t>(do_ht ? cur_ht_slot : 0) * stride_state_slot +
          head_elem;
      const uint32_t eb0 = static_cast<uint32_t>(head_elem);
      h1_0 = vseg_boundary_state_vec4<STATE_DTYPE, USE_SR>(
          ssm_state_ptr, ck_ro0, ht_ro0, do_ck, do_ht, do_round_back, h1_0,
          seed_s, eb0);
      h2_0 = vseg_boundary_state_vec4<STATE_DTYPE, USE_SR>(
          ssm_state_ptr, ck_ro0 + 64, ht_ro0 + 64, do_ck, do_ht, do_round_back,
          h2_0, seed_s, eb0 + 64);
      h1_1 = vseg_boundary_state_vec4<STATE_DTYPE, USE_SR>(
          ssm_state_ptr, ck_ro0 + 16 * 128, ht_ro0 + 16 * 128, do_ck, do_ht,
          do_round_back, h1_1, seed_s, eb0 + 16 * 128);
      h2_1 = vseg_boundary_state_vec4<STATE_DTYPE, USE_SR>(
          ssm_state_ptr, ck_ro0 + 16 * 128 + 64, ht_ro0 + 16 * 128 + 64, do_ck,
          do_ht, do_round_back, h2_1, seed_s, eb0 + 16 * 128 + 64);
    }
  }
}

}  // namespace gdn_ch_vseg

void chunk_delta_h_v2_vseg_c550(
    torch::Tensor k, torch::Tensor w, torch::Tensor u, torch::Tensor g,
    torch::Tensor h, torch::Tensor v_new, torch::Tensor ssm_state,
    torch::Tensor state_indices, torch::Tensor has_initial_state,
    torch::Tensor req_seg_offsets, torch::Tensor seg_cu_seqlens,
    torch::Tensor seg_chunk_offsets, torch::Tensor seg_end_pos,
    torch::Tensor seg_ckpt_req_idx,
    c10::optional<torch::Tensor> ckpt_indices_opt, int layer_id, bool use_sr) {
  TORCH_CHECK(k.is_cuda() && w.is_cuda() && u.is_cuda() && g.is_cuda() &&
                  h.is_cuda() && v_new.is_cuda() && ssm_state.is_cuda(),
              "chunk_delta_h_v2_vseg_c550: CUDA tensors required");
  TORCH_CHECK(
      k.scalar_type() == torch::kBFloat16 &&
          w.scalar_type() == torch::kBFloat16 &&
          u.scalar_type() == torch::kBFloat16 &&
          v_new.scalar_type() == torch::kBFloat16 &&
          h.scalar_type() == torch::kBFloat16 &&
          g.scalar_type() == torch::kFloat32,
      "chunk_delta_h_v2_vseg_c550: bf16 k/w/u/v_new/h and fp32 g required");
  TORCH_CHECK(
      k.is_contiguous() && w.is_contiguous() && u.is_contiguous() &&
          g.is_contiguous() && h.is_contiguous() && v_new.is_contiguous(),
      "chunk_delta_h_v2_vseg_c550: contiguous k/w/u/g/h/v_new required");
  TORCH_CHECK(
      state_indices.is_cuda() && state_indices.is_contiguous() &&
          state_indices.scalar_type() == torch::kInt32 &&
          has_initial_state.is_cuda() && has_initial_state.is_contiguous() &&
          (has_initial_state.scalar_type() == torch::kBool ||
           has_initial_state.scalar_type() == torch::kUInt8) &&
          req_seg_offsets.is_cuda() && req_seg_offsets.is_contiguous() &&
          req_seg_offsets.scalar_type() == torch::kInt32 &&
          seg_cu_seqlens.is_cuda() && seg_cu_seqlens.is_contiguous() &&
          seg_cu_seqlens.scalar_type() == torch::kInt32 &&
          seg_chunk_offsets.is_cuda() && seg_chunk_offsets.is_contiguous() &&
          seg_chunk_offsets.scalar_type() == torch::kInt32 &&
          seg_end_pos.is_cuda() && seg_end_pos.is_contiguous() &&
          seg_end_pos.scalar_type() == torch::kInt32 &&
          seg_ckpt_req_idx.is_cuda() && seg_ckpt_req_idx.is_contiguous() &&
          seg_ckpt_req_idx.scalar_type() == torch::kInt32,
      "chunk_delta_h_v2_vseg_c550: invalid meta tensors");
  TORCH_CHECK(k.dim() == 4 && w.dim() == 4 && u.dim() == 4 &&
                  v_new.dim() == 4 && g.dim() == 3 && h.dim() == 5,
              "chunk_delta_h_v2_vseg_c550: invalid ranks");
  const int total_T = static_cast<int>(k.size(1));
  const int Hg = static_cast<int>(k.size(2));
  const int H = static_cast<int>(u.size(2));
  const int N_reqs = static_cast<int>(req_seg_offsets.numel()) - 1;
  const int total_segs = static_cast<int>(seg_cu_seqlens.numel()) - 1;
  const int total_NT = static_cast<int>(h.size(1));
  const int num_slots = static_cast<int>(ssm_state.size(0));
  if (N_reqs <= 0 || total_segs <= 0 || total_T <= 0) return;

  TORCH_CHECK(
      k.size(0) == 1 && w.size(0) == 1 && u.size(0) == 1 &&
          v_new.size(0) == 1 && g.size(0) == 1 && h.size(0) == 1 &&
          w.size(1) == total_T && u.size(1) == total_T &&
          v_new.size(1) == total_T && g.size(1) == total_T && w.size(2) == H &&
          v_new.size(2) == H && g.size(2) == H && h.size(2) == H &&
          k.size(3) == 128 && w.size(3) == 128 && u.size(3) == 128 &&
          v_new.size(3) == 128 && h.size(3) == 128 && h.size(4) == 128 &&
          Hg > 0 && H > 0 && (H % Hg == 0) && ssm_state.dim() == 4 &&
          ssm_state.size(1) == H && ssm_state.size(2) == 128 &&
          ssm_state.size(3) == 128 && ssm_state.stride(1) == 128 * 128 &&
          ssm_state.stride(2) == 128 && ssm_state.stride(3) == 1 &&
          (ssm_state.stride(0) & 3) == 0 &&
          static_cast<int64_t>(N_reqs) * H <= 65535 &&
          state_indices.numel() >= N_reqs &&
          has_initial_state.numel() >= N_reqs &&
          seg_chunk_offsets.numel() >= total_segs &&
          seg_end_pos.numel() >= total_segs &&
          seg_ckpt_req_idx.numel() >= total_segs,
      "chunk_delta_h_v2_vseg_c550: shape/bounds mismatch");
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(k.data_ptr()) |
                reinterpret_cast<uintptr_t>(w.data_ptr()) |
                reinterpret_cast<uintptr_t>(u.data_ptr()) |
                reinterpret_cast<uintptr_t>(h.data_ptr()) |
                reinterpret_cast<uintptr_t>(v_new.data_ptr()) |
                reinterpret_cast<uintptr_t>(ssm_state.data_ptr())) &
               15) == 0,
              "chunk_delta_h_v2_vseg_c550: 16B alignment required");

  const int32_t* ckpt_idx_p = nullptr;
  int num_ckpt_reqs = 0;
  if (ckpt_indices_opt.has_value() && ckpt_indices_opt->numel() > 0) {
    TORCH_CHECK(ckpt_indices_opt->is_cuda() &&
                    ckpt_indices_opt->is_contiguous() &&
                    ckpt_indices_opt->scalar_type() == torch::kInt32,
                "chunk_delta_h_v2_vseg_c550: invalid ckpt_indices");
    ckpt_idx_p = ckpt_indices_opt->data_ptr<int32_t>();
    num_ckpt_reqs = static_cast<int>(ckpt_indices_opt->numel());
  }

  auto stream = at::cuda::getCurrentCUDAStream();
  auto dt = ssm_state.scalar_type();

#define CALL_VS_B64(SD, SR)                                                  \
  gdn_ch_vseg::chunk_delta_h_v2_bv64_vseg_kernel<SD, SR>                     \
      <<<dim3(2u, static_cast<unsigned>(N_reqs * H)), 256, 0, stream>>>(     \
          reinterpret_cast<const __maca_bfloat16*>(k.data_ptr()),            \
          reinterpret_cast<const __maca_bfloat16*>(w.data_ptr()),            \
          reinterpret_cast<const __maca_bfloat16*>(u.data_ptr()),            \
          g.data_ptr<float>(),                                               \
          reinterpret_cast<__maca_bfloat16*>(h.data_ptr()),                  \
          reinterpret_cast<__maca_bfloat16*>(v_new.data_ptr()),              \
          ssm_state.data_ptr(), state_indices.data_ptr<int32_t>(),           \
          reinterpret_cast<const uint8_t*>(has_initial_state.data_ptr()),    \
          req_seg_offsets.data_ptr<int32_t>(),                               \
          seg_cu_seqlens.data_ptr<int32_t>(),                                \
          seg_chunk_offsets.data_ptr<int32_t>(),                             \
          seg_end_pos.data_ptr<int32_t>(),                                   \
          seg_ckpt_req_idx.data_ptr<int32_t>(), ckpt_idx_p,                  \
          ssm_state.stride(0), H, Hg, N_reqs, total_segs, total_T, total_NT, \
          num_slots, num_ckpt_reqs, layer_id)

#define CALL_VS_B32(SD, SR)                                                  \
  gdn_ch_vseg::chunk_delta_h_v3_vseg_kernel<SD, SR, 2>                       \
      <<<dim3(4u, static_cast<unsigned>(N_reqs * H)), 256, 0, stream>>>(     \
          reinterpret_cast<const __maca_bfloat16*>(k.data_ptr()),            \
          reinterpret_cast<const __maca_bfloat16*>(w.data_ptr()),            \
          reinterpret_cast<const __maca_bfloat16*>(u.data_ptr()),            \
          g.data_ptr<float>(),                                               \
          reinterpret_cast<__maca_bfloat16*>(h.data_ptr()),                  \
          reinterpret_cast<__maca_bfloat16*>(v_new.data_ptr()),              \
          ssm_state.data_ptr(), state_indices.data_ptr<int32_t>(),           \
          reinterpret_cast<const uint8_t*>(has_initial_state.data_ptr()),    \
          req_seg_offsets.data_ptr<int32_t>(),                               \
          seg_cu_seqlens.data_ptr<int32_t>(),                                \
          seg_chunk_offsets.data_ptr<int32_t>(),                             \
          seg_end_pos.data_ptr<int32_t>(),                                   \
          seg_ckpt_req_idx.data_ptr<int32_t>(), ckpt_idx_p,                  \
          ssm_state.stride(0), H, Hg, N_reqs, total_segs, total_T, total_NT, \
          num_slots, num_ckpt_reqs, layer_id)

  if (N_reqs >= 2) {
    if (dt == torch::kFloat16) {
      if (use_sr)
        CALL_VS_B64(1, true);
      else
        CALL_VS_B64(1, false);
    } else if (dt == torch::kBFloat16) {
      if (use_sr)
        CALL_VS_B64(2, true);
      else
        CALL_VS_B64(2, false);
    } else if (dt == torch::kFloat32) {
      CALL_VS_B64(0, false);
    } else {
      TORCH_CHECK(false, "chunk_delta_h_v2_vseg_c550: unsupported state dtype");
    }
  } else {
    if (dt == torch::kFloat16) {
      if (use_sr)
        CALL_VS_B32(1, true);
      else
        CALL_VS_B32(1, false);
    } else if (dt == torch::kBFloat16) {
      if (use_sr)
        CALL_VS_B32(2, true);
      else
        CALL_VS_B32(2, false);
    } else if (dt == torch::kFloat32) {
      CALL_VS_B32(0, false);
    } else {
      TORCH_CHECK(false, "chunk_delta_h_v2_vseg_c550: unsupported state dtype");
    }
  }
#undef CALL_VS_B64
#undef CALL_VS_B32
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdn_single_chunk_16_c550", &gdn_single_chunk_16_c550,
        "1-launch GDN single-chunk L<=16");
  m.def("rms_norm_gated_strided_c550", &rms_norm_gated_strided_c550,
        "Zero-copy strided RMSNormGated", py::arg("x"), py::arg("z"),
        py::arg("weight"), py::arg("out"), py::arg("eps"),
        py::arg("is_sigmoid") = false);
  m.def("merge_16x16_to_64x64_c550", &merge_16x16_to_64x64_c550,
        "Strict bd=0 chained-MMA merge_16x16_to_64x64");
  m.def("fused_conv1d_post_conv_f2_v2_c550", &fused_conv1d_post_conv_f2_v2_c550,
        "Zero-setcsr C550 F2 conv1d+post_conv");
  m.def("fused_conv1d_post_conv_f2_v3_c550", &fused_conv1d_post_conv_f2_v3_c550,
        "Wave 23 finite-RN C550 F2 conv1d+post_conv");
  m.def("fused_conv1d_post_conv_f2_v4_c550", &fused_conv1d_post_conv_f2_v4_c550,
        "FP32-FMA + 1NR rcp + rsqrtf C550 F2 conv1d+post_conv");
  m.def("chunk_fwd_o_c550", &chunk_fwd_o_c550,
        "Wave 23 full-V=128 L2-paired C550 chunk_fwd_o");
  m.def("gdn_wy_fused_64_v2b_c550", &gdn_wy_fused_64_v2b_c550,
        "Strict bd=0 4-in-1 WY fused v2b (19.8KB 3-CTA/SM)");
  m.def("chunk_delta_h_v2_c550", &chunk_delta_h_v2_c550,
        "Wave 26 strict bd=0 BV=64 native C550 chunk_delta_h");
  m.def("chunk_delta_h_v2_vseg_c550", &chunk_delta_h_v2_vseg_c550,
        "Wave 27 strict bd=0 hybrid BV=64/BV=32 Option B virtual-segment "
        "chunk_delta_h");
}
