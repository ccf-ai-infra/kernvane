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

#ifndef C550_CHECK_CUDA
  #define C550_CHECK_CUDA(x) \
    TORCH_CHECK((x).is_cuda(), #x " must be a CUDA/MACA tensor")
  #define C550_CHECK_OPT_CUDA(x)                                            \
    if ((x).has_value()) {                                                  \
      TORCH_CHECK((x).value().is_cuda(), #x " must be a CUDA/MACA tensor"); \
    }
#endif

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
  C550_CHECK_CUDA(q);
  C550_CHECK_CUDA(k);
  C550_CHECK_CUDA(v);
  C550_CHECK_CUDA(g);
  C550_CHECK_CUDA(beta);
  C550_CHECK_CUDA(ssm_state);
  C550_CHECK_CUDA(state_indices);
  C550_CHECK_CUDA(has_initial_state);
  C550_CHECK_CUDA(cu_seqlens);
  C550_CHECK_OPT_CUDA(seq_lens);
  C550_CHECK_CUDA(out);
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
template <bool W_FP32, bool IS_SIGMOID>
__global__ void __launch_bounds__(64) rms_norm_gated_strided_c550_kernel(
    const __maca_bfloat16* __restrict__ x_ptr,
    const __maca_bfloat16* __restrict__ z_ptr, const void* __restrict__ w_ptr,
    __maca_bfloat16* __restrict__ out_ptr, int64_t stride_x_tok,
    int64_t stride_z_tok, int64_t stride_out_tok, float eps) {
  const int tok = blockIdx.x;
  const int h_grp = blockIdx.y;
  const int lid = threadIdx.x;
  const int sub_h = lid >> 4;
  const int lane16 = lid & 15;
  const int head = h_grp * 4 + sub_h;
  const int d0 = lane16 * 8;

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

  float var = gdn_fmul_nf(sum, 0.0078125f);
  float rstd = rsqrtf(gdn_fadd_nf(var, eps));

  uint4 out_u4;
  __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&out_u4);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float zf = __bfloat162float(zb[i]);
    float y = gdn_fmul_nf(gdn_fmul_nf(xf[i], rstd), wf[i]);
    float sig = gdn_fdiv_nf(1.0f, gdn_fadd_nf(1.0f, __expf(gdn_fneg_sub0(zf))));
    float gate = IS_SIGMOID ? sig : gdn_fmul_nf(zf, sig);
    ob[i] = __float2bfloat16(gdn_fmul_nf(y, gate));
  }
  *reinterpret_cast<uint4*>(out_ptr + (int64_t)tok * stride_out_tok +
                            head * 128 + d0) = out_u4;
}

void rms_norm_gated_strided_c550(torch::Tensor x, torch::Tensor z,
                                 torch::Tensor weight, torch::Tensor out,
                                 double eps, bool is_sigmoid) {
  C550_CHECK_CUDA(x);
  C550_CHECK_CUDA(z);
  C550_CHECK_CUDA(weight);
  C550_CHECK_CUDA(out);
  const int M = static_cast<int>(x.size(0));
  if (M <= 0) return;
  const int64_t sx = x.stride(0);
  const int64_t sz = z.stride(0);
  const int64_t so = out.stride(0);
  dim3 grid(M, 8);
  dim3 block(64);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto xp = reinterpret_cast<const __maca_bfloat16*>(x.data_ptr());
  auto zp = reinterpret_cast<const __maca_bfloat16*>(z.data_ptr());
  auto op = reinterpret_cast<__maca_bfloat16*>(out.data_ptr());
  const float eps_f = static_cast<float>(eps);
  if (weight.scalar_type() == torch::kFloat32) {
    if (is_sigmoid) {
      rms_norm_gated_strided_c550_kernel<true, true>
          <<<grid, block, 0, stream>>>(xp, zp, weight.data_ptr(), op, sx, sz,
                                       so, eps_f);
    } else {
      rms_norm_gated_strided_c550_kernel<true, false>
          <<<grid, block, 0, stream>>>(xp, zp, weight.data_ptr(), op, sx, sz,
                                       so, eps_f);
    }
  } else {
    if (is_sigmoid) {
      rms_norm_gated_strided_c550_kernel<false, true>
          <<<grid, block, 0, stream>>>(xp, zp, weight.data_ptr(), op, sx, sz,
                                       so, eps_f);
    } else {
      rms_norm_gated_strided_c550_kernel<false, false>
          <<<grid, block, 0, stream>>>(xp, zp, weight.data_ptr(), op, sx, sz,
                                       so, eps_f);
    }
  }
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
  C550_CHECK_CUDA(A);
  C550_CHECK_CUDA(Ai);
  C550_CHECK_OPT_CUDA(cu_seqlens);
  C550_CHECK_OPT_CUDA(chunk_indices);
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
  C550_CHECK_CUDA(x);
  C550_CHECK_CUDA(w);
  C550_CHECK_CUDA(conv_states);
  C550_CHECK_CUDA(cache_indices);
  C550_CHECK_CUDA(has_initial_state);
  C550_CHECK_CUDA(query_start_loc);
  C550_CHECK_CUDA(batch_ptr);
  C550_CHECK_CUDA(token_chunk_offset);
  C550_CHECK_CUDA(a);
  C550_CHECK_CUDA(b);
  C550_CHECK_CUDA(A_log);
  C550_CHECK_CUDA(dt_bias);
  C550_CHECK_CUDA(q);
  C550_CHECK_CUDA(k);
  C550_CHECK_CUDA(v);
  C550_CHECK_CUDA(g);
  C550_CHECK_CUDA(beta);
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
  uint32_t b0 = static_cast<uint32_t>(gdn_f32_to_bf16_u16(val));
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
    dst[row][swz_grp * 4 + sub] = __float2bfloat16(c[r]);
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

__device__ __forceinline__ void wy_store_bt_scaled_k(__maca_bfloat16 BT[64][64],
                                                     uint4 kv, int c0, int r,
                                                     float br, float eg) {
  BT[c0 + 0][wy_bt_swz_col(c0 + 0, r)] = __float2bfloat16(
      gdn_fmul_nf(gdn_fmul_nf(wy_bf16_bits_to_f32(kv.x & 0xffffu), br), eg));
  BT[c0 + 1][wy_bt_swz_col(c0 + 1, r)] = __float2bfloat16(
      gdn_fmul_nf(gdn_fmul_nf(wy_bf16_bits_to_f32(kv.x >> 16), br), eg));
  BT[c0 + 2][wy_bt_swz_col(c0 + 2, r)] = __float2bfloat16(
      gdn_fmul_nf(gdn_fmul_nf(wy_bf16_bits_to_f32(kv.y & 0xffffu), br), eg));
  BT[c0 + 3][wy_bt_swz_col(c0 + 3, r)] = __float2bfloat16(
      gdn_fmul_nf(gdn_fmul_nf(wy_bf16_bits_to_f32(kv.y >> 16), br), eg));
  BT[c0 + 4][wy_bt_swz_col(c0 + 4, r)] = __float2bfloat16(
      gdn_fmul_nf(gdn_fmul_nf(wy_bf16_bits_to_f32(kv.z & 0xffffu), br), eg));
  BT[c0 + 5][wy_bt_swz_col(c0 + 5, r)] = __float2bfloat16(
      gdn_fmul_nf(gdn_fmul_nf(wy_bf16_bits_to_f32(kv.z >> 16), br), eg));
  BT[c0 + 6][wy_bt_swz_col(c0 + 6, r)] = __float2bfloat16(
      gdn_fmul_nf(gdn_fmul_nf(wy_bf16_bits_to_f32(kv.w & 0xffffu), br), eg));
  BT[c0 + 7][wy_bt_swz_col(c0 + 7, r)] = __float2bfloat16(
      gdn_fmul_nf(gdn_fmul_nf(wy_bf16_bits_to_f32(kv.w >> 16), br), eg));
}

__device__ __forceinline__ void wy_store_bt_scaled_v(__maca_bfloat16 BT[64][64],
                                                     uint4 vv, int c0, int r,
                                                     float br) {
  BT[c0 + 0][wy_bt_swz_col(c0 + 0, r)] =
      __float2bfloat16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.x & 0xffffu), br));
  BT[c0 + 1][wy_bt_swz_col(c0 + 1, r)] =
      __float2bfloat16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.x >> 16), br));
  BT[c0 + 2][wy_bt_swz_col(c0 + 2, r)] =
      __float2bfloat16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.y & 0xffffu), br));
  BT[c0 + 3][wy_bt_swz_col(c0 + 3, r)] =
      __float2bfloat16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.y >> 16), br));
  BT[c0 + 4][wy_bt_swz_col(c0 + 4, r)] =
      __float2bfloat16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.z & 0xffffu), br));
  BT[c0 + 5][wy_bt_swz_col(c0 + 5, r)] =
      __float2bfloat16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.z >> 16), br));
  BT[c0 + 6][wy_bt_swz_col(c0 + 6, r)] =
      __float2bfloat16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.w & 0xffffu), br));
  BT[c0 + 7][wy_bt_swz_col(c0 + 7, r)] =
      __float2bfloat16(gdn_fmul_nf(wy_bf16_bits_to_f32(vv.w >> 16), br));
}

__device__ __forceinline__ void wy_run_tri_block_ek8(
    const __maca_bfloat16 Ai[10][16][16], const __maca_bfloat16 BT[64][64],
    __maca_bfloat16* out_base, int64_t out_row_stride, int n_off, int bi,
    int bn0, int t0, int T_seq, int m, int g) {
  const int c_col0 = (bn0 + 0) * 16 + m;
  const int c_col1 = (bn0 + 1) * 16 + m;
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
      v2i b0 = wy_bt_load_v2i_grp(BT, c_col0, r_grp);
      v2i b1 = wy_bt_load_v2i_grp(BT, c_col1, r_grp);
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

__global__ void __launch_bounds__(256)
    gdn_wy_fused_64_v2b_c550_kernel(const __maca_bfloat16* __restrict__ k_ptr,
                                    const __maca_bfloat16* __restrict__ v_ptr,
                                    const float* __restrict__ g_ptr,
                                    const float* __restrict__ beta_ptr,
                                    float* __restrict__ g_out_ptr,
                                    __maca_bfloat16* __restrict__ w_out_ptr,
                                    __maca_bfloat16* __restrict__ u_out_ptr,
                                    const int32_t* __restrict__ cu_seqlens,
                                    const int32_t* __restrict__ chunk_indices,
                                    int T_total, int H, int Hg, int is_varlen) {
  int i_t = blockIdx.x;
  const int i_bh = blockIdx.y;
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
      __maca_bfloat16 BT[64][64];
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

  v4f diag_A = {0.f, 0.f, 0.f, 0.f};
  v4f od0 = {0.f, 0.f, 0.f, 0.f};
  v4f od1 = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
  for (int khalf = 0; khalf < 2; ++khalf) {
    const int c_chunk = tid & 7;
    const int r_init = tid >> 3;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int r = r_init + it * 32;
      const int gr = t0 + r;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gr < T_seq) {
        v = *reinterpret_cast<const uint4*>(
            k_base + (int64_t)gr * k_row_stride + khalf * 64 + c_chunk * 8);
      }
      const int swz_c = (c_chunk ^ (r & 7)) * 8;
      *reinterpret_cast<uint4*>(&sm.solve.stage.K64[r][swz_c]) = v;
    }
    __syncthreads();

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
  const int bi_lo = (wid < 2) ? 0 : 1;
  const int bi_hi = (wid < 2) ? 3 : 2;
  const int bn0 = (wid & 1) * 2;

#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int c_chunk = tid & 7;
    const int r_init = tid >> 3;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int r = r_init + it * 32;
      const int gr = t0 + r;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      if (gr < T_seq) {
        kv = *reinterpret_cast<const uint4*>(
            k_base + (int64_t)gr * k_row_stride + half * 64 + c_chunk * 8);
      }
      wy_store_bt_scaled_k(sm.wu.BT, kv, c_chunk * 8, r, s_beta[r], s_exp_g[r]);
    }
    __syncthreads();
    wy_run_tri_block_ek8(sm.wu.Ai, sm.wu.BT, w_base, out_row_stride, half * 64,
                         bi_lo, bn0, t0, T_seq, m, g);
    wy_run_tri_block_ek8(sm.wu.Ai, sm.wu.BT, w_base, out_row_stride, half * 64,
                         bi_hi, bn0, t0, T_seq, m, g);
    __syncthreads();
  }

  const __maca_bfloat16* v_base = v_ptr + ((int64_t)bos * H + i_h) * 128;
  const int64_t v_row_stride = static_cast<int64_t>(H) * 128;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int c_chunk = tid & 7;
    const int r_init = tid >> 3;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int r = r_init + it * 32;
      const int gr = t0 + r;
      uint4 vv = make_uint4(0u, 0u, 0u, 0u);
      if (gr < T_seq) {
        vv = *reinterpret_cast<const uint4*>(
            v_base + (int64_t)gr * v_row_stride + half * 64 + c_chunk * 8);
      }
      wy_store_bt_scaled_v(sm.wu.BT, vv, c_chunk * 8, r, s_beta[r]);
    }
    __syncthreads();
    wy_run_tri_block_ek8(sm.wu.Ai, sm.wu.BT, u_base, out_row_stride, half * 64,
                         bi_lo, bn0, t0, T_seq, m, g);
    wy_run_tri_block_ek8(sm.wu.Ai, sm.wu.BT, u_base, out_row_stride, half * 64,
                         bi_hi, bn0, t0, T_seq, m, g);
    if (half == 0) __syncthreads();
  }
}

void gdn_wy_fused_64_v2b_c550(torch::Tensor k, torch::Tensor v, torch::Tensor g,
                              torch::Tensor beta, torch::Tensor g_out,
                              torch::Tensor w_out, torch::Tensor u_out,
                              c10::optional<torch::Tensor> cu_seqlens,
                              c10::optional<torch::Tensor> chunk_indices,
                              int64_t NT, int64_t T_total) {
  C550_CHECK_CUDA(k);
  C550_CHECK_CUDA(v);
  C550_CHECK_CUDA(g);
  C550_CHECK_CUDA(beta);
  C550_CHECK_CUDA(g_out);
  C550_CHECK_CUDA(w_out);
  C550_CHECK_CUDA(u_out);
  C550_CHECK_OPT_CUDA(cu_seqlens);
  C550_CHECK_OPT_CUDA(chunk_indices);
  const int B = static_cast<int>(k.size(0));
  const int Hg = static_cast<int>(k.size(2));
  const int H = static_cast<int>(v.size(2));
  const bool is_varlen = cu_seqlens.has_value() && cu_seqlens.value().defined();
  const int32_t* cu_p =
      is_varlen ? cu_seqlens.value().data_ptr<int32_t>() : nullptr;
  const int32_t* ci_p =
      is_varlen ? chunk_indices.value().data_ptr<int32_t>() : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(NT), static_cast<unsigned>(B * H));
  gdn_wy_fused_64_v2b_c550_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __maca_bfloat16*>(k.data_ptr()),
      reinterpret_cast<const __maca_bfloat16*>(v.data_ptr()),
      g.data_ptr<float>(), beta.data_ptr<float>(), g_out.data_ptr<float>(),
      reinterpret_cast<__maca_bfloat16*>(w_out.data_ptr()),
      reinterpret_cast<__maca_bfloat16*>(u_out.data_ptr()), cu_p, ci_p,
      static_cast<int>(T_total), H, Hg, is_varlen ? 1 : 0);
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
  m.def("gdn_wy_fused_64_v2b_c550", &gdn_wy_fused_64_v2b_c550,
        "Strict bd=0 4-in-1 WY fused v2b (19.8KB 3-CTA/SM)");
}
