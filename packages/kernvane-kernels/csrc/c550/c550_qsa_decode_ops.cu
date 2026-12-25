// SPDX-License-Identifier: Apache-2.0
// Wave 11 Turbo: Native MetaX C550 Wave64 __builtin_mxc_mma_16x16x16f16
// NVFP4 QSA Sparse Paged Decode MQ Split-K for Q_PACK in {1, 4, 5, 6}!
//   - Q_PACK=6, N_WARPS=3 -> 48 rows = 3x16 = 100.0% zero-waste MMA utilization
//   for k=5!
//   - mode 0: V2_Q64 (proven #98 1.71x: Q_REG + single-buf 4.6KB QTR-64D SMEM)
//   - mode 1: V3_Q64_DB_XPREF lb4/6 (Q_REG + double-buf 9.2KB QTR-64D SMEM, 8
//   syncs/tile, XPREF)
//   - mode 2: V3_Q64_DB_XPREF lb2/4 (same, relaxed register budget)
//   - Plus Wave64 qsa_merge_splitk_c550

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
#include <string.h>

#ifndef C550_CHECK_CUDA
  #define C550_CHECK_CUDA(x) \
    TORCH_CHECK((x).is_cuda(), #x " must be a CUDA/MACA tensor")
  #define C550_CHECK_OPT_CUDA(x)                                            \
    if ((x).has_value()) {                                                  \
      TORCH_CHECK((x).value().is_cuda(), #x " must be a CUDA/MACA tensor"); \
    }
#endif

namespace {

using v2u = uint32_t __attribute__((ext_vector_type(2)));
using v4f = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ v2u pack_h4(uint16_t h0, uint16_t h1, uint16_t h2,
                                       uint16_t h3) {
  v2u r;
  r[0] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
  r[1] = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
  return r;
}

__device__ __forceinline__ uint16_t f32_to_h16_bits(float x) {
  __half h = __float2half(x);
  return *reinterpret_cast<uint16_t*>(&h);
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

__device__ __forceinline__ __half e4m3_to_fp16_s256_mul16384(uint8_t bits) {
  const uint16_t c = static_cast<uint16_t>(bits);
  const uint16_t u =
      static_cast<uint16_t>(((c & 0x0080u) << 8) | ((c & 0x007Fu) << 7));
  const __half h = *reinterpret_cast<const __half*>(&u);
  const uint16_t c16384 = 0x7400u;
  return __hmul(h, *reinterpret_cast<const __half*>(&c16384));
}

__device__ __forceinline__ __half2 unpack_byte_to_h2(uint32_t b,
                                                     __half2 sc_h2) {
  const uint32_t u_lo = ((b & 0x08u) << 12) | ((b & 0x07u) << 9);
  const uint32_t u_hi = ((b & 0x80u) << 8) | ((b & 0x70u) << 5);
  const uint32_t packed = u_lo | (u_hi << 16);
  const __half2 h2 = *reinterpret_cast<const __half2*>(&packed);
  return __hmul2(h2, sc_h2);
}

__device__ __forceinline__ uint4 unpack_u32_to_h8(uint32_t w, __half2 sc_h2) {
  uint4 out;
  __half2 h0 = unpack_byte_to_h2(w & 0xFFu, sc_h2);
  __half2 h1 = unpack_byte_to_h2((w >> 8) & 0xFFu, sc_h2);
  __half2 h2 = unpack_byte_to_h2((w >> 16) & 0xFFu, sc_h2);
  __half2 h3 = unpack_byte_to_h2((w >> 24) & 0xFFu, sc_h2);
  out.x = *reinterpret_cast<const uint32_t*>(&h0);
  out.y = *reinterpret_cast<const uint32_t*>(&h1);
  out.z = *reinterpret_cast<const uint32_t*>(&h2);
  out.w = *reinterpret_cast<const uint32_t*>(&h3);
  return out;
}

__device__ __forceinline__ void unpack_u2_to_smem16(uint2 raw, uint8_t sc,
                                                    uint4* dst_u4) {
  const __half s0 = e4m3_to_fp16_s256_mul16384(sc);
  const __half2 s0_h2 = __half2half2(s0);
  dst_u4[0] = unpack_u32_to_h8(raw.x, s0_h2);
  dst_u4[1] = unpack_u32_to_h8(raw.y, s0_h2);
}

__device__ __forceinline__ float triton_exact_sum32(const float pr0[4],
                                                    const float pr1[4]) {
  float t0 = fadd_nf(pr0[0], pr1[0]);
  float t1 = fadd_nf(pr0[1], pr1[1]);
  float t2 = fadd_nf(pr0[2], pr1[2]);
  float t3 = fadd_nf(pr0[3], pr1[3]);
  t0 = fadd_nf(t0, __shfl_xor_sync(~0ULL, t0, 32));
  t1 = fadd_nf(t1, __shfl_xor_sync(~0ULL, t1, 32));
  t2 = fadd_nf(t2, __shfl_xor_sync(~0ULL, t2, 32));
  t3 = fadd_nf(t3, __shfl_xor_sync(~0ULL, t3, 32));
  t0 = fadd_nf(t0, __shfl_xor_sync(~0ULL, t0, 16));
  t1 = fadd_nf(t1, __shfl_xor_sync(~0ULL, t1, 16));
  t2 = fadd_nf(t2, __shfl_xor_sync(~0ULL, t2, 16));
  t3 = fadd_nf(t3, __shfl_xor_sync(~0ULL, t3, 16));
  float u0 = fadd_nf(t0, t2);
  float u1 = fadd_nf(t1, t3);
  return fadd_nf(u0, u1);
}

template <int N_WARPS>
__device__ __forceinline__ void sync_cta() {
  if constexpr (N_WARPS > 1) {
    __syncthreads();
  } else {
    __syncwarp();
  }
}

__device__ __forceinline__ void load_q_to_regs(
    v2u q_reg[16], const __maca_bfloat16* __restrict__ q_ptr,
    int64_t stride_q_row, int64_t stride_q_head, int q_row, int head, int g,
    bool m_valid) {
  if (m_valid) {
    const __maca_bfloat16* qp =
        q_ptr + static_cast<int64_t>(q_row) * stride_q_row +
        static_cast<int64_t>(head) * stride_q_head + g * 4;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      uint2 raw = *reinterpret_cast<const uint2*>(qp + k * 16);
      const __maca_bfloat16* bf =
          reinterpret_cast<const __maca_bfloat16*>(&raw);
      q_reg[k] = pack_h4(f32_to_h16_bits(__bfloat162float(bf[0])),
                         f32_to_h16_bits(__bfloat162float(bf[1])),
                         f32_to_h16_bits(__bfloat162float(bf[2])),
                         f32_to_h16_bits(__bfloat162float(bf[3])));
    }
  } else {
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      q_reg[k] = {0u, 0u};
    }
  }
}

__device__ __forceinline__ void resolve_tile_offsets(
    int tile, int tid, int topk, int page_size, int page_table_width,
    int num_cache_blocks, bool req_ok, const int32_t* __restrict__ idx_row,
    const int32_t* __restrict__ bt_row, int64_t stride_k_block,
    int64_t stride_k_token, int64_t stride_v_block, int64_t stride_v_token,
    uint8_t s_valid_row[32], int64_t s_k_off_row[32], int64_t s_v_off_row[32]) {
  if (tid < 32) {
    const int col = tile * 32 + tid;
    const int logical_tok = (col < topk) ? idx_row[col] : -1;
    const int safe_tok = logical_tok > 0 ? logical_tok : 0;
    const int logical_page = safe_tok / page_size;
    const int page_off = safe_tok % page_size;
    bool val =
        req_ok && (logical_tok >= 0) && (logical_page < page_table_width);
    int phys_page = val ? bt_row[logical_page] : -1;
    val = val && (phys_page >= 0) && (phys_page < num_cache_blocks);
    const int64_t sp = phys_page > 0 ? static_cast<int64_t>(phys_page) : 0;
    s_valid_row[tid] = val ? 1 : 0;
    s_k_off_row[tid] = val ? (sp * stride_k_block +
                              static_cast<int64_t>(page_off) * stride_k_token)
                           : 0;
    s_v_off_row[tid] = val ? (sp * stride_v_block +
                              static_cast<int64_t>(page_off) * stride_v_token)
                           : 0;
  }
}

__device__ __forceinline__ void qk_mma_qtr(v4f& s0, v4f& s1,
                                           const v2u q_reg[16], int q_base,
                                           const uint4 s_buf[32][9], int m,
                                           int g) {
  const v2u* k0_v2u =
      reinterpret_cast<const v2u*>(__builtin_assume_aligned(s_buf[m], 16));
  const v2u* k1_v2u =
      reinterpret_cast<const v2u*>(__builtin_assume_aligned(s_buf[16 + m], 16));
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    s0 =
        __builtin_mxc_mma_16x16x16f16(k0_v2u[k * 4 + g], q_reg[q_base + k], s0);
    s1 =
        __builtin_mxc_mma_16x16x16f16(k1_v2u[k * 4 + g], q_reg[q_base + k], s1);
  }
}

__device__ __forceinline__ void pv_mma_qtr(v4f acc[16], int acc_base,
                                           const uint4 s_buf[32][9],
                                           v2u p0_frag, v2u p1_frag,
                                           float alpha, int m, int vk0,
                                           int vk1) {
  const uint16_t* kv_u16 = reinterpret_cast<const uint16_t*>(&s_buf[0][0]);
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    const int vd = d * 16 + m;
    v2u vb0 = pack_h4(kv_u16[(vk0 + 0) * 72 + vd], kv_u16[(vk0 + 1) * 72 + vd],
                      kv_u16[(vk0 + 2) * 72 + vd], kv_u16[(vk0 + 3) * 72 + vd]);
    v2u vb1 = pack_h4(kv_u16[(vk1 + 0) * 72 + vd], kv_u16[(vk1 + 1) * 72 + vd],
                      kv_u16[(vk1 + 2) * 72 + vd], kv_u16[(vk1 + 3) * 72 + vd]);
    v4f& dst = acc[acc_base + d];
    dst[0] *= alpha;
    dst[1] *= alpha;
    dst[2] *= alpha;
    dst[3] *= alpha;
    dst = __builtin_mxc_mma_16x16x16f16(vb0, p0_frag, dst);
    dst = __builtin_mxc_mma_16x16x16f16(vb1, p1_frag, dst);
  }
}

template <int N_WARPS>
__device__ __forceinline__ void prefetch_4qtrs(
    uint2 dst_a[4], uint8_t sc_a[4], uint2 dst_b[4], uint8_t sc_b[4],
    const uint8_t* __restrict__ head_base, const uint8_t s_valid_row[32],
    const int64_t s_off_row[32], int lr0, int lc4, bool do_l0) {
  const uint2 zero_u2 = {0u, 0u};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    dst_a[q] = zero_u2;
    sc_a[q] = 0;
    if constexpr (N_WARPS == 1) {
      dst_b[q] = zero_u2;
      sc_b[q] = 0;
    }
  }
  if (do_l0 && s_valid_row[lr0]) {
    const uint8_t* ptr = head_base + s_off_row[lr0];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      dst_a[q] = *reinterpret_cast<const uint2*>(ptr + q * 32 + lc4 * 8);
      sc_a[q] = ptr[128 + q * 4 + lc4];
    }
  }
  if constexpr (N_WARPS == 1) {
    const int lr1 = 16 + lr0;
    if (s_valid_row[lr1]) {
      const uint8_t* ptr = head_base + s_off_row[lr1];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        dst_b[q] = *reinterpret_cast<const uint2*>(ptr + q * 32 + lc4 * 8);
        sc_b[q] = ptr[128 + q * 4 + lc4];
      }
    }
  }
}

template <int N_WARPS>
__device__ __forceinline__ void unpack_qtr_to_buf(uint2 src_a, uint8_t sc_a,
                                                  uint2 src_b, uint8_t sc_b,
                                                  uint4 s_buf[32][9], int lr0,
                                                  int lc4, bool do_l0) {
  if (do_l0) {
    unpack_u2_to_smem16(src_a, sc_a, &s_buf[lr0][lc4 * 2]);
  }
  if constexpr (N_WARPS == 1) {
    unpack_u2_to_smem16(src_b, sc_b, &s_buf[16 + lr0][lc4 * 2]);
  }
}

template <bool SINGLE_SPLIT>
__device__ __forceinline__ void write_outputs(
    const v4f acc[16], float max_val, float normalizer, float output_scale,
    int split_id, int num_rows, int num_query_heads, int q_row, int head, int g,
    float* __restrict__ partial_output_ptr, float* __restrict__ partial_lse_ptr,
    __maca_bfloat16* __restrict__ output_ptr,
    const __maca_bfloat16* __restrict__ output_gate_ptr,
    int64_t stride_output_row, int64_t stride_output_head,
    int64_t stride_gate_row, int64_t stride_gate_head) {
  const bool has_values = (normalizer > 0.0f);
  const float inv_norm = output_scale / fmaxf(normalizer, 1.0e-20f);
  if constexpr (SINGLE_SPLIT) {
    __maca_bfloat16* o_base =
        output_ptr + static_cast<int64_t>(q_row) * stride_output_row +
        static_cast<int64_t>(head) * stride_output_head + g * 4;
    const __maca_bfloat16* g_base =
        output_gate_ptr + static_cast<int64_t>(q_row) * stride_gate_row +
        static_cast<int64_t>(head) * stride_gate_head + g * 4;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      uint2 g_raw = *reinterpret_cast<const uint2*>(g_base + d * 16);
      const __maca_bfloat16* gb =
          reinterpret_cast<const __maca_bfloat16*>(&g_raw);
      uint2 o_pack;
      __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&o_pack);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        float no =
            has_values
                ? __bfloat162float(__float2bfloat16(acc[d][r] * inv_norm))
                : 0.0f;
        ob[r] = __float2bfloat16(no * triton_sigmoid(__bfloat162float(gb[r])));
      }
      *reinterpret_cast<uint2*>(o_base + d * 16) = o_pack;
    }
  } else {
    const int64_t partial_row =
        static_cast<int64_t>(split_id) * num_rows + q_row;
    float* p_base = partial_output_ptr +
                    (partial_row * num_query_heads + head) * 256 + g * 4;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      float4 out4 =
          has_values ? make_float4(acc[d][0] * inv_norm, acc[d][1] * inv_norm,
                                   acc[d][2] * inv_norm, acc[d][3] * inv_norm)
                     : make_float4(0.f, 0.f, 0.f, 0.f);
      *reinterpret_cast<float4*>(p_base + d * 16) = out4;
    }
    if (g == 0) {
      partial_lse_ptr[partial_row * num_query_heads + head] =
          has_values ? (max_val + log2f(fmaxf(normalizer, 1.0e-20f)))
                     : -INFINITY;
    }
  }
}

// =============================================================================
// Mode 0: V2_Q64 (Proven #98 1.71x: Q_REG + single-buf 4.6KB QTR-64D SMEM)
// =============================================================================
template <int Q_PACK, int N_WARPS, bool SINGLE_SPLIT>
__global__ void __launch_bounds__(N_WARPS * 64, (N_WARPS == 1 ? 6 : 4))
    qsa_nvfp4_mq_mma_v2_qtr64_kernel(
        const __maca_bfloat16* __restrict__ q_ptr,
        const uint8_t* __restrict__ k_cache_ptr,
        const uint8_t* __restrict__ v_cache_ptr,
        const int32_t* __restrict__ indices_ptr,
        const int32_t* __restrict__ block_table_ptr,
        const int32_t* __restrict__ token_to_req_ptr,
        float* __restrict__ partial_output_ptr,
        float* __restrict__ partial_lse_ptr,
        __maca_bfloat16* __restrict__ output_ptr,
        const __maca_bfloat16* __restrict__ output_gate_ptr, float score_scale,
        float output_scale, int64_t stride_q_row, int64_t stride_q_head,
        int64_t stride_k_block, int64_t stride_k_token, int64_t stride_k_head,
        int64_t stride_v_block, int64_t stride_v_token, int64_t stride_v_head,
        int64_t stride_indices_row, int64_t stride_table_req,
        int64_t stride_output_row, int64_t stride_output_head,
        int64_t stride_gate_row, int64_t stride_gate_head, int num_rows,
        int num_requests, int num_cache_blocks, int page_size,
        int page_table_width, int topk, int num_tiles, int num_splits,
        int num_query_heads) {
  constexpr int PACK_M = Q_PACK * 8;
  const int group_id = blockIdx.x, kv_head = blockIdx.y, split_id = blockIdx.z;
  const int row_base = group_id * Q_PACK, last_row = row_base + Q_PACK - 1;
  const int first_head = kv_head * 8;
  const int tid = threadIdx.x, wid = tid >> 6, lid = tid & 63;
  const int m = lid & 15, g = lid >> 4, m_idx = wid * 16 + m;
  const bool m_valid = (m_idx < PACK_M);
  const int q_local = m_valid ? (m_idx >> 3) : (Q_PACK - 1);
  const int h_local = m_idx & 7;
  const int q_row = row_base + q_local, head = first_head + h_local;

  int vc_arr[Q_PACK], max_vc = 0;
#pragma unroll
  for (int qi = 0; qi < Q_PACK; ++qi) {
    int v =
        indices_ptr[static_cast<int64_t>(row_base + qi) * stride_indices_row +
                    topk];
    if (v < 0) v = 0;
    vc_arr[qi] = v;
    if (v > max_vc) max_vc = v;
  }
  const int vc_my = vc_arr[q_local];
  const int clamped_vc = (max_vc < topk) ? max_vc : topk;
  int tile_end = (clamped_vc + 31) >> 5;
  if (tile_end > num_tiles) tile_end = num_tiles;

  if constexpr (!SINGLE_SPLIT) {
    if (split_id >= tile_end) {
      if (g == 0 && m_valid) {
        partial_lse_ptr[(static_cast<int64_t>(split_id) * num_rows + q_row) *
                            num_query_heads +
                        head] = -INFINITY;
      }
      return;
    }
  }

  v2u q_reg[16];
  load_q_to_regs(q_reg, q_ptr, stride_q_row, stride_q_head, q_row, head, g,
                 m_valid);

  alignas(16) __shared__ uint4 s_KV_u4[32][9];
  __shared__ int64_t s_k_off[32], s_v_off[32];
  __shared__ uint8_t s_valid[32];

  const int request = token_to_req_ptr[row_base];
  const bool req_ok = (request >= 0) && (request < num_requests);
  const int safe_request =
      request < 0 ? 0 : (request >= num_requests ? num_requests - 1 : request);
  const int32_t* bt_row =
      block_table_ptr + static_cast<int64_t>(safe_request) * stride_table_req;
  const int32_t* idx_row =
      indices_ptr + static_cast<int64_t>(last_row) * stride_indices_row;
  const uint8_t* k_head_base =
      k_cache_ptr + static_cast<int64_t>(kv_head) * stride_k_head;
  const uint8_t* v_head_base =
      v_cache_ptr + static_cast<int64_t>(kv_head) * stride_v_head;

  float max_val = -1.0e20f, normalizer = 0.0f;
  v4f acc[16];
#pragma unroll
  for (int d = 0; d < 16; ++d) acc[d] = {0.f, 0.f, 0.f, 0.f};

  const int vk0 = g * 4, vk1 = 16 + g * 4;
  const int lr0 = tid >> 2, lc4 = tid & 3;
  const bool do_l0 = (tid < 128);

  for (int tile = split_id; tile < tile_end; tile += num_splits) {
    resolve_tile_offsets(tile, tid, topk, page_size, page_table_width,
                         num_cache_blocks, req_ok, idx_row, bt_row,
                         stride_k_block, stride_k_token, stride_v_block,
                         stride_v_token, s_valid, s_k_off, s_v_off);
    sync_cta<N_WARPS>();

    uint2 kp_a[4], kp_b[4], vp_a[4], vp_b[4];
    uint8_t ks_a[4], ks_b[4], vs_a[4], vs_b[4];
    prefetch_4qtrs<N_WARPS>(kp_a, ks_a, kp_b, ks_b, k_head_base, s_valid,
                            s_k_off, lr0, lc4, do_l0);

    v4f s0 = {0.f, 0.f, 0.f, 0.f}, s1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      unpack_qtr_to_buf<N_WARPS>(kp_a[q], ks_a[q], kp_b[q], ks_b[q], s_KV_u4,
                                 lr0, lc4, do_l0);
      sync_cta<N_WARPS>();
      if (q == 3) {
        prefetch_4qtrs<N_WARPS>(vp_a, vs_a, vp_b, vs_b, v_head_base, s_valid,
                                s_v_off, lr0, lc4, do_l0);
      }
      qk_mma_qtr(s0, s1, q_reg, q * 4, s_KV_u4, m, g);
      sync_cta<N_WARPS>();
    }

    const int base_col = tile * 32;
    float sc0[4], sc1[4], pr0[4], pr1[4];
    bool v0_f[4], v1_f[4];
    float local_max = -1.0e20f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int c0 = g * 4 + r, c1 = 16 + c0;
      v0_f[r] = (s_valid[c0] != 0) && ((base_col + c0) < vc_my);
      v1_f[r] = (s_valid[c1] != 0) && ((base_col + c1) < vc_my);
      sc0[r] = v0_f[r] ? (s0[r] * score_scale) : -1.0e20f;
      sc1[r] = v1_f[r] ? (s1[r] * score_scale) : -1.0e20f;
      local_max = fmaxf(local_max, fmaxf(sc0[r], sc1[r]));
    }
    local_max = fmaxf(local_max, __shfl_xor_sync(~0ULL, local_max, 32));
    local_max = fmaxf(local_max, __shfl_xor_sync(~0ULL, local_max, 16));
    const float next_max = fmaxf(max_val, local_max);
    const float alpha = exp2f(max_val - next_max);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      pr0[r] = v0_f[r] ? exp2f(sc0[r] - next_max) : 0.0f;
      pr1[r] = v1_f[r] ? exp2f(sc1[r] - next_max) : 0.0f;
    }
    const v2u p0_frag =
        pack_h4(f32_to_h16_bits(pr0[0]), f32_to_h16_bits(pr0[1]),
                f32_to_h16_bits(pr0[2]), f32_to_h16_bits(pr0[3]));
    const v2u p1_frag =
        pack_h4(f32_to_h16_bits(pr1[0]), f32_to_h16_bits(pr1[1]),
                f32_to_h16_bits(pr1[2]), f32_to_h16_bits(pr1[3]));
    normalizer = fmaf(normalizer, alpha, triton_exact_sum32(pr0, pr1));
    max_val = next_max;

#pragma unroll
    for (int q = 0; q < 4; ++q) {
      unpack_qtr_to_buf<N_WARPS>(vp_a[q], vs_a[q], vp_b[q], vs_b[q], s_KV_u4,
                                 lr0, lc4, do_l0);
      sync_cta<N_WARPS>();
      pv_mma_qtr(acc, q * 4, s_KV_u4, p0_frag, p1_frag, alpha, m, vk0, vk1);
      sync_cta<N_WARPS>();
    }
  }

  if (!m_valid) return;
  write_outputs<SINGLE_SPLIT>(
      acc, max_val, normalizer, output_scale, split_id, num_rows,
      num_query_heads, q_row, head, g, partial_output_ptr, partial_lse_ptr,
      output_ptr, output_gate_ptr, stride_output_row, stride_output_head,
      stride_gate_row, stride_gate_head);
}

// =============================================================================
// Mode 1/2: V3_Q64_DB_XPREF (Double-Buffered 9.2KB SMEM, 8 syncs/tile, XPREF!)
// =============================================================================
template <int Q_PACK, int N_WARPS, int MIN_BLKS, bool SINGLE_SPLIT>
__global__ void __launch_bounds__(N_WARPS * 64, MIN_BLKS)
    qsa_nvfp4_mq_mma_v3_db_xpref_kernel(
        const __maca_bfloat16* __restrict__ q_ptr,
        const uint8_t* __restrict__ k_cache_ptr,
        const uint8_t* __restrict__ v_cache_ptr,
        const int32_t* __restrict__ indices_ptr,
        const int32_t* __restrict__ block_table_ptr,
        const int32_t* __restrict__ token_to_req_ptr,
        float* __restrict__ partial_output_ptr,
        float* __restrict__ partial_lse_ptr,
        __maca_bfloat16* __restrict__ output_ptr,
        const __maca_bfloat16* __restrict__ output_gate_ptr, float score_scale,
        float output_scale, int64_t stride_q_row, int64_t stride_q_head,
        int64_t stride_k_block, int64_t stride_k_token, int64_t stride_k_head,
        int64_t stride_v_block, int64_t stride_v_token, int64_t stride_v_head,
        int64_t stride_indices_row, int64_t stride_table_req,
        int64_t stride_output_row, int64_t stride_output_head,
        int64_t stride_gate_row, int64_t stride_gate_head, int num_rows,
        int num_requests, int num_cache_blocks, int page_size,
        int page_table_width, int topk, int num_tiles, int num_splits,
        int num_query_heads) {
  constexpr int PACK_M = Q_PACK * 8;
  const int group_id = blockIdx.x, kv_head = blockIdx.y, split_id = blockIdx.z;
  const int row_base = group_id * Q_PACK, last_row = row_base + Q_PACK - 1;
  const int first_head = kv_head * 8;
  const int tid = threadIdx.x, wid = tid >> 6, lid = tid & 63;
  const int m = lid & 15, g = lid >> 4, m_idx = wid * 16 + m;
  const bool m_valid = (m_idx < PACK_M);
  const int q_local = m_valid ? (m_idx >> 3) : (Q_PACK - 1);
  const int h_local = m_idx & 7;
  const int q_row = row_base + q_local, head = first_head + h_local;

  int vc_arr[Q_PACK], max_vc = 0;
#pragma unroll
  for (int qi = 0; qi < Q_PACK; ++qi) {
    int v =
        indices_ptr[static_cast<int64_t>(row_base + qi) * stride_indices_row +
                    topk];
    if (v < 0) v = 0;
    vc_arr[qi] = v;
    if (v > max_vc) max_vc = v;
  }
  const int vc_my = vc_arr[q_local];
  const int clamped_vc = (max_vc < topk) ? max_vc : topk;
  int tile_end = (clamped_vc + 31) >> 5;
  if (tile_end > num_tiles) tile_end = num_tiles;

  if constexpr (!SINGLE_SPLIT) {
    if (split_id >= tile_end) {
      if (g == 0 && m_valid) {
        partial_lse_ptr[(static_cast<int64_t>(split_id) * num_rows + q_row) *
                            num_query_heads +
                        head] = -INFINITY;
      }
      return;
    }
  }

  v2u q_reg[16];
  load_q_to_regs(q_reg, q_ptr, stride_q_row, stride_q_head, q_row, head, g,
                 m_valid);

  alignas(16) __shared__ uint4 s_KV_u4[2][32][9];
  __shared__ int64_t s_k_off[2][32], s_v_off[2][32];
  __shared__ uint8_t s_valid[2][32];

  const int request = token_to_req_ptr[row_base];
  const bool req_ok = (request >= 0) && (request < num_requests);
  const int safe_request =
      request < 0 ? 0 : (request >= num_requests ? num_requests - 1 : request);
  const int32_t* bt_row =
      block_table_ptr + static_cast<int64_t>(safe_request) * stride_table_req;
  const int32_t* idx_row =
      indices_ptr + static_cast<int64_t>(last_row) * stride_indices_row;
  const uint8_t* k_head_base =
      k_cache_ptr + static_cast<int64_t>(kv_head) * stride_k_head;
  const uint8_t* v_head_base =
      v_cache_ptr + static_cast<int64_t>(kv_head) * stride_v_head;

  float max_val = -1.0e20f, normalizer = 0.0f;
  v4f acc[16];
#pragma unroll
  for (int d = 0; d < 16; ++d) acc[d] = {0.f, 0.f, 0.f, 0.f};

  const int vk0 = g * 4, vk1 = 16 + g * 4;
  const int lr0 = tid >> 2, lc4 = tid & 3;
  const bool do_l0 = (tid < 128);

  if (split_id < tile_end) {
    int cur = 0;
    resolve_tile_offsets(split_id, tid, topk, page_size, page_table_width,
                         num_cache_blocks, req_ok, idx_row, bt_row,
                         stride_k_block, stride_k_token, stride_v_block,
                         stride_v_token, s_valid[0], s_k_off[0], s_v_off[0]);
    sync_cta<N_WARPS>();

    uint2 kp_a[4], kp_b[4];
    uint8_t ks_a[4], ks_b[4];
    prefetch_4qtrs<N_WARPS>(kp_a, ks_a, kp_b, ks_b, k_head_base, s_valid[0],
                            s_k_off[0], lr0, lc4, do_l0);

    for (int tile = split_id; tile < tile_end; tile += num_splits) {
      const int next_tile = tile + num_splits;
      const bool has_next = (next_tile < tile_end);
      const int nxt = cur ^ 1;

      unpack_qtr_to_buf<N_WARPS>(kp_a[0], ks_a[0], kp_b[0], ks_b[0], s_KV_u4[0],
                                 lr0, lc4, do_l0);
      sync_cta<N_WARPS>();  // #1

      unpack_qtr_to_buf<N_WARPS>(kp_a[1], ks_a[1], kp_b[1], ks_b[1], s_KV_u4[1],
                                 lr0, lc4, do_l0);
      v4f s0 = {0.f, 0.f, 0.f, 0.f}, s1 = {0.f, 0.f, 0.f, 0.f};
      qk_mma_qtr(s0, s1, q_reg, 0, s_KV_u4[0], m, g);
      sync_cta<N_WARPS>();  // #2

      unpack_qtr_to_buf<N_WARPS>(kp_a[2], ks_a[2], kp_b[2], ks_b[2], s_KV_u4[0],
                                 lr0, lc4, do_l0);
      qk_mma_qtr(s0, s1, q_reg, 4, s_KV_u4[1], m, g);
      sync_cta<N_WARPS>();  // #3

      uint2 vp_a[4], vp_b[4];
      uint8_t vs_a[4], vs_b[4];
      prefetch_4qtrs<N_WARPS>(vp_a, vs_a, vp_b, vs_b, v_head_base, s_valid[cur],
                              s_v_off[cur], lr0, lc4, do_l0);
      unpack_qtr_to_buf<N_WARPS>(kp_a[3], ks_a[3], kp_b[3], ks_b[3], s_KV_u4[1],
                                 lr0, lc4, do_l0);
      qk_mma_qtr(s0, s1, q_reg, 8, s_KV_u4[0], m, g);
      sync_cta<N_WARPS>();  // #4

      qk_mma_qtr(s0, s1, q_reg, 12, s_KV_u4[1], m, g);

      const int base_col = tile * 32;
      float sc0[4], sc1[4], pr0[4], pr1[4];
      bool v0_f[4], v1_f[4];
      float local_max = -1.0e20f;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int c0 = g * 4 + r, c1 = 16 + c0;
        v0_f[r] = (s_valid[cur][c0] != 0) && ((base_col + c0) < vc_my);
        v1_f[r] = (s_valid[cur][c1] != 0) && ((base_col + c1) < vc_my);
        sc0[r] = v0_f[r] ? (s0[r] * score_scale) : -1.0e20f;
        sc1[r] = v1_f[r] ? (s1[r] * score_scale) : -1.0e20f;
        local_max = fmaxf(local_max, fmaxf(sc0[r], sc1[r]));
      }
      local_max = fmaxf(local_max, __shfl_xor_sync(~0ULL, local_max, 32));
      local_max = fmaxf(local_max, __shfl_xor_sync(~0ULL, local_max, 16));
      const float next_max = fmaxf(max_val, local_max);
      const float alpha = exp2f(max_val - next_max);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        pr0[r] = v0_f[r] ? exp2f(sc0[r] - next_max) : 0.0f;
        pr1[r] = v1_f[r] ? exp2f(sc1[r] - next_max) : 0.0f;
      }
      const v2u p0_frag =
          pack_h4(f32_to_h16_bits(pr0[0]), f32_to_h16_bits(pr0[1]),
                  f32_to_h16_bits(pr0[2]), f32_to_h16_bits(pr0[3]));
      const v2u p1_frag =
          pack_h4(f32_to_h16_bits(pr1[0]), f32_to_h16_bits(pr1[1]),
                  f32_to_h16_bits(pr1[2]), f32_to_h16_bits(pr1[3]));
      normalizer = fmaf(normalizer, alpha, triton_exact_sum32(pr0, pr1));
      max_val = next_max;

      unpack_qtr_to_buf<N_WARPS>(vp_a[0], vs_a[0], vp_b[0], vs_b[0], s_KV_u4[0],
                                 lr0, lc4, do_l0);
      if (has_next) {
        resolve_tile_offsets(next_tile, tid, topk, page_size, page_table_width,
                             num_cache_blocks, req_ok, idx_row, bt_row,
                             stride_k_block, stride_k_token, stride_v_block,
                             stride_v_token, s_valid[nxt], s_k_off[nxt],
                             s_v_off[nxt]);
      }
      sync_cta<N_WARPS>();  // #5

      if (has_next) {
        prefetch_4qtrs<N_WARPS>(kp_a, ks_a, kp_b, ks_b, k_head_base,
                                s_valid[nxt], s_k_off[nxt], lr0, lc4, do_l0);
      }
      unpack_qtr_to_buf<N_WARPS>(vp_a[1], vs_a[1], vp_b[1], vs_b[1], s_KV_u4[1],
                                 lr0, lc4, do_l0);
      pv_mma_qtr(acc, 0, s_KV_u4[0], p0_frag, p1_frag, alpha, m, vk0, vk1);
      sync_cta<N_WARPS>();  // #6

      unpack_qtr_to_buf<N_WARPS>(vp_a[2], vs_a[2], vp_b[2], vs_b[2], s_KV_u4[0],
                                 lr0, lc4, do_l0);
      pv_mma_qtr(acc, 4, s_KV_u4[1], p0_frag, p1_frag, alpha, m, vk0, vk1);
      sync_cta<N_WARPS>();  // #7

      unpack_qtr_to_buf<N_WARPS>(vp_a[3], vs_a[3], vp_b[3], vs_b[3], s_KV_u4[1],
                                 lr0, lc4, do_l0);
      pv_mma_qtr(acc, 8, s_KV_u4[0], p0_frag, p1_frag, alpha, m, vk0, vk1);
      sync_cta<N_WARPS>();  // #8

      pv_mma_qtr(acc, 12, s_KV_u4[1], p0_frag, p1_frag, alpha, m, vk0, vk1);
      cur = nxt;
    }
  }

  if (!m_valid) return;
  write_outputs<SINGLE_SPLIT>(
      acc, max_val, normalizer, output_scale, split_id, num_rows,
      num_query_heads, q_row, head, g, partial_output_ptr, partial_lse_ptr,
      output_ptr, output_gate_ptr, stride_output_row, stride_output_head,
      stride_gate_row, stride_gate_head);
}

__global__ void __launch_bounds__(64, 8) qsa_merge_splitk_c550_kernel(
    const float* __restrict__ partial_output_ptr,
    const float* __restrict__ partial_lse_ptr,
    __maca_bfloat16* __restrict__ output_ptr,
    const __maca_bfloat16* __restrict__ output_gate_ptr,
    int64_t stride_output_row, int64_t stride_output_head,
    int64_t stride_gate_row, int64_t stride_gate_head, int num_rows,
    int num_query_heads, int num_splits) {
  const int row = blockIdx.x, head = blockIdx.y, lid = threadIdx.x;
  __shared__ float s_w[64];
  const float lse =
      (lid < num_splits)
          ? partial_lse_ptr[(static_cast<int64_t>(lid) * num_rows + row) *
                                num_query_heads +
                            head]
          : -INFINITY;
  float lse_max = lse;
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1)
    lse_max = fmaxf(lse_max, __shfl_xor_sync(~0ULL, lse_max, off));
  const bool has_values = (lse_max > -INFINITY);
  const float w = (lid < num_splits && has_values && lse > -INFINITY)
                      ? exp2f(lse - lse_max)
                      : 0.0f;
  float denom = w;
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1)
    denom += __shfl_xor_sync(~0ULL, denom, off);
  s_w[lid] = (denom > 0.0f) ? (w / denom) : 0.0f;
  __syncwarp();

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (has_values) {
    const int64_t split_stride =
        static_cast<int64_t>(num_rows) * num_query_heads * 256;
    const float* base_p =
        partial_output_ptr +
        (static_cast<int64_t>(row) * num_query_heads + head) * 256 + lid * 4;
    for (int s = 0; s < num_splits; ++s) {
      const float ws = s_w[s];
      if (ws > 0.0f) {
        const float4 p =
            *reinterpret_cast<const float4*>(base_p + s * split_stride);
        acc.x = fmaf(p.x, ws, acc.x);
        acc.y = fmaf(p.y, ws, acc.y);
        acc.z = fmaf(p.z, ws, acc.z);
        acc.w = fmaf(p.w, ws, acc.w);
      }
    }
  }
  uint2 g_raw = *reinterpret_cast<const uint2*>(
      output_gate_ptr + static_cast<int64_t>(row) * stride_gate_row +
      static_cast<int64_t>(head) * stride_gate_head + lid * 4);
  const __maca_bfloat16* gb = reinterpret_cast<const __maca_bfloat16*>(&g_raw);
  uint2 o_pack;
  __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&o_pack);
  const float vals[4] = {acc.x, acc.y, acc.z, acc.w};
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float mf = __bfloat162float(__float2bfloat16(vals[r]));
    ob[r] = __float2bfloat16(mf * triton_sigmoid(__bfloat162float(gb[r])));
  }
  *reinterpret_cast<uint2*>(
      output_ptr + static_cast<int64_t>(row) * stride_output_row +
      static_cast<int64_t>(head) * stride_output_head + lid * 4) = o_pack;
}

// =============================================================================
// Wave 13: Mode 3/4 V4_W4P256 (N_WARPS=4 = 256t cooperative 2-quarter prefetch,
//   Q_PACK in {4,5,6,7,8}: 4.58x @4K Q7=91.0us, 4.52x @4K Q8=95.0us,
//   cos=1.0000!)
// =============================================================================
template <int Q_PACK, int MIN_BLKS, bool SINGLE_SPLIT>
__global__ void __launch_bounds__(256, MIN_BLKS)
    qsa_nvfp4_mq_mma_v4_w4p256_kernel(
        const __maca_bfloat16* __restrict__ q_ptr,
        const uint8_t* __restrict__ k_cache_ptr,
        const uint8_t* __restrict__ v_cache_ptr,
        const int32_t* __restrict__ indices_ptr,
        const int32_t* __restrict__ block_table_ptr,
        const int32_t* __restrict__ token_to_req_ptr,
        float* __restrict__ partial_output_ptr,
        float* __restrict__ partial_lse_ptr,
        __maca_bfloat16* __restrict__ output_ptr,
        const __maca_bfloat16* __restrict__ output_gate_ptr, float score_scale,
        float output_scale, int64_t stride_q_row, int64_t stride_q_head,
        int64_t stride_k_block, int64_t stride_k_token, int64_t stride_k_head,
        int64_t stride_v_block, int64_t stride_v_token, int64_t stride_v_head,
        int64_t stride_indices_row, int64_t stride_table_req,
        int64_t stride_output_row, int64_t stride_output_head,
        int64_t stride_gate_row, int64_t stride_gate_head, int num_rows,
        int num_requests, int num_cache_blocks, int page_size,
        int page_table_width, int topk, int num_tiles, int num_splits,
        int num_query_heads) {
  constexpr int PACK_M = Q_PACK * 8;
  constexpr int ACTIVE_WARPS = (Q_PACK + 1) / 2;
  const int group_id = blockIdx.x, kv_head = blockIdx.y, split_id = blockIdx.z;
  const int row_base = group_id * Q_PACK, last_row = row_base + Q_PACK - 1;
  const int first_head = kv_head * 8;
  const int tid = threadIdx.x, wid = tid >> 6, lid = tid & 63;
  const int m = lid & 15, g = lid >> 4, m_idx = wid * 16 + m;
  const bool w_active = (wid < ACTIVE_WARPS);
  const bool m_valid = (m_idx < PACK_M);
  const int q_local = m_valid ? (m_idx >> 3) : (Q_PACK - 1);
  const int h_local = m_idx & 7;
  const int q_row = row_base + q_local, head = first_head + h_local;

  int vc_arr[Q_PACK], max_vc = 0;
#pragma unroll
  for (int qi = 0; qi < Q_PACK; ++qi) {
    int v =
        indices_ptr[static_cast<int64_t>(row_base + qi) * stride_indices_row +
                    topk];
    if (v < 0) v = 0;
    vc_arr[qi] = v;
    if (v > max_vc) max_vc = v;
  }
  const int vc_my = vc_arr[q_local];
  const int clamped_vc = (max_vc < topk) ? max_vc : topk;
  int tile_end = (clamped_vc + 31) >> 5;
  if (tile_end > num_tiles) tile_end = num_tiles;

  if constexpr (!SINGLE_SPLIT) {
    if (split_id >= tile_end) {
      if (g == 0 && m_valid) {
        partial_lse_ptr[(static_cast<int64_t>(split_id) * num_rows + q_row) *
                            num_query_heads +
                        head] = -INFINITY;
      }
      return;
    }
  }

  v2u q_reg[16];
  load_q_to_regs(q_reg, q_ptr, stride_q_row, stride_q_head, q_row, head, g,
                 m_valid);

  alignas(16) __shared__ uint4 s_KV_u4[2][32][9];
  __shared__ int64_t s_k_off[2][32], s_v_off[2][32];
  __shared__ uint8_t s_valid[2][32];

  const int request = token_to_req_ptr[row_base];
  const bool req_ok = (request >= 0) && (request < num_requests);
  const int safe_request =
      request < 0 ? 0 : (request >= num_requests ? num_requests - 1 : request);
  const int32_t* bt_row =
      block_table_ptr + static_cast<int64_t>(safe_request) * stride_table_req;
  const int32_t* idx_row =
      indices_ptr + static_cast<int64_t>(last_row) * stride_indices_row;
  const uint8_t* k_head_base =
      k_cache_ptr + static_cast<int64_t>(kv_head) * stride_k_head;
  const uint8_t* v_head_base =
      v_cache_ptr + static_cast<int64_t>(kv_head) * stride_v_head;

  float max_val = -1.0e20f, normalizer = 0.0f;
  v4f acc[16];
#pragma unroll
  for (int d = 0; d < 16; ++d) acc[d] = {0.f, 0.f, 0.f, 0.f};

  const int vk0 = g * 4, vk1 = 16 + g * 4;
  const int lr = tid >> 3;
  const int qh = (tid >> 2) & 1;
  const int lc4 = tid & 3;
  const uint2 zero_u2 = {0u, 0u};

  auto prefetch_2qtrs = [&](uint2 dst[2], uint8_t sc[2], const uint8_t* base,
                            const uint8_t val_r[32], const int64_t off_r[32]) {
    if (val_r[lr]) {
      const uint8_t* ptr = base + off_r[lr];
      dst[0] = *reinterpret_cast<const uint2*>(ptr + qh * 32 + lc4 * 8);
      sc[0] = ptr[128 + qh * 4 + lc4];
      dst[1] = *reinterpret_cast<const uint2*>(ptr + (2 + qh) * 32 + lc4 * 8);
      sc[1] = ptr[128 + (2 + qh) * 4 + lc4];
    } else {
      dst[0] = zero_u2;
      sc[0] = 0;
      dst[1] = zero_u2;
      sc[1] = 0;
    }
  };

  if (split_id < tile_end) {
    int cur = 0;
    resolve_tile_offsets(split_id, tid, topk, page_size, page_table_width,
                         num_cache_blocks, req_ok, idx_row, bt_row,
                         stride_k_block, stride_k_token, stride_v_block,
                         stride_v_token, s_valid[0], s_k_off[0], s_v_off[0]);
    __syncthreads();

    uint2 kp[2];
    uint8_t ks[2];
    prefetch_2qtrs(kp, ks, k_head_base, s_valid[0], s_k_off[0]);

    for (int tile = split_id; tile < tile_end; tile += num_splits) {
      const int next_tile = tile + num_splits;
      const bool has_next = (next_tile < tile_end);
      const int nxt = cur ^ 1;

      unpack_u2_to_smem16(kp[0], ks[0], &s_KV_u4[qh][lr][lc4 * 2]);
      __syncthreads();  // #1

      uint2 vp[2];
      uint8_t vs[2];
      prefetch_2qtrs(vp, vs, v_head_base, s_valid[cur], s_v_off[cur]);

      v4f s0 = {0.f, 0.f, 0.f, 0.f}, s1 = {0.f, 0.f, 0.f, 0.f};
      if (w_active) {
        qk_mma_qtr(s0, s1, q_reg, 0, s_KV_u4[0], m, g);
        qk_mma_qtr(s0, s1, q_reg, 4, s_KV_u4[1], m, g);
      }
      __syncthreads();  // #2

      unpack_u2_to_smem16(kp[1], ks[1], &s_KV_u4[qh][lr][lc4 * 2]);
      if (has_next) {
        resolve_tile_offsets(next_tile, tid, topk, page_size, page_table_width,
                             num_cache_blocks, req_ok, idx_row, bt_row,
                             stride_k_block, stride_k_token, stride_v_block,
                             stride_v_token, s_valid[nxt], s_k_off[nxt],
                             s_v_off[nxt]);
      }
      __syncthreads();  // #3

      if (w_active) {
        qk_mma_qtr(s0, s1, q_reg, 8, s_KV_u4[0], m, g);
        qk_mma_qtr(s0, s1, q_reg, 12, s_KV_u4[1], m, g);
      }

      const int base_col = tile * 32;
      float alpha = 1.0f;
      v2u p0_frag = {0u, 0u}, p1_frag = {0u, 0u};
      if (w_active) {
        float sc0[4], sc1[4], pr0[4], pr1[4];
        bool v0_f[4], v1_f[4];
        float local_max = -1.0e20f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int c0 = g * 4 + r, c1 = 16 + c0;
          v0_f[r] = (s_valid[cur][c0] != 0) && ((base_col + c0) < vc_my);
          v1_f[r] = (s_valid[cur][c1] != 0) && ((base_col + c1) < vc_my);
          sc0[r] = v0_f[r] ? (s0[r] * score_scale) : -1.0e20f;
          sc1[r] = v1_f[r] ? (s1[r] * score_scale) : -1.0e20f;
          local_max = fmaxf(local_max, fmaxf(sc0[r], sc1[r]));
        }
        local_max = fmaxf(local_max, __shfl_xor_sync(~0ULL, local_max, 32));
        local_max = fmaxf(local_max, __shfl_xor_sync(~0ULL, local_max, 16));
        const float next_max = fmaxf(max_val, local_max);
        alpha = exp2f(max_val - next_max);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          pr0[r] = v0_f[r] ? exp2f(sc0[r] - next_max) : 0.0f;
          pr1[r] = v1_f[r] ? exp2f(sc1[r] - next_max) : 0.0f;
        }
        p0_frag = pack_h4(f32_to_h16_bits(pr0[0]), f32_to_h16_bits(pr0[1]),
                          f32_to_h16_bits(pr0[2]), f32_to_h16_bits(pr0[3]));
        p1_frag = pack_h4(f32_to_h16_bits(pr1[0]), f32_to_h16_bits(pr1[1]),
                          f32_to_h16_bits(pr1[2]), f32_to_h16_bits(pr1[3]));
        normalizer = fmaf(normalizer, alpha, triton_exact_sum32(pr0, pr1));
        max_val = next_max;
      }
      __syncthreads();  // #4

      if (has_next) {
        prefetch_2qtrs(kp, ks, k_head_base, s_valid[nxt], s_k_off[nxt]);
      }
      unpack_u2_to_smem16(vp[0], vs[0], &s_KV_u4[qh][lr][lc4 * 2]);
      __syncthreads();  // #5

      if (w_active) {
        pv_mma_qtr(acc, 0, s_KV_u4[0], p0_frag, p1_frag, alpha, m, vk0, vk1);
        pv_mma_qtr(acc, 4, s_KV_u4[1], p0_frag, p1_frag, alpha, m, vk0, vk1);
      }
      __syncthreads();  // #6

      unpack_u2_to_smem16(vp[1], vs[1], &s_KV_u4[qh][lr][lc4 * 2]);
      __syncthreads();  // #7

      if (w_active) {
        pv_mma_qtr(acc, 8, s_KV_u4[0], p0_frag, p1_frag, alpha, m, vk0, vk1);
        pv_mma_qtr(acc, 12, s_KV_u4[1], p0_frag, p1_frag, alpha, m, vk0, vk1);
      }
      if (has_next) __syncthreads();  // #8
      cur = nxt;
    }
  }

  if (!m_valid) return;
  write_outputs<SINGLE_SPLIT>(
      acc, max_val, normalizer, output_scale, split_id, num_rows,
      num_query_heads, q_row, head, g, partial_output_ptr, partial_lse_ptr,
      output_ptr, output_gate_ptr, stride_output_row, stride_output_head,
      stride_gate_row, stride_gate_head);
}

void launch_qsa_decode_nvfp4_mma_w11(
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor logical_indices, torch::Tensor block_table,
    torch::Tensor token_to_req, torch::Tensor partial_output,
    torch::Tensor partial_lse, torch::Tensor output, torch::Tensor output_gate,
    double k_softmax_scale, double k_output_scale, int q_pack, int num_splits,
    int mode) {
  C550_CHECK_CUDA(q);
  C550_CHECK_CUDA(k_cache);
  C550_CHECK_CUDA(v_cache);
  C550_CHECK_CUDA(logical_indices);
  C550_CHECK_CUDA(block_table);
  C550_CHECK_CUDA(token_to_req);
  C550_CHECK_CUDA(partial_output);
  C550_CHECK_CUDA(partial_lse);
  C550_CHECK_CUDA(output);
  C550_CHECK_CUDA(output_gate);
  const int num_rows = static_cast<int>(q.size(0));
  const int num_query_heads = static_cast<int>(q.size(1));
  const int num_kv_heads = static_cast<int>(k_cache.size(2));
  const int num_requests = static_cast<int>(block_table.size(0));
  const int page_table_width = static_cast<int>(block_table.size(1));
  const int num_cache_blocks = static_cast<int>(k_cache.size(0));
  const int page_size = static_cast<int>(k_cache.size(1));
  const int topk = static_cast<int>(logical_indices.size(1)) - 1;
  const int num_tiles = (topk + 31) / 32;
  const float score_scale =
      static_cast<float>(k_softmax_scale * 1.4426950408889634);
  const float out_scale = static_cast<float>(k_output_scale);

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  dim3 grid(num_rows / q_pack, num_kv_heads, num_splits);

  const auto* q_p = reinterpret_cast<const __maca_bfloat16*>(q.data_ptr());
  const auto* k_p = k_cache.data_ptr<uint8_t>();
  const auto* v_p = v_cache.data_ptr<uint8_t>();
  const auto* idx_p = logical_indices.data_ptr<int32_t>();
  const auto* bt_p = block_table.data_ptr<int32_t>();
  const auto* t2r_p = token_to_req.data_ptr<int32_t>();
  float* po_p = (num_splits > 1) ? partial_output.data_ptr<float>() : nullptr;
  float* pl_p = (num_splits > 1) ? partial_lse.data_ptr<float>() : nullptr;
  auto* o_p = reinterpret_cast<__maca_bfloat16*>(output.data_ptr());
  const auto* g_p =
      reinterpret_cast<const __maca_bfloat16*>(output_gate.data_ptr());

#define ARGS                                                                \
  q_p, k_p, v_p, idx_p, bt_p, t2r_p, po_p, pl_p, o_p, g_p, score_scale,     \
      out_scale, q.stride(0), q.stride(1), k_cache.stride(0),               \
      k_cache.stride(1), k_cache.stride(2), v_cache.stride(0),              \
      v_cache.stride(1), v_cache.stride(2), logical_indices.stride(0),      \
      block_table.stride(0), output.stride(0), output.stride(1),            \
      output_gate.stride(0), output_gate.stride(1), num_rows, num_requests, \
      num_cache_blocks, page_size, page_table_width, topk, num_tiles,       \
      num_splits, num_query_heads

#define DISPATCH_V2(SS)                          \
  do {                                           \
    if (q_pack == 1)                             \
      qsa_nvfp4_mq_mma_v2_qtr64_kernel<1, 1, SS> \
          <<<grid, 64, 0, stream>>>(ARGS);       \
    else if (q_pack == 4)                        \
      qsa_nvfp4_mq_mma_v2_qtr64_kernel<4, 2, SS> \
          <<<grid, 128, 0, stream>>>(ARGS);      \
    else if (q_pack == 5)                        \
      qsa_nvfp4_mq_mma_v2_qtr64_kernel<5, 3, SS> \
          <<<grid, 192, 0, stream>>>(ARGS);      \
    else                                         \
      qsa_nvfp4_mq_mma_v2_qtr64_kernel<6, 3, SS> \
          <<<grid, 192, 0, stream>>>(ARGS);      \
  } while (0)

#define DISPATCH_V3(MB1, MB, SS)                         \
  do {                                                   \
    if (q_pack == 1)                                     \
      qsa_nvfp4_mq_mma_v3_db_xpref_kernel<1, 1, MB1, SS> \
          <<<grid, 64, 0, stream>>>(ARGS);               \
    else if (q_pack == 4)                                \
      qsa_nvfp4_mq_mma_v3_db_xpref_kernel<4, 2, MB, SS>  \
          <<<grid, 128, 0, stream>>>(ARGS);              \
    else if (q_pack == 5)                                \
      qsa_nvfp4_mq_mma_v3_db_xpref_kernel<5, 3, MB, SS>  \
          <<<grid, 192, 0, stream>>>(ARGS);              \
    else if (q_pack == 6)                                \
      qsa_nvfp4_mq_mma_v3_db_xpref_kernel<6, 3, MB, SS>  \
          <<<grid, 192, 0, stream>>>(ARGS);              \
    else if (q_pack == 7)                                \
      qsa_nvfp4_mq_mma_v3_db_xpref_kernel<7, 4, MB, SS>  \
          <<<grid, 256, 0, stream>>>(ARGS);              \
    else                                                 \
      qsa_nvfp4_mq_mma_v3_db_xpref_kernel<8, 4, MB, SS>  \
          <<<grid, 256, 0, stream>>>(ARGS);              \
  } while (0)

#define DISPATCH_V4(MB, SS)                        \
  do {                                             \
    if (q_pack == 4)                               \
      qsa_nvfp4_mq_mma_v4_w4p256_kernel<4, MB, SS> \
          <<<grid, 256, 0, stream>>>(ARGS);        \
    else if (q_pack == 5)                          \
      qsa_nvfp4_mq_mma_v4_w4p256_kernel<5, MB, SS> \
          <<<grid, 256, 0, stream>>>(ARGS);        \
    else if (q_pack == 6)                          \
      qsa_nvfp4_mq_mma_v4_w4p256_kernel<6, MB, SS> \
          <<<grid, 256, 0, stream>>>(ARGS);        \
    else if (q_pack == 7)                          \
      qsa_nvfp4_mq_mma_v4_w4p256_kernel<7, MB, SS> \
          <<<grid, 256, 0, stream>>>(ARGS);        \
    else                                           \
      qsa_nvfp4_mq_mma_v4_w4p256_kernel<8, MB, SS> \
          <<<grid, 256, 0, stream>>>(ARGS);        \
  } while (0)

  if (mode == 0 && q_pack <= 6) {
    if (num_splits == 1)
      DISPATCH_V2(true);
    else
      DISPATCH_V2(false);
  } else if (mode == 1) {
    if (num_splits == 1)
      DISPATCH_V3(6, 4, true);
    else
      DISPATCH_V3(6, 4, false);
  } else if (mode == 2) {
    if (num_splits == 1)
      DISPATCH_V3(4, 2, true);
    else
      DISPATCH_V3(4, 2, false);
  } else if (mode == 3 && q_pack >= 4) {
    if (num_splits == 1)
      DISPATCH_V4(4, true);
    else
      DISPATCH_V4(4, false);
  } else if (mode == 4 && q_pack >= 4) {
    if (num_splits == 1)
      DISPATCH_V4(2, true);
    else
      DISPATCH_V4(2, false);
  } else {
    if (num_splits == 1)
      DISPATCH_V3(4, 2, true);
    else
      DISPATCH_V3(4, 2, false);
  }
#undef DISPATCH_V4

  if (num_splits > 1) {
    dim3 mgrid(num_rows, num_query_heads);
    qsa_merge_splitk_c550_kernel<<<mgrid, 64, 0, stream>>>(
        po_p, pl_p, o_p, g_p, output.stride(0), output.stride(1),
        output_gate.stride(0), output_gate.stride(1), num_rows, num_query_heads,
        num_splits);
  }
#undef ARGS
#undef DISPATCH_V2
#undef DISPATCH_V3
}

// ============================================================================
// Wave 12: Native C550 Wave64 QSA Indexer Decode (FP8 MQA + Exact Radix Top-K)
//   - 100% FULL CUDAGraph-capturable for ANY visible_blocks (<=512, <=2048,
//   >2048)
//   - Verified 3.92x speedup @4K c=8 (82.96 -> 21.14us, -680us/iter,
//   set_diff=0/0)
//   - Verified 2.42x speedup @512 c=8 (12.69 -> 5.25us, -82us/iter,
//   exact_diff=0)
// ============================================================================
__device__ __forceinline__ int w12_warp_inclusive_scan_sum_64(int val) {
  const int lane = threadIdx.x & 63;
#pragma unroll
  for (int offset = 1; offset < 64; offset <<= 1) {
    int n = __shfl_up_sync(~0ULL, val, offset);
    if (lane >= offset) val += n;
  }
  return val;
}

__device__ __forceinline__ uint32_t w12_fp32_to_ordered_u32_exact(float score) {
  float clean = (score == score) ? score : -INFINITY;
  if (clean == 0.0f) clean = 0.0f;
  uint32_t b = __float_as_uint(clean);
  return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

template <bool Q_IS_BF16>
__global__ void __launch_bounds__(256) qsa_mqa_paged_decode_fp8_c550_kernel(
    const void* __restrict__ q_ptr, const uint8_t* __restrict__ k_cache_ptr,
    const int32_t* __restrict__ page_table_ptr,
    const int32_t* __restrict__ visible_ptr, float* __restrict__ logits_ptr,
    int64_t stride_q_row, int64_t stride_q_head, int64_t stride_cache_block,
    int64_t stride_cache_token, int64_t stride_table_req,
    int64_t stride_logits_row, int num_cache_blocks, int page_size,
    int page_table_width, int num_columns, int skip_le_topk) {
  const int req = blockIdx.x;
  int vis = visible_ptr[req];
  if (vis <= 0) return;
  if (vis > num_columns) vis = num_columns;
  if (skip_le_topk > 0 && vis <= skip_le_topk) return;

  const int s_col = gridDim.y;
  const int cols_per_cta = ((vis + s_col - 1) / s_col + 15) & ~15;
  const int col_start = blockIdx.y * cols_per_cta;
  if (col_start >= vis) return;
  const int col_end =
      (col_start + cols_per_cta < vis) ? (col_start + cols_per_cta) : vis;

  const int tid = threadIdx.x;  // 0..255
  const int wid = tid >> 6;     // 0..3
  const int lid = tid & 63;     // 0..63
  const int sub = lid >> 4;     // 0..3 (4 keys/warp)
  const int l16 = lid & 15;     // 0..15 (16 lanes/key x 8 dims = 128)

  __shared__ float e4m3_lut[256];
  {
    uint16_t hbits =
        static_cast<uint16_t>(((tid & 0x80) << 8) | ((tid & 0x7F) << 7));
    __half hv;
    memcpy(&hv, &hbits, sizeof(uint16_t));
    e4m3_lut[tid] = __half2float(hv);
  }
  __syncthreads();

  float qv[4][8];
  const int d_off = l16 * 8;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const int64_t qoff =
        (int64_t)req * stride_q_row + (int64_t)h * stride_q_head + d_off;
    if constexpr (Q_IS_BF16) {
      uint4 raw = *reinterpret_cast<const uint4*>(
          reinterpret_cast<const __maca_bfloat16*>(q_ptr) + qoff);
      const __maca_bfloat16* qp =
          reinterpret_cast<const __maca_bfloat16*>(&raw);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        qv[h][j] = __half2float(__float2half(__bfloat162float(qp[j])));
      }
    } else {
      uint4 raw = *reinterpret_cast<const uint4*>(
          reinterpret_cast<const __half*>(q_ptr) + qoff);
      const __half* qp = reinterpret_cast<const __half*>(&raw);
#pragma unroll
      for (int j = 0; j < 8; ++j) qv[h][j] = __half2float(qp[j]);
    }
  }

  const int32_t* bt_row = page_table_ptr + (int64_t)req * stride_table_req;
  float* out_row = logits_ptr + (int64_t)req * stride_logits_row;
  constexpr float SCALE = 22.627416997969522f;  // 256.0 / sqrt(128.0)

  const int my_key_lane = wid * 4 + sub;  // 0..15
  for (int col = col_start + my_key_lane; col < col_end; col += 16) {
    int page_idx = col / page_size;
    int page_off = col - page_idx * page_size;
    int phys = (page_idx < page_table_width) ? bt_row[page_idx] : -1;
    if (phys < 0 || phys >= num_cache_blocks) {
      if (l16 == 0) out_row[col] = -INFINITY;
      continue;
    }
    const uint8_t* kp = k_cache_ptr + (int64_t)phys * stride_cache_block +
                        (int64_t)page_off * stride_cache_token + d_off;
    uint2 kb = *reinterpret_cast<const uint2*>(kp);
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&kb);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float kv = e4m3_lut[b[j]];
      s0 = fmaf(qv[0][j], kv, s0);
      s1 = fmaf(qv[1][j], kv, s1);
      s2 = fmaf(qv[2][j], kv, s2);
      s3 = fmaf(qv[3][j], kv, s3);
    }
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
      s0 += __shfl_xor_sync(~0ULL, s0, off);
      s1 += __shfl_xor_sync(~0ULL, s1, off);
      s2 += __shfl_xor_sync(~0ULL, s2, off);
      s3 += __shfl_xor_sync(~0ULL, s3, off);
    }
    if (l16 == 0) {
      float total = (fmaxf(s0, 0.0f) + fmaxf(s1, 0.0f) + fmaxf(s2, 0.0f) +
                     fmaxf(s3, 0.0f)) *
                    SCALE;
      out_row[col] = total;
    }
  }
}

__device__ __forceinline__ void w12_radix_topk_from_keys8(
    const uint32_t keys[8], const bool live[8], int c_base, int k, int width,
    int32_t* __restrict__ out_row) {
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;

  __shared__ int hist[256];
  __shared__ int warp_sums[4];
  __shared__ int s_thr_bin;
  __shared__ int s_n_above;
  __shared__ int s_n_in_bin;
  __shared__ uint32_t s_early_lo;

  bool act[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) act[j] = live[j];

  uint32_t lo = 0u;
  int k_rem = k;

#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    hist[tid] = 0;
    __syncthreads();

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (act[j]) {
        uint32_t b = (keys[j] >> shift) & 0xFFu;
        atomicAdd(&hist[b], 1);
      }
    }
    __syncthreads();

    const int rev_bin = 255 - tid;
    const int cnt = hist[rev_bin];
    int w_scan = w12_warp_inclusive_scan_sum_64(cnt);
    if (lid == 63) warp_sums[wid] = w_scan;
    __syncthreads();

    int w_off = 0;
    if (wid >= 1) w_off += warp_sums[0];
    if (wid >= 2) w_off += warp_sums[1];
    if (wid >= 3) w_off += warp_sums[2];
    int cum = w_off + w_scan;
    int prev_cum = cum - cnt;

    if (prev_cum < k_rem && cum >= k_rem) {
      s_thr_bin = rev_bin;
      s_n_above = prev_cum;
      s_n_in_bin = cnt;
    }
    if (tid == 0) s_early_lo = 0u;
    __syncthreads();

    const int tb = s_thr_bin;
    const int n_above = s_n_above;
    const int n_in_bin = s_n_in_bin;
    lo |= (static_cast<uint32_t>(tb) << shift);
    k_rem -= n_above;

    if (pass < 3) {
      if (n_in_bin == 1) {
        uint32_t my_k = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (act[j] &&
              (((keys[j] >> shift) & 0xFFu) == static_cast<uint32_t>(tb))) {
            my_k = keys[j];
          }
        }
        if (my_k != 0u) atomicMax(&s_early_lo, my_k);
        __syncthreads();
        lo = s_early_lo;
        break;
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        act[j] = act[j] &&
                 (((keys[j] >> shift) & 0xFFu) == static_cast<uint32_t>(tb));
      }
    }
  }

  bool is_gt[8], is_eq[8];
  int gt_cnt = 0, eq_cnt = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    is_gt[j] = live[j] && (keys[j] > lo);
    is_eq[j] = live[j] && (keys[j] == lo);
    gt_cnt += is_gt[j] ? 1 : 0;
    eq_cnt += is_eq[j] ? 1 : 0;
  }

  int gt_w = w12_warp_inclusive_scan_sum_64(gt_cnt);
  int eq_w = w12_warp_inclusive_scan_sum_64(eq_cnt);
  __shared__ int gt_ws[4], eq_ws[4];
  if (lid == 63) {
    gt_ws[wid] = gt_w;
    eq_ws[wid] = eq_w;
  }
  __syncthreads();

  int n_gt = gt_ws[0] + gt_ws[1] + gt_ws[2] + gt_ws[3];
  int eq_off = 0;
  if (wid >= 1) eq_off += eq_ws[0];
  if (wid >= 2) eq_off += eq_ws[1];
  if (wid >= 3) eq_off += eq_ws[2];
  int eq_rank_base = eq_off + (eq_w - eq_cnt);
  int eq_budget = k - n_gt;

  bool keep[8];
  int keep_cnt = 0;
  int r_eq = eq_rank_base;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    bool take_eq = is_eq[j] && (r_eq < eq_budget);
    if (is_eq[j]) ++r_eq;
    keep[j] = is_gt[j] || take_eq;
    keep_cnt += keep[j] ? 1 : 0;
  }

  int kp_w = w12_warp_inclusive_scan_sum_64(keep_cnt);
  if (lid == 63) warp_sums[wid] = kp_w;
  __syncthreads();

  int kp_off = 0;
  if (wid >= 1) kp_off += warp_sums[0];
  if (wid >= 2) kp_off += warp_sums[1];
  if (wid >= 3) kp_off += warp_sums[2];
  int out_pos = kp_off + (kp_w - keep_cnt);

  constexpr uint32_t NEG_INF_KEY = 0x007FFFFFu;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (keep[j]) {
      out_row[out_pos++] = (keys[j] > NEG_INF_KEY) ? (c_base + j) : -1;
    }
  }
  for (int c = k + tid; c < width; c += 256) {
    out_row[c] = -1;
  }
}

__device__ __forceinline__ void w12_radix_topk_general_from_gmem(
    const float* __restrict__ row_logits, int vis, int k, int width,
    int32_t* __restrict__ out_row) {
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;

  __shared__ int hist[256];
  __shared__ int warp_sums[4];
  __shared__ int s_thr_bin;
  __shared__ int s_n_above;
  __shared__ int s_n_in_bin;
  __shared__ uint32_t s_early_lo;

  uint32_t lo = 0u;
  uint32_t prefix_mask = 0u;
  int k_rem = k;

  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    hist[tid] = 0;
    __syncthreads();

    for (int c_blk = 0; c_blk < vis; c_blk += 1024) {
      int c_base = c_blk + tid * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int c = c_base + j;
        if (c < vis) {
          uint32_t key = w12_fp32_to_ordered_u32_exact(row_logits[c]);
          if (pass == 0 || ((key & prefix_mask) == lo)) {
            uint32_t b = (key >> shift) & 0xFFu;
            atomicAdd(&hist[b], 1);
          }
        }
      }
    }
    __syncthreads();

    const int rev_bin = 255 - tid;
    const int cnt = hist[rev_bin];
    int w_scan = w12_warp_inclusive_scan_sum_64(cnt);
    if (lid == 63) warp_sums[wid] = w_scan;
    __syncthreads();

    int w_off = 0;
    if (wid >= 1) w_off += warp_sums[0];
    if (wid >= 2) w_off += warp_sums[1];
    if (wid >= 3) w_off += warp_sums[2];
    int cum = w_off + w_scan;
    int prev_cum = cum - cnt;

    if (prev_cum < k_rem && cum >= k_rem) {
      s_thr_bin = rev_bin;
      s_n_above = prev_cum;
      s_n_in_bin = cnt;
    }
    if (tid == 0) s_early_lo = 0u;
    __syncthreads();

    const int tb = s_thr_bin;
    const int n_above = s_n_above;
    const int n_in_bin = s_n_in_bin;
    uint32_t new_lo = lo | (static_cast<uint32_t>(tb) << shift);
    uint32_t new_mask = prefix_mask | (0xFFu << shift);
    k_rem -= n_above;

    if (pass < 3 && n_in_bin == 1) {
      uint32_t my_k = 0u;
      for (int c_blk = 0; c_blk < vis; c_blk += 1024) {
        int c_base = c_blk + tid * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int c = c_base + j;
          if (c < vis) {
            uint32_t key = w12_fp32_to_ordered_u32_exact(row_logits[c]);
            if ((key & new_mask) == new_lo) my_k = key;
          }
        }
      }
      if (my_k != 0u) atomicMax(&s_early_lo, my_k);
      __syncthreads();
      lo = s_early_lo;
      break;
    }
    lo = new_lo;
    prefix_mask = new_mask;
  }

  int my_gt = 0;
  for (int c_blk = 0; c_blk < vis; c_blk += 1024) {
    int c_base = c_blk + tid * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int c = c_base + j;
      if (c < vis) {
        if (w12_fp32_to_ordered_u32_exact(row_logits[c]) > lo) ++my_gt;
      }
    }
  }
  int gt_w = w12_warp_inclusive_scan_sum_64(my_gt);
  if (lid == 63) warp_sums[wid] = gt_w;
  __syncthreads();
  int n_gt = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
  int eq_rem = k - n_gt;
  int out_base_total = 0;

  constexpr uint32_t NEG_INF_KEY = 0x007FFFFFu;
  for (int c_blk = 0; c_blk < vis; c_blk += 1024) {
    int c_base = c_blk + tid * 4;
    uint32_t keys[4];
    bool is_gt[4], is_eq[4];
    int eq_cnt = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int c = c_base + j;
      if (c < vis) {
        keys[j] = w12_fp32_to_ordered_u32_exact(row_logits[c]);
        is_gt[j] = (keys[j] > lo);
        is_eq[j] = (keys[j] == lo);
      } else {
        keys[j] = 0u;
        is_gt[j] = false;
        is_eq[j] = false;
      }
      eq_cnt += is_eq[j] ? 1 : 0;
    }
    int eq_w = w12_warp_inclusive_scan_sum_64(eq_cnt);
    if (lid == 63) warp_sums[wid] = eq_w;
    __syncthreads();
    int eq_off = 0;
    if (wid >= 1) eq_off += warp_sums[0];
    if (wid >= 2) eq_off += warp_sums[1];
    if (wid >= 3) eq_off += warp_sums[2];
    int r_eq = eq_off + (eq_w - eq_cnt);
    int blk_eq_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];

    bool keep[4];
    int kp_cnt = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      bool take_eq = is_eq[j] && (r_eq < eq_rem);
      if (is_eq[j]) ++r_eq;
      keep[j] = is_gt[j] || take_eq;
      kp_cnt += keep[j] ? 1 : 0;
    }
    int kp_w = w12_warp_inclusive_scan_sum_64(kp_cnt);
    if (lid == 63) warp_sums[wid] = kp_w;
    __syncthreads();
    int kp_off = 0;
    if (wid >= 1) kp_off += warp_sums[0];
    if (wid >= 2) kp_off += warp_sums[1];
    if (wid >= 3) kp_off += warp_sums[2];
    int out_pos = out_base_total + kp_off + (kp_w - kp_cnt);
    int blk_kp_tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (keep[j]) {
        out_row[out_pos++] = (keys[j] > NEG_INF_KEY) ? (c_base + j) : -1;
      }
    }
    out_base_total += blk_kp_tot;
    eq_rem = (eq_rem > blk_eq_tot) ? (eq_rem - blk_eq_tot) : 0;
    __syncthreads();
  }
  for (int c = k + tid; c < width; c += 256) {
    out_row[c] = -1;
  }
}

__global__ void __launch_bounds__(256) qsa_hist_topk_decode_exact_c550_kernel(
    const float* __restrict__ logits_ptr,
    const int32_t* __restrict__ visible_ptr, int32_t* __restrict__ out_ptr,
    int64_t stride_logits_row, int64_t stride_out_row, int num_columns,
    int selected, int width, int skip_le_topk) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;

  int vis = visible_ptr[row];
  if (vis < 0) vis = 0;
  if (vis > num_columns) vis = num_columns;
  const int k = (vis < selected) ? vis : selected;
  int32_t* out_row = out_ptr + (int64_t)row * stride_out_row;

  if (skip_le_topk > 0 && vis <= skip_le_topk) {
    for (int c = tid; c < width; c += 256) {
      out_row[c] = (c < k) ? c : -1;
    }
    return;
  }
  if (k == 0) {
    for (int c = tid; c < width; c += 256) out_row[c] = -1;
    return;
  }

  const float* row_logits = logits_ptr + (int64_t)row * stride_logits_row;
  if (vis <= 2048) {
    const int c_base = tid * 8;
    uint32_t keys[8];
    bool live[8];
    if (c_base + 8 <= vis &&
        ((reinterpret_cast<uintptr_t>(row_logits + c_base) & 15u) == 0)) {
      float4 fv0 = *reinterpret_cast<const float4*>(row_logits + c_base);
      float4 fv1 = *reinterpret_cast<const float4*>(row_logits + c_base + 4);
      keys[0] = w12_fp32_to_ordered_u32_exact(fv0.x);
      keys[1] = w12_fp32_to_ordered_u32_exact(fv0.y);
      keys[2] = w12_fp32_to_ordered_u32_exact(fv0.z);
      keys[3] = w12_fp32_to_ordered_u32_exact(fv0.w);
      keys[4] = w12_fp32_to_ordered_u32_exact(fv1.x);
      keys[5] = w12_fp32_to_ordered_u32_exact(fv1.y);
      keys[6] = w12_fp32_to_ordered_u32_exact(fv1.z);
      keys[7] = w12_fp32_to_ordered_u32_exact(fv1.w);
#pragma unroll
      for (int j = 0; j < 8; ++j) live[j] = true;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int c = c_base + j;
        live[j] = (c < vis);
        keys[j] = live[j] ? w12_fp32_to_ordered_u32_exact(row_logits[c]) : 0u;
      }
    }
    w12_radix_topk_from_keys8(keys, live, c_base, k, width, out_row);
  } else {
    w12_radix_topk_general_from_gmem(row_logits, vis, k, width, out_row);
  }
}

void launch_qsa_mqa_paged_decode_fp8(torch::Tensor q, torch::Tensor k_cache,
                                     torch::Tensor page_table,
                                     torch::Tensor visible_blocks,
                                     torch::Tensor logits, int page_size,
                                     int skip_le_topk, int s_col) {
  C550_CHECK_CUDA(q);
  C550_CHECK_CUDA(k_cache);
  C550_CHECK_CUDA(page_table);
  C550_CHECK_CUDA(visible_blocks);
  C550_CHECK_CUDA(logits);
  const int num_reqs = q.size(0);
  if (num_reqs == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  dim3 grid(num_reqs, s_col);
  if (q.scalar_type() == torch::kBFloat16) {
    qsa_mqa_paged_decode_fp8_c550_kernel<true><<<grid, 256, 0, stream>>>(
        q.data_ptr(), k_cache.data_ptr<uint8_t>(),
        page_table.data_ptr<int32_t>(), visible_blocks.data_ptr<int32_t>(),
        logits.data_ptr<float>(), q.stride(0), q.stride(1), k_cache.stride(0),
        k_cache.stride(1), page_table.stride(0), logits.stride(0),
        k_cache.size(0), page_size, page_table.size(1), logits.size(1),
        skip_le_topk);
  } else {
    qsa_mqa_paged_decode_fp8_c550_kernel<false><<<grid, 256, 0, stream>>>(
        q.data_ptr(), k_cache.data_ptr<uint8_t>(),
        page_table.data_ptr<int32_t>(), visible_blocks.data_ptr<int32_t>(),
        logits.data_ptr<float>(), q.stride(0), q.stride(1), k_cache.stride(0),
        k_cache.stride(1), page_table.stride(0), logits.stride(0),
        k_cache.size(0), page_size, page_table.size(1), logits.size(1),
        skip_le_topk);
  }
}

void launch_qsa_hist_topk_decode_exact(torch::Tensor logits,
                                       torch::Tensor visible_blocks,
                                       torch::Tensor out, int selected,
                                       int skip_le_topk) {
  C550_CHECK_CUDA(logits);
  C550_CHECK_CUDA(visible_blocks);
  C550_CHECK_CUDA(out);
  const int rows = logits.size(0);
  if (rows == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  qsa_hist_topk_decode_exact_c550_kernel<<<rows, 256, 0, stream>>>(
      logits.data_ptr<float>(), visible_blocks.data_ptr<int32_t>(),
      out.data_ptr<int32_t>(), logits.stride(0), out.stride(0), logits.size(1),
      selected, out.size(1), skip_le_topk);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qsa_decode_nvfp4_mma_w11", &launch_qsa_decode_nvfp4_mma_w11,
        "Wave 11 QSA Decode MMA (Q_PACK in {1,4,5,6}; mode: 0=V2_Q64, "
        "1=V3_DB_XPREF_lb4, 2=V3_DB_XPREF_lb2)");
  m.def("qsa_mqa_paged_decode_fp8", &launch_qsa_mqa_paged_decode_fp8,
        "Wave 12 C550 Wave64 Split-Col FP8 QSA Indexer MQA Decode");
  m.def("qsa_hist_topk_decode_exact", &launch_qsa_hist_topk_decode_exact,
        "Wave 12 C550 Wave64 Exact Radix Top-K Decode (CG-safe, any "
        "visible_blocks)");
}
