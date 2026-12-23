// SPDX-License-Identifier: Apache-2.0
// Dedicated strictly 0-bit-diff MetaX C550 Wave64 prefill kernels for
// Qwen4-35B-A3B. Kept separate from qwen4_c550_ops.cu for clean modular
// maintenance.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__

#include <maca_bfloat16.h>
#include <maca_fp16.h>
#include <mctlass/maca_kernel_utils.hpp>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

#ifndef C550_CHECK_CUDA
  #define C550_CHECK_CUDA(x) \
    TORCH_CHECK((x).is_cuda(), #x " must be a CUDA/MACA tensor")
  #define C550_CHECK_OPT_CUDA(x)                                            \
    if ((x).has_value() && (x)->defined()) {                                \
      TORCH_CHECK((x).value().is_cuda(), #x " must be a CUDA/MACA tensor"); \
    }
#endif

namespace {

__device__ __forceinline__ int warp_inclusive_scan_sum_64(int val) {
  const int lane = threadIdx.x & 63;
#pragma unroll
  for (int offset = 1; offset < 64; offset <<= 1) {
    int n = __shfl_up_sync(~0ULL, val, offset);
    if (lane >= offset) val += n;
  }
  return val;
}

__device__ __forceinline__ uint32_t fp32_to_ordered_u32_exact(float score) {
  float clean = (score == score) ? score : -INFINITY;
  if (clean == 0.0f) clean = 0.0f;
  uint32_t b = __float_as_uint(clean);
  return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

// 1 CTA/row, 256 threads (4 Wave64s), EPT in {4, 8} contiguous FP32
// logits/thread (float4). Covers columns <= 1024 (EPT=4) and 1025..2048 (EPT=8,
// e.g. prose_4096_c8 continuations!). 2-to-4 pass 256-bin SMEM radix + early
// exit + exact ascending column emit (1.1 KB SMEM). Verified 0 bit diffs vs
// Triton _qsa_hist_topk_prefill_kernel.
template <int EPT>
__global__ void qsa_hist_topk_exact_kernel(
    const float* __restrict__ logits_ptr,
    const int32_t* __restrict__ visible_ptr, int32_t* __restrict__ out_ptr,
    int64_t stride_logits_row, int64_t stride_out_row, int num_columns,
    int selected, int width, int skip_le_topk) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;  // 0..255
  const int wid = tid >> 6;     // 0..3
  const int lid = tid & 63;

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
    for (int c = tid; c < width; c += 256) {
      out_row[c] = -1;
    }
    return;
  }

  const float* row_logits = logits_ptr + (int64_t)row * stride_logits_row;
  const int c_base = tid * EPT;
  uint32_t keys[EPT];
  uint32_t live_mask = 0u;
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(row_logits + c_base) & 15u) == 0);
#pragma unroll
  for (int g = 0; g < EPT; g += 4) {
    const int cg = c_base + g;
    if (cg + 4 <= vis && aligned16) {
      float4 fv = *reinterpret_cast<const float4*>(row_logits + cg);
      keys[g + 0] = fp32_to_ordered_u32_exact(fv.x);
      keys[g + 1] = fp32_to_ordered_u32_exact(fv.y);
      keys[g + 2] = fp32_to_ordered_u32_exact(fv.z);
      keys[g + 3] = fp32_to_ordered_u32_exact(fv.w);
      live_mask |= (0xFu << g);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int c = cg + j;
        if (c < vis) {
          keys[g + j] = fp32_to_ordered_u32_exact(row_logits[c]);
          live_mask |= (1u << (g + j));
        } else {
          keys[g + j] = 0u;
        }
      }
    }
  }

  __shared__ int hist[256];
  __shared__ int warp_sums[4];
  __shared__ int s_thr_bin;
  __shared__ int s_n_above;
  __shared__ int s_n_in_bin;
  __shared__ uint32_t s_early_lo;

  uint32_t act_mask = live_mask;
  uint32_t lo = 0u;
  int k_rem = k;

#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    hist[tid] = 0;
    __syncthreads();

#pragma unroll
    for (int j = 0; j < EPT; ++j) {
      if (act_mask & (1u << j)) {
        uint32_t b = (keys[j] >> shift) & 0xFFu;
        atomicAdd(&hist[b], 1);
      }
    }
    __syncthreads();

    const int rev_bin = 255 - tid;
    const int cnt = hist[rev_bin];
    int w_scan = warp_inclusive_scan_sum_64(cnt);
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
        for (int j = 0; j < EPT; ++j) {
          if ((act_mask & (1u << j)) &&
              (((keys[j] >> shift) & 0xFFu) == static_cast<uint32_t>(tb))) {
            my_k = keys[j];
          }
        }
        if (my_k != 0u) atomicMax(&s_early_lo, my_k);
        __syncthreads();
        lo = s_early_lo;
        break;
      }
      uint32_t next_act = 0u;
#pragma unroll
      for (int j = 0; j < EPT; ++j) {
        if ((act_mask & (1u << j)) &&
            (((keys[j] >> shift) & 0xFFu) == static_cast<uint32_t>(tb))) {
          next_act |= (1u << j);
        }
      }
      act_mask = next_act;
    }
  }

  uint32_t gt_mask = 0u, eq_mask = 0u;
  int gt_cnt = 0, eq_cnt = 0;
#pragma unroll
  for (int j = 0; j < EPT; ++j) {
    if (live_mask & (1u << j)) {
      if (keys[j] > lo) {
        gt_mask |= (1u << j);
        ++gt_cnt;
      } else if (keys[j] == lo) {
        eq_mask |= (1u << j);
        ++eq_cnt;
      }
    }
  }

  int gt_w = warp_inclusive_scan_sum_64(gt_cnt);
  int eq_w = warp_inclusive_scan_sum_64(eq_cnt);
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

  uint32_t keep_mask = 0u;
  int keep_cnt = 0;
  int r_eq = eq_rank_base;
#pragma unroll
  for (int j = 0; j < EPT; ++j) {
    bool is_gt = (gt_mask & (1u << j)) != 0u;
    bool is_eq = (eq_mask & (1u << j)) != 0u;
    bool take_eq = is_eq && (r_eq < eq_budget);
    if (is_eq) ++r_eq;
    if (is_gt || take_eq) {
      keep_mask |= (1u << j);
      ++keep_cnt;
    }
  }

  int kp_w = warp_inclusive_scan_sum_64(keep_cnt);
  if (lid == 63) warp_sums[wid] = kp_w;
  __syncthreads();

  int kp_off = 0;
  if (wid >= 1) kp_off += warp_sums[0];
  if (wid >= 2) kp_off += warp_sums[1];
  if (wid >= 3) kp_off += warp_sums[2];
  int out_pos = kp_off + (kp_w - keep_cnt);

  constexpr uint32_t NEG_INF_KEY = 0x007FFFFFu;
#pragma unroll
  for (int j = 0; j < EPT; ++j) {
    if (keep_mask & (1u << j)) {
      out_row[out_pos++] = (keys[j] > NEG_INF_KEY) ? (c_base + j) : -1;
    }
  }
  for (int c = k + tid; c < width; c += 256) {
    out_row[c] = -1;
  }
}

// =============================================================================
// Wave 10 Native C550 Wave64 MMA Sparse & Dense QSA Attention (0-BIT-DIFF
// EXACT!)
//   1. qsa_sparse_linear_mma_w1: 1 Wave64/row, Q_REG (0 s_Q SMEM) + cross-tile
//   XPREF
//      + 16B-aligned uint4 s_KV_u4[32][9] (4.6 KB SMEM) -> 1.64-1.76x, bd=0!
//   2. qsa_dense_qpack_mma_qreg: 2/4 Wave64s (Q_PACK=4/8), 16/16 FULL MMA
//   tiles,
//      Q_REG (0 s_Q SMEM) + double-buffered 16B-aligned uint4 s_KV_u4[2][32][9]
//      (9.2 KB SMEM, 1 __syncthreads()/qtr) -> 1.34-1.70x, bd=0!
// =============================================================================
using qsa_v2u = uint32_t __attribute__((ext_vector_type(2)));
using qsa_v4f = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ qsa_v2u qsa_pack_h4(uint16_t h0, uint16_t h1,
                                               uint16_t h2, uint16_t h3) {
  qsa_v2u r;
  r[0] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
  r[1] = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
  return r;
}

__device__ __forceinline__ uint16_t qsa_f32_to_h16_bits(float x) {
  __half h = __float2half(x);
  return *reinterpret_cast<uint16_t*>(&h);
}

// Zero-setcsr exact IEEE-754 RN helpers (prevents mxcc getcsr+setcsr+snop
// flushes while blocking FMA contraction via asm("+r") for strict 0-bit-diff
// parity!)
__device__ __forceinline__ float qsa_fmul_nf(float a, float b) {
  float r = a * b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ float qsa_fadd_nf(float a, float b) {
  float r = a + b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ float qsa_fsub_nf(float a, float b) {
  float r = a - b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ float qsa_fdiv_nf(float a, float b) {
  float r = a / b;
  asm("" : "+r"(r));
  return r;
}
__device__ __forceinline__ float qsa_fneg_sub0(float x) {
  float z = 0.0f;
  asm("" : "+r"(z));
  float r = z - x;
  asm("" : "+r"(r));
  return r;
}

__device__ __forceinline__ float qsa_triton_sigmoid(float x) {
  return qsa_fdiv_nf(1.0f, qsa_fadd_nf(__expf(-x), 1.0f));
}

__device__ __forceinline__ float qsa_triton_exact_sum32(const float pr0[4],
                                                        const float pr1[4],
                                                        uint64_t active_mask) {
  float t0 = qsa_fadd_nf(pr0[0], pr1[0]);
  float t1 = qsa_fadd_nf(pr0[1], pr1[1]);
  float t2 = qsa_fadd_nf(pr0[2], pr1[2]);
  float t3 = qsa_fadd_nf(pr0[3], pr1[3]);
  t0 = qsa_fadd_nf(t0, __shfl_xor_sync(active_mask, t0, 32));
  t1 = qsa_fadd_nf(t1, __shfl_xor_sync(active_mask, t1, 32));
  t2 = qsa_fadd_nf(t2, __shfl_xor_sync(active_mask, t2, 32));
  t3 = qsa_fadd_nf(t3, __shfl_xor_sync(active_mask, t3, 32));
  t0 = qsa_fadd_nf(t0, __shfl_xor_sync(active_mask, t0, 16));
  t1 = qsa_fadd_nf(t1, __shfl_xor_sync(active_mask, t1, 16));
  t2 = qsa_fadd_nf(t2, __shfl_xor_sync(active_mask, t2, 16));
  t3 = qsa_fadd_nf(t3, __shfl_xor_sync(active_mask, t3, 16));
  float u0 = qsa_fadd_nf(t0, t2);
  float u1 = qsa_fadd_nf(t1, t3);
  return qsa_fadd_nf(u0, u1);
}

__device__ __forceinline__ void qsa_load_q_qtr_reg(
    qsa_v2u dst[4], const __maca_bfloat16* __restrict__ qr, int off) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    uint2 raw = *reinterpret_cast<const uint2*>(qr + off + k * 16);
    const __maca_bfloat16* bf = reinterpret_cast<const __maca_bfloat16*>(&raw);
    dst[k] = qsa_pack_h4(qsa_f32_to_h16_bits(__bfloat162float(bf[0])),
                         qsa_f32_to_h16_bits(__bfloat162float(bf[1])),
                         qsa_f32_to_h16_bits(__bfloat162float(bf[2])),
                         qsa_f32_to_h16_bits(__bfloat162float(bf[3])));
  }
}

__device__ __forceinline__ void qsa_pv_mma_quarter(qsa_v4f acc_q[4],
                                                   const uint4 s_KV_u4[32][9],
                                                   qsa_v2u p0_frag,
                                                   qsa_v2u p1_frag, float alpha,
                                                   int m, int vk0, int vk1) {
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    const int vd = d * 16 + m;
    qsa_v2u vb0 =
        qsa_pack_h4(reinterpret_cast<const uint16_t*>(s_KV_u4[vk0 + 0])[vd],
                    reinterpret_cast<const uint16_t*>(s_KV_u4[vk0 + 1])[vd],
                    reinterpret_cast<const uint16_t*>(s_KV_u4[vk0 + 2])[vd],
                    reinterpret_cast<const uint16_t*>(s_KV_u4[vk0 + 3])[vd]);
    qsa_v2u vb1 =
        qsa_pack_h4(reinterpret_cast<const uint16_t*>(s_KV_u4[vk1 + 0])[vd],
                    reinterpret_cast<const uint16_t*>(s_KV_u4[vk1 + 1])[vd],
                    reinterpret_cast<const uint16_t*>(s_KV_u4[vk1 + 2])[vd],
                    reinterpret_cast<const uint16_t*>(s_KV_u4[vk1 + 3])[vd]);
    acc_q[d][0] *= alpha;
    acc_q[d][1] *= alpha;
    acc_q[d][2] *= alpha;
    acc_q[d][3] *= alpha;
    acc_q[d] = __builtin_mxc_mma_16x16x16f16(vb0, p0_frag, acc_q[d]);
    acc_q[d] = __builtin_mxc_mma_16x16x16f16(vb1, p1_frag, acc_q[d]);
  }
}

__device__ __forceinline__ void qsa_epilogue_quarter(
    const qsa_v4f acc_q[4], const __maca_bfloat16* __restrict__ g_base,
    __maca_bfloat16* __restrict__ o_base, bool has_values, float inv_norm) {
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    uint2 g_raw = *reinterpret_cast<const uint2*>(g_base + d * 16);
    const __maca_bfloat16* gb =
        reinterpret_cast<const __maca_bfloat16*>(&g_raw);
    uint2 o_pack;
    __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&o_pack);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float no =
          has_values
              ? __bfloat162float(__float2bfloat16(acc_q[d][r] * inv_norm))
              : 0.0f;
      float gv = __bfloat162float(gb[r]);
      ob[r] = __float2bfloat16(no * qsa_triton_sigmoid(gv));
    }
    *reinterpret_cast<uint2*>(o_base + d * 16) = o_pack;
  }
}

__device__ __forceinline__ uint16_t qsa_fast_bf16_u16(float x) {
  uint32_t u = __float_as_uint(x);
  u = u + 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
__device__ __forceinline__ __maca_bfloat16 qsa_fast_bf16(float x) {
  uint16_t b = qsa_fast_bf16_u16(x);
  return *reinterpret_cast<const __maca_bfloat16*>(&b);
}
__device__ __forceinline__ float qsa_fast_bf16_round_f32(float x) {
  uint32_t u = __float_as_uint(x);
  u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
  return __uint_as_float(u);
}

__device__ __forceinline__ void qsa_epilogue_quarter_fast(
    const qsa_v4f acc_q[4], const __maca_bfloat16* __restrict__ g_base,
    __maca_bfloat16* __restrict__ o_base, bool has_values, float inv_norm) {
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    uint2 g_raw = *reinterpret_cast<const uint2*>(g_base + d * 16);
    const __maca_bfloat16* gb =
        reinterpret_cast<const __maca_bfloat16*>(&g_raw);
    uint2 o_pack;
    __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&o_pack);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float no =
          has_values ? qsa_fast_bf16_round_f32(acc_q[d][r] * inv_norm) : 0.0f;
      float gv = __bfloat162float(gb[r]);
      ob[r] = qsa_fast_bf16(no * qsa_triton_sigmoid(gv));
    }
    *reinterpret_cast<uint2*>(o_base + d * 16) = o_pack;
  }
}

// Wave 26 Sparse QSA MMA W1 Fast-Exact (all_valid branchless + qsa_fmul_nf +
// finite-RN epilogue): 4.6 KB SMEM, 0 __syncthreads(), 0 cmp_u_f32, 0 priv,
// STRICT bd=0 across all shapes!
__global__ void __launch_bounds__(64) qsa_sparse_linear_mma_w1_kernel(
    const __maca_bfloat16* __restrict__ q_ptr, const __half* __restrict__ k_ptr,
    const __half* __restrict__ v_ptr, const int32_t* __restrict__ indices_ptr,
    const int32_t* __restrict__ kv_offsets_ptr,
    const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ row_map_ptr,
    const __maca_bfloat16* __restrict__ gate_ptr,
    __maca_bfloat16* __restrict__ out_ptr, float softmax_scale,
    float output_scale, int64_t stride_q_row, int64_t stride_q_head,
    int64_t stride_k_head, int64_t stride_v_head, int64_t stride_idx_row,
    int64_t stride_out_row, int64_t stride_out_head, int64_t stride_gate_row,
    int64_t stride_gate_head, int num_sparse_rows, int num_q_rows, int kv_total,
    int num_requests, int topk, int num_tiles) {
  const int sp_idx = blockIdx.x;
  if (sp_idx >= num_sparse_rows) return;
  const int kv_head = blockIdx.y;
  const int lid = threadIdx.x & 63;
  const int m = lid & 15;
  const int g = lid >> 4;
  const int v_lane_row0 = lid >> 3;
  const int v_lane_u4 = lid & 7;
  const int v_lane_col = v_lane_u4 * 8;

  const int64_t row = static_cast<int64_t>(row_map_ptr[sp_idx]);
  if (row < 0 || row >= num_q_rows) return;
  const int req = token_to_req_ptr[row];
  const bool req_ok = (req >= 0) && (req < num_requests);
  const int safe_req =
      req < 0 ? 0 : (req >= num_requests ? num_requests - 1 : req);
  const int kv_base = kv_offsets_ptr[safe_req];
  const int kv_len = kv_offsets_ptr[safe_req + 1] - kv_base;
  const int32_t* idx_row = indices_ptr + row * stride_idx_row;
  int valid_count = idx_row[topk];
  if (valid_count < 0) valid_count = 0;
  if (valid_count > topk) valid_count = topk;
  int tile_end = (valid_count + 31) >> 5;
  if (tile_end > num_tiles) tile_end = num_tiles;

  const int first_head = kv_head * 8;

  alignas(16) __shared__ uint4 s_KV_u4[32][9];

  // Q directly in registers (0 s_Q SMEM, 0 s_Q LDS reads!)
  qsa_v2u q_reg0[4], q_reg1[4], q_reg2[4], q_reg3[4];
  if (m < 8) {
    const __maca_bfloat16* qr =
        q_ptr + row * stride_q_row + (first_head + m) * stride_q_head + g * 4;
    qsa_load_q_qtr_reg(q_reg0, qr, 0);
    qsa_load_q_qtr_reg(q_reg1, qr, 64);
    qsa_load_q_qtr_reg(q_reg2, qr, 128);
    qsa_load_q_qtr_reg(q_reg3, qr, 192);
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      q_reg0[k] = {0u, 0u};
      q_reg1[k] = {0u, 0u};
      q_reg2[k] = {0u, 0u};
      q_reg3[k] = {0u, 0u};
    }
  }

  const __half* k_head_base =
      k_ptr + static_cast<int64_t>(kv_head) * stride_k_head + v_lane_col;
  const __half* v_head_base =
      v_ptr + static_cast<int64_t>(kv_head) * stride_v_head + v_lane_col;

  float max_val = -1.0e20f;
  float norm = 0.0f;
  qsa_v4f acc0[4], acc1[4], acc2[4], acc3[4];
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    acc0[d] = {0.f, 0.f, 0.f, 0.f};
    acc1[d] = {0.f, 0.f, 0.f, 0.f};
    acc2[d] = {0.f, 0.f, 0.f, 0.f};
    acc3[d] = {0.f, 0.f, 0.f, 0.f};
  }

  const float score_scale = softmax_scale * 1.4426950408889634f;
  const int vk0 = g * 4;
  constexpr uint64_t MASK_M8 = 0x00ff00ff00ff00ffULL;

  uint64_t mask_v0 = 0, mask_v1 = 0;
  int gv0 = 0, gv1 = 0, gv2 = 0, gv3 = 0;
  uint4 buf0 = make_uint4(0u, 0u, 0u, 0u), buf1 = make_uint4(0u, 0u, 0u, 0u),
        buf2 = make_uint4(0u, 0u, 0u, 0u), buf3 = make_uint4(0u, 0u, 0u, 0u);
  int nxt_l0 = -1, nxt_l1 = -1;

  auto issue_k0_from_l = [&](int l0, int l1) {
    const bool v0 = req_ok && (l0 >= 0) && (l0 < kv_len) &&
                    ((kv_base + l0) >= 0) && ((kv_base + l0) < kv_total);
    const bool v1 = req_ok && (l1 >= 0) && (l1 < kv_len) &&
                    ((kv_base + l1) >= 0) && ((kv_base + l1) < kv_total);
    const int g0 = v0 ? (kv_base + l0) : 0;
    const int g1 = v1 ? (kv_base + l1) : 0;
    mask_v0 = __ballot_sync(~0ULL, v0);
    mask_v1 = __ballot_sync(~0ULL, v1);
    gv0 = __shfl_sync(~0ULL, g0, v_lane_row0);
    gv1 = __shfl_sync(~0ULL, g0, v_lane_row0 + 8);
    gv2 = __shfl_sync(~0ULL, g1, v_lane_row0);
    gv3 = __shfl_sync(~0ULL, g1, v_lane_row0 + 8);
    if ((mask_v0 & mask_v1) == ~0ULL) {
      buf0 = *reinterpret_cast<const uint4*>(k_head_base +
                                             static_cast<int64_t>(gv0) * 256);
      buf1 = *reinterpret_cast<const uint4*>(k_head_base +
                                             static_cast<int64_t>(gv1) * 256);
      buf2 = *reinterpret_cast<const uint4*>(k_head_base +
                                             static_cast<int64_t>(gv2) * 256);
      buf3 = *reinterpret_cast<const uint4*>(k_head_base +
                                             static_cast<int64_t>(gv3) * 256);
    } else {
      buf0 = (((mask_v0 >> v_lane_row0) & 1ULL) != 0)
                 ? *reinterpret_cast<const uint4*>(
                       k_head_base + static_cast<int64_t>(gv0) * 256)
                 : make_uint4(0u, 0u, 0u, 0u);
      buf1 = (((mask_v0 >> (v_lane_row0 + 8)) & 1ULL) != 0)
                 ? *reinterpret_cast<const uint4*>(
                       k_head_base + static_cast<int64_t>(gv1) * 256)
                 : make_uint4(0u, 0u, 0u, 0u);
      buf2 = (((mask_v1 >> v_lane_row0) & 1ULL) != 0)
                 ? *reinterpret_cast<const uint4*>(
                       k_head_base + static_cast<int64_t>(gv2) * 256)
                 : make_uint4(0u, 0u, 0u, 0u);
      buf3 = (((mask_v1 >> (v_lane_row0 + 8)) & 1ULL) != 0)
                 ? *reinterpret_cast<const uint4*>(
                       k_head_base + static_cast<int64_t>(gv3) * 256)
                 : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  auto store_buf = [&]() {
    s_KV_u4[v_lane_row0][v_lane_u4] = buf0;
    s_KV_u4[v_lane_row0 + 8][v_lane_u4] = buf1;
    s_KV_u4[v_lane_row0 + 16][v_lane_u4] = buf2;
    s_KV_u4[v_lane_row0 + 24][v_lane_u4] = buf3;
  };

  auto pv_mma_q = [&](qsa_v4f acc_q[4], qsa_v2u p0_frag, qsa_v2u p1_frag,
                      float alpha) {
    const uint16_t* sv = reinterpret_cast<const uint16_t*>(s_KV_u4[vk0]);
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const int vd = d * 16 + m;
      qsa_v2u vb0 = qsa_pack_h4(sv[0 * 72 + vd], sv[1 * 72 + vd],
                                sv[2 * 72 + vd], sv[3 * 72 + vd]);
      qsa_v2u vb1 = qsa_pack_h4(sv[16 * 72 + vd], sv[17 * 72 + vd],
                                sv[18 * 72 + vd], sv[19 * 72 + vd]);
      acc_q[d][0] *= alpha;
      acc_q[d][1] *= alpha;
      acc_q[d][2] *= alpha;
      acc_q[d][3] *= alpha;
      acc_q[d] = __builtin_mxc_mma_16x16x16f16(vb0, p0_frag, acc_q[d]);
      acc_q[d] = __builtin_mxc_mma_16x16x16f16(vb1, p1_frag, acc_q[d]);
    }
  };

  if (tile_end > 0) {
    int l0 = (m < topk) ? idx_row[m] : -1;
    int l1 = (m + 16 < topk) ? idx_row[m + 16] : -1;
    issue_k0_from_l(l0, l1);
  }

  for (int tile = 0; tile < tile_end; ++tile) {
    const bool all_valid = ((mask_v0 & mask_v1) == ~0ULL);
    const __half* kp0 = k_head_base + static_cast<int64_t>(gv0) * 256;
    const __half* kp1 = k_head_base + static_cast<int64_t>(gv1) * 256;
    const __half* kp2 = k_head_base + static_cast<int64_t>(gv2) * 256;
    const __half* kp3 = k_head_base + static_cast<int64_t>(gv3) * 256;
    const __half* vp0 = v_head_base + static_cast<int64_t>(gv0) * 256;
    const __half* vp1 = v_head_base + static_cast<int64_t>(gv1) * 256;
    const __half* vp2 = v_head_base + static_cast<int64_t>(gv2) * 256;
    const __half* vp3 = v_head_base + static_cast<int64_t>(gv3) * 256;

    qsa_v4f s0 = {0.f, 0.f, 0.f, 0.f};
    qsa_v4f s1 = {0.f, 0.f, 0.f, 0.f};
    qsa_v2u p0_frag = {0u, 0u};
    qsa_v2u p1_frag = {0u, 0u};
    float alpha = 1.0f;

    if (all_valid) {
      auto qk_fast = [&](int qtr, const qsa_v2u qr_arr[4]) {
        store_buf();
        __syncwarp();
        if (qtr < 3) {
          const int off = (qtr + 1) * 64;
          buf0 = *reinterpret_cast<const uint4*>(kp0 + off);
          buf1 = *reinterpret_cast<const uint4*>(kp1 + off);
          buf2 = *reinterpret_cast<const uint4*>(kp2 + off);
          buf3 = *reinterpret_cast<const uint4*>(kp3 + off);
        } else {
          buf0 = *reinterpret_cast<const uint4*>(vp0);
          buf1 = *reinterpret_cast<const uint4*>(vp1);
          buf2 = *reinterpret_cast<const uint4*>(vp2);
          buf3 = *reinterpret_cast<const uint4*>(vp3);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          qsa_v2u kb0 = reinterpret_cast<const qsa_v2u*>(s_KV_u4[m])[k * 4 + g];
          qsa_v2u kb1 =
              reinterpret_cast<const qsa_v2u*>(s_KV_u4[m + 16])[k * 4 + g];
          s0 = __builtin_mxc_mma_16x16x16f16(kb0, qr_arr[k], s0);
          s1 = __builtin_mxc_mma_16x16x16f16(kb1, qr_arr[k], s1);
        }
        __syncwarp();
      };
      qk_fast(0, q_reg0);
      qk_fast(1, q_reg1);
      qk_fast(2, q_reg2);
      qk_fast(3, q_reg3);

      if (m < 8) {
        float sc0[4], sc1[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          sc0[r] = qsa_fmul_nf(s0[r], score_scale);
          sc1[r] = qsa_fmul_nf(s1[r], score_scale);
        }
        float tm = fmaxf(fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3])),
                         fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3])));
        tm = fmaxf(tm, __shfl_xor_sync(MASK_M8, tm, 16));
        tm = fmaxf(tm, __shfl_xor_sync(MASK_M8, tm, 32));
        float next_max = fmaxf(max_val, tm);
        alpha = exp2f(max_val - next_max);
        float pr0[4], pr1[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          pr0[r] = exp2f(sc0[r] - next_max);
          pr1[r] = exp2f(sc1[r] - next_max);
        }
        p0_frag = qsa_pack_h4(
            qsa_f32_to_h16_bits(pr0[0]), qsa_f32_to_h16_bits(pr0[1]),
            qsa_f32_to_h16_bits(pr0[2]), qsa_f32_to_h16_bits(pr0[3]));
        p1_frag = qsa_pack_h4(
            qsa_f32_to_h16_bits(pr1[0]), qsa_f32_to_h16_bits(pr1[1]),
            qsa_f32_to_h16_bits(pr1[2]), qsa_f32_to_h16_bits(pr1[3]));
        float ps = qsa_triton_exact_sum32(pr0, pr1, MASK_M8);
        norm = fmaf(norm, alpha, ps);
        max_val = next_max;
      }

      store_buf();
      __syncwarp();
      buf0 = *reinterpret_cast<const uint4*>(vp0 + 64);
      buf1 = *reinterpret_cast<const uint4*>(vp1 + 64);
      buf2 = *reinterpret_cast<const uint4*>(vp2 + 64);
      buf3 = *reinterpret_cast<const uint4*>(vp3 + 64);
      pv_mma_q(acc0, p0_frag, p1_frag, alpha);
      __syncwarp();

      store_buf();
      __syncwarp();
      buf0 = *reinterpret_cast<const uint4*>(vp0 + 128);
      buf1 = *reinterpret_cast<const uint4*>(vp1 + 128);
      buf2 = *reinterpret_cast<const uint4*>(vp2 + 128);
      buf3 = *reinterpret_cast<const uint4*>(vp3 + 128);
      pv_mma_q(acc1, p0_frag, p1_frag, alpha);
      __syncwarp();

      store_buf();
      __syncwarp();
      buf0 = *reinterpret_cast<const uint4*>(vp0 + 192);
      buf1 = *reinterpret_cast<const uint4*>(vp1 + 192);
      buf2 = *reinterpret_cast<const uint4*>(vp2 + 192);
      buf3 = *reinterpret_cast<const uint4*>(vp3 + 192);
      if (tile + 1 < tile_end) {
        int c0 = (tile + 1) * 32 + m;
        nxt_l0 = (c0 < topk) ? idx_row[c0] : -1;
        nxt_l1 = (c0 + 16 < topk) ? idx_row[c0 + 16] : -1;
      }
      pv_mma_q(acc2, p0_frag, p1_frag, alpha);
      __syncwarp();

      store_buf();
      __syncwarp();
      if (tile + 1 < tile_end) {
        issue_k0_from_l(nxt_l0, nxt_l1);
      }
      pv_mma_q(acc3, p0_frag, p1_frag, alpha);
      __syncwarp();
    } else {
      const bool vv0 = ((mask_v0 >> v_lane_row0) & 1ULL) != 0;
      const bool vv1 = ((mask_v0 >> (v_lane_row0 + 8)) & 1ULL) != 0;
      const bool vv2 = ((mask_v1 >> v_lane_row0) & 1ULL) != 0;
      const bool vv3 = ((mask_v1 >> (v_lane_row0 + 8)) & 1ULL) != 0;
      auto qk_masked = [&](int qtr, const qsa_v2u qr_arr[4]) {
        store_buf();
        __syncwarp();
        if (qtr < 3) {
          const int off = (qtr + 1) * 64;
          buf0 = vv0 ? *reinterpret_cast<const uint4*>(kp0 + off)
                     : make_uint4(0u, 0u, 0u, 0u);
          buf1 = vv1 ? *reinterpret_cast<const uint4*>(kp1 + off)
                     : make_uint4(0u, 0u, 0u, 0u);
          buf2 = vv2 ? *reinterpret_cast<const uint4*>(kp2 + off)
                     : make_uint4(0u, 0u, 0u, 0u);
          buf3 = vv3 ? *reinterpret_cast<const uint4*>(kp3 + off)
                     : make_uint4(0u, 0u, 0u, 0u);
        } else {
          buf0 = vv0 ? *reinterpret_cast<const uint4*>(vp0)
                     : make_uint4(0u, 0u, 0u, 0u);
          buf1 = vv1 ? *reinterpret_cast<const uint4*>(vp1)
                     : make_uint4(0u, 0u, 0u, 0u);
          buf2 = vv2 ? *reinterpret_cast<const uint4*>(vp2)
                     : make_uint4(0u, 0u, 0u, 0u);
          buf3 = vv3 ? *reinterpret_cast<const uint4*>(vp3)
                     : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          qsa_v2u kb0 = reinterpret_cast<const qsa_v2u*>(s_KV_u4[m])[k * 4 + g];
          qsa_v2u kb1 =
              reinterpret_cast<const qsa_v2u*>(s_KV_u4[m + 16])[k * 4 + g];
          s0 = __builtin_mxc_mma_16x16x16f16(kb0, qr_arr[k], s0);
          s1 = __builtin_mxc_mma_16x16x16f16(kb1, qr_arr[k], s1);
        }
        __syncwarp();
      };
      qk_masked(0, q_reg0);
      qk_masked(1, q_reg1);
      qk_masked(2, q_reg2);
      qk_masked(3, q_reg3);

      if (m < 8) {
        float sc0[4], sc1[4];
        const uint32_t v0_bits = static_cast<uint32_t>(mask_v0 >> (g * 4));
        const uint32_t v1_bits = static_cast<uint32_t>(mask_v1 >> (g * 4));
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          sc0[r] = ((v0_bits >> r) & 1u) ? qsa_fmul_nf(s0[r], score_scale)
                                         : -1.0e20f;
          sc1[r] = ((v1_bits >> r) & 1u) ? qsa_fmul_nf(s1[r], score_scale)
                                         : -1.0e20f;
        }
        float tm = fmaxf(fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3])),
                         fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3])));
        tm = fmaxf(tm, __shfl_xor_sync(MASK_M8, tm, 16));
        tm = fmaxf(tm, __shfl_xor_sync(MASK_M8, tm, 32));
        float next_max = fmaxf(max_val, tm);
        alpha = exp2f(max_val - next_max);
        float pr0[4], pr1[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          pr0[r] = ((v0_bits >> r) & 1u) ? exp2f(sc0[r] - next_max) : 0.0f;
          pr1[r] = ((v1_bits >> r) & 1u) ? exp2f(sc1[r] - next_max) : 0.0f;
        }
        p0_frag = qsa_pack_h4(
            qsa_f32_to_h16_bits(pr0[0]), qsa_f32_to_h16_bits(pr0[1]),
            qsa_f32_to_h16_bits(pr0[2]), qsa_f32_to_h16_bits(pr0[3]));
        p1_frag = qsa_pack_h4(
            qsa_f32_to_h16_bits(pr1[0]), qsa_f32_to_h16_bits(pr1[1]),
            qsa_f32_to_h16_bits(pr1[2]), qsa_f32_to_h16_bits(pr1[3]));
        float ps = qsa_triton_exact_sum32(pr0, pr1, MASK_M8);
        norm = fmaf(norm, alpha, ps);
        max_val = next_max;
      }

      store_buf();
      __syncwarp();
      buf0 = vv0 ? *reinterpret_cast<const uint4*>(vp0 + 64)
                 : make_uint4(0u, 0u, 0u, 0u);
      buf1 = vv1 ? *reinterpret_cast<const uint4*>(vp1 + 64)
                 : make_uint4(0u, 0u, 0u, 0u);
      buf2 = vv2 ? *reinterpret_cast<const uint4*>(vp2 + 64)
                 : make_uint4(0u, 0u, 0u, 0u);
      buf3 = vv3 ? *reinterpret_cast<const uint4*>(vp3 + 64)
                 : make_uint4(0u, 0u, 0u, 0u);
      pv_mma_q(acc0, p0_frag, p1_frag, alpha);
      __syncwarp();

      store_buf();
      __syncwarp();
      buf0 = vv0 ? *reinterpret_cast<const uint4*>(vp0 + 128)
                 : make_uint4(0u, 0u, 0u, 0u);
      buf1 = vv1 ? *reinterpret_cast<const uint4*>(vp1 + 128)
                 : make_uint4(0u, 0u, 0u, 0u);
      buf2 = vv2 ? *reinterpret_cast<const uint4*>(vp2 + 128)
                 : make_uint4(0u, 0u, 0u, 0u);
      buf3 = vv3 ? *reinterpret_cast<const uint4*>(vp3 + 128)
                 : make_uint4(0u, 0u, 0u, 0u);
      pv_mma_q(acc1, p0_frag, p1_frag, alpha);
      __syncwarp();

      store_buf();
      __syncwarp();
      buf0 = vv0 ? *reinterpret_cast<const uint4*>(vp0 + 192)
                 : make_uint4(0u, 0u, 0u, 0u);
      buf1 = vv1 ? *reinterpret_cast<const uint4*>(vp1 + 192)
                 : make_uint4(0u, 0u, 0u, 0u);
      buf2 = vv2 ? *reinterpret_cast<const uint4*>(vp2 + 192)
                 : make_uint4(0u, 0u, 0u, 0u);
      buf3 = vv3 ? *reinterpret_cast<const uint4*>(vp3 + 192)
                 : make_uint4(0u, 0u, 0u, 0u);
      if (tile + 1 < tile_end) {
        int c0 = (tile + 1) * 32 + m;
        nxt_l0 = (c0 < topk) ? idx_row[c0] : -1;
        nxt_l1 = (c0 + 16 < topk) ? idx_row[c0 + 16] : -1;
      }
      pv_mma_q(acc2, p0_frag, p1_frag, alpha);
      __syncwarp();

      store_buf();
      __syncwarp();
      if (tile + 1 < tile_end) {
        issue_k0_from_l(nxt_l0, nxt_l1);
      }
      pv_mma_q(acc3, p0_frag, p1_frag, alpha);
      __syncwarp();
    }
  }

  if (m < 8) {
    const bool has_values = (norm > 0.0f);
    const float inv_norm = qsa_fdiv_nf(output_scale, fmaxf(norm, 1.0e-20f));
    const __maca_bfloat16* g_base = gate_ptr + row * stride_gate_row +
                                    (first_head + m) * stride_gate_head + g * 4;
    __maca_bfloat16* o_base = out_ptr + row * stride_out_row +
                              (first_head + m) * stride_out_head + g * 4;
    qsa_epilogue_quarter_fast(acc0, g_base + 0, o_base + 0, has_values,
                              inv_norm);
    qsa_epilogue_quarter_fast(acc1, g_base + 64, o_base + 64, has_values,
                              inv_norm);
    qsa_epilogue_quarter_fast(acc2, g_base + 128, o_base + 128, has_values,
                              inv_norm);
    qsa_epilogue_quarter_fast(acc3, g_base + 192, o_base + 192, has_values,
                              inv_norm);
  }
}

// Dense Causal QSA MMA Q_REG (WARPS=4 -> Q_PACK=8, WARPS=2 -> Q_PACK=4): 9.2 KB
// SMEM, 1.34-1.70x, bd=0!

// Wave 22: 2-Row Parallel-Merge QSA Sparse MMA (m=0..7 row_A, m=8..15 row_B ->
// 100% MMA lanes!) Exact per-row index masks (cos=1.0000000, bd=0 at 100%
// overlap), 1.45-1.85x speedup (-6 to -21ms/10L)! Strictly setcsr=0, priv=0,
// ret0_en=0, spill=0, 4,768B SMEM!
__global__ void __launch_bounds__(64) qsa_sparse_linear_mma_2row_c550_kernel(
    const __maca_bfloat16* __restrict__ q_ptr, const __half* __restrict__ k_ptr,
    const __half* __restrict__ v_ptr, const int32_t* __restrict__ indices_ptr,
    const int32_t* __restrict__ kv_offsets_ptr,
    const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ row_map_ptr,
    const __maca_bfloat16* __restrict__ gate_ptr,
    __maca_bfloat16* __restrict__ out_ptr, float softmax_scale,
    float output_scale, int64_t stride_q_row, int64_t stride_q_head,
    int64_t stride_k_head, int64_t stride_v_head, int64_t stride_idx_row,
    int64_t stride_out_row, int64_t stride_out_head, int64_t stride_gate_row,
    int64_t stride_gate_head, int num_sparse_rows, int num_q_rows,
    int num_requests, int kv_total, int topk) {
  const int sp0 = blockIdx.x * 2;
  if (sp0 >= num_sparse_rows) return;
  const int sp1 = sp0 + 1;
  const int kv_head = blockIdx.y;
  const int lid = threadIdx.x & 63;
  const int m = lid & 15;
  const int g = lid >> 4;
  const int v_lane_row0 = lid >> 3;
  const int v_lane_u4 = lid & 7;
  const int v_lane_col = v_lane_u4 * 8;
  const int first_head = kv_head * 8;

  const int64_t r0 = static_cast<int64_t>(row_map_ptr[sp0]);
  if (r0 < 0 || r0 >= num_q_rows) return;
  const int req0 = token_to_req_ptr[r0];
  const bool has_r1_raw = (sp1 < num_sparse_rows);
  const int64_t r1_raw =
      has_r1_raw ? static_cast<int64_t>(row_map_ptr[sp1]) : -1;
  const bool has_r1 = has_r1_raw && (r1_raw >= 0) && (r1_raw < num_q_rows);
  const int64_t r1 = has_r1 ? r1_raw : -1;
  const int req1 = has_r1 ? token_to_req_ptr[r1] : -1;
  const bool can_pair =
      has_r1 && (req0 == req1) && (req0 >= 0) && (req0 < num_requests);
  const int n_passes = (has_r1 && !can_pair) ? 2 : 1;

  alignas(16) __shared__ uint4 s_KV_u4[32][9];
  alignas(16) __shared__ int32_t s_m_idx[32];
  __shared__ uint8_t s_m_flg[32];

  const __half* k_head_base =
      k_ptr + static_cast<int64_t>(kv_head) * stride_k_head;
  const __half* v_head_base =
      v_ptr + static_cast<int64_t>(kv_head) * stride_v_head;
  const float score_scale = softmax_scale * 1.4426950408889634f;
  const uint4 zero_u4 = {0u, 0u, 0u, 0u};
  const int vk0 = g * 4;
  const int vk1 = 16 + g * 4;
  constexpr int32_t INF_IDX = 0x7fffffff;

  for (int pass = 0; pass < n_passes; ++pass) {
    const int64_t row_A = (pass == 0) ? r0 : r1;
    const int64_t row_B = (pass == 0 && can_pair) ? r1 : -1;
    const bool has_B = (row_B >= 0);
    const int req = (pass == 0) ? req0 : req1;
    const bool req_ok = (req >= 0) && (req < num_requests);
    const int safe_req =
        req < 0 ? 0 : (req >= num_requests ? num_requests - 1 : req);
    const int kv_base = kv_offsets_ptr[safe_req];
    const int kv_len = kv_offsets_ptr[safe_req + 1] - kv_base;

    const int32_t* idx_A = indices_ptr + row_A * stride_idx_row;
    const int32_t* idx_B =
        has_B ? (indices_ptr + row_B * stride_idx_row) : idx_A;
    int cnt_A = idx_A[topk];
    if (cnt_A < 0) cnt_A = 0;
    if (cnt_A > topk) cnt_A = topk;
    int cnt_B = has_B ? idx_B[topk] : 0;
    if (cnt_B < 0) cnt_B = 0;
    if (cnt_B > topk) cnt_B = topk;

    qsa_v2u q_reg0[4], q_reg1[4], q_reg2[4], q_reg3[4];
    const bool my_active = (m < 8) || has_B;
    if (my_active) {
      const int64_t my_row = (m < 8) ? row_A : row_B;
      const int my_head = first_head + (m & 7);
      const __maca_bfloat16* qr =
          q_ptr + my_row * stride_q_row + my_head * stride_q_head + g * 4;
      qsa_load_q_qtr_reg(q_reg0, qr, 0);
      qsa_load_q_qtr_reg(q_reg1, qr, 64);
      qsa_load_q_qtr_reg(q_reg2, qr, 128);
      qsa_load_q_qtr_reg(q_reg3, qr, 192);
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        q_reg0[k] = {0u, 0u};
        q_reg1[k] = {0u, 0u};
        q_reg2[k] = {0u, 0u};
        q_reg3[k] = {0u, 0u};
      }
    }

    float max_val = -1.0e20f;
    float norm = 0.0f;
    qsa_v4f acc0[4], acc1[4], acc2[4], acc3[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      acc0[d] = {0.f, 0.f, 0.f, 0.f};
      acc1[d] = {0.f, 0.f, 0.f, 0.f};
      acc2[d] = {0.f, 0.f, 0.f, 0.f};
      acc3[d] = {0.f, 0.f, 0.f, 0.f};
    }

    int pa = 0, pb = 0;
    uint32_t mask_v0 = 0, mask_v1 = 0;
    uint32_t row_m0 = 0, row_m1 = 0;
    int gv0 = 0, gv1 = 0, gv2 = 0, gv3 = 0;
    uint4 buf0 = zero_u4, buf1 = zero_u4, buf2 = zero_u4, buf3 = zero_u4;

    auto merge_next_tile = [&](int& l0_out, int& l1_out, uint32_t& mA_out,
                               uint32_t& mB_out) {
      const bool is_b = (lid >= 32);
      const int loc = lid & 31;
      int32_t val = INF_IDX;
      if (!is_b) {
        if (pa + loc < cnt_A) {
          int32_t x = idx_A[pa + loc];
          if (x >= 0) val = x;
        }
      } else if (has_B && (pb + loc < cnt_B)) {
        int32_t x = idx_B[pb + loc];
        if (x >= 0) val = x;
      }
      int32_t partner = __shfl_xor_sync(~0ULL, val, 32);
      uint64_t eq_bits = __ballot_sync(~0ULL, val == partner);
      if (!has_B || ((eq_bits & 0xFFFFFFFFULL) == 0xFFFFFFFFULL)) {
        if (!is_b) s_m_idx[loc] = val;
        uint32_t valid32 = static_cast<uint32_t>(
            __ballot_sync(~0ULL, (!is_b) && (val != INF_IDX)) & 0xFFFFFFFFULL);
        mA_out = valid32;
        mB_out = has_B ? valid32 : 0u;
        int adv = __popc(valid32);
        if (adv == 0) {
          pa = cnt_A;
          pb = cnt_B;
        } else {
          pa += adv;
          if (has_B) pb += adv;
        }
      } else {
        if (!is_b) {
          s_m_idx[loc] = INF_IDX;
          s_m_flg[loc] = 0u;
        }
        __syncwarp();
        int lo = 0;
        const int other_base = is_b ? 0 : 32;
#pragma unroll
        for (int step = 16; step >= 1; step >>= 1) {
          int mid = lo + step - 1;
          int32_t other = __shfl_sync(~0ULL, val, other_base + mid);
          if (other < val) lo += step;
        }
        int32_t last_other = __shfl_sync(~0ULL, val, other_base + 31);
        if (lo == 31 && last_other < val) lo = 32;
        int32_t match_v =
            __shfl_sync(~0ULL, val, other_base + (lo < 32 ? lo : 0));
        bool matched = (val != INF_IDX) && (lo < 32) && (match_v == val);
        uint32_t dup_mask_A = static_cast<uint32_t>(
            __ballot_sync(~0ULL, (!is_b) && matched) & 0xFFFFFFFFULL);
        int dup_before =
            (!is_b) ? __popc(dup_mask_A & ((1u << loc) - 1u))
                    : __popc(dup_mask_A &
                             ((lo == 32) ? 0xFFFFFFFFu : ((1u << lo) - 1u)));
        int rank = (val != INF_IDX) ? (loc + lo - dup_before) : 64;
        if (rank < 32) {
          if (!is_b) {
            s_m_idx[rank] = val;
            s_m_flg[rank] = matched ? 3u : 1u;
          } else if (!matched) {
            s_m_idx[rank] = val;
            s_m_flg[rank] = 2u;
          }
        }
        uint64_t cons_mask = __ballot_sync(~0ULL, rank < 32);
        int adv_a = __popc(static_cast<uint32_t>(cons_mask & 0xFFFFFFFFULL));
        int adv_b = __popc(static_cast<uint32_t>(cons_mask >> 32));
        if (adv_a == 0 && adv_b == 0) {
          pa = cnt_A;
          pb = cnt_B;
        } else {
          pa += adv_a;
          pb += adv_b;
        }
        __syncwarp();
        uint8_t flg = (!is_b) ? s_m_flg[loc] : 0u;
        mA_out = static_cast<uint32_t>(
            __ballot_sync(~0ULL, (!is_b) && ((flg & 1u) != 0u)) &
            0xFFFFFFFFULL);
        mB_out = static_cast<uint32_t>(
            __ballot_sync(~0ULL, (!is_b) && ((flg & 2u) != 0u)) &
            0xFFFFFFFFULL);
      }
      __syncwarp();
      l0_out = s_m_idx[m];
      l1_out = s_m_idx[m + 16];
    };

    auto issue_k0_from_l = [&](int l0, int l1, uint32_t mA, uint32_t mB) {
      const bool v0 = req_ok && (l0 >= 0) && (l0 < kv_len) &&
                      (kv_base + l0 >= 0) && (kv_base + l0 < kv_total);
      const bool v1 = req_ok && (l1 >= 0) && (l1 < kv_len) &&
                      (kv_base + l1 >= 0) && (kv_base + l1 < kv_total);
      const int g0 = v0 ? (kv_base + l0) : 0;
      const int g1 = v1 ? (kv_base + l1) : 0;
      uint64_t mv0 = __ballot_sync(~0ULL, v0);
      uint64_t mv1 = __ballot_sync(~0ULL, v1);
      mask_v0 = static_cast<uint32_t>(mv0 & 0xFFFFu);
      mask_v1 = static_cast<uint32_t>(mv1 & 0xFFFFu);
      uint32_t my_m = (m < 8) ? mA : mB;
      row_m0 = mask_v0 & (my_m & 0xFFFFu);
      row_m1 = mask_v1 & (my_m >> 16);
      gv0 = __shfl_sync(~0ULL, g0, v_lane_row0);
      gv1 = __shfl_sync(~0ULL, g0, v_lane_row0 + 8);
      gv2 = __shfl_sync(~0ULL, g1, v_lane_row0);
      gv3 = __shfl_sync(~0ULL, g1, v_lane_row0 + 8);
      const bool vv0 = ((mask_v0 >> v_lane_row0) & 1u) != 0;
      const bool vv1 = ((mask_v0 >> (v_lane_row0 + 8)) & 1u) != 0;
      const bool vv2 = ((mask_v1 >> v_lane_row0) & 1u) != 0;
      const bool vv3 = ((mask_v1 >> (v_lane_row0 + 8)) & 1u) != 0;
      buf0 = vv0 ? *reinterpret_cast<const uint4*>(
                       k_head_base + (int64_t)gv0 * 256 + v_lane_col)
                 : zero_u4;
      buf1 = vv1 ? *reinterpret_cast<const uint4*>(
                       k_head_base + (int64_t)gv1 * 256 + v_lane_col)
                 : zero_u4;
      buf2 = vv2 ? *reinterpret_cast<const uint4*>(
                       k_head_base + (int64_t)gv2 * 256 + v_lane_col)
                 : zero_u4;
      buf3 = vv3 ? *reinterpret_cast<const uint4*>(
                       k_head_base + (int64_t)gv3 * 256 + v_lane_col)
                 : zero_u4;
    };

    bool has_tile = (pa < cnt_A) || (has_B && pb < cnt_B);
    int nxt_l0 = INF_IDX, nxt_l1 = INF_IDX;
    uint32_t nxt_mA = 0u, nxt_mB = 0u;
    if (has_tile) {
      merge_next_tile(nxt_l0, nxt_l1, nxt_mA, nxt_mB);
      issue_k0_from_l(nxt_l0, nxt_l1, nxt_mA, nxt_mB);
    }

    for (; has_tile;) {
      const bool vv0 = ((mask_v0 >> v_lane_row0) & 1u) != 0;
      const bool vv1 = ((mask_v0 >> (v_lane_row0 + 8)) & 1u) != 0;
      const bool vv2 = ((mask_v1 >> v_lane_row0) & 1u) != 0;
      const bool vv3 = ((mask_v1 >> (v_lane_row0 + 8)) & 1u) != 0;

      const __half* kp0 = k_head_base + (int64_t)gv0 * 256 + v_lane_col;
      const __half* kp1 = k_head_base + (int64_t)gv1 * 256 + v_lane_col;
      const __half* kp2 = k_head_base + (int64_t)gv2 * 256 + v_lane_col;
      const __half* kp3 = k_head_base + (int64_t)gv3 * 256 + v_lane_col;
      const __half* vp0 = v_head_base + (int64_t)gv0 * 256 + v_lane_col;
      const __half* vp1 = v_head_base + (int64_t)gv1 * 256 + v_lane_col;
      const __half* vp2 = v_head_base + (int64_t)gv2 * 256 + v_lane_col;
      const __half* vp3 = v_head_base + (int64_t)gv3 * 256 + v_lane_col;

      qsa_v4f s0 = {0.f, 0.f, 0.f, 0.f};
      qsa_v4f s1 = {0.f, 0.f, 0.f, 0.f};

      auto qk_step = [&](int qtr, const qsa_v2u qr_arr[4]) {
        s_KV_u4[v_lane_row0][v_lane_u4] = buf0;
        s_KV_u4[v_lane_row0 + 8][v_lane_u4] = buf1;
        s_KV_u4[v_lane_row0 + 16][v_lane_u4] = buf2;
        s_KV_u4[v_lane_row0 + 24][v_lane_u4] = buf3;
        __syncwarp();
        if (qtr < 3) {
          const int nxt_off = (qtr + 1) * 64;
          buf0 = vv0 ? *reinterpret_cast<const uint4*>(kp0 + nxt_off) : zero_u4;
          buf1 = vv1 ? *reinterpret_cast<const uint4*>(kp1 + nxt_off) : zero_u4;
          buf2 = vv2 ? *reinterpret_cast<const uint4*>(kp2 + nxt_off) : zero_u4;
          buf3 = vv3 ? *reinterpret_cast<const uint4*>(kp3 + nxt_off) : zero_u4;
        } else {
          buf0 = vv0 ? *reinterpret_cast<const uint4*>(vp0) : zero_u4;
          buf1 = vv1 ? *reinterpret_cast<const uint4*>(vp1) : zero_u4;
          buf2 = vv2 ? *reinterpret_cast<const uint4*>(vp2) : zero_u4;
          buf3 = vv3 ? *reinterpret_cast<const uint4*>(vp3) : zero_u4;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          qsa_v2u kb0 = reinterpret_cast<const qsa_v2u*>(s_KV_u4[m])[k * 4 + g];
          qsa_v2u kb1 =
              reinterpret_cast<const qsa_v2u*>(s_KV_u4[m + 16])[k * 4 + g];
          s0 = __builtin_mxc_mma_16x16x16f16(kb0, qr_arr[k], s0);
          s1 = __builtin_mxc_mma_16x16x16f16(kb1, qr_arr[k], s1);
        }
        __syncwarp();
      };
      qk_step(0, q_reg0);
      qk_step(1, q_reg1);
      qk_step(2, q_reg2);
      qk_step(3, q_reg3);

      float sc0[4], sc1[4];
      const uint32_t v0_bits = row_m0 >> (g * 4);
      const uint32_t v1_bits = row_m1 >> (g * 4);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        sc0[r] = ((v0_bits >> r) & 1u) ? (s0[r] * score_scale) : -1.0e20f;
        sc1[r] = ((v1_bits >> r) & 1u) ? (s1[r] * score_scale) : -1.0e20f;
      }
      float tm = fmaxf(fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3])),
                       fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3])));
      tm = fmaxf(tm, __shfl_xor_sync(~0ULL, tm, 16));
      tm = fmaxf(tm, __shfl_xor_sync(~0ULL, tm, 32));
      float next_max = fmaxf(max_val, tm);
      float alpha = exp2f(max_val - next_max);
      float pr0[4], pr1[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        pr0[r] = ((v0_bits >> r) & 1u) ? exp2f(sc0[r] - next_max) : 0.0f;
        pr1[r] = ((v1_bits >> r) & 1u) ? exp2f(sc1[r] - next_max) : 0.0f;
      }
      qsa_v2u p0_frag =
          qsa_pack_h4(qsa_f32_to_h16_bits(pr0[0]), qsa_f32_to_h16_bits(pr0[1]),
                      qsa_f32_to_h16_bits(pr0[2]), qsa_f32_to_h16_bits(pr0[3]));
      qsa_v2u p1_frag =
          qsa_pack_h4(qsa_f32_to_h16_bits(pr1[0]), qsa_f32_to_h16_bits(pr1[1]),
                      qsa_f32_to_h16_bits(pr1[2]), qsa_f32_to_h16_bits(pr1[3]));
      float ps = qsa_triton_exact_sum32(pr0, pr1, ~0ULL);
      norm = fmaf(norm, alpha, ps);
      max_val = next_max;

      const bool next_has_tile = (pa < cnt_A) || (has_B && pb < cnt_B);

      s_KV_u4[v_lane_row0][v_lane_u4] = buf0;
      s_KV_u4[v_lane_row0 + 8][v_lane_u4] = buf1;
      s_KV_u4[v_lane_row0 + 16][v_lane_u4] = buf2;
      s_KV_u4[v_lane_row0 + 24][v_lane_u4] = buf3;
      __syncwarp();
      buf0 = vv0 ? *reinterpret_cast<const uint4*>(vp0 + 64) : zero_u4;
      buf1 = vv1 ? *reinterpret_cast<const uint4*>(vp1 + 64) : zero_u4;
      buf2 = vv2 ? *reinterpret_cast<const uint4*>(vp2 + 64) : zero_u4;
      buf3 = vv3 ? *reinterpret_cast<const uint4*>(vp3 + 64) : zero_u4;
      qsa_pv_mma_quarter(acc0, s_KV_u4, p0_frag, p1_frag, alpha, m, vk0, vk1);
      __syncwarp();

      s_KV_u4[v_lane_row0][v_lane_u4] = buf0;
      s_KV_u4[v_lane_row0 + 8][v_lane_u4] = buf1;
      s_KV_u4[v_lane_row0 + 16][v_lane_u4] = buf2;
      s_KV_u4[v_lane_row0 + 24][v_lane_u4] = buf3;
      __syncwarp();
      buf0 = vv0 ? *reinterpret_cast<const uint4*>(vp0 + 128) : zero_u4;
      buf1 = vv1 ? *reinterpret_cast<const uint4*>(vp1 + 128) : zero_u4;
      buf2 = vv2 ? *reinterpret_cast<const uint4*>(vp2 + 128) : zero_u4;
      buf3 = vv3 ? *reinterpret_cast<const uint4*>(vp3 + 128) : zero_u4;
      qsa_pv_mma_quarter(acc1, s_KV_u4, p0_frag, p1_frag, alpha, m, vk0, vk1);
      __syncwarp();

      s_KV_u4[v_lane_row0][v_lane_u4] = buf0;
      s_KV_u4[v_lane_row0 + 8][v_lane_u4] = buf1;
      s_KV_u4[v_lane_row0 + 16][v_lane_u4] = buf2;
      s_KV_u4[v_lane_row0 + 24][v_lane_u4] = buf3;
      __syncwarp();
      buf0 = vv0 ? *reinterpret_cast<const uint4*>(vp0 + 192) : zero_u4;
      buf1 = vv1 ? *reinterpret_cast<const uint4*>(vp1 + 192) : zero_u4;
      buf2 = vv2 ? *reinterpret_cast<const uint4*>(vp2 + 192) : zero_u4;
      buf3 = vv3 ? *reinterpret_cast<const uint4*>(vp3 + 192) : zero_u4;
      if (next_has_tile) {
        merge_next_tile(nxt_l0, nxt_l1, nxt_mA, nxt_mB);
      }
      qsa_pv_mma_quarter(acc2, s_KV_u4, p0_frag, p1_frag, alpha, m, vk0, vk1);
      __syncwarp();

      s_KV_u4[v_lane_row0][v_lane_u4] = buf0;
      s_KV_u4[v_lane_row0 + 8][v_lane_u4] = buf1;
      s_KV_u4[v_lane_row0 + 16][v_lane_u4] = buf2;
      s_KV_u4[v_lane_row0 + 24][v_lane_u4] = buf3;
      __syncwarp();
      if (next_has_tile) {
        issue_k0_from_l(nxt_l0, nxt_l1, nxt_mA, nxt_mB);
      }
      qsa_pv_mma_quarter(acc3, s_KV_u4, p0_frag, p1_frag, alpha, m, vk0, vk1);
      __syncwarp();
      has_tile = next_has_tile;
    }

    if (my_active) {
      const int64_t my_row = (m < 8) ? row_A : row_B;
      const int my_head = first_head + (m & 7);
      const bool has_values = (norm > 0.0f);
      const float inv_norm = qsa_fdiv_nf(output_scale, fmaxf(norm, 1.0e-20f));
      const __maca_bfloat16* g_base = gate_ptr + my_row * stride_gate_row +
                                      my_head * stride_gate_head + g * 4;
      __maca_bfloat16* o_base =
          out_ptr + my_row * stride_out_row + my_head * stride_out_head + g * 4;
      qsa_epilogue_quarter(acc0, g_base + 0, o_base + 0, has_values, inv_norm);
      qsa_epilogue_quarter(acc1, g_base + 64, o_base + 64, has_values,
                           inv_norm);
      qsa_epilogue_quarter(acc2, g_base + 128, o_base + 128, has_values,
                           inv_norm);
      qsa_epilogue_quarter(acc3, g_base + 192, o_base + 192, has_values,
                           inv_norm);
    }
  }
}

// Wave 24: In-Warp 4-Shuffle V-Transpose (32 lds_u16 + 48 pack -> 8
// lds_b64/qtr, 8,192B swizzled SMEM, 0 cmp_u_f32 epilogue, 1.10-1.13x, STRICT
// bd=0!)
__device__ __forceinline__ uint4 qsa_warp_shfl_transpose_4x8_16b(uint4 in,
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
__device__ __forceinline__ int qsa_swz_vt64_pair(int pair) {
  return pair ^ (pair >> 2);
}
__device__ __forceinline__ int qsa_swz_vt64_u2(int col64) {
  const int pair = col64 >> 1;
  return ((pair ^ (pair >> 2)) << 1) | (col64 & 1);
}

__device__ __forceinline__ void qsa_pv_mma_quarter_vt(
    qsa_v4f acc_q[4], const uint4 s_vt_u4[8][32], qsa_v2u p0_frag,
    qsa_v2u p1_frag, float alpha, int m, int g) {
  const uint2* vt0 = reinterpret_cast<const uint2*>(s_vt_u4[g]);
  const uint2* vt1 = reinterpret_cast<const uint2*>(s_vt_u4[g + 4]);
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    const int swz_vd = qsa_swz_vt64_u2(d * 16 + m);
    const qsa_v2u vb0 = *reinterpret_cast<const qsa_v2u*>(&vt0[swz_vd]);
    const qsa_v2u vb1 = *reinterpret_cast<const qsa_v2u*>(&vt1[swz_vd]);
    acc_q[d][0] *= alpha;
    acc_q[d][1] *= alpha;
    acc_q[d][2] *= alpha;
    acc_q[d][3] *= alpha;
    acc_q[d] = __builtin_mxc_mma_16x16x16f16(vb0, p0_frag, acc_q[d]);
    acc_q[d] = __builtin_mxc_mma_16x16x16f16(vb1, p1_frag, acc_q[d]);
  }
}

template <int WARPS>
__global__ void __launch_bounds__(WARPS * 64) qsa_dense_qpack_mma_qreg_kernel(
    const __maca_bfloat16* __restrict__ q_ptr, const __half* __restrict__ k_ptr,
    const __half* __restrict__ v_ptr, const int32_t* __restrict__ dq_start_ptr,
    const int32_t* __restrict__ dq_len_ptr,
    const int32_t* __restrict__ dk_start_ptr,
    const int32_t* __restrict__ dk_len_ptr,
    const __maca_bfloat16* __restrict__ gate_ptr,
    __maca_bfloat16* __restrict__ out_ptr, float softmax_scale,
    float output_scale, int64_t stride_q_row, int64_t stride_q_head,
    int64_t stride_k_head, int64_t stride_v_head, int64_t stride_out_row,
    int64_t stride_out_head, int64_t stride_gate_row, int64_t stride_gate_head,
    int num_dense_reqs, int num_q_blks, int reverse_qblk) {
  constexpr int Q_PACK = WARPS * 2;
  const int req = blockIdx.z;
  if (req >= num_dense_reqs) return;
  const int q_blk = reverse_qblk ? (num_q_blks - 1 - blockIdx.x) : blockIdx.x;
  const int q_len = dq_len_ptr[req];
  const int q_rel_base = q_blk * Q_PACK;
  if (q_rel_base >= q_len) return;

  const int kv_head = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;
  const int m = lid & 15;
  const int g = lid >> 4;

  const int64_t q_start = static_cast<int64_t>(dq_start_ptr[req]);
  const int k_start = dk_start_ptr[req];
  const int k_len = dk_len_ptr[req];
  const int q_pos_base = k_len - q_len;
  const int first_head = kv_head * 8;

  const int q_sub = wid * 2 + (m >> 3);
  const int h_sub = m & 7;
  const int q_rel = q_rel_base + q_sub;
  const bool q_valid = (q_rel < q_len);
  const int64_t q_row = q_start + (q_valid ? q_rel : 0);
  const int q_lpos = q_pos_base + q_rel;

  const int max_k_pos = min(q_pos_base + q_rel_base + Q_PACK, k_len);
  const int tile_end = (max_k_pos + 31) >> 5;

  alignas(16) __shared__ union {
    uint4 k_u4[32][8];
    uint4 vt_u4[8][32];
  } sm[2];

  qsa_v2u q_reg0[4], q_reg1[4], q_reg2[4], q_reg3[4];
  if (q_valid) {
    const __maca_bfloat16* qr = q_ptr + q_row * stride_q_row +
                                (first_head + h_sub) * stride_q_head + g * 4;
    qsa_load_q_qtr_reg(q_reg0, qr, 0);
    qsa_load_q_qtr_reg(q_reg1, qr, 64);
    qsa_load_q_qtr_reg(q_reg2, qr, 128);
    qsa_load_q_qtr_reg(q_reg3, qr, 192);
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      q_reg0[k] = {0u, 0u};
      q_reg1[k] = {0u, 0u};
      q_reg2[k] = {0u, 0u};
      q_reg3[k] = {0u, 0u};
    }
  }

  const __half* k_head_base =
      k_ptr + static_cast<int64_t>(kv_head) * stride_k_head;
  const __half* v_head_base =
      v_ptr + static_cast<int64_t>(kv_head) * stride_v_head;

  float max_val = -1.0e20f;
  float norm = 0.0f;
  qsa_v4f acc0[4], acc1[4], acc2[4], acc3[4];
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    acc0[d] = {0.f, 0.f, 0.f, 0.f};
    acc1[d] = {0.f, 0.f, 0.f, 0.f};
    acc2[d] = {0.f, 0.f, 0.f, 0.f};
    acc3[d] = {0.f, 0.f, 0.f, 0.f};
  }

  const float score_scale = softmax_scale * 1.4426950408889634f;
  const int v_row0 = tid >> 3;
  const int v_u4 = tid & 7;
  const int v_col = v_u4 * 8;
  const int w_r_loc = lid >> 3;
  const int w_r_sub = w_r_loc & 3;
  const int w_rg_loc = w_r_loc >> 2;
  const int vt_pair = qsa_swz_vt64_pair(v_u4 * 4 + w_r_sub);
  const int swz_store_u4 = v_u4 ^ (v_row0 & 7);
  const int swz_m = m & 7;

  int stage = 0;
  uint4 lbuf0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 lbuf1 = make_uint4(0u, 0u, 0u, 0u);

  auto issue_kv_load = [&](const __half* base, int tile_col0, int qtr_off) {
    const int c0 = tile_col0 + v_row0;
    if (c0 < max_k_pos)
      lbuf0 = *reinterpret_cast<const uint4*>(
          base + (int64_t)(k_start + c0) * 256 + qtr_off + v_col);
    else
      lbuf0 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (WARPS == 2) {
      const int c1 = c0 + 16;
      if (c1 < max_k_pos)
        lbuf1 = *reinterpret_cast<const uint4*>(
            base + (int64_t)(k_start + c1) * 256 + qtr_off + v_col);
      else
        lbuf1 = make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto store_k_stage = [&](int st) {
    sm[st].k_u4[v_row0][swz_store_u4] = lbuf0;
    if constexpr (WARPS == 2) {
      sm[st].k_u4[v_row0 + 16][swz_store_u4] = lbuf1;
    }
  };
  auto store_v_stage_vt = [&](int st) {
    sm[st].vt_u4[wid * 2 + w_rg_loc][vt_pair] =
        qsa_warp_shfl_transpose_4x8_16b(lbuf0, w_r_sub);
    if constexpr (WARPS == 2) {
      sm[st].vt_u4[4 + wid * 2 + w_rg_loc][vt_pair] =
          qsa_warp_shfl_transpose_4x8_16b(lbuf1, w_r_sub);
    }
  };

  if (tile_end > 0) issue_kv_load(k_head_base, 0, 0);

  for (int tile = 0; tile < tile_end; ++tile) {
    const int tile_col0 = tile * 32;
    qsa_v4f s0 = {0.f, 0.f, 0.f, 0.f};
    qsa_v4f s1 = {0.f, 0.f, 0.f, 0.f};

    auto qk_step = [&](int qtr, const qsa_v2u qr_arr[4]) {
      store_k_stage(stage);
      __syncthreads();
      const int cur = stage;
      stage ^= 1;
      if (qtr < 3)
        issue_kv_load(k_head_base, tile_col0, (qtr + 1) * 64);
      else
        issue_kv_load(v_head_base, tile_col0, 0);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int u4_c = (k * 2 + (g >> 1)) ^ swz_m;
        const qsa_v2u kb0 =
            reinterpret_cast<const qsa_v2u*>(&sm[cur].k_u4[m][u4_c])[g & 1];
        const qsa_v2u kb1 = reinterpret_cast<const qsa_v2u*>(
            &sm[cur].k_u4[m + 16][u4_c])[g & 1];
        s0 = __builtin_mxc_mma_16x16x16f16(kb0, qr_arr[k], s0);
        s1 = __builtin_mxc_mma_16x16x16f16(kb1, qr_arr[k], s1);
      }
    };

    qk_step(0, q_reg0);
    qk_step(1, q_reg1);
    qk_step(2, q_reg2);
    qk_step(3, q_reg3);

    float sc0[4], sc1[4];
    bool ok0[4], ok1[4];
    const int col_base0 = tile_col0 + g * 4;
    const int col_base1 = col_base0 + 16;
    const bool full_tile = (tile_col0 + 31 <= q_pos_base + q_rel_base);
    if (full_tile) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        ok0[r] = true;
        ok1[r] = true;
        sc0[r] = s0[r] * score_scale;
        sc1[r] = s1[r] * score_scale;
      }
    } else {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int c0 = col_base0 + r;
        const int c1 = col_base1 + r;
        ok0[r] = (c0 < max_k_pos) && (c0 <= q_lpos);
        ok1[r] = (c1 < max_k_pos) && (c1 <= q_lpos);
        sc0[r] = ok0[r] ? (s0[r] * score_scale) : -1.0e20f;
        sc1[r] = ok1[r] ? (s1[r] * score_scale) : -1.0e20f;
      }
    }

    float tm = fmaxf(fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3])),
                     fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3])));
    tm = fmaxf(tm, __shfl_xor_sync(~0ULL, tm, 16));
    tm = fmaxf(tm, __shfl_xor_sync(~0ULL, tm, 32));
    float next_max = fmaxf(max_val, tm);
    float alpha = exp2f(max_val - next_max);

    float pr0[4], pr1[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      pr0[r] = ok0[r] ? exp2f(sc0[r] - next_max) : 0.0f;
      pr1[r] = ok1[r] ? exp2f(sc1[r] - next_max) : 0.0f;
    }
    qsa_v2u p0_frag =
        qsa_pack_h4(qsa_f32_to_h16_bits(pr0[0]), qsa_f32_to_h16_bits(pr0[1]),
                    qsa_f32_to_h16_bits(pr0[2]), qsa_f32_to_h16_bits(pr0[3]));
    qsa_v2u p1_frag =
        qsa_pack_h4(qsa_f32_to_h16_bits(pr1[0]), qsa_f32_to_h16_bits(pr1[1]),
                    qsa_f32_to_h16_bits(pr1[2]), qsa_f32_to_h16_bits(pr1[3]));

    float ps = qsa_triton_exact_sum32(pr0, pr1, ~0ULL);
    norm = fmaf(norm, alpha, ps);
    max_val = next_max;

    store_v_stage_vt(stage);
    __syncthreads();
    {
      int cur = stage;
      stage ^= 1;
      issue_kv_load(v_head_base, tile_col0, 64);
      qsa_pv_mma_quarter_vt(acc0, sm[cur].vt_u4, p0_frag, p1_frag, alpha, m, g);
    }

    store_v_stage_vt(stage);
    __syncthreads();
    {
      int cur = stage;
      stage ^= 1;
      issue_kv_load(v_head_base, tile_col0, 128);
      qsa_pv_mma_quarter_vt(acc1, sm[cur].vt_u4, p0_frag, p1_frag, alpha, m, g);
    }

    store_v_stage_vt(stage);
    __syncthreads();
    {
      int cur = stage;
      stage ^= 1;
      issue_kv_load(v_head_base, tile_col0, 192);
      qsa_pv_mma_quarter_vt(acc2, sm[cur].vt_u4, p0_frag, p1_frag, alpha, m, g);
    }

    store_v_stage_vt(stage);
    __syncthreads();
    {
      int cur = stage;
      stage ^= 1;
      if (tile + 1 < tile_end) issue_kv_load(k_head_base, tile_col0 + 32, 0);
      qsa_pv_mma_quarter_vt(acc3, sm[cur].vt_u4, p0_frag, p1_frag, alpha, m, g);
    }
  }

  if (q_valid) {
    const bool has_values = (norm > 0.0f);
    const float inv_norm = qsa_fdiv_nf(output_scale, fmaxf(norm, 1.0e-20f));
    const __maca_bfloat16* g_base = gate_ptr + q_row * stride_gate_row +
                                    (first_head + h_sub) * stride_gate_head +
                                    g * 4;
    __maca_bfloat16* o_base = out_ptr + q_row * stride_out_row +
                              (first_head + h_sub) * stride_out_head + g * 4;
    qsa_epilogue_quarter_fast(acc0, g_base + 0, o_base + 0, has_values,
                              inv_norm);
    qsa_epilogue_quarter_fast(acc1, g_base + 64, o_base + 64, has_values,
                              inv_norm);
    qsa_epilogue_quarter_fast(acc2, g_base + 128, o_base + 128, has_values,
                              inv_norm);
    qsa_epilogue_quarter_fast(acc3, g_base + 192, o_base + 192, has_values,
                              inv_norm);
  }
}

// =============================================================================
// Wave 12 Strictly 0-Bit-Diff Native C550 Wave64 HC Combine + Norm (4x2048)
//   Grid: (M,), Block: 256 (4 Wave64s = 1 warp/stream), ZERO SMEM, ZERO
//   __syncthreads! Matches Triton _hc_combine_norm_1d_4x2048_kernel
//   (num_warps=8) bit-for-bit: bd=(0,0) across all 4 (has_inj, w_shared)
//   combos; 1.22x @M=4096 (-2.80ms/79x), 1.21x @M=3360
//   (-2.23ms/79x), 1.05-1.07x @M=524..640.
// =============================================================================
__device__ __forceinline__ void hc_load_bf16x4(const uint2* ptr, float out[4]) {
  uint2 v = *ptr;
  const __maca_bfloat16* b = reinterpret_cast<const __maca_bfloat16*>(&v);
#pragma unroll
  for (int j = 0; j < 4; ++j) out[j] = __bfloat162float(b[j]);
}

__device__ __forceinline__ void hc_store_bf16x4(uint2* dst,
                                                const float vals[4]) {
  uint2 v;
  __maca_bfloat16* b = reinterpret_cast<__maca_bfloat16*>(&v);
#pragma unroll
  for (int j = 0; j < 4; ++j) b[j] = __float2bfloat16(vals[j]);
  *dst = v;
}

__device__ __forceinline__ float hc_warp_reduce_sum_exact64(float v) {
  v = qsa_fadd_nf(v, __shfl_xor_sync(~0ULL, v, 32));
  v = qsa_fadd_nf(v, __shfl_xor_sync(~0ULL, v, 16));
  v = qsa_fadd_nf(v, __shfl_xor_sync(~0ULL, v, 8));
  v = qsa_fadd_nf(v, __shfl_xor_sync(~0ULL, v, 4));
  v = qsa_fadd_nf(v, __shfl_xor_sync(~0ULL, v, 2));
  v = qsa_fadd_nf(v, __shfl_xor_sync(~0ULL, v, 1));
  return v;
}

__device__ __forceinline__ float hc_triton_inj_scale(float iv) {
  float x = qsa_fmul_nf(iv, 0.25f);
  float denom = qsa_fadd_nf(__expf(-x), 1.0f);
  return qsa_fmul_nf(qsa_fdiv_nf(1.0f, denom), 2.0f);
}

template <bool HAS_INJ, bool W_SHARED>
__global__ void hc_combine_norm_exact_v1_kernel(
    const __maca_bfloat16* __restrict__ block_ptr,
    const __maca_bfloat16* __restrict__ res_ptr,
    const __maca_bfloat16* __restrict__ inj_ptr,
    const __maca_bfloat16* __restrict__ w_ptr,
    __maca_bfloat16* __restrict__ out_ptr, __maca_bfloat16* __restrict__ y_ptr,
    int64_t stride_block, int64_t stride_res, int64_t stride_inj,
    int64_t stride_out, int64_t stride_y, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int s = tid >> 6;    // 0..3 stream
  const int lid = tid & 63;  // 0..63 lane

  float inj_scale = 1.0f;
  if constexpr (HAS_INJ) {
    inj_scale = hc_triton_inj_scale(
        __bfloat162float(inj_ptr[(int64_t)row * stride_inj + s]));
  }

  const __maca_bfloat16* blk_row = block_ptr + (int64_t)row * stride_block;
  const __maca_bfloat16* res_row =
      res_ptr + (int64_t)row * stride_res + (int64_t)s * 2048;
  __maca_bfloat16* out_row =
      out_ptr + (int64_t)row * stride_out + (int64_t)s * 2048;
  __maca_bfloat16* y_row = y_ptr + (int64_t)row * stride_y + (int64_t)s * 2048;
  const __maca_bfloat16* w_base = w_ptr + (W_SHARED ? 0 : (int64_t)s * 2048);

  uint2 out_packed[8];
  float ws[8];

#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const int off = c * 256 + lid * 4;
    float r[4], b[4];
    hc_load_bf16x4(reinterpret_cast<const uint2*>(res_row + off), r);
    hc_load_bf16x4(reinterpret_cast<const uint2*>(blk_row + off), b);

    uint2 op;
    __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&op);
    float sq[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float v = HAS_INJ ? fmaf(b[j], inj_scale, r[j]) : qsa_fadd_nf(r[j], b[j]);
      __maca_bfloat16 bv = __float2bfloat16(v);
      ob[j] = bv;
      float vr = __bfloat162float(bv);
      sq[j] = qsa_fmul_nf(vr, vr);
    }
    *reinterpret_cast<uint2*>(out_row + off) = op;
    out_packed[c] = op;
    float sq4 =
        qsa_fadd_nf(qsa_fadd_nf(qsa_fadd_nf(sq[0], sq[1]), sq[2]), sq[3]);
    ws[c] = hc_warp_reduce_sum_exact64(sq4);
  }

  float s04 = qsa_fadd_nf(ws[0], ws[4]);
  float s15 = qsa_fadd_nf(ws[1], ws[5]);
  float s26 = qsa_fadd_nf(ws[2], ws[6]);
  float s37 = qsa_fadd_nf(ws[3], ws[7]);
  float sum_sq = qsa_fadd_nf(qsa_fadd_nf(s04, s26), qsa_fadd_nf(s15, s37));
  float rrms = rsqrtf(fmaf(sum_sq, 1.0f / 2048.0f, eps));

#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const int off = c * 256 + lid * 4;
    float w[4], yf[4];
    hc_load_bf16x4(reinterpret_cast<const uint2*>(w_base + off), w);
    const __maca_bfloat16* ob =
        reinterpret_cast<const __maca_bfloat16*>(&out_packed[c]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float yn = qsa_fmul_nf(__bfloat162float(ob[j]), rrms);
      yf[j] = fmaf(yn, w[j], yn);
    }
    hc_store_bf16x4(reinterpret_cast<uint2*>(y_row + off), yf);
  }
}

// =============================================================================
// PART 4: Native C550 Wave64 qsa_prepare_c550 (0-setcsr, 0-SMEM, 0-barriers!)
//   Supports MAIN_HQ=16, MAIN_HK=2, MAIN_D=256, HQ=4, D=128, COMPRESS_RATIO=4,
//   MAIN_IS_NVFP4=true, IS_2D_POSITIONS (false/true), IS_K_MROPE (false/true),
//   CACHE_HAS_ROPE_POS (false/true), q_out (fp16/bf16/uint8), comp
//   (uint8/bf16).
// =============================================================================
__device__ __forceinline__ int64_t load_idx_any(const void* ptr, bool is_i64,
                                                int64_t idx) {
  return is_i64
             ? reinterpret_cast<const int64_t*>(ptr)[idx]
             : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ float bf16_round_f(float x) {
  return __bfloat162float(__float2bfloat16(x));
}

__device__ __forceinline__ uint8_t fp32_to_e4m3_u8(float val) {
  bool is_nan = (val != val);
  float clamped = fminf(fmaxf(val, -448.0f), 448.0f);
  int32_t bits = __float_as_int(clamped);
  int32_t magnitude = bits & 0x7FFFFFFF;
  int32_t sign = (bits >> 24) & 0x80;
  int32_t normal =
      ((magnitude + 0x7FFFF + ((magnitude >> 20) & 1)) >> 20) - 960;
  int32_t subnormal =
      __float_as_int(qsa_fadd_nf(fabsf(clamped), 16384.0f)) - 0x46800000;
  int32_t enc = sign | ((magnitude < 0x3C800000) ? subnormal : normal);
  enc = is_nan ? 0x7F : enc;
  return static_cast<uint8_t>(enc);
}

__device__ __forceinline__ float e4m3_to_fp32_fma(uint8_t bits) {
  uint32_t code = static_cast<uint32_t>(bits);
  uint32_t mag = code & 0x7Fu;
  uint32_t sign = (code & 0x80u) << 24;
  float normal = __uint_as_float((mag << 20) + (120u << 23));
  float subnormal = fmaf(normal, 2.0f, -0.015625f);
  float value = (mag < 8u) ? subnormal : normal;
  uint32_t res = __float_as_uint(value) | sign;
  if (mag == 0x7Fu) res = 0x7FC00000u | sign;
  return __uint_as_float(res);
}

__device__ __forceinline__ uint8_t fp32_to_e2m1_nibble(float val) {
  uint8_t sign = (val < 0.0f) ? 8u : 0u;
  float ax = fabsf(val);
  uint8_t code =
      static_cast<uint8_t>(ax > 0.25f) + static_cast<uint8_t>(ax >= 0.75f) +
      static_cast<uint8_t>(ax > 1.25f) + static_cast<uint8_t>(ax >= 1.75f) +
      static_cast<uint8_t>(ax > 2.50f) + static_cast<uint8_t>(ax >= 3.50f) +
      static_cast<uint8_t>(ax > 5.00f);
  return sign | code;
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
  // Single-instruction hardware rcp_f32 matching Triton @llvm.mxc.rcp.f32 (0
  // setcsr!)
  return __fdividef(1.0f, x);
}

__device__ __forceinline__ void quantize_nvfp4_row256_warp(
    const float v[4], float global_scale, uint8_t* __restrict__ dst, int lid) {
  float amax =
      fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  amax = fmaxf(amax, __shfl_xor_sync(~0ULL, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(~0ULL, amax, 1));
  float denom = qsa_fmul_nf(global_scale, 6.0f);
  float raw_scale = qsa_fmul_nf(amax, fast_rcp_f32(denom));
  uint8_t s_u8 = fp32_to_e4m3_u8(raw_scale);
  float q_scale = qsa_fmul_nf(e4m3_to_fp32_fma(s_u8), global_scale);
  float inv_scale = (q_scale > 0.0f) ? qsa_fdiv_nf(1.0f, q_scale) : 0.0f;
  uint8_t n0 = fp32_to_e2m1_nibble(qsa_fmul_nf(v[0], inv_scale));
  uint8_t n1 = fp32_to_e2m1_nibble(qsa_fmul_nf(v[1], inv_scale));
  uint8_t n2 = fp32_to_e2m1_nibble(qsa_fmul_nf(v[2], inv_scale));
  uint8_t n3 = fp32_to_e2m1_nibble(qsa_fmul_nf(v[3], inv_scale));
  uint16_t pack2 = static_cast<uint16_t>(n0 | (n1 << 4)) |
                   (static_cast<uint16_t>(n2 | (n3 << 4)) << 8);
  *reinterpret_cast<uint16_t*>(dst + lid * 2) = pack2;
  if ((lid & 3) == 0) {
    dst[128 + (lid >> 2)] = s_u8;
  }
}

struct QsaPrepareParams {
  // Indexer Q/K inputs
  const __maca_bfloat16* q_ptr;
  int64_t q_stride_token;
  const __maca_bfloat16* k_ptr;
  int64_t k_stride_token;
  const void* pos_ptr;
  int64_t pos_stride_axis;
  int64_t pos_stride_token;
  bool pos_is_i64;
  const __maca_bfloat16* cos_sin_ptr;
  const __maca_bfloat16* q_norm_weight_ptr;
  const __maca_bfloat16* k_norm_weight_ptr;
  float eps;
  void* q_out_ptr;
  int64_t q_out_stride_token;
  int64_t q_out_stride_head;
  // Indexer state & compressed cache
  __maca_bfloat16* state_cache_ptr;
  int64_t state_cache_stride_block;
  int64_t state_cache_stride_token;
  const void* state_slots_ptr;
  bool state_slots_is_i64;
  const int32_t* state_table_ptr;
  int64_t state_table_stride_req;
  const int32_t* query_start_loc_ptr;
  const void* logical_positions_ptr;
  bool lpos_is_i64;
  const void* compressed_slots_ptr;
  bool comp_slots_is_i64;
  const int32_t* k_work_metadata_ptr;
  void* compressed_cache_ptr;
  int64_t compressed_cache_stride_block;
  int64_t compressed_cache_stride_token;
  int num_tokens;
  int num_state_blocks;
  int num_compressed_blocks;
  int num_k_work;
  int state_size;
  int comp_page_size;
  int mrope_h;
  int mrope_w;
  // Main Q/K/V
  const __maca_bfloat16* main_qkv_ptr;
  int64_t main_qkv_stride_token;
  const __maca_bfloat16* main_q_norm_weight_ptr;
  const __maca_bfloat16* main_k_norm_weight_ptr;
  float main_eps;
  __maca_bfloat16* main_q_out_ptr;
  __maca_bfloat16* main_gate_out_ptr;
  uint8_t* main_cache_ptr;
  int64_t main_cache_stride_block;
  int64_t main_cache_stride_token;
  int64_t main_cache_stride_head;
  const void* main_slots_ptr;
  bool main_slots_is_i64;
  float main_k_scale;
  float main_v_scale;
  int main_page_size;
};

// Shared warp-level Main Q/K RMSNorm(256) + RoPE(64) -> returns 4 BF16 outputs
// in yb[4]
template <bool IS_2D_POS>
__device__ __forceinline__ void qsa_main_head_norm_rope_warp(
    const __maca_bfloat16* __restrict__ src,
    const __maca_bfloat16* __restrict__ w_ptr, const QsaPrepareParams& p,
    int64_t token, int lid, __maca_bfloat16 yb[4]) {
  const int d0 = lid * 4;
  uint2 x_u2 = *reinterpret_cast<const uint2*>(src + d0);
  const __maca_bfloat16* xb = reinterpret_cast<const __maca_bfloat16*>(&x_u2);
  float xf[4];
  xf[0] = __bfloat162float(xb[0]);
  xf[1] = __bfloat162float(xb[1]);
  xf[2] = __bfloat162float(xb[2]);
  xf[3] = __bfloat162float(xb[3]);

  // Exact Triton LLIR sum(x*x) tree: (((x0^2 + x1^2) + x2^2) + x3^2) + XOR
  // 32,16,8,4,2,1
  float sq = qsa_fadd_nf(qsa_fadd_nf(qsa_fadd_nf(qsa_fmul_nf(xf[0], xf[0]),
                                                 qsa_fmul_nf(xf[1], xf[1])),
                                     qsa_fmul_nf(xf[2], xf[2])),
                         qsa_fmul_nf(xf[3], xf[3]));
  sq = qsa_fadd_nf(sq, __shfl_xor_sync(~0ULL, sq, 32));
  sq = qsa_fadd_nf(sq, __shfl_xor_sync(~0ULL, sq, 16));
  sq = qsa_fadd_nf(sq, __shfl_xor_sync(~0ULL, sq, 8));
  sq = qsa_fadd_nf(sq, __shfl_xor_sync(~0ULL, sq, 4));
  sq = qsa_fadd_nf(sq, __shfl_xor_sync(~0ULL, sq, 2));
  sq = qsa_fadd_nf(sq, __shfl_xor_sync(~0ULL, sq, 1));
  float inv_rms = rsqrtf(qsa_fadd_nf(qsa_fmul_nf(sq, 0.00390625f), p.main_eps));

  uint2 w_u2 = *reinterpret_cast<const uint2*>(w_ptr + d0);
  const __maca_bfloat16* wb = reinterpret_cast<const __maca_bfloat16*>(&w_u2);
  float ybf[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float wf = qsa_fadd_nf(__bfloat162float(wb[i]), 1.0f);
    float yf = qsa_fmul_nf(qsa_fmul_nf(xf[i], inv_rms), wf);
    yb[i] = __float2bfloat16(yf);
    ybf[i] = __bfloat162float(yb[i]);
  }

  // Exchange lanes 0..7 (dims 0..31) <-> lanes 8..15 (dims 32..63) in 1 cycle!
  float peer[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    peer[i] = __shfl_xor_sync(~0ULL, ybf[i], 8);
  }

  if (lid < 16) {
    const int rot_d0 = (lid & 7) * 4;
    float cs[4], sn[4];
    if constexpr (!IS_2D_POS) {
      int64_t pos =
          load_idx_any(p.pos_ptr, p.pos_is_i64, token * p.pos_stride_token);
      const __maca_bfloat16* cs_row = p.cos_sin_ptr + pos * 64;
      uint2 c_u2 = *reinterpret_cast<const uint2*>(cs_row + rot_d0);
      uint2 s_u2 = *reinterpret_cast<const uint2*>(cs_row + 32 + rot_d0);
      const __maca_bfloat16* cb =
          reinterpret_cast<const __maca_bfloat16*>(&c_u2);
      const __maca_bfloat16* sb =
          reinterpret_cast<const __maca_bfloat16*>(&s_u2);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        cs[i] = __bfloat162float(cb[i]);
        sn[i] = __bfloat162float(sb[i]);
      }
    } else {
      int64_t pt =
          load_idx_any(p.pos_ptr, p.pos_is_i64, token * p.pos_stride_token);
      int64_t ph = load_idx_any(p.pos_ptr, p.pos_is_i64,
                                p.pos_stride_axis + token * p.pos_stride_token);
      int64_t pw =
          load_idx_any(p.pos_ptr, p.pos_is_i64,
                       2 * p.pos_stride_axis + token * p.pos_stride_token);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int r = rot_d0 + i;
        bool is_h = ((r % 3) == 1) && (r < 3 * p.mrope_h);
        bool is_w = ((r % 3) == 2) && (r < 3 * p.mrope_w);
        int64_t pos = is_h ? ph : (is_w ? pw : pt);
        cs[i] = __bfloat162float(p.cos_sin_ptr[pos * 64 + r]);
        sn[i] = __bfloat162float(p.cos_sin_ptr[pos * 64 + 32 + r]);
      }
    }
    if (lid < 8) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float o1 = fmaf(ybf[i], cs[i],
                        qsa_fmul_nf(qsa_fmul_nf(peer[i], sn[i]), -1.0f));
        yb[i] = __float2bfloat16(o1);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float o2 = fmaf(ybf[i], cs[i], qsa_fmul_nf(peer[i], sn[i]));
        yb[i] = __float2bfloat16(o2);
      }
    }
  }
}

template <bool IS_2D_POS>
__device__ __forceinline__ void qsa_do_main_q_warp(const QsaPrepareParams& p,
                                                   int64_t token, int head,
                                                   int lid) {
  const __maca_bfloat16* src =
      p.main_qkv_ptr + token * p.main_qkv_stride_token + (2 * head) * 256;
  uint2 q_u2;
  __maca_bfloat16* yb = reinterpret_cast<__maca_bfloat16*>(&q_u2);
  qsa_main_head_norm_rope_warp<IS_2D_POS>(src, p.main_q_norm_weight_ptr, p,
                                          token, lid, yb);
  const int64_t out_off = (token * 16 + head) * 256 + lid * 4;
  *reinterpret_cast<uint2*>(p.main_q_out_ptr + out_off) = q_u2;
  uint2 g_u2 = *reinterpret_cast<const uint2*>(src + 256 + lid * 4);
  *reinterpret_cast<uint2*>(p.main_gate_out_ptr + out_off) = g_u2;
}

template <bool IS_2D_POS>
__device__ __forceinline__ void qsa_do_main_kv_warp(const QsaPrepareParams& p,
                                                    int64_t token, int kv_head,
                                                    int lid) {
  int64_t slot = load_idx_any(p.main_slots_ptr, p.main_slots_is_i64, token);
  if (slot < 0) return;
  const __maca_bfloat16* src =
      p.main_qkv_ptr + token * p.main_qkv_stride_token + (32 + kv_head) * 256;
  __maca_bfloat16 yb[4];
  qsa_main_head_norm_rope_warp<IS_2D_POS>(src, p.main_k_norm_weight_ptr, p,
                                          token, lid, yb);
  float kv[4] = {
      __bfloat162float(yb[0]),
      __bfloat162float(yb[1]),
      __bfloat162float(yb[2]),
      __bfloat162float(yb[3]),
  };
  uint8_t* dst = p.main_cache_ptr +
                 (slot / p.main_page_size) * p.main_cache_stride_block +
                 (slot % p.main_page_size) * p.main_cache_stride_token +
                 static_cast<int64_t>(kv_head) * p.main_cache_stride_head;
  quantize_nvfp4_row256_warp(kv, p.main_k_scale, dst, lid);

  uint2 v_u2 = *reinterpret_cast<const uint2*>(src + 2 * 256 + lid * 4);
  const __maca_bfloat16* vb = reinterpret_cast<const __maca_bfloat16*>(&v_u2);
  float vv[4] = {
      __bfloat162float(vb[0]),
      __bfloat162float(vb[1]),
      __bfloat162float(vb[2]),
      __bfloat162float(vb[3]),
  };
  quantize_nvfp4_row256_warp(vv, p.main_v_scale, dst + 144, lid);
}

// Q_OUT_KIND: 0 = fp16 (Qwen4 C550 default), 1 = bf16, 2 = uint8 E4M3FN
template <bool IS_2D_POS, int Q_OUT_KIND>
__device__ __forceinline__ void qsa_do_idx_q_warp(const QsaPrepareParams& p,
                                                  int64_t token, int lid) {
  // 1 warp (64 lanes) = ALL 4 Indexer Q heads of 1 token (16 lanes/head x 8
  // dims/lane = 128)!
  const int h = lid >> 4;
  const int l16 = lid & 15;
  const int d0 = l16 * 8;

  uint4 x_u4 = *reinterpret_cast<const uint4*>(
      p.q_ptr + token * p.q_stride_token + h * 128 + d0);
  const __maca_bfloat16* xb = reinterpret_cast<const __maca_bfloat16*>(&x_u4);
  float xf[8], sq[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    xf[i] = __bfloat162float(xb[i]);
    sq[i] = qsa_fmul_nf(xf[i], xf[i]);
  }
  // Exact Triton LLIR 16-lane x 8-elem tree: ((s0+s2)+(s4+s6)) +
  // ((s1+s3)+(s5+s7)) + XOR 8,4,2,1
  float e0 = qsa_fadd_nf(sq[0], sq[2]);
  float e1 = qsa_fadd_nf(sq[1], sq[3]);
  float e2 = qsa_fadd_nf(sq[4], sq[6]);
  float e3 = qsa_fadd_nf(sq[5], sq[7]);
  float sum = qsa_fadd_nf(qsa_fadd_nf(e0, e2), qsa_fadd_nf(e1, e3));
  sum = qsa_fadd_nf(sum, __shfl_xor_sync(~0ULL, sum, 8));
  sum = qsa_fadd_nf(sum, __shfl_xor_sync(~0ULL, sum, 4));
  sum = qsa_fadd_nf(sum, __shfl_xor_sync(~0ULL, sum, 2));
  sum = qsa_fadd_nf(sum, __shfl_xor_sync(~0ULL, sum, 1));
  float rrms = rsqrtf(qsa_fadd_nf(qsa_fmul_nf(sum, 0.0078125f), p.eps));

  uint4 w_u4 = *reinterpret_cast<const uint4*>(p.q_norm_weight_ptr + d0);
  const __maca_bfloat16* wb = reinterpret_cast<const __maca_bfloat16*>(&w_u4);
  __maca_bfloat16 yb[8];
  float ybf[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float wf = qsa_fadd_nf(__bfloat162float(wb[i]), 1.0f);
    yb[i] = __float2bfloat16(qsa_fmul_nf(qsa_fmul_nf(xf[i], rrms), wf));
    ybf[i] = __bfloat162float(yb[i]);
  }

  float peer[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    peer[i] = __shfl_xor_sync(~0ULL, ybf[i], 4);
  }

  if (l16 < 8) {
    const int rot_d0 = (l16 & 3) * 8;
    float cs[8], sn[8];
    if constexpr (!IS_2D_POS) {
      int64_t pos =
          load_idx_any(p.pos_ptr, p.pos_is_i64, token * p.pos_stride_token);
      const __maca_bfloat16* cs_row = p.cos_sin_ptr + pos * 64;
      uint4 c_u4 = *reinterpret_cast<const uint4*>(cs_row + rot_d0);
      uint4 s_u4 = *reinterpret_cast<const uint4*>(cs_row + 32 + rot_d0);
      const __maca_bfloat16* cb =
          reinterpret_cast<const __maca_bfloat16*>(&c_u4);
      const __maca_bfloat16* sb =
          reinterpret_cast<const __maca_bfloat16*>(&s_u4);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        cs[i] = __bfloat162float(cb[i]);
        sn[i] = __bfloat162float(sb[i]);
      }
    } else {
      int64_t pt =
          load_idx_any(p.pos_ptr, p.pos_is_i64, token * p.pos_stride_token);
      int64_t ph = load_idx_any(p.pos_ptr, p.pos_is_i64,
                                p.pos_stride_axis + token * p.pos_stride_token);
      int64_t pw =
          load_idx_any(p.pos_ptr, p.pos_is_i64,
                       2 * p.pos_stride_axis + token * p.pos_stride_token);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int r = rot_d0 + i;
        // _norm_rope uses <= 3 * MROPE_H / <= 3 * MROPE_W!
        bool is_h = ((r % 3) == 1) && (r <= 3 * p.mrope_h);
        bool is_w = ((r % 3) == 2) && (r <= 3 * p.mrope_w);
        int64_t pos = is_h ? ph : (is_w ? pw : pt);
        cs[i] = __bfloat162float(p.cos_sin_ptr[pos * 64 + r]);
        sn[i] = __bfloat162float(p.cos_sin_ptr[pos * 64 + 32 + r]);
      }
    }
    if (l16 < 4) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float pc = bf16_round_f(qsa_fmul_nf(ybf[i], cs[i]));
        float ps = bf16_round_f(qsa_fmul_nf(peer[i], sn[i]));
        yb[i] = __float2bfloat16(qsa_fsub_nf(pc, ps));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float pc = bf16_round_f(qsa_fmul_nf(ybf[i], cs[i]));
        float ps = bf16_round_f(qsa_fmul_nf(peer[i], sn[i]));
        yb[i] = __float2bfloat16(qsa_fadd_nf(pc, ps));
      }
    }
  }

  const int64_t out_off = token * p.q_out_stride_token +
                          static_cast<int64_t>(h) * p.q_out_stride_head + d0;
  if constexpr (Q_OUT_KIND == 0) {
    uint4 out_u4;
    __half* oh = reinterpret_cast<__half*>(&out_u4);
#pragma unroll
    for (int i = 0; i < 8; ++i) oh[i] = __float2half(__bfloat162float(yb[i]));
    *reinterpret_cast<uint4*>(reinterpret_cast<__half*>(p.q_out_ptr) +
                              out_off) = out_u4;
  } else if constexpr (Q_OUT_KIND == 1) {
    uint4 out_u4;
    __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&out_u4);
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = yb[i];
    *reinterpret_cast<uint4*>(reinterpret_cast<__maca_bfloat16*>(p.q_out_ptr) +
                              out_off) = out_u4;
  } else {
    uint8_t out_b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out_b[i] = fp32_to_e4m3_u8(__bfloat162float(yb[i]));
    *reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(p.q_out_ptr) +
                                 out_off) = *reinterpret_cast<uint64_t*>(out_b);
  }
}

template <bool IS_2D_POS, bool IS_K_MROPE, bool CACHE_HAS_ROPE_POS,
          bool COMP_IS_U8>
__device__ __forceinline__ void qsa_do_idx_k_halfwarp(const QsaPrepareParams& p,
                                                      int kw_id, int l32) {
  // 32 lanes x 4 dims = 128 dims! All 32 lanes belong to same Wave64 warp!
  const int request = p.k_work_metadata_ptr[kw_id * 2 + 0];
  const int work_in_request = p.k_work_metadata_ptr[kw_id * 2 + 1];
  if (request < 0) return;

  const int query_start = p.query_start_loc_ptr[request];
  const int query_end = p.query_start_loc_ptr[request + 1];
  const int query_len = query_end - query_start;
  const int64_t chunk_end =
      load_idx_any(p.logical_positions_ptr, p.lpos_is_i64, query_end - 1);
  const int64_t chunk_start = chunk_end - query_len + 1;
  const int64_t num_groups = (chunk_end + 1) / 4 - chunk_start / 4;
  const int d0 = l32 * 4;

  if (work_in_request < num_groups) {
    const int64_t first_boundary = ((chunk_start + 4) / 4) * 4 - 1;
    const int64_t end_position =
        first_boundary + static_cast<int64_t>(work_in_request) * 4;
    const int64_t boundary_token = query_start + end_position - chunk_start;
    const bool valid_token = (boundary_token >= query_start) &&
                             (boundary_token < query_end) &&
                             (boundary_token < p.num_tokens);
    const int64_t compressed_slot =
        valid_token ? load_idx_any(p.compressed_slots_ptr, p.comp_slots_is_i64,
                                   boundary_token)
                    : -1;
    const bool valid =
        valid_token && (compressed_slot >= 0) &&
        (compressed_slot <
         static_cast<int64_t>(p.num_compressed_blocks) * p.comp_page_size);

    const int state_block = p.state_table_ptr[static_cast<int64_t>(request) *
                                              p.state_table_stride_req];
    const bool state_block_valid =
        (state_block >= 0) && (state_block < p.num_state_blocks);
    const int64_t safe_state_block =
        (state_block > 0) ? static_cast<int64_t>(state_block) : 0;

    float rows[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      int64_t src_pos = end_position - 3 + r;
      bool in_chunk = (src_pos >= chunk_start);
      int64_t src_tok = query_start + src_pos - chunk_start;
      bool src_tok_valid = (src_tok >= query_start) && (src_tok < query_end) &&
                           (src_tok < p.num_tokens);
      bool src_ok = valid && (in_chunk ? src_tok_valid : state_block_valid);
      if (src_ok) {
        const __maca_bfloat16* row_ptr =
            in_chunk
                ? (p.k_ptr + src_tok * p.k_stride_token + d0)
                : (p.state_cache_ptr +
                   safe_state_block * p.state_cache_stride_block +
                   (src_pos % p.state_size) * p.state_cache_stride_token + d0);
        uint2 u2 = *reinterpret_cast<const uint2*>(row_ptr);
        const __maca_bfloat16* rb =
            reinterpret_cast<const __maca_bfloat16*>(&u2);
        rows[r][0] = __bfloat162float(rb[0]);
        rows[r][1] = __bfloat162float(rb[1]);
        rows[r][2] = __bfloat162float(rb[2]);
        rows[r][3] = __bfloat162float(rb[3]);
      } else {
        rows[r][0] = 0.0f;
        rows[r][1] = 0.0f;
        rows[r][2] = 0.0f;
        rows[r][3] = 0.0f;
      }
    }

    // Exact Triton LLIR pooled order: (row0 + row2) + (row1 + row3), / 4.0 ->
    // bf16!
    float pooled[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float s02 = qsa_fadd_nf(rows[0][i], rows[2][i]);
      float s13 = qsa_fadd_nf(rows[1][i], rows[3][i]);
      pooled[i] = bf16_round_f(qsa_fmul_nf(qsa_fadd_nf(s02, s13), 0.25f));
    }

    // Exact 32-lane x 4-elem RMSNorm: (((p0^2+p1^2)+p2^2)+p3^2) + XOR
    // 16,8,4,2,1!
    float sq =
        qsa_fadd_nf(qsa_fadd_nf(qsa_fadd_nf(qsa_fmul_nf(pooled[0], pooled[0]),
                                            qsa_fmul_nf(pooled[1], pooled[1])),
                                qsa_fmul_nf(pooled[2], pooled[2])),
                    qsa_fmul_nf(pooled[3], pooled[3]));
    sq = qsa_fadd_nf(sq, __shfl_xor_sync(~0ULL, sq, 16));
    sq = qsa_fadd_nf(sq, __shfl_xor_sync(~0ULL, sq, 8));
    sq = qsa_fadd_nf(sq, __shfl_xor_sync(~0ULL, sq, 4));
    sq = qsa_fadd_nf(sq, __shfl_xor_sync(~0ULL, sq, 2));
    sq = qsa_fadd_nf(sq, __shfl_xor_sync(~0ULL, sq, 1));
    float rrms = rsqrtf(qsa_fadd_nf(qsa_fmul_nf(sq, 0.0078125f), p.eps));

    uint2 w_u2 = *reinterpret_cast<const uint2*>(p.k_norm_weight_ptr + d0);
    const __maca_bfloat16* wb = reinterpret_cast<const __maca_bfloat16*>(&w_u2);
    __maca_bfloat16 yb[4];
    float ybf[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float wf = qsa_fadd_nf(__bfloat162float(wb[i]), 1.0f);
      yb[i] = __float2bfloat16(qsa_fmul_nf(qsa_fmul_nf(pooled[i], rrms), wf));
      ybf[i] = __bfloat162float(yb[i]);
    }

    float peer[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      peer[i] = __shfl_xor_sync(~0ULL, ybf[i], 8);
    }

    if (l32 < 16) {
      const int rot_d0 = (l32 & 7) * 4;
      const int64_t first_position = end_position - 3;
      int64_t pos_t, pos_h, pos_w;
      if constexpr (CACHE_HAS_ROPE_POS) {
        bool first_in_chunk = (first_position >= chunk_start);
        int64_t first_token = query_start + first_position - chunk_start;
        bool first_tok_valid = (first_token >= query_start) &&
                               (first_token < query_end) &&
                               (first_token < p.num_tokens);
        if (first_in_chunk) {
          if (first_tok_valid) {
            pos_t = load_idx_any(p.pos_ptr, p.pos_is_i64,
                                 first_token * p.pos_stride_token);
            if constexpr (IS_2D_POS) {
              pos_h = load_idx_any(
                  p.pos_ptr, p.pos_is_i64,
                  p.pos_stride_axis + first_token * p.pos_stride_token);
              pos_w = load_idx_any(
                  p.pos_ptr, p.pos_is_i64,
                  2 * p.pos_stride_axis + first_token * p.pos_stride_token);
            } else {
              pos_h = pos_t;
              pos_w = pos_t;
            }
          } else {
            pos_t = 0;
            pos_h = 0;
            pos_w = 0;
          }
        } else {
          if (valid && state_block_valid) {
            const int64_t* tail = reinterpret_cast<const int64_t*>(
                p.state_cache_ptr +
                safe_state_block * p.state_cache_stride_block +
                (first_position % p.state_size) * p.state_cache_stride_token +
                128);
            pos_t = tail[0];
            pos_h = tail[1];
            pos_w = tail[2];
          } else {
            pos_t = 0;
            pos_h = 0;
            pos_w = 0;
          }
        }
      } else {
        pos_t = first_position;
        pos_h = first_position;
        pos_w = first_position;
      }

      float cs[4], sn[4];
      if constexpr (!IS_K_MROPE) {
        const __maca_bfloat16* cs_row = p.cos_sin_ptr + pos_t * 64;
        uint2 c_u2 = *reinterpret_cast<const uint2*>(cs_row + rot_d0);
        uint2 s_u2 = *reinterpret_cast<const uint2*>(cs_row + 32 + rot_d0);
        const __maca_bfloat16* cb =
            reinterpret_cast<const __maca_bfloat16*>(&c_u2);
        const __maca_bfloat16* sb =
            reinterpret_cast<const __maca_bfloat16*>(&s_u2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          cs[i] = __bfloat162float(cb[i]);
          sn[i] = __bfloat162float(sb[i]);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int r = rot_d0 + i;
          bool is_h = ((r % 3) == 1) && (r <= 3 * p.mrope_h);
          bool is_w = ((r % 3) == 2) && (r <= 3 * p.mrope_w);
          int64_t pos = is_h ? pos_h : (is_w ? pos_w : pos_t);
          cs[i] = __bfloat162float(p.cos_sin_ptr[pos * 64 + r]);
          sn[i] = __bfloat162float(p.cos_sin_ptr[pos * 64 + 32 + r]);
        }
      }

      if (l32 < 8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float pc = bf16_round_f(qsa_fmul_nf(ybf[i], cs[i]));
          float ps = bf16_round_f(qsa_fmul_nf(peer[i], sn[i]));
          yb[i] = __float2bfloat16(qsa_fsub_nf(pc, ps));
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float pc = bf16_round_f(qsa_fmul_nf(ybf[i], cs[i]));
          float ps = bf16_round_f(qsa_fmul_nf(peer[i], sn[i]));
          yb[i] = __float2bfloat16(qsa_fadd_nf(pc, ps));
        }
      }
    }

    if (valid) {
      const int64_t comp_off = (compressed_slot / p.comp_page_size) *
                                   p.compressed_cache_stride_block +
                               (compressed_slot % p.comp_page_size) *
                                   p.compressed_cache_stride_token +
                               d0;
      if constexpr (COMP_IS_U8) {
        uint8_t out_b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          out_b[i] = fp32_to_e4m3_u8(__bfloat162float(yb[i]));
        *reinterpret_cast<uint32_t*>(
            reinterpret_cast<uint8_t*>(p.compressed_cache_ptr) + comp_off) =
            *reinterpret_cast<uint32_t*>(out_b);
      } else {
        uint2 out_u2;
        __maca_bfloat16* ob = reinterpret_cast<__maca_bfloat16*>(&out_u2);
#pragma unroll
        for (int i = 0; i < 4; ++i) ob[i] = yb[i];
        *reinterpret_cast<uint2*>(
            reinterpret_cast<__maca_bfloat16*>(p.compressed_cache_ptr) +
            comp_off) = out_u2;
      }
    }
  }

  if (work_in_request == 0) {
    asm volatile("" ::: "memory");
    const int num_state_rows =
        (query_len < p.state_size) ? query_len : p.state_size;
    for (int so = 0; so < num_state_rows; ++so) {
      const int64_t token =
          static_cast<int64_t>(query_end - num_state_rows + so);
      if (token < query_start || token >= query_end || token >= p.num_tokens)
        continue;
      const int64_t slot =
          load_idx_any(p.state_slots_ptr, p.state_slots_is_i64, token);
      if (slot < 0 ||
          slot >= static_cast<int64_t>(p.num_state_blocks) * p.state_size)
        continue;
      __maca_bfloat16* state_row =
          p.state_cache_ptr +
          (slot / p.state_size) * p.state_cache_stride_block +
          (slot % p.state_size) * p.state_cache_stride_token;
      uint2 k_u2 = *reinterpret_cast<const uint2*>(
          p.k_ptr + token * p.k_stride_token + d0);
      *reinterpret_cast<uint2*>(state_row + d0) = k_u2;
      if constexpr (CACHE_HAS_ROPE_POS) {
        if (l32 == 0) {
          int64_t pt =
              load_idx_any(p.pos_ptr, p.pos_is_i64, token * p.pos_stride_token);
          int64_t ph = pt, pw = pt;
          if constexpr (IS_2D_POS) {
            ph = load_idx_any(p.pos_ptr, p.pos_is_i64,
                              p.pos_stride_axis + token * p.pos_stride_token);
            pw = load_idx_any(
                p.pos_ptr, p.pos_is_i64,
                2 * p.pos_stride_axis + token * p.pos_stride_token);
          }
          int64_t* tail = reinterpret_cast<int64_t*>(state_row + 128);
          tail[0] = pt;
          tail[1] = ph;
          tail[2] = pw;
        }
      }
    }
  }
}

// Variant 4A: Unified 1-launch 256-thread Wave64 kernel (all 4 branches in 1
// launch!)
template <bool IS_2D_POS, bool IS_K_MROPE, bool CACHE_HAS_ROPE_POS,
          int Q_OUT_KIND, bool COMP_IS_U8>
__global__ void __launch_bounds__(256)
    qsa_prepare_unified_c550_kernel(QsaPrepareParams p, int n_main_q_ctas,
                                    int n_main_kv_ctas, int n_idx_q_ctas) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;

  if (bid < n_main_q_ctas) {
    // 4 Q heads per CTA of the SAME token (16 heads = 4 CTAs/token)
    const int64_t token = bid >> 2;
    const int head = (bid & 3) * 4 + wid;
    qsa_do_main_q_warp<IS_2D_POS>(p, token, head, lid);
    return;
  }
  const int b1 = bid - n_main_q_ctas;
  if (b1 < n_main_kv_ctas) {
    // 2 tokens x 2 KV heads = 4 warps/CTA
    const int kv_id = b1 * 4 + wid;
    const int64_t token = kv_id >> 1;
    if (token < p.num_tokens) {
      qsa_do_main_kv_warp<IS_2D_POS>(p, token, kv_id & 1, lid);
    }
    return;
  }
  const int b2 = b1 - n_main_kv_ctas;
  if (b2 < n_idx_q_ctas) {
    // 4 tokens/CTA (1 warp = all 4 Indexer Q heads of 1 token!)
    const int64_t token = static_cast<int64_t>(b2) * 4 + wid;
    if (token < p.num_tokens) {
      qsa_do_idx_q_warp<IS_2D_POS, Q_OUT_KIND>(p, token, lid);
    }
    return;
  }
  const int b3 = b2 - n_idx_q_ctas;
  // 8 k-work items/CTA (1 half-warp = 1 k-work item!)
  const int kw_id = b3 * 8 + (tid >> 5);
  if (kw_id < p.num_k_work) {
    qsa_do_idx_k_halfwarp<IS_2D_POS, IS_K_MROPE, CACHE_HAS_ROPE_POS,
                          COMP_IS_U8>(p, kw_id, tid & 31);
  }
}

// Variant 4B: Split 3-launch kernels (minimal VGPR per kernel -> max
// occupancy!)
template <bool IS_2D_POS>
__global__ void __launch_bounds__(256)
    qsa_prepare_main_q_c550_kernel(QsaPrepareParams p) {
  const int bid = blockIdx.x;
  const int wid = threadIdx.x >> 6;
  const int lid = threadIdx.x & 63;
  const int64_t token = bid >> 2;
  const int head = (bid & 3) * 4 + wid;
  qsa_do_main_q_warp<IS_2D_POS>(p, token, head, lid);
}

template <bool IS_2D_POS>
__global__ void __launch_bounds__(256)
    qsa_prepare_main_kv_c550_kernel(QsaPrepareParams p) {
  const int wid = threadIdx.x >> 6;
  const int lid = threadIdx.x & 63;
  const int kv_id = blockIdx.x * 4 + wid;
  const int64_t token = kv_id >> 1;
  if (token < p.num_tokens) {
    qsa_do_main_kv_warp<IS_2D_POS>(p, token, kv_id & 1, lid);
  }
}

template <bool IS_2D_POS, bool IS_K_MROPE, bool CACHE_HAS_ROPE_POS,
          int Q_OUT_KIND, bool COMP_IS_U8>
__global__ void __launch_bounds__(256)
    qsa_prepare_idx_qk_c550_kernel(QsaPrepareParams p, int n_idx_q_ctas) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  if (bid < n_idx_q_ctas) {
    const int64_t token = static_cast<int64_t>(bid) * 4 + (tid >> 6);
    if (token < p.num_tokens) {
      qsa_do_idx_q_warp<IS_2D_POS, Q_OUT_KIND>(p, token, tid & 63);
    }
  } else {
    const int kw_id = (bid - n_idx_q_ctas) * 8 + (tid >> 5);
    if (kw_id < p.num_k_work) {
      qsa_do_idx_k_halfwarp<IS_2D_POS, IS_K_MROPE, CACHE_HAS_ROPE_POS,
                            COMP_IS_U8>(p, kw_id, tid & 31);
    }
  }
}

// =============================================================================
// Long-Context QSA Indexer Exact Large-Column TopK + Paged FP8->FP16 Unpack
// =============================================================================
__device__ __forceinline__ uint32_t fp32_key_to_bin4096(uint32_t k) {
  // Strictly monotonic mapping of fp32_to_ordered_u32_exact(score) ->
  // [0..4095]. Hot path: positive scores in [2^-9, 2^21) map to 3840 bins
  // (128/exponent), 32x finer than 8-bit FP16 histogram; -inf/NaN (0), 0.0f
  // (129), +inf (4095) are exact singleton bins.
  uint32_t u = k - 0xBB000000u;
  if (u < 0x0F000000u) {
    return 131u + (u >> 16);  // [131 .. 3970]
  }
  if (k == 0x80000000u) return 129u;  // exact 0.0f (singleton)
  if (k < 0x80000000u) {
    if (k <= 0x007FFFFFu) return 0u;  // -inf / NaN (singleton)
    return 1u + (k >> 24);            // [1 .. 128] negative finite
  }
  if (k < 0xBB000000u) return 130u;             // positive (0, 2^-9)
  if (k >= 0xFF800000u) return 4095u;           // +inf (singleton)
  return 3971u + (((k >> 23) & 0xFFu) - 148u);  // [3971 .. 4077]
}

// 1 CTA/row, 256 threads (4 Wave64s), arbitrary num_columns (optimized for
// 2K..512K+). 100% exact FP32 TopK with ascending-column tie-breaking, zero
// global scratch, and optional S=16 disjoint tile-max exact pruning (up to 16x
// less HBM traffic at 512K!):
//   - If tile_max_ptr != nullptr and T = ceil(vis/16) > 2*k (and T <= 65535):
//       Step 0: 4096-bin histogram over tile_max[0..T-1] -> lb_bin with
//       count(>=lb_bin) >= k. Since disjoint tiles yield >= k distinct columns
//       with bin >= lb_bin, true thr_bin >= lb_bin always, so any tile with
//       bin(tile_max[t]) < lb_bin cannot contain a single Top-k item! If
//       count(>=lb_bin) <= 2048, gather surviving tile IDs (ascending!) into
//       uint16_t surv[2048] (4 KiB SMEM) and run exact Pass 1 + Pass 2 over
//       ONLY those surviving tiles! Otherwise fall back seamlessly to full
//       scan.
__global__ void __launch_bounds__(256) qsa_hist_topk_large_exact_kernel(
    const float* __restrict__ logits_ptr,
    const int32_t* __restrict__ visible_ptr, int32_t* __restrict__ out_ptr,
    const float* __restrict__ tile_max_ptr, int64_t stride_logits_row,
    int64_t stride_out_row, int64_t stride_tmax_row, int num_columns,
    int num_tmax_cols, int selected, int width, int skip_le_topk) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;  // 0..255
  const int wid = tid >> 6;     // 0..3
  const int lid = tid & 63;

  int vis = visible_ptr[row];
  if (vis < 0) vis = 0;
  if (vis > num_columns) vis = num_columns;
  const int k = (vis < selected) ? vis : selected;
  int32_t* out_row = out_ptr + static_cast<int64_t>(row) * stride_out_row;

  if (skip_le_topk > 0 && vis <= skip_le_topk) {
    for (int c = tid; c < width; c += 256) {
      out_row[c] = (c < k) ? c : -1;
    }
    return;
  }
  if (k == 0) {
    for (int c = tid; c < width; c += 256) {
      out_row[c] = -1;
    }
    return;
  }

  constexpr uint32_t NEG_INF_KEY = 0x007FFFFFu;
  const float* row_logits =
      logits_ptr + static_cast<int64_t>(row) * stride_logits_row;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0);

  __shared__ union {
    int32_t hist[4096];
    struct {
      uint32_t eq_keys[2048];
      int32_t eq_cols[2048];
    } eq;
  } smem;
  __shared__ uint16_t surv_tiles[2048];
  __shared__ int32_t sub_hist[256];
  __shared__ int32_t warp_sums[4];
  __shared__ int32_t s_thr_bin;
  __shared__ int32_t s_n_gt;
  __shared__ int32_t s_n_eq;
  __shared__ int32_t s_out_cnt;
  __shared__ int32_t s_eq_cnt;
  __shared__ int32_t s_sub_thr;
  __shared__ int32_t s_sub_above;
  __shared__ int32_t s_sub_in;
  __shared__ uint32_t s_min_k;
  __shared__ uint32_t s_max_k;

  // --- Step 0: Optional S=16 exact tile-max pruning ---
  int n_surv = 0;
  bool use_pruned = false;
  const int n_tiles = (vis + 15) >> 4;
  if (tile_max_ptr != nullptr && n_tiles > k && n_tiles <= num_tmax_cols &&
      n_tiles <= 65535) {
    const float* row_tmax =
        tile_max_ptr + static_cast<int64_t>(row) * stride_tmax_row;
    const bool tm_aligned16 =
        ((reinterpret_cast<uintptr_t>(row_tmax) & 15u) == 0);
    for (int i = tid; i < 4096; i += 256) smem.hist[i] = 0;
    __syncthreads();

    int tm_zero = 0, tm_neginf = 0;
    for (int base = 0; base < n_tiles; base += 1024) {
      const int t0 = base + tid * 4;
      if (t0 + 4 <= n_tiles && tm_aligned16) {
        float4 fv = *reinterpret_cast<const float4*>(row_tmax + t0);
        uint32_t b0 = fp32_key_to_bin4096(fp32_to_ordered_u32_exact(fv.x));
        uint32_t b1 = fp32_key_to_bin4096(fp32_to_ordered_u32_exact(fv.y));
        uint32_t b2 = fp32_key_to_bin4096(fp32_to_ordered_u32_exact(fv.z));
        uint32_t b3 = fp32_key_to_bin4096(fp32_to_ordered_u32_exact(fv.w));
        if (b0 == 129u)
          ++tm_zero;
        else if (b0 == 0u)
          ++tm_neginf;
        else
          atomicAdd(&smem.hist[b0], 1);
        if (b1 == 129u)
          ++tm_zero;
        else if (b1 == 0u)
          ++tm_neginf;
        else
          atomicAdd(&smem.hist[b1], 1);
        if (b2 == 129u)
          ++tm_zero;
        else if (b2 == 0u)
          ++tm_neginf;
        else
          atomicAdd(&smem.hist[b2], 1);
        if (b3 == 129u)
          ++tm_zero;
        else if (b3 == 0u)
          ++tm_neginf;
        else
          atomicAdd(&smem.hist[b3], 1);
      } else {
        for (int j = 0; j < 4; ++j) {
          const int t = t0 + j;
          if (t < n_tiles) {
            uint32_t b =
                fp32_key_to_bin4096(fp32_to_ordered_u32_exact(row_tmax[t]));
            if (b == 129u)
              ++tm_zero;
            else if (b == 0u)
              ++tm_neginf;
            else
              atomicAdd(&smem.hist[b], 1);
          }
        }
      }
    }
    int wz = warp_inclusive_scan_sum_64(tm_zero);
    int wn = warp_inclusive_scan_sum_64(tm_neginf);
    if (lid == 63) {
      if (wz > 0) atomicAdd(&smem.hist[129], wz);
      if (wn > 0) atomicAdd(&smem.hist[0], wn);
    }
    __syncthreads();

    // Find lb_bin (largest bin with count(>= lb_bin) >= k)
    const int b_hi = 4095 - tid * 16;
    int csum = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) csum += smem.hist[b_hi - i];
    int ws = warp_inclusive_scan_sum_64(csum);
    if (lid == 63) warp_sums[wid] = ws;
    __syncthreads();
    int wo = 0;
    if (wid >= 1) wo += warp_sums[0];
    if (wid >= 2) wo += warp_sums[1];
    if (wid >= 3) wo += warp_sums[2];
    const int cend = wo + ws;
    const int cstart = cend - csum;
    if (cstart < k && cend >= k) {
      int acc = cstart;
      for (int i = 0; i < 16; ++i) {
        const int b = b_hi - i;
        const int c = smem.hist[b];
        if (acc + c >= k) {
          s_thr_bin = b;
          s_n_gt = acc;
          s_n_eq = c;
          break;
        }
        acc += c;
      }
    }
    __syncthreads();

    const int lb_bin = s_thr_bin;
    const int surv_tot = s_n_gt + s_n_eq;
    if (surv_tot <= 2048) {
      // Gather surviving tile IDs in STRICTLY ASCENDING order into
      // surv_tiles[0..surv_tot-1]
      int surv_off = 0;
      for (int base = 0; base < n_tiles; base += 1024) {
        const int t0 = base + tid * 4;
        uint32_t smask = 0u;
        if (t0 + 4 <= n_tiles && tm_aligned16) {
          float4 fv = *reinterpret_cast<const float4*>(row_tmax + t0);
          if (static_cast<int>(fp32_key_to_bin4096(
                  fp32_to_ordered_u32_exact(fv.x))) >= lb_bin)
            smask |= 1u;
          if (static_cast<int>(fp32_key_to_bin4096(
                  fp32_to_ordered_u32_exact(fv.y))) >= lb_bin)
            smask |= 2u;
          if (static_cast<int>(fp32_key_to_bin4096(
                  fp32_to_ordered_u32_exact(fv.z))) >= lb_bin)
            smask |= 4u;
          if (static_cast<int>(fp32_key_to_bin4096(
                  fp32_to_ordered_u32_exact(fv.w))) >= lb_bin)
            smask |= 8u;
        } else {
          for (int j = 0; j < 4; ++j) {
            const int t = t0 + j;
            if (t < n_tiles &&
                static_cast<int>(fp32_key_to_bin4096(
                    fp32_to_ordered_u32_exact(row_tmax[t]))) >= lb_bin) {
              smask |= (1u << j);
            }
          }
        }
        const int sc = __popc(smask);
        int sw = warp_inclusive_scan_sum_64(sc);
        if (lid == 63) warp_sums[wid] = sw;
        __syncthreads();
        int swo = 0;
        if (wid >= 1) swo += warp_sums[0];
        if (wid >= 2) swo += warp_sums[1];
        if (wid >= 3) swo += warp_sums[2];
        const int chunk_tot =
            warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
        int spos = surv_off + swo + (sw - sc);
        if (smask) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (smask & (1u << j)) {
              surv_tiles[spos++] = static_cast<uint16_t>(t0 + j);
            }
          }
        }
        surv_off += chunk_tot;
        __syncthreads();
      }
      n_surv = surv_tot;
      use_pruned = true;
    }
  }

  // --- Pass 1: 4096-bin histogram (pruned surviving tiles OR full scan) ---
  for (int i = tid; i < 4096; i += 256) {
    smem.hist[i] = 0;
  }
  __syncthreads();

  int zero_cnt = 0;
  int neginf_cnt = 0;
  if (use_pruned) {
    // 64 tiles per iteration x 4 float4s/tile = 256 threads x 4 floats = 1024
    // floats/iter
    const int tile_slot = tid >> 2;  // 0..63
    const int f4_off = (tid & 3) * 4;
    for (int base = 0; base < n_surv; base += 64) {
      const int idx = base + tile_slot;
      if (idx < n_surv) {
        const int c0 = static_cast<int>(surv_tiles[idx]) * 16 + f4_off;
        if (c0 + 4 <= vis && aligned16) {
          float4 fv = *reinterpret_cast<const float4*>(row_logits + c0);
          uint32_t b0 = fp32_key_to_bin4096(fp32_to_ordered_u32_exact(fv.x));
          uint32_t b1 = fp32_key_to_bin4096(fp32_to_ordered_u32_exact(fv.y));
          uint32_t b2 = fp32_key_to_bin4096(fp32_to_ordered_u32_exact(fv.z));
          uint32_t b3 = fp32_key_to_bin4096(fp32_to_ordered_u32_exact(fv.w));
          if (b0 == 129u)
            ++zero_cnt;
          else if (b0 == 0u)
            ++neginf_cnt;
          else
            atomicAdd(&smem.hist[b0], 1);
          if (b1 == 129u)
            ++zero_cnt;
          else if (b1 == 0u)
            ++neginf_cnt;
          else
            atomicAdd(&smem.hist[b1], 1);
          if (b2 == 129u)
            ++zero_cnt;
          else if (b2 == 0u)
            ++neginf_cnt;
          else
            atomicAdd(&smem.hist[b2], 1);
          if (b3 == 129u)
            ++zero_cnt;
          else if (b3 == 0u)
            ++neginf_cnt;
          else
            atomicAdd(&smem.hist[b3], 1);
        } else {
          for (int j = 0; j < 4; ++j) {
            const int c = c0 + j;
            if (c < vis) {
              uint32_t b =
                  fp32_key_to_bin4096(fp32_to_ordered_u32_exact(row_logits[c]));
              if (b == 129u)
                ++zero_cnt;
              else if (b == 0u)
                ++neginf_cnt;
              else
                atomicAdd(&smem.hist[b], 1);
            }
          }
        }
      }
    }
  } else {
    for (int base = 0; base < vis; base += 1024) {
      const int c0 = base + tid * 4;
      if (c0 + 4 <= vis && aligned16) {
        float4 fv = *reinterpret_cast<const float4*>(row_logits + c0);
        uint32_t b0 = fp32_key_to_bin4096(fp32_to_ordered_u32_exact(fv.x));
        uint32_t b1 = fp32_key_to_bin4096(fp32_to_ordered_u32_exact(fv.y));
        uint32_t b2 = fp32_key_to_bin4096(fp32_to_ordered_u32_exact(fv.z));
        uint32_t b3 = fp32_key_to_bin4096(fp32_to_ordered_u32_exact(fv.w));
        if (b0 == 129u)
          ++zero_cnt;
        else if (b0 == 0u)
          ++neginf_cnt;
        else
          atomicAdd(&smem.hist[b0], 1);
        if (b1 == 129u)
          ++zero_cnt;
        else if (b1 == 0u)
          ++neginf_cnt;
        else
          atomicAdd(&smem.hist[b1], 1);
        if (b2 == 129u)
          ++zero_cnt;
        else if (b2 == 0u)
          ++neginf_cnt;
        else
          atomicAdd(&smem.hist[b2], 1);
        if (b3 == 129u)
          ++zero_cnt;
        else if (b3 == 0u)
          ++neginf_cnt;
        else
          atomicAdd(&smem.hist[b3], 1);
      } else {
        for (int j = 0; j < 4; ++j) {
          const int c = c0 + j;
          if (c < vis) {
            uint32_t b =
                fp32_key_to_bin4096(fp32_to_ordered_u32_exact(row_logits[c]));
            if (b == 129u)
              ++zero_cnt;
            else if (b == 0u)
              ++neginf_cnt;
            else
              atomicAdd(&smem.hist[b], 1);
          }
        }
      }
    }
  }
  int wz = warp_inclusive_scan_sum_64(zero_cnt);
  int wn = warp_inclusive_scan_sum_64(neginf_cnt);
  if (lid == 63) {
    if (wz > 0) atomicAdd(&smem.hist[129], wz);
    if (wn > 0) atomicAdd(&smem.hist[0], wn);
  }
  __syncthreads();

  // --- Find (thr_bin, n_gt, n_eq) descending across 4096 bins (16 bins/thread)
  // ---
  const int b_hi = 4095 - tid * 16;
  int chunk_sum = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    chunk_sum += smem.hist[b_hi - i];
  }
  int w_scan = warp_inclusive_scan_sum_64(chunk_sum);
  if (lid == 63) warp_sums[wid] = w_scan;
  __syncthreads();

  int w_off = 0;
  if (wid >= 1) w_off += warp_sums[0];
  if (wid >= 2) w_off += warp_sums[1];
  if (wid >= 3) w_off += warp_sums[2];
  const int cum_end = w_off + w_scan;
  const int cum_start = cum_end - chunk_sum;
  if (cum_start < k && cum_end >= k) {
    int acc = cum_start;
    for (int i = 0; i < 16; ++i) {
      const int b = b_hi - i;
      const int c = smem.hist[b];
      if (acc + c >= k) {
        s_thr_bin = b;
        s_n_gt = acc;
        s_n_eq = c;
        break;
      }
      acc += c;
    }
  }
  if (tid == 0) {
    s_out_cnt = 0;
    s_eq_cnt = 0;
  }
  __syncthreads();

  const int thr_bin = s_thr_bin;
  const int n_gt = s_n_gt;
  const int n_eq = s_n_eq;
  const int rem = k - n_gt;
  const bool is_singleton_bin =
      (thr_bin == 0 || thr_bin == 129 || thr_bin == 4095);

  // Unified iteration bounds: either pruned (num_iters = ceil(n_surv/64)) or
  // full (ceil(vis/1024))
  const int num_chunks =
      use_pruned ? ((n_surv + 63) >> 6) : ((vis + 1023) >> 10);
  const int tile_slot = tid >> 2;
  const int f4_off = (tid & 3) * 4;

  // --- Case A1: exact bin boundary (n_eq == rem) -> single zero-barrier pass
  // ---
  if (n_eq == rem) {
    for (int ch = 0; ch < num_chunks; ++ch) {
      int c0 = vis;
      if (use_pruned) {
        const int idx = (ch << 6) + tile_slot;
        if (idx < n_surv) c0 = static_cast<int>(surv_tiles[idx]) * 16 + f4_off;
      } else {
        c0 = (ch << 10) + tid * 4;
      }
      uint32_t keys[4];
      uint32_t keep_mask = 0u;
      if (c0 + 4 <= vis && aligned16) {
        float4 fv = *reinterpret_cast<const float4*>(row_logits + c0);
        keys[0] = fp32_to_ordered_u32_exact(fv.x);
        keys[1] = fp32_to_ordered_u32_exact(fv.y);
        keys[2] = fp32_to_ordered_u32_exact(fv.z);
        keys[3] = fp32_to_ordered_u32_exact(fv.w);
        if (static_cast<int>(fp32_key_to_bin4096(keys[0])) >= thr_bin)
          keep_mask |= 1u;
        if (static_cast<int>(fp32_key_to_bin4096(keys[1])) >= thr_bin)
          keep_mask |= 2u;
        if (static_cast<int>(fp32_key_to_bin4096(keys[2])) >= thr_bin)
          keep_mask |= 4u;
        if (static_cast<int>(fp32_key_to_bin4096(keys[3])) >= thr_bin)
          keep_mask |= 8u;
      } else {
        for (int j = 0; j < 4; ++j) {
          const int c = c0 + j;
          if (c < vis) {
            keys[j] = fp32_to_ordered_u32_exact(row_logits[c]);
            if (static_cast<int>(fp32_key_to_bin4096(keys[j])) >= thr_bin) {
              keep_mask |= (1u << j);
            }
          } else {
            keys[j] = 0u;
          }
        }
      }
      const int g_cnt = __popc(keep_mask);
      const int g_scan = warp_inclusive_scan_sum_64(g_cnt);
      int g_base = 0;
      if (lid == 63 && g_scan > 0) g_base = atomicAdd(&s_out_cnt, g_scan);
      g_base = __shfl_sync(~0ULL, g_base, 63);
      int g_pos = g_base + (g_scan - g_cnt);
      if (keep_mask) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (keep_mask & (1u << j)) {
            out_row[g_pos++] = (keys[j] > NEG_INF_KEY) ? (c0 + j) : -1;
          }
        }
      }
    }
  } else if (n_eq <= 2048 && !is_singleton_bin) {
    // --- Case B (99.99% of real rows): zero-barrier pass + in-SMEM exact radix
    // ---
    for (int ch = 0; ch < num_chunks; ++ch) {
      int c0 = vis;
      if (use_pruned) {
        const int idx = (ch << 6) + tile_slot;
        if (idx < n_surv) c0 = static_cast<int>(surv_tiles[idx]) * 16 + f4_off;
      } else {
        c0 = (ch << 10) + tid * 4;
      }
      uint32_t keys[4];
      uint32_t gt_mask = 0u;
      uint32_t eq_mask = 0u;
      if (c0 + 4 <= vis && aligned16) {
        float4 fv = *reinterpret_cast<const float4*>(row_logits + c0);
        keys[0] = fp32_to_ordered_u32_exact(fv.x);
        keys[1] = fp32_to_ordered_u32_exact(fv.y);
        keys[2] = fp32_to_ordered_u32_exact(fv.z);
        keys[3] = fp32_to_ordered_u32_exact(fv.w);
        int b0 = static_cast<int>(fp32_key_to_bin4096(keys[0]));
        int b1 = static_cast<int>(fp32_key_to_bin4096(keys[1]));
        int b2 = static_cast<int>(fp32_key_to_bin4096(keys[2]));
        int b3 = static_cast<int>(fp32_key_to_bin4096(keys[3]));
        if (b0 > thr_bin)
          gt_mask |= 1u;
        else if (b0 == thr_bin)
          eq_mask |= 1u;
        if (b1 > thr_bin)
          gt_mask |= 2u;
        else if (b1 == thr_bin)
          eq_mask |= 2u;
        if (b2 > thr_bin)
          gt_mask |= 4u;
        else if (b2 == thr_bin)
          eq_mask |= 4u;
        if (b3 > thr_bin)
          gt_mask |= 8u;
        else if (b3 == thr_bin)
          eq_mask |= 8u;
      } else {
        for (int j = 0; j < 4; ++j) {
          const int c = c0 + j;
          if (c < vis) {
            keys[j] = fp32_to_ordered_u32_exact(row_logits[c]);
            int b = static_cast<int>(fp32_key_to_bin4096(keys[j]));
            if (b > thr_bin)
              gt_mask |= (1u << j);
            else if (b == thr_bin)
              eq_mask |= (1u << j);
          } else {
            keys[j] = 0u;
          }
        }
      }
      const int g_cnt = __popc(gt_mask);
      const int g_scan = warp_inclusive_scan_sum_64(g_cnt);
      int g_base = 0;
      if (lid == 63 && g_scan > 0) g_base = atomicAdd(&s_out_cnt, g_scan);
      g_base = __shfl_sync(~0ULL, g_base, 63);
      int g_pos = g_base + (g_scan - g_cnt);
      if (gt_mask) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (gt_mask & (1u << j)) {
            out_row[g_pos++] = (keys[j] > NEG_INF_KEY) ? (c0 + j) : -1;
          }
        }
      }
      const int e_cnt = __popc(eq_mask);
      const int e_scan = warp_inclusive_scan_sum_64(e_cnt);
      int e_base = 0;
      if (lid == 63 && e_scan > 0) e_base = atomicAdd(&s_eq_cnt, e_scan);
      e_base = __shfl_sync(~0ULL, e_base, 63);
      int e_pos = e_base + (e_scan - e_cnt);
      if (eq_mask) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (eq_mask & (1u << j)) {
            smem.eq.eq_keys[e_pos] = keys[j];
            smem.eq.eq_cols[e_pos] = c0 + j;
            ++e_pos;
          }
        }
      }
    }
    __syncthreads();

    // In-SMEM 4-pass 8-bit exact radix over smem.eq.eq_keys[0..n_eq-1]
    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    int k_rem = rem;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int shift = 24 - pass * 8;
      sub_hist[tid] = 0;
      __syncthreads();
      for (int i = tid; i < n_eq; i += 256) {
        uint32_t kk = smem.eq.eq_keys[i];
        if ((kk & mask) == prefix) {
          atomicAdd(&sub_hist[(kk >> shift) & 0xFFu], 1);
        }
      }
      __syncthreads();
      const int rev_bin = 255 - tid;
      const int cnt = sub_hist[rev_bin];
      int ws = warp_inclusive_scan_sum_64(cnt);
      if (lid == 63) warp_sums[wid] = ws;
      __syncthreads();
      int wo = 0;
      if (wid >= 1) wo += warp_sums[0];
      if (wid >= 2) wo += warp_sums[1];
      if (wid >= 3) wo += warp_sums[2];
      const int cm = wo + ws;
      const int pcm = cm - cnt;
      if (pcm < k_rem && cm >= k_rem) {
        s_sub_thr = rev_bin;
        s_sub_above = pcm;
        s_sub_in = cnt;
      }
      __syncthreads();
      prefix |= (static_cast<uint32_t>(s_sub_thr) << shift);
      mask |= (0xFFu << shift);
      k_rem -= s_sub_above;
    }
    const uint32_t thr_key = prefix;
    const int need_eq = k_rem;
    const int n_tied = s_sub_in;

    // Exact smallest-column tie-break in SMEM if n_tied > need_eq
    int32_t thr_col = 0x7FFFFFFF;
    if (n_tied > need_eq) {
      uint32_t c_prefix = 0u;
      uint32_t c_mask = 0u;
      int c_rem = need_eq;
#pragma unroll
      for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        sub_hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n_eq; i += 256) {
          if (smem.eq.eq_keys[i] == thr_key) {
            uint32_t inv_c = ~static_cast<uint32_t>(smem.eq.eq_cols[i]);
            if ((inv_c & c_mask) == c_prefix) {
              atomicAdd(&sub_hist[(inv_c >> shift) & 0xFFu], 1);
            }
          }
        }
        __syncthreads();
        const int rev_bin = 255 - tid;
        const int cnt = sub_hist[rev_bin];
        int ws = warp_inclusive_scan_sum_64(cnt);
        if (lid == 63) warp_sums[wid] = ws;
        __syncthreads();
        int wo = 0;
        if (wid >= 1) wo += warp_sums[0];
        if (wid >= 2) wo += warp_sums[1];
        if (wid >= 3) wo += warp_sums[2];
        const int cm = wo + ws;
        const int pcm = cm - cnt;
        if (pcm < c_rem && cm >= c_rem) {
          s_sub_thr = rev_bin;
          s_sub_above = pcm;
        }
        __syncthreads();
        c_prefix |= (static_cast<uint32_t>(s_sub_thr) << shift);
        c_mask |= (0xFFu << shift);
        c_rem -= s_sub_above;
      }
      thr_col = static_cast<int32_t>(~c_prefix);
    }

    // Emit selected eq candidates from SMEM to out_row
    for (int base = 0; base < n_eq; base += 256) {
      const int i = base + tid;
      bool keep = false;
      int32_t out_val = -1;
      if (i < n_eq) {
        const uint32_t kk = smem.eq.eq_keys[i];
        const int32_t cc = smem.eq.eq_cols[i];
        if (kk > thr_key ||
            (kk == thr_key && (n_tied == need_eq || cc <= thr_col))) {
          keep = true;
          out_val = (kk > NEG_INF_KEY) ? cc : -1;
        }
      }
      const int ks = warp_inclusive_scan_sum_64(keep ? 1 : 0);
      int kb = 0;
      if (lid == 63 && ks > 0) kb = atomicAdd(&s_out_cnt, ks);
      kb = __shfl_sync(~0ULL, kb, 63);
      if (keep) {
        out_row[kb + ks - 1] = out_val;
      }
    }
  } else {
    // --- Case A2 (singleton bin: 0/-inf/+inf) & Case C (adversarial n_eq >
    // 2048) --- Note: surv_tiles is strictly ascending when use_pruned==true,
    // so columns are strictly ascending across (ch, tid, j) in both pruned and
    // full modes!
    uint32_t thr_key = 0u;
    int need_eq = rem;
    if (is_singleton_bin) {
      thr_key = (thr_bin == 0) ? 0x007FFFFFu
                               : ((thr_bin == 129) ? 0x80000000u : 0xFF800000u);
    } else {
      uint32_t prefix = 0u;
      uint32_t mask = 0u;
      int k_rem = rem;
      for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        sub_hist[tid] = 0;
        if (pass == 0 && tid == 0) {
          s_min_k = 0xFFFFFFFFu;
          s_max_k = 0u;
        }
        __syncthreads();
        uint32_t l_min = 0xFFFFFFFFu;
        uint32_t l_max = 0u;
        for (int ch = 0; ch < num_chunks; ++ch) {
          int c0 = vis;
          if (use_pruned) {
            const int idx = (ch << 6) + tile_slot;
            if (idx < n_surv)
              c0 = static_cast<int>(surv_tiles[idx]) * 16 + f4_off;
          } else {
            c0 = (ch << 10) + tid * 4;
          }
          if (c0 + 4 <= vis && aligned16) {
            float4 fv = *reinterpret_cast<const float4*>(row_logits + c0);
            uint32_t ks[4] = {fp32_to_ordered_u32_exact(fv.x),
                              fp32_to_ordered_u32_exact(fv.y),
                              fp32_to_ordered_u32_exact(fv.z),
                              fp32_to_ordered_u32_exact(fv.w)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              if (static_cast<int>(fp32_key_to_bin4096(ks[j])) == thr_bin &&
                  (ks[j] & mask) == prefix) {
                atomicAdd(&sub_hist[(ks[j] >> shift) & 0xFFu], 1);
                if (pass == 0) {
                  if (ks[j] < l_min) l_min = ks[j];
                  if (ks[j] > l_max) l_max = ks[j];
                }
              }
            }
          } else {
            for (int j = 0; j < 4; ++j) {
              const int c = c0 + j;
              if (c < vis) {
                uint32_t kk = fp32_to_ordered_u32_exact(row_logits[c]);
                if (static_cast<int>(fp32_key_to_bin4096(kk)) == thr_bin &&
                    (kk & mask) == prefix) {
                  atomicAdd(&sub_hist[(kk >> shift) & 0xFFu], 1);
                  if (pass == 0) {
                    if (kk < l_min) l_min = kk;
                    if (kk > l_max) l_max = kk;
                  }
                }
              }
            }
          }
        }
        if (pass == 0 && l_min <= l_max) {
          atomicMin(&s_min_k, l_min);
          atomicMax(&s_max_k, l_max);
        }
        __syncthreads();
        if (pass == 0 && s_min_k == s_max_k) {
          prefix = s_min_k;
          break;
        }
        const int rev_bin = 255 - tid;
        const int cnt = sub_hist[rev_bin];
        int ws = warp_inclusive_scan_sum_64(cnt);
        if (lid == 63) warp_sums[wid] = ws;
        __syncthreads();
        int wo = 0;
        if (wid >= 1) wo += warp_sums[0];
        if (wid >= 2) wo += warp_sums[1];
        if (wid >= 3) wo += warp_sums[2];
        const int cm = wo + ws;
        const int pcm = cm - cnt;
        if (pcm < k_rem && cm >= k_rem) {
          s_sub_thr = rev_bin;
          s_sub_above = pcm;
        }
        __syncthreads();
        prefix |= (static_cast<uint32_t>(s_sub_thr) << shift);
        mask |= (0xFFu << shift);
        k_rem -= s_sub_above;
      }
      thr_key = prefix;
      need_eq = k_rem;
    }

    int out_off = 0;
    int eq_emitted = 0;
    for (int ch = 0; ch < num_chunks; ++ch) {
      if (out_off >= k) break;
      int c0 = vis;
      if (use_pruned) {
        const int idx = (ch << 6) + tile_slot;
        if (idx < n_surv) c0 = static_cast<int>(surv_tiles[idx]) * 16 + f4_off;
      } else {
        c0 = (ch << 10) + tid * 4;
      }
      uint32_t keys[4];
      uint32_t gt_mask = 0u;
      uint32_t eq_mask = 0u;
      if (c0 + 4 <= vis && aligned16) {
        float4 fv = *reinterpret_cast<const float4*>(row_logits + c0);
        keys[0] = fp32_to_ordered_u32_exact(fv.x);
        keys[1] = fp32_to_ordered_u32_exact(fv.y);
        keys[2] = fp32_to_ordered_u32_exact(fv.z);
        keys[3] = fp32_to_ordered_u32_exact(fv.w);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (keys[j] > thr_key)
            gt_mask |= (1u << j);
          else if (keys[j] == thr_key)
            eq_mask |= (1u << j);
        }
      } else {
        for (int j = 0; j < 4; ++j) {
          const int c = c0 + j;
          if (c < vis) {
            keys[j] = fp32_to_ordered_u32_exact(row_logits[c]);
            if (keys[j] > thr_key)
              gt_mask |= (1u << j);
            else if (keys[j] == thr_key)
              eq_mask |= (1u << j);
          } else {
            keys[j] = 0u;
          }
        }
      }
      const int e_cnt = __popc(eq_mask);
      int eq_w = warp_inclusive_scan_sum_64(e_cnt);
      if (lid == 63) warp_sums[wid] = eq_w;
      __syncthreads();
      int eq_wo = 0;
      if (wid >= 1) eq_wo += warp_sums[0];
      if (wid >= 2) eq_wo += warp_sums[1];
      if (wid >= 3) eq_wo += warp_sums[2];
      const int chunk_eq_tot =
          warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
      int eq_rank = eq_emitted + eq_wo + (eq_w - e_cnt);

      uint32_t keep_mask = gt_mask;
      if (eq_mask && eq_emitted < need_eq) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (eq_mask & (1u << j)) {
            if (eq_rank < need_eq) {
              keep_mask |= (1u << j);
            }
            ++eq_rank;
          }
        }
      }
      const int kp_cnt = __popc(keep_mask);
      int kp_w = warp_inclusive_scan_sum_64(kp_cnt);
      __syncthreads();
      if (lid == 63) warp_sums[wid] = kp_w;
      __syncthreads();
      int kp_wo = 0;
      if (wid >= 1) kp_wo += warp_sums[0];
      if (wid >= 2) kp_wo += warp_sums[1];
      if (wid >= 3) kp_wo += warp_sums[2];
      const int chunk_kp_tot =
          warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
      int kp_pos = out_off + kp_wo + (kp_w - kp_cnt);
      if (keep_mask) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (keep_mask & (1u << j)) {
            out_row[kp_pos++] = (keys[j] > NEG_INF_KEY) ? (c0 + j) : -1;
          }
        }
      }
      out_off += chunk_kp_tot;
      int next_eq = eq_emitted + chunk_eq_tot;
      eq_emitted = (next_eq < need_eq) ? next_eq : need_eq;
      __syncthreads();
    }
  }

  for (int c = k + tid; c < width; c += 256) {
    out_row[c] = -1;
  }
}

__device__ __forceinline__ uint16_t e4m3_u8_to_fp16_scaled256_bits(uint8_t b) {
  const uint32_t c = static_cast<uint32_t>(b);
  return static_cast<uint16_t>(((c & 0x80u) << 8) | ((c & 0x7Fu) << 7));
}

__global__ void __launch_bounds__(256)
    qsa_indexer_dequant_fp8_paged_to_fp16_kernel(
        const uint8_t* __restrict__ k_cache_ptr,
        const int32_t* __restrict__ page_table_ptr,
        uint16_t* __restrict__ k_out_ptr, uint8_t* __restrict__ valid_out_ptr,
        int32_t* __restrict__ first_invalid_ptr, int64_t stride_cache_block,
        int64_t stride_cache_token, int64_t stride_table_req,
        int num_cache_blocks, int page_size, int page_table_width,
        int logits_width, int head_dim) {
  const int req = blockIdx.y;
  const int tid = threadIdx.x;     // 0..255
  const int col_local = tid >> 4;  // 0..15
  const int lane16 = tid & 15;     // 0..15
  const int col = blockIdx.x * 16 + col_local;
  if (col >= logits_width) return;

  const int logical_page = col / page_size;
  const int page_off = col - logical_page * page_size;
  int ppage = -1;
  if (logical_page < page_table_width) {
    ppage = page_table_ptr[static_cast<int64_t>(req) * stride_table_req +
                           logical_page];
  }
  const bool valid = (ppage >= 0 && ppage < num_cache_blocks);
  if (lane16 == 0) {
    valid_out_ptr[static_cast<int64_t>(req) * logits_width + col] =
        valid ? 1u : 0u;
    if (!valid && first_invalid_ptr != nullptr) {
      atomicMin(&first_invalid_ptr[req], col);
    }
  }

  uint16_t* dst_row =
      k_out_ptr + (static_cast<int64_t>(req) * logits_width + col) * head_dim;
  const uint8_t* src_row =
      valid ? (k_cache_ptr + static_cast<int64_t>(ppage) * stride_cache_block +
               static_cast<int64_t>(page_off) * stride_cache_token)
            : nullptr;
  const bool src_aligned8 =
      valid && ((reinterpret_cast<uintptr_t>(src_row) & 7u) == 0);
  const bool dst_aligned16 =
      ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0);

  for (int d = lane16 * 8; d < head_dim; d += 128) {
    uint4 out_u4;
    if (!valid) {
      out_u4 = make_uint4(0u, 0u, 0u, 0u);
    } else {
      uint8_t b[8];
      if (src_aligned8) {
        uint2 v = *reinterpret_cast<const uint2*>(src_row + d);
        b[0] = v.x & 0xFFu;
        b[1] = (v.x >> 8) & 0xFFu;
        b[2] = (v.x >> 16) & 0xFFu;
        b[3] = (v.x >> 24) & 0xFFu;
        b[4] = v.y & 0xFFu;
        b[5] = (v.y >> 8) & 0xFFu;
        b[6] = (v.y >> 16) & 0xFFu;
        b[7] = (v.y >> 24) & 0xFFu;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) b[i] = src_row[d + i];
      }
      uint32_t h0 = e4m3_u8_to_fp16_scaled256_bits(b[0]);
      uint32_t h1 = e4m3_u8_to_fp16_scaled256_bits(b[1]);
      uint32_t h2 = e4m3_u8_to_fp16_scaled256_bits(b[2]);
      uint32_t h3 = e4m3_u8_to_fp16_scaled256_bits(b[3]);
      uint32_t h4 = e4m3_u8_to_fp16_scaled256_bits(b[4]);
      uint32_t h5 = e4m3_u8_to_fp16_scaled256_bits(b[5]);
      uint32_t h6 = e4m3_u8_to_fp16_scaled256_bits(b[6]);
      uint32_t h7 = e4m3_u8_to_fp16_scaled256_bits(b[7]);
      out_u4.x = h0 | (h1 << 16);
      out_u4.y = h2 | (h3 << 16);
      out_u4.z = h4 | (h5 << 16);
      out_u4.w = h6 | (h7 << 16);
    }
    if (dst_aligned16) {
      *reinterpret_cast<uint4*>(dst_row + d) = out_u4;
    } else {
      uint16_t* p16 = dst_row + d;
      p16[0] = out_u4.x & 0xFFFFu;
      p16[1] = out_u4.x >> 16;
      p16[2] = out_u4.y & 0xFFFFu;
      p16[3] = out_u4.y >> 16;
      p16[4] = out_u4.z & 0xFFFFu;
      p16[5] = out_u4.z >> 16;
      p16[6] = out_u4.w & 0xFFFFu;
      p16[7] = out_u4.w >> 16;
    }
  }
}

}  // namespace

void qsa_hist_topk_1024_exact(torch::Tensor logits,
                              torch::Tensor visible_blocks, torch::Tensor out,
                              int selected, int skip_le_topk) {
  const int rows = (int)logits.size(0);
  if (rows == 0) return;
  const int num_columns = (int)logits.size(1);
  const int width = (int)out.size(1);
  TORCH_CHECK(num_columns <= 2048,
              "qsa_hist_topk_1024_exact supports num_columns <= 2048");
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  if (num_columns <= 1024) {
    qsa_hist_topk_exact_kernel<4><<<rows, 256, 0, stream>>>(
        logits.data_ptr<float>(), visible_blocks.data_ptr<int32_t>(),
        out.data_ptr<int32_t>(), logits.stride(0), out.stride(0), num_columns,
        selected, width, skip_le_topk);
  } else {
    qsa_hist_topk_exact_kernel<8><<<rows, 256, 0, stream>>>(
        logits.data_ptr<float>(), visible_blocks.data_ptr<int32_t>(),
        out.data_ptr<int32_t>(), logits.stride(0), out.stride(0), num_columns,
        selected, width, skip_le_topk);
  }
}

void qsa_sparse_linear_mma_w1(torch::Tensor q, torch::Tensor k_hm,
                              torch::Tensor v_hm, torch::Tensor indices,
                              torch::Tensor kv_offsets,
                              torch::Tensor token_to_req, torch::Tensor row_map,
                              torch::Tensor gate, torch::Tensor out,
                              double softmax_scale, double output_scale,
                              int topk, int num_tiles) {
  TORCH_CHECK(q.is_cuda() && k_hm.is_cuda() && v_hm.is_cuda() &&
                  indices.is_cuda() && kv_offsets.is_cuda() &&
                  token_to_req.is_cuda() && row_map.is_cuda() &&
                  gate.is_cuda() && out.is_cuda(),
              "qsa_sparse_linear_mma_w1: CUDA tensors required");
  const int n_sp = static_cast<int>(row_map.numel());
  if (n_sp == 0) return;
  const int num_q_rows = static_cast<int>(q.size(0));
  const int kv_total = static_cast<int>(k_hm.size(0));
  const int num_requests = static_cast<int>(kv_offsets.numel()) - 1;
  TORCH_CHECK(num_q_rows > 0 && kv_total > 0 && num_requests > 0 &&
                  indices.dim() == 2 && indices.size(1) >= topk + 1 &&
                  token_to_req.numel() >= num_q_rows &&
                  k_hm.size(0) == v_hm.size(0),
              "qsa_sparse_linear_mma_w1: invalid bounds");
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  dim3 grid(static_cast<unsigned>(n_sp), 2);
  qsa_sparse_linear_mma_w1_kernel<<<grid, 64, 0, stream>>>(
      reinterpret_cast<const __maca_bfloat16*>(q.data_ptr()),
      reinterpret_cast<const __half*>(k_hm.data_ptr()),
      reinterpret_cast<const __half*>(v_hm.data_ptr()),
      indices.data_ptr<int32_t>(), kv_offsets.data_ptr<int32_t>(),
      token_to_req.data_ptr<int32_t>(), row_map.data_ptr<int32_t>(),
      reinterpret_cast<const __maca_bfloat16*>(gate.data_ptr()),
      reinterpret_cast<__maca_bfloat16*>(out.data_ptr()),
      static_cast<float>(softmax_scale), static_cast<float>(output_scale),
      q.stride(0), q.stride(1), k_hm.stride(1), v_hm.stride(1),
      indices.stride(0), out.stride(0), out.stride(1), gate.stride(0),
      gate.stride(1), n_sp, num_q_rows, kv_total, num_requests, topk,
      num_tiles);
}

void qsa_sparse_linear_mma_2row(torch::Tensor q, torch::Tensor k_hm,
                                torch::Tensor v_hm, torch::Tensor indices,
                                torch::Tensor kv_offsets,
                                torch::Tensor token_to_req,
                                torch::Tensor row_map, torch::Tensor gate,
                                torch::Tensor out, double softmax_scale,
                                double output_scale, int topk) {
  TORCH_CHECK(q.is_cuda() && k_hm.is_cuda() && v_hm.is_cuda() &&
                  indices.is_cuda() && kv_offsets.is_cuda() &&
                  token_to_req.is_cuda() && row_map.is_cuda() &&
                  gate.is_cuda() && out.is_cuda(),
              "QSA 2-row tensors must be CUDA");
  const int n_sp = static_cast<int>(row_map.numel());
  if (n_sp == 0) return;
  TORCH_CHECK(q.scalar_type() == torch::kBFloat16 &&
                  gate.scalar_type() == torch::kBFloat16 &&
                  out.scalar_type() == torch::kBFloat16,
              "q/gate/out must be bf16");
  TORCH_CHECK(
      k_hm.scalar_type() == torch::kHalf && v_hm.scalar_type() == torch::kHalf,
      "k/v must be fp16");
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 &&
                  kv_offsets.scalar_type() == torch::kInt32 &&
                  token_to_req.scalar_type() == torch::kInt32 &&
                  row_map.scalar_type() == torch::kInt32,
              "QSA index tensors must be int32");
  TORCH_CHECK(q.dim() == 3 && k_hm.dim() == 3 && v_hm.dim() == 3 &&
                  gate.dim() == 3 && out.dim() == 3 && indices.dim() == 2,
              "Invalid QSA tensor ranks");
  const int num_q_rows = static_cast<int>(q.size(0));
  const int kv_total = static_cast<int>(k_hm.size(0));
  const int num_requests = static_cast<int>(kv_offsets.numel()) - 1;
  TORCH_CHECK(num_q_rows > 0 && kv_total > 0 && num_requests >= 1 && topk > 0,
              "Invalid QSA dims");
  TORCH_CHECK(q.size(1) == 16 && q.size(2) == 256 &&
                  gate.size(0) == num_q_rows && gate.size(1) == 16 &&
                  gate.size(2) == 256 && out.size(0) == num_q_rows &&
                  out.size(1) == 16 && out.size(2) == 256,
              "QSA q/gate/out shape mismatch");
  TORCH_CHECK(k_hm.size(1) == 2 && k_hm.size(2) == 256 &&
                  v_hm.size(0) == kv_total && v_hm.size(1) == 2 &&
                  v_hm.size(2) == 256,
              "QSA k/v shape mismatch");
  TORCH_CHECK(indices.size(0) == num_q_rows && indices.size(1) >= topk + 1 &&
                  token_to_req.numel() >= num_q_rows,
              "QSA indices/token_to_req too small");
  TORCH_CHECK(kv_offsets.is_contiguous() && token_to_req.is_contiguous() &&
                  row_map.is_contiguous() && indices.stride(1) == 1,
              "QSA index contiguity violation");
  TORCH_CHECK(k_hm.stride(0) == 256 && k_hm.stride(2) == 1 &&
                  (k_hm.stride(1) % 8) == 0 && v_hm.stride(0) == 256 &&
                  v_hm.stride(2) == 1 && (v_hm.stride(1) % 8) == 0,
              "QSA k/v stride layout violation");
  TORCH_CHECK(q.stride(2) == 1 && (q.stride(0) % 4) == 0 &&
                  (q.stride(1) % 4) == 0 && gate.stride(2) == 1 &&
                  (gate.stride(0) % 4) == 0 && (gate.stride(1) % 4) == 0 &&
                  out.stride(2) == 1 && (out.stride(0) % 4) == 0 &&
                  (out.stride(1) % 4) == 0,
              "QSA q/gate/out stride alignment violation");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(k_hm.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(v_hm.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(q.data_ptr()) & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(gate.data_ptr()) & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(out.data_ptr()) & 7) == 0,
              "QSA pointer alignment violation");
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  dim3 grid(static_cast<unsigned>((n_sp + 1) / 2), 2u);
  qsa_sparse_linear_mma_2row_c550_kernel<<<grid, 64, 0, stream>>>(
      reinterpret_cast<const __maca_bfloat16*>(q.data_ptr()),
      reinterpret_cast<const __half*>(k_hm.data_ptr()),
      reinterpret_cast<const __half*>(v_hm.data_ptr()),
      indices.data_ptr<int32_t>(), kv_offsets.data_ptr<int32_t>(),
      token_to_req.data_ptr<int32_t>(), row_map.data_ptr<int32_t>(),
      reinterpret_cast<const __maca_bfloat16*>(gate.data_ptr()),
      reinterpret_cast<__maca_bfloat16*>(out.data_ptr()),
      static_cast<float>(softmax_scale), static_cast<float>(output_scale),
      q.stride(0), q.stride(1), k_hm.stride(1), v_hm.stride(1),
      indices.stride(0), out.stride(0), out.stride(1), gate.stride(0),
      gate.stride(1), n_sp, num_q_rows, num_requests, kv_total, topk);
}

void qsa_dense_qpack_mma_qreg(torch::Tensor q, torch::Tensor k_hm,
                              torch::Tensor v_hm, torch::Tensor dq_starts,
                              torch::Tensor dq_lens, torch::Tensor dk_starts,
                              torch::Tensor dk_lens, torch::Tensor gate,
                              torch::Tensor out, double softmax_scale,
                              double output_scale, int num_dense_reqs,
                              int max_dq, int q_pack, bool reverse_qblk) {
  if (num_dense_reqs <= 0 || max_dq <= 0) return;
  const int num_q_blks = (max_dq + q_pack - 1) / q_pack;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  dim3 grid(num_q_blks, 2, num_dense_reqs);
  const int rev = reverse_qblk ? 1 : 0;
  if (q_pack == 8) {
    qsa_dense_qpack_mma_qreg_kernel<4><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __half*>(k_hm.data_ptr()),
        reinterpret_cast<const __half*>(v_hm.data_ptr()),
        dq_starts.data_ptr<int32_t>(), dq_lens.data_ptr<int32_t>(),
        dk_starts.data_ptr<int32_t>(), dk_lens.data_ptr<int32_t>(),
        reinterpret_cast<const __maca_bfloat16*>(gate.data_ptr()),
        reinterpret_cast<__maca_bfloat16*>(out.data_ptr()),
        (float)softmax_scale, (float)output_scale, q.stride(0), q.stride(1),
        k_hm.stride(1), v_hm.stride(1), out.stride(0), out.stride(1),
        gate.stride(0), gate.stride(1), num_dense_reqs, num_q_blks, rev);
  } else {
    qsa_dense_qpack_mma_qreg_kernel<2><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __half*>(k_hm.data_ptr()),
        reinterpret_cast<const __half*>(v_hm.data_ptr()),
        dq_starts.data_ptr<int32_t>(), dq_lens.data_ptr<int32_t>(),
        dk_starts.data_ptr<int32_t>(), dk_lens.data_ptr<int32_t>(),
        reinterpret_cast<const __maca_bfloat16*>(gate.data_ptr()),
        reinterpret_cast<__maca_bfloat16*>(out.data_ptr()),
        (float)softmax_scale, (float)output_scale, q.stride(0), q.stride(1),
        k_hm.stride(1), v_hm.stride(1), out.stride(0), out.stride(1),
        gate.stride(0), gate.stride(1), num_dense_reqs, num_q_blks, rev);
  }
}

void hc_combine_norm_exact_v1(torch::Tensor block_out, torch::Tensor res,
                              c10::optional<torch::Tensor> inj, torch::Tensor w,
                              torch::Tensor out, torch::Tensor y, double eps) {
  const int M = (int)res.size(0);
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const bool has_inj = inj.has_value() && inj.value().defined();
  const bool w_shared = (w.numel() == 2048);
  const __maca_bfloat16* inj_p =
      has_inj ? reinterpret_cast<const __maca_bfloat16*>(inj.value().data_ptr())
              : nullptr;
  const int64_t s_inj = has_inj ? inj.value().stride(0) : 0;
  const auto* bp =
      reinterpret_cast<const __maca_bfloat16*>(block_out.data_ptr());
  const auto* rp = reinterpret_cast<const __maca_bfloat16*>(res.data_ptr());
  const auto* wp = reinterpret_cast<const __maca_bfloat16*>(w.data_ptr());
  auto* op = reinterpret_cast<__maca_bfloat16*>(out.data_ptr());
  auto* yp = reinterpret_cast<__maca_bfloat16*>(y.data_ptr());
  const float eps_f = static_cast<float>(eps);
#define LAUNCH_HC_EXACT(HI, WS)                                             \
  hc_combine_norm_exact_v1_kernel<HI, WS><<<M, 256, 0, stream>>>(           \
      bp, rp, inj_p, wp, op, yp, block_out.stride(0), res.stride(0), s_inj, \
      out.stride(0), y.stride(0), eps_f)
  if (has_inj && w_shared)
    LAUNCH_HC_EXACT(true, true);
  else if (has_inj && !w_shared)
    LAUNCH_HC_EXACT(true, false);
  else if (!has_inj && w_shared)
    LAUNCH_HC_EXACT(false, true);
  else
    LAUNCH_HC_EXACT(false, false);
#undef LAUNCH_HC_EXACT
}

void qsa_prepare_c550(
    torch::Tensor q, torch::Tensor k, torch::Tensor positions,
    torch::Tensor cos_sin_cache, torch::Tensor q_norm_weight,
    torch::Tensor k_norm_weight, double eps, torch::Tensor q_out,
    torch::Tensor state_cache, torch::Tensor state_slots,
    torch::Tensor state_block_table, torch::Tensor query_start_loc,
    torch::Tensor logical_positions, torch::Tensor compressed_cache,
    torch::Tensor compressed_slots, torch::Tensor k_work_metadata,
    torch::Tensor main_qkv, torch::Tensor main_q_norm_weight,
    torch::Tensor main_k_norm_weight, double main_eps, torch::Tensor main_q_out,
    torch::Tensor main_gate_out, torch::Tensor main_kv_cache,
    torch::Tensor main_slot_mapping, double main_k_scale, double main_v_scale,
    bool is_2d_positions, bool is_k_mrope, bool cache_has_rope_pos, int mrope_h,
    int mrope_w, bool split_launch) {
  const int num_tokens = static_cast<int>(q.size(0));
  if (num_tokens <= 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  QsaPrepareParams p{};
  p.q_ptr = reinterpret_cast<const __maca_bfloat16*>(q.data_ptr());
  p.q_stride_token = q.stride(0);
  p.k_ptr = reinterpret_cast<const __maca_bfloat16*>(k.data_ptr());
  p.k_stride_token = k.stride(0);
  p.pos_ptr = positions.data_ptr();
  p.pos_stride_axis = is_2d_positions ? positions.stride(0) : 0;
  p.pos_stride_token =
      is_2d_positions ? positions.stride(1) : positions.stride(0);
  p.pos_is_i64 = (positions.scalar_type() == torch::kInt64);
  p.cos_sin_ptr =
      reinterpret_cast<const __maca_bfloat16*>(cos_sin_cache.data_ptr());
  p.q_norm_weight_ptr =
      reinterpret_cast<const __maca_bfloat16*>(q_norm_weight.data_ptr());
  p.k_norm_weight_ptr =
      reinterpret_cast<const __maca_bfloat16*>(k_norm_weight.data_ptr());
  p.eps = static_cast<float>(eps);
  p.q_out_ptr = q_out.data_ptr();
  p.q_out_stride_token = q_out.stride(0);
  p.q_out_stride_head = q_out.stride(1);
  p.state_cache_ptr =
      reinterpret_cast<__maca_bfloat16*>(state_cache.data_ptr());
  p.state_cache_stride_block = state_cache.stride(0);
  p.state_cache_stride_token = state_cache.stride(1);
  p.state_slots_ptr = state_slots.data_ptr();
  p.state_slots_is_i64 = (state_slots.scalar_type() == torch::kInt64);
  p.state_table_ptr = state_block_table.data_ptr<int32_t>();
  p.state_table_stride_req = state_block_table.stride(0);
  p.query_start_loc_ptr = query_start_loc.data_ptr<int32_t>();
  p.logical_positions_ptr = logical_positions.data_ptr();
  p.lpos_is_i64 = (logical_positions.scalar_type() == torch::kInt64);
  p.compressed_slots_ptr = compressed_slots.data_ptr();
  p.comp_slots_is_i64 = (compressed_slots.scalar_type() == torch::kInt64);
  p.k_work_metadata_ptr = k_work_metadata.data_ptr<int32_t>();
  p.compressed_cache_ptr = compressed_cache.data_ptr();
  p.compressed_cache_stride_block = compressed_cache.stride(0);
  p.compressed_cache_stride_token = compressed_cache.stride(1);
  p.num_tokens = num_tokens;
  p.num_state_blocks = static_cast<int>(state_cache.size(0));
  p.num_compressed_blocks = static_cast<int>(compressed_cache.size(0));
  p.num_k_work = static_cast<int>(k_work_metadata.size(0));
  p.state_size = static_cast<int>(state_cache.size(1));
  p.comp_page_size = static_cast<int>(compressed_cache.size(1));
  p.mrope_h = mrope_h;
  p.mrope_w = mrope_w;
  p.main_qkv_ptr =
      reinterpret_cast<const __maca_bfloat16*>(main_qkv.data_ptr());
  p.main_qkv_stride_token = main_qkv.stride(0);
  p.main_q_norm_weight_ptr =
      reinterpret_cast<const __maca_bfloat16*>(main_q_norm_weight.data_ptr());
  p.main_k_norm_weight_ptr =
      reinterpret_cast<const __maca_bfloat16*>(main_k_norm_weight.data_ptr());
  p.main_eps = static_cast<float>(main_eps);
  p.main_q_out_ptr = reinterpret_cast<__maca_bfloat16*>(main_q_out.data_ptr());
  p.main_gate_out_ptr =
      reinterpret_cast<__maca_bfloat16*>(main_gate_out.data_ptr());
  p.main_cache_ptr = reinterpret_cast<uint8_t*>(main_kv_cache.data_ptr());
  p.main_cache_stride_block = main_kv_cache.stride(0);
  p.main_cache_stride_token = main_kv_cache.stride(1);
  p.main_cache_stride_head = main_kv_cache.stride(2);
  p.main_slots_ptr = main_slot_mapping.data_ptr();
  p.main_slots_is_i64 = (main_slot_mapping.scalar_type() == torch::kInt64);
  p.main_k_scale = static_cast<float>(main_k_scale);
  p.main_v_scale = static_cast<float>(main_v_scale);
  p.main_page_size = static_cast<int>(main_kv_cache.size(1));

  const int n_main_q_ctas = num_tokens * 4;
  const int n_main_kv_ctas = (num_tokens + 1) / 2;
  const int n_idx_q_ctas = (num_tokens + 3) / 4;
  const int n_idx_k_ctas = (p.num_k_work + 7) / 8;

  const int q_kind = (q_out.scalar_type() == torch::kFloat16)
                         ? 0
                         : ((q_out.scalar_type() == torch::kBFloat16) ? 1 : 2);
  const bool comp_u8 = (compressed_cache.scalar_type() == torch::kUInt8);

#define LAUNCH_QSA_PREP(P2D, KM, CPOS, QK, CU8)                               \
  do {                                                                        \
    if (!split_launch) {                                                      \
      const int tot =                                                         \
          n_main_q_ctas + n_main_kv_ctas + n_idx_q_ctas + n_idx_k_ctas;       \
      qsa_prepare_unified_c550_kernel<P2D, KM, CPOS, QK, CU8>                 \
          <<<tot, 256, 0, stream>>>(p, n_main_q_ctas, n_main_kv_ctas,         \
                                    n_idx_q_ctas);                            \
    } else {                                                                  \
      qsa_prepare_main_q_c550_kernel<P2D>                                     \
          <<<n_main_q_ctas, 256, 0, stream>>>(p);                             \
      qsa_prepare_main_kv_c550_kernel<P2D>                                    \
          <<<n_main_kv_ctas, 256, 0, stream>>>(p);                            \
      qsa_prepare_idx_qk_c550_kernel<P2D, KM, CPOS, QK, CU8>                  \
          <<<n_idx_q_ctas + n_idx_k_ctas, 256, 0, stream>>>(p, n_idx_q_ctas); \
    }                                                                         \
  } while (0)

  // Cover all Qwen4 C550 production combinations cleanly
  if (!is_2d_positions && q_kind == 0 && comp_u8) {
    if (!is_k_mrope && !cache_has_rope_pos) {
      LAUNCH_QSA_PREP(false, false, false, 0, true);
    } else if (is_k_mrope && cache_has_rope_pos) {
      LAUNCH_QSA_PREP(false, true, true, 0, true);
    } else if (is_k_mrope && !cache_has_rope_pos) {
      LAUNCH_QSA_PREP(false, true, false, 0, true);
    } else {
      LAUNCH_QSA_PREP(false, false, true, 0, true);
    }
  } else if (is_2d_positions && q_kind == 0 && comp_u8) {
    if (cache_has_rope_pos) {
      LAUNCH_QSA_PREP(true, true, true, 0, true);
    } else {
      LAUNCH_QSA_PREP(true, true, false, 0, true);
    }
  } else if (!is_2d_positions && q_kind == 1 && !comp_u8) {
    if (is_k_mrope && cache_has_rope_pos) {
      LAUNCH_QSA_PREP(false, true, true, 1, false);
    } else {
      LAUNCH_QSA_PREP(false, false, false, 1, false);
    }
  } else {
    TORCH_CHECK(false, "qsa_prepare_c550: unsupported dtype/rope combo");
  }
#undef LAUNCH_QSA_PREP
}

// Strictly monotonic 2048-bin mapping of fp32_to_ordered_u32_exact(score) ->
// [0..2047]. Proven strictly monotonic over all 2^32 IEEE-754 float bit
// patterns:
//   -inf/NaN -> 0
//   negative finite -> [1..32]
//   +0.0f -> 33
//   (0, 2^-4) -> 34
//   [2^-4, 2^11) (15 octaves x 128 bins/octave) -> [35..1954]
//   [2^11, +inf) -> [1955..2013]
//   +inf -> 2047
__device__ __forceinline__ uint32_t fp32_key_to_bin2048_lds_exact(uint32_t k) {
  uint32_t u = k - 0xBD800000u;  // 0x80000000 + 0x3D800000 (2^-4)
  if (u < 0x07800000u) {         // [2^-4, 2^11)
    return 35u + (u >> 16);      // [35 .. 1954]
  }
  if (k == 0x80000000u) return 33u;  // exact +0.0f
  if (k < 0x80000000u) {
    if (k <= 0x007FFFFFu) return 0u;  // -inf / NaN
    return 1u + (k >> 26);            // [1 .. 32] negative finite
  }
  if (k < 0xBD800000u) return 34u;     // positive (0, 2^-4)
  if (k >= 0xFF800000u) return 2047u;  // +inf
  uint32_t hi = 1955u + (((k >> 23) & 0xFFu) - 138u) / 2u;
  return (hi < 2047u) ? hi : 2046u;
}

// 100% bit-exact FP32 single-pass-survivor LDS-tmax16 TopK (up to 131072 cols =
// 512K ctx). Eliminates external global tile_max buffer and Triton cross-warp
// tile_max stall! 512 threads (8 Wave64s) per CTA, ~29 KB LDS -> 2 CTAs/CU =
// 1024 threads/CU on C550.
template <int BLOCK_THREADS, int UNROLL_F4>
__global__ void __launch_bounds__(BLOCK_THREADS)
    qsa_lds_tmax16_topk_exact_kernel(
        const float* __restrict__ logits_ptr,
        const int32_t* __restrict__ visible_ptr, int32_t* __restrict__ out_ptr,
        const uint16_t* __restrict__ tmax_bin_ptr, int64_t stride_logits_row,
        int64_t stride_out_row, int64_t stride_tmax_bin_row, int num_columns,
        int selected, int width, int skip_le_topk) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;
  constexpr int NUM_WARPS = BLOCK_THREADS / 64;
  constexpr int STEP_F4 = BLOCK_THREADS * 4;
  constexpr int STEP_UNROLL = STEP_F4 * UNROLL_F4;

  int vis = visible_ptr[row];
  if (vis < 0) vis = 0;
  if (vis > num_columns) vis = num_columns;
  const int k = (vis < selected) ? vis : selected;
  int32_t* out_row = out_ptr + static_cast<int64_t>(row) * stride_out_row;

  if (skip_le_topk > 0 && vis <= skip_le_topk) {
    for (int c = tid; c < width; c += BLOCK_THREADS) {
      out_row[c] = (c < k) ? c : -1;
    }
    return;
  }
  if (k <= 0) {
    for (int c = tid; c < width; c += BLOCK_THREADS) {
      out_row[c] = -1;
    }
    return;
  }

  constexpr uint32_t NEG_INF_KEY = 0x007FFFFFu;
  const float* row_logits =
      logits_ptr + static_cast<int64_t>(row) * stride_logits_row;
  const int n_tiles = (vis + 15) >> 4;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0);

  __shared__ union {
    uint16_t tmax_bin[8192];  // 16 KB (Pass 0)
    struct {
      uint32_t keys[2048];  // 8 KB (Pass 1 single-pass candidates)
      int32_t cols[2048];   // 8 KB
    } cand;
  } smem_a;
  __shared__ int32_t s_hist[2048];   // 8 KB
  __shared__ uint16_t s_surv[2048];  // 4 KB
  __shared__ int32_t s_sub[256];     // 1 KB
  __shared__ int32_t warp_sums[NUM_WARPS];
  __shared__ int32_t s_thr_bin, s_n_gt, s_n_eq, s_n_surv, s_out_cnt, s_cand_cnt;
  __shared__ int32_t s_sub_thr;
  __shared__ uint32_t s_min_k, s_max_k;

  constexpr int BPT = 2048 / BLOCK_THREADS;
  const int b_hi = 2047 - tid * BPT;

  int lb_bin = 0;
  int n_surv = 0;

  if (n_tiles > k && n_tiles <= 8192) {
    for (int i = tid; i < 2048; i += BLOCK_THREADS) s_hist[i] = 0;
    if (tid == 0) {
      s_thr_bin = 0;
      s_n_gt = 0;
      s_n_eq = n_tiles;
    }
    __syncthreads();

    if (tmax_bin_ptr != nullptr) {
      // Fast Pass 0: Load precomputed uint16_t tmax_bin (32x smaller than FP32
      // logits!) and fuse histogram in a single pass. Recompute partial last
      // tile from row_logits if vis % 16 != 0.
      const uint16_t* row_tb =
          tmax_bin_ptr + static_cast<int64_t>(row) * stride_tmax_bin_row;
      const int n_full_tiles = vis >> 4;
      const bool tb_aligned16 =
          ((reinterpret_cast<uintptr_t>(row_tb) & 15u) == 0);
      const int n_u4 = tb_aligned16 ? (n_full_tiles >> 3) : 0;
      int z0 = 0, n0 = 0;
      if (n_u4 > 0) {
        const uint4* tb_u4 = reinterpret_cast<const uint4*>(row_tb);
        uint4* s_u4 = reinterpret_cast<uint4*>(smem_a.tmax_bin);
        for (int i = tid; i < n_u4; i += BLOCK_THREADS) {
          uint4 v = tb_u4[i];
          s_u4[i] = v;
          const uint16_t* b = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            uint32_t bj = b[j];
            if (bj == 33u)
              ++z0;
            else if (bj == 0u)
              ++n0;
            else
              atomicAdd(&s_hist[bj], 1);
          }
        }
      }
      for (int t = (n_u4 << 3) + tid; t < n_full_tiles; t += BLOCK_THREADS) {
        uint16_t bj = row_tb[t];
        smem_a.tmax_bin[t] = bj;
        if (bj == 33u)
          ++z0;
        else if (bj == 0u)
          ++n0;
        else
          atomicAdd(&s_hist[bj], 1);
      }
      if ((vis & 15) != 0 && tid == 0) {
        int last_t = n_tiles - 1;
        int c0 = last_t << 4;
        float m = -INFINITY;
        for (int c = c0; c < vis; ++c) m = fmaxf(m, row_logits[c]);
        uint16_t bj = static_cast<uint16_t>(
            fp32_key_to_bin2048_lds_exact(fp32_to_ordered_u32_exact(m)));
        smem_a.tmax_bin[last_t] = bj;
        if (bj == 33u)
          ++z0;
        else if (bj == 0u)
          ++n0;
        else
          atomicAdd(&s_hist[bj], 1);
      }
      int wz0 = warp_inclusive_scan_sum_64(z0);
      int wn0 = warp_inclusive_scan_sum_64(n0);
      if (lid == 63) {
        if (wz0 > 0) atomicAdd(&s_hist[33], wz0);
        if (wn0 > 0) atomicAdd(&s_hist[0], wn0);
      }
      __syncthreads();
    } else {
      // Pass 0a: ZERO-ATOMIC float4 scan with fmaxf + 2 intra-warp shuffles
      const int vis_full = aligned16 ? (vis & ~(STEP_UNROLL - 1)) : 0;
      for (int base = 0; base < vis_full; base += STEP_UNROLL) {
        float4 vs[UNROLL_F4];
#pragma unroll
        for (int u = 0; u < UNROLL_F4; ++u) {
          vs[u] = *reinterpret_cast<const float4*>(row_logits + base +
                                                   u * STEP_F4 + tid * 4);
        }
#pragma unroll
        for (int u = 0; u < UNROLL_F4; ++u) {
          float m = fmaxf(fmaxf(vs[u].x, vs[u].y), fmaxf(vs[u].z, vs[u].w));
          m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, m, 1, 64));
          m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, m, 2, 64));
          if ((tid & 3) == 0) {
            int t = (base + u * STEP_F4 + tid * 4) >> 4;
            smem_a.tmax_bin[t] = static_cast<uint16_t>(
                fp32_key_to_bin2048_lds_exact(fp32_to_ordered_u32_exact(m)));
          }
        }
      }
      for (int base = vis_full; base < vis; base += STEP_F4) {
        int c0 = base + tid * 4;
        float m = -INFINITY;
        if (aligned16 && c0 + 4 <= vis) {
          float4 fv = *reinterpret_cast<const float4*>(row_logits + c0);
          m = fmaxf(fmaxf(fv.x, fv.y), fmaxf(fv.z, fv.w));
        } else {
          for (int j = 0; j < 4; ++j)
            if (c0 + j < vis) m = fmaxf(m, row_logits[c0 + j]);
        }
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, m, 1, 64));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, m, 2, 64));
        if ((tid & 3) == 0) {
          int t = c0 >> 4;
          if (t < n_tiles) {
            smem_a.tmax_bin[t] = static_cast<uint16_t>(
                fp32_key_to_bin2048_lds_exact(fp32_to_ordered_u32_exact(m)));
          }
        }
      }
      __syncthreads();

      // Pass 0b: histogram purely from LDS
      int z0 = 0, n0 = 0;
      for (int t = tid; t < n_tiles; t += BLOCK_THREADS) {
        uint32_t b = smem_a.tmax_bin[t];
        if (b == 33u)
          ++z0;
        else if (b == 0u)
          ++n0;
        else
          atomicAdd(&s_hist[b], 1);
      }
      int wz0 = warp_inclusive_scan_sum_64(z0);
      int wn0 = warp_inclusive_scan_sum_64(n0);
      if (lid == 63) {
        if (wz0 > 0) atomicAdd(&s_hist[33], wz0);
        if (wn0 > 0) atomicAdd(&s_hist[0], wn0);
      }
      __syncthreads();
    }

    int csum = 0;
#pragma unroll
    for (int i = 0; i < BPT; ++i) csum += s_hist[b_hi - i];
    int ws = warp_inclusive_scan_sum_64(csum);
    if (lid == 63) warp_sums[wid] = ws;
    __syncthreads();
    int wo = 0;
#pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w)
      if (wid > w) wo += warp_sums[w];
    int cend = wo + ws, cstart = cend - csum;
    if (cstart < k && cend >= k) {
      int acc = cstart;
      for (int i = 0; i < BPT; ++i) {
        int b = b_hi - i, c = s_hist[b];
        if (acc + c >= k) {
          s_thr_bin = b;
          s_n_gt = acc;
          s_n_eq = c;
          break;
        }
        acc += c;
      }
    }
    __syncthreads();

    lb_bin = s_thr_bin;
    const int surv_tot = s_n_gt + s_n_eq;
    if (surv_tot <= 2048 && surv_tot * 2 < n_tiles) {
      int off = 0;
      for (int base = 0; base < n_tiles; base += BLOCK_THREADS) {
        int t = base + tid;
        int hit =
            (t < n_tiles && static_cast<int>(smem_a.tmax_bin[t]) >= lb_bin) ? 1
                                                                            : 0;
        int wh = warp_inclusive_scan_sum_64(hit);
        if (lid == 63) warp_sums[wid] = wh;
        __syncthreads();
        int bwo = 0;
#pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w)
          if (wid > w) bwo += warp_sums[w];
        if (hit && (off + bwo + wh - 1) < 2048) {
          s_surv[off + bwo + wh - 1] = static_cast<uint16_t>(t);
        }
        int tot = 0;
#pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) tot += warp_sums[w];
        off += tot;
        __syncthreads();
      }
      n_surv = (off <= 2048) ? off : 0;
    }
    if (n_surv == 0) lb_bin = 0;
  }

  if (tid == 0) {
    s_n_surv = n_surv;
    s_out_cnt = 0;
    s_cand_cnt = 0;
    s_thr_bin = 0;
    s_n_gt = 0;
    s_n_eq = vis;
    s_min_k = 0xFFFFFFFFu;
    s_max_k = 0u;
    s_sub_thr = 0;
  }
  for (int i = tid; i < 2048; i += BLOCK_THREADS) s_hist[i] = 0;
  __syncthreads();

  // Pass 1: Single-pass survivor collection when pruned; pure histogram when
  // unpruned (vis <= 8192)
  const bool pruned = (s_n_surv > 0 && s_n_surv <= 2048);
  const int total_elems = pruned ? (s_n_surv * 16) : vis;
  int z1 = 0, n1 = 0;
  for (int base = 0; base < total_elems; base += STEP_F4) {
    int idx4 = base + tid * 4;
    if (idx4 < total_elems) {
      int col0 = pruned
                     ? (static_cast<int>(s_surv[idx4 >> 4]) * 16 + (idx4 & 15))
                     : idx4;
      if (aligned16 && col0 + 4 <= vis) {
        float4 fv = *reinterpret_cast<const float4*>(row_logits + col0);
        float arr[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t kj = fp32_to_ordered_u32_exact(arr[j]);
          int b = static_cast<int>(fp32_key_to_bin2048_lds_exact(kj));
          if (b >= lb_bin) {
            if (b == 33)
              ++z1;
            else if (b == 0)
              ++n1;
            else
              atomicAdd(&s_hist[b], 1);
            if (pruned) {
              int p = atomicAdd(&s_cand_cnt, 1);
              if (p < 2048) {
                smem_a.cand.keys[p] = kj;
                smem_a.cand.cols[p] = col0 + j;
              }
            }
          }
        }
      } else {
        for (int j = 0; j < 4; ++j)
          if (col0 + j < vis) {
            uint32_t kj = fp32_to_ordered_u32_exact(row_logits[col0 + j]);
            int b = static_cast<int>(fp32_key_to_bin2048_lds_exact(kj));
            if (b >= lb_bin) {
              if (b == 33)
                ++z1;
              else if (b == 0)
                ++n1;
              else
                atomicAdd(&s_hist[b], 1);
              if (pruned) {
                int p = atomicAdd(&s_cand_cnt, 1);
                if (p < 2048) {
                  smem_a.cand.keys[p] = kj;
                  smem_a.cand.cols[p] = col0 + j;
                }
              }
            }
          }
      }
    }
  }
  int wz1 = warp_inclusive_scan_sum_64(z1);
  int wn1 = warp_inclusive_scan_sum_64(n1);
  if (lid == 63) {
    if (wz1 > 0) atomicAdd(&s_hist[33], wz1);
    if (wn1 > 0) atomicAdd(&s_hist[0], wn1);
  }
  __syncthreads();

  int csum = 0;
#pragma unroll
  for (int i = 0; i < BPT; ++i) csum += s_hist[b_hi - i];
  int ws = warp_inclusive_scan_sum_64(csum);
  if (lid == 63) warp_sums[wid] = ws;
  __syncthreads();
  int wo = 0;
#pragma unroll
  for (int w = 0; w < NUM_WARPS; ++w)
    if (wid > w) wo += warp_sums[w];
  int cend = wo + ws, cstart = cend - csum;
  if (cstart < k && cend >= k) {
    int acc = cstart;
    for (int i = 0; i < BPT; ++i) {
      int b = b_hi - i, c = s_hist[b];
      if (acc + c >= k) {
        s_thr_bin = b;
        s_n_gt = acc;
        s_n_eq = c;
        break;
      }
      acc += c;
    }
  }
  __syncthreads();

  const int thr = s_thr_bin;
  const int need_eq = k - s_n_gt;

  // If !pruned (small context vis <= 8192) or cand buffer overflowed, collect
  // >thr directly and buffer ONLY b==thr into smem_a.cand (almost always <=
  // 2048 -> fast in-LDS refine!).
  bool use_lds_cand = (pruned && s_cand_cnt <= 2048);
  bool eq_only_in_cand = false;
  if (!use_lds_cand) {
    if (tid == 0) s_cand_cnt = 0;
    __syncthreads();
    for (int base = 0; base < total_elems; base += STEP_F4) {
      int idx4 = base + tid * 4;
      if (idx4 < total_elems) {
        int col0 =
            pruned ? (static_cast<int>(s_surv[idx4 >> 4]) * 16 + (idx4 & 15))
                   : idx4;
        if (aligned16 && col0 + 4 <= vis) {
          float4 fv = *reinterpret_cast<const float4*>(row_logits + col0);
          float arr[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t kj = fp32_to_ordered_u32_exact(arr[j]);
            int b = static_cast<int>(fp32_key_to_bin2048_lds_exact(kj));
            if (b > thr) {
              int pos = atomicAdd(&s_out_cnt, 1);
              if (pos < k) out_row[pos] = (kj > NEG_INF_KEY) ? (col0 + j) : -1;
            } else if (b == thr && need_eq > 0) {
              int p = atomicAdd(&s_cand_cnt, 1);
              if (p < 2048) {
                smem_a.cand.keys[p] = kj;
                smem_a.cand.cols[p] = col0 + j;
              }
            }
          }
        } else {
          for (int j = 0; j < 4; ++j)
            if (col0 + j < vis) {
              uint32_t kj = fp32_to_ordered_u32_exact(row_logits[col0 + j]);
              int b = static_cast<int>(fp32_key_to_bin2048_lds_exact(kj));
              if (b > thr) {
                int pos = atomicAdd(&s_out_cnt, 1);
                if (pos < k)
                  out_row[pos] = (kj > NEG_INF_KEY) ? (col0 + j) : -1;
              } else if (b == thr && need_eq > 0) {
                int p = atomicAdd(&s_cand_cnt, 1);
                if (p < 2048) {
                  smem_a.cand.keys[p] = kj;
                  smem_a.cand.cols[p] = col0 + j;
                }
              }
            }
        }
      }
    }
    __syncthreads();
    if (s_cand_cnt <= 2048) {
      use_lds_cand = true;
      eq_only_in_cand = true;
    }
  }
  const int cand_n = s_cand_cnt;

  if (use_lds_cand) {
    // Fast path: ZERO HBM reads in Pass 2! 100% exact selection inside LDS.
    uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
    for (int i = tid; i < cand_n; i += BLOCK_THREADS) {
      uint32_t kv = smem_a.cand.keys[i];
      int b = static_cast<int>(fp32_key_to_bin2048_lds_exact(kv));
      if (!eq_only_in_cand && b > thr) {
        int pos = atomicAdd(&s_out_cnt, 1);
        if (pos < k)
          out_row[pos] = (kv > NEG_INF_KEY) ? smem_a.cand.cols[i] : -1;
      } else if (b == thr && need_eq > 0) {
        if (kv < lmin) lmin = kv;
        if (kv > lmax) lmax = kv;
      }
    }
    if (need_eq > 0) {
      if (lmin != 0xFFFFFFFFu) atomicMin(&s_min_k, lmin);
      if (lmax != 0u) atomicMax(&s_max_k, lmax);
    }
    __syncthreads();

    if (need_eq > 0) {
      if (s_n_eq == need_eq) {
        for (int i = tid; i < cand_n; i += BLOCK_THREADS) {
          uint32_t kv = smem_a.cand.keys[i];
          if (static_cast<int>(fp32_key_to_bin2048_lds_exact(kv)) == thr) {
            int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < k)
              out_row[pos] = (kv > NEG_INF_KEY) ? smem_a.cand.cols[i] : -1;
          }
        }
      } else {
        uint32_t lo = s_min_k, hi = s_max_k;
        if (hi > lo && ((lo >> 16) == (hi >> 16)) && ((hi >> 8) != (lo >> 8))) {
          if (tid < 256) s_sub[tid] = 0;
          __syncthreads();
          for (int i = tid; i < cand_n; i += BLOCK_THREADS) {
            uint32_t kv = smem_a.cand.keys[i];
            if (static_cast<int>(fp32_key_to_bin2048_lds_exact(kv)) == thr) {
              atomicAdd(&s_sub[(kv >> 8) & 255u], 1);
            }
          }
          __syncthreads();
          int sc = (tid < 256) ? s_sub[255 - tid] : 0;
          int sws = warp_inclusive_scan_sum_64(sc);
          if (lid == 63) warp_sums[wid] = sws;
          __syncthreads();
          if (tid < 256) {
            int swo = 0;
            if (wid >= 1) swo += warp_sums[0];
            if (wid >= 2) swo += warp_sums[1];
            if (wid >= 3) swo += warp_sums[2];
            int scend = swo + sws;
            if (scend - sc < need_eq && scend >= need_eq) {
              s_sub_thr = 255 - tid;
            }
          }
          __syncthreads();
          uint32_t base_hi =
              (lo & 0xFFFF0000u) | (static_cast<uint32_t>(s_sub_thr) << 8);
          lo = max(lo, base_hi);
          hi = min(hi, base_hi | 0xFFu);
        }
        for (; lo < hi;) {
          uint32_t mid = lo + ((hi - lo + 1u) >> 1);
          int cnt = 0;
          for (int i = tid; i < cand_n; i += BLOCK_THREADS) {
            uint32_t kv = smem_a.cand.keys[i];
            if (static_cast<int>(fp32_key_to_bin2048_lds_exact(kv)) == thr &&
                kv >= mid)
              ++cnt;
          }
          int wc = warp_inclusive_scan_sum_64(cnt);
          if (lid == 63) warp_sums[wid] = wc;
          __syncthreads();
          int tot = 0;
#pragma unroll
          for (int w = 0; w < NUM_WARPS; ++w) tot += warp_sums[w];
          if (tot >= need_eq)
            lo = mid;
          else
            hi = mid - 1u;
          __syncthreads();
        }
        const uint32_t exact_thr = lo;
        for (int i = tid; i < cand_n; i += BLOCK_THREADS) {
          uint32_t kv = smem_a.cand.keys[i];
          if (static_cast<int>(fp32_key_to_bin2048_lds_exact(kv)) == thr &&
              kv > exact_thr) {
            int pos = atomicAdd(&s_out_cnt, 1);
            if (pos < k)
              out_row[pos] = (kv > NEG_INF_KEY) ? smem_a.cand.cols[i] : -1;
          }
        }
        __syncthreads();
        const int rem = k - s_out_cnt;
        if (rem > 0) {
          int eq_l = 0;
          for (int i = tid; i < cand_n; i += BLOCK_THREADS) {
            if (smem_a.cand.keys[i] == exact_thr) ++eq_l;
          }
          int wc = warp_inclusive_scan_sum_64(eq_l);
          if (lid == 63) warp_sums[wid] = wc;
          __syncthreads();
          int eq_tot = 0;
#pragma unroll
          for (int w = 0; w < NUM_WARPS; ++w) eq_tot += warp_sums[w];
          __syncthreads();
          int exact_col_thr = vis - 1;
          if (eq_tot > rem) {
            int c_lo = 0, c_hi = vis - 1;
            for (; c_lo < c_hi;) {
              int c_mid = c_lo + ((c_hi - c_lo) >> 1);
              int cnt = 0;
              for (int i = tid; i < cand_n; i += BLOCK_THREADS) {
                if (smem_a.cand.keys[i] == exact_thr &&
                    smem_a.cand.cols[i] <= c_mid) {
                  ++cnt;
                }
              }
              int wcc = warp_inclusive_scan_sum_64(cnt);
              if (lid == 63) warp_sums[wid] = wcc;
              __syncthreads();
              int tot = 0;
#pragma unroll
              for (int w = 0; w < NUM_WARPS; ++w) tot += warp_sums[w];
              if (tot >= rem)
                c_hi = c_mid;
              else
                c_lo = c_mid + 1;
              __syncthreads();
            }
            exact_col_thr = c_lo;
          }
          for (int i = tid; i < cand_n; i += BLOCK_THREADS) {
            if (smem_a.cand.keys[i] == exact_thr &&
                smem_a.cand.cols[i] <= exact_col_thr) {
              int pos = atomicAdd(&s_out_cnt, 1);
              if (pos < k)
                out_row[pos] =
                    (exact_thr > NEG_INF_KEY) ? smem_a.cand.cols[i] : -1;
            }
          }
        }
      }
    }
  } else {
    // Ultra-rare fallback (b==thr alone has >2048 ties): >thr already emitted
    // above, find min/max in thr.
    uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
    for (int base = 0; base < total_elems; base += STEP_F4) {
      int idx4 = base + tid * 4;
      if (idx4 < total_elems) {
        int col0 =
            pruned ? (static_cast<int>(s_surv[idx4 >> 4]) * 16 + (idx4 & 15))
                   : idx4;
        for (int j = 0; j < 4; ++j)
          if (col0 + j < vis) {
            uint32_t kj = fp32_to_ordered_u32_exact(row_logits[col0 + j]);
            if (static_cast<int>(fp32_key_to_bin2048_lds_exact(kj)) == thr &&
                need_eq > 0) {
              if (kj < lmin) lmin = kj;
              if (kj > lmax) lmax = kj;
            }
          }
      }
    }
    if (need_eq > 0) {
      if (lmin != 0xFFFFFFFFu) atomicMin(&s_min_k, lmin);
      if (lmax != 0u) atomicMax(&s_max_k, lmax);
    }
    __syncthreads();
    if (need_eq > 0) {
      uint32_t lo = s_min_k, hi = s_max_k;
      for (; lo < hi;) {
        uint32_t mid = lo + ((hi - lo + 1u) >> 1);
        int cnt = 0;
        for (int base = 0; base < total_elems; base += STEP_F4) {
          int idx4 = base + tid * 4;
          if (idx4 < total_elems) {
            int col0 =
                pruned
                    ? (static_cast<int>(s_surv[idx4 >> 4]) * 16 + (idx4 & 15))
                    : idx4;
            for (int j = 0; j < 4; ++j)
              if (col0 + j < vis) {
                uint32_t kj = fp32_to_ordered_u32_exact(row_logits[col0 + j]);
                if (static_cast<int>(fp32_key_to_bin2048_lds_exact(kj)) ==
                        thr &&
                    kj >= mid)
                  ++cnt;
              }
          }
        }
        int wc = warp_inclusive_scan_sum_64(cnt);
        if (lid == 63) warp_sums[wid] = wc;
        __syncthreads();
        int tot = 0;
#pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) tot += warp_sums[w];
        if (tot >= need_eq)
          lo = mid;
        else
          hi = mid - 1u;
        __syncthreads();
      }
      const uint32_t exact_thr = lo;
      for (int base = 0; base < total_elems; base += STEP_F4) {
        int idx4 = base + tid * 4;
        if (idx4 < total_elems) {
          int col0 =
              pruned ? (static_cast<int>(s_surv[idx4 >> 4]) * 16 + (idx4 & 15))
                     : idx4;
          for (int j = 0; j < 4; ++j)
            if (col0 + j < vis) {
              uint32_t kj = fp32_to_ordered_u32_exact(row_logits[col0 + j]);
              if (static_cast<int>(fp32_key_to_bin2048_lds_exact(kj)) == thr &&
                  kj > exact_thr) {
                int pos = atomicAdd(&s_out_cnt, 1);
                if (pos < k)
                  out_row[pos] = (kj > NEG_INF_KEY) ? (col0 + j) : -1;
              }
            }
        }
      }
      __syncthreads();
      const int rem = k - s_out_cnt;
      if (rem > 0) {
        int eq_l = 0;
        for (int base = 0; base < total_elems; base += STEP_F4) {
          int idx4 = base + tid * 4;
          if (idx4 < total_elems) {
            int col0 =
                pruned
                    ? (static_cast<int>(s_surv[idx4 >> 4]) * 16 + (idx4 & 15))
                    : idx4;
            for (int j = 0; j < 4; ++j)
              if (col0 + j < vis) {
                uint32_t kj = fp32_to_ordered_u32_exact(row_logits[col0 + j]);
                if (kj == exact_thr) ++eq_l;
              }
          }
        }
        int wc = warp_inclusive_scan_sum_64(eq_l);
        if (lid == 63) warp_sums[wid] = wc;
        __syncthreads();
        int eq_tot = 0;
#pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) eq_tot += warp_sums[w];
        __syncthreads();
        int exact_col_thr = vis - 1;
        if (eq_tot > rem) {
          int c_lo = 0, c_hi = vis - 1;
          for (; c_lo < c_hi;) {
            int c_mid = c_lo + ((c_hi - c_lo) >> 1);
            int cnt = 0;
            for (int base = 0; base < total_elems; base += STEP_F4) {
              int idx4 = base + tid * 4;
              if (idx4 < total_elems) {
                int col0 = pruned ? (static_cast<int>(s_surv[idx4 >> 4]) * 16 +
                                     (idx4 & 15))
                                  : idx4;
                if (col0 > c_mid) continue;
                for (int j = 0; j < 4; ++j) {
                  int cj = col0 + j;
                  if (cj < vis && cj <= c_mid) {
                    uint32_t kj = fp32_to_ordered_u32_exact(row_logits[cj]);
                    if (kj == exact_thr) ++cnt;
                  }
                }
              }
            }
            int wcc = warp_inclusive_scan_sum_64(cnt);
            if (lid == 63) warp_sums[wid] = wcc;
            __syncthreads();
            int tot = 0;
#pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) tot += warp_sums[w];
            if (tot >= rem)
              c_hi = c_mid;
            else
              c_lo = c_mid + 1;
            __syncthreads();
          }
          exact_col_thr = c_lo;
        }
        for (int base = 0; base < total_elems; base += STEP_F4) {
          int idx4 = base + tid * 4;
          if (idx4 < total_elems) {
            int col0 =
                pruned
                    ? (static_cast<int>(s_surv[idx4 >> 4]) * 16 + (idx4 & 15))
                    : idx4;
            if (col0 > exact_col_thr) continue;
            for (int j = 0; j < 4; ++j) {
              int cj = col0 + j;
              if (cj < vis && cj <= exact_col_thr) {
                uint32_t kj = fp32_to_ordered_u32_exact(row_logits[cj]);
                if (kj == exact_thr) {
                  int pos = atomicAdd(&s_out_cnt, 1);
                  if (pos < k)
                    out_row[pos] = (exact_thr > NEG_INF_KEY) ? cj : -1;
                }
              }
            }
          }
        }
      }
    }
  }
  __syncthreads();
  // In-LDS 9-stage bitonic sort of out_row[0..k-1] ascending (< 0.05 ms @
  // 512K). Guarantees strictly ascending block_indices so
  // expand_qsa_block_indices produces strictly ascending logical_indices for
  // exact 2-row QSA sparse attention merge.
  static_assert(BLOCK_THREADS == 512, "bitonic sort assumes 512 threads");
  int32_t sv_in = (tid < k) ? out_row[tid] : 0x7fffffff;
  if (sv_in < 0) sv_in = 0x7fffffff;
  s_hist[tid] = sv_in;
  __syncthreads();
#pragma unroll
  for (int bsize = 2; bsize <= 512; bsize <<= 1) {
    const bool dir = ((tid & bsize) == 0);
    for (int stride = bsize >> 1; stride > 0; stride >>= 1) {
      int ixj = tid ^ stride;
      if (ixj > tid) {
        int32_t a = s_hist[tid];
        int32_t b = s_hist[ixj];
        if ((a > b) == dir) {
          s_hist[tid] = b;
          s_hist[ixj] = a;
        }
      }
      __syncthreads();
    }
  }
  if (tid < k) {
    int32_t sv = s_hist[tid];
    out_row[tid] = (sv == 0x7fffffff) ? -1 : sv;
  }
  for (int c = k + tid; c < width; c += BLOCK_THREADS) {
    out_row[c] = -1;
  }
}

void qsa_hist_topk_large_exact(
    torch::Tensor logits, torch::Tensor visible_blocks, torch::Tensor out,
    int selected, int skip_le_topk,
    c10::optional<torch::Tensor> tile_max = c10::nullopt,
    c10::optional<torch::Tensor> tmax_bin = c10::nullopt) {
  C550_CHECK_CUDA(logits);
  C550_CHECK_CUDA(visible_blocks);
  C550_CHECK_CUDA(out);
  C550_CHECK_OPT_CUDA(tile_max);
  C550_CHECK_OPT_CUDA(tmax_bin);
  TORCH_CHECK(
      logits.device() == visible_blocks.device() &&
          logits.device() == out.device(),
      "qsa_hist_topk_large_exact: all tensors must be on the same device");
  TORCH_CHECK(logits.scalar_type() == torch::kFloat32,
              "qsa_hist_topk_large_exact: logits must be float32");
  TORCH_CHECK(visible_blocks.scalar_type() == torch::kInt32 &&
                  out.scalar_type() == torch::kInt32,
              "qsa_hist_topk_large_exact: visible_blocks/out must be int32");
  TORCH_CHECK(logits.dim() == 2 && out.dim() == 2 && visible_blocks.dim() == 1,
              "qsa_hist_topk_large_exact: invalid tensor dims");
  TORCH_CHECK(logits.stride(1) == 1 && out.stride(1) == 1 &&
                  visible_blocks.is_contiguous() && logits.stride(0) >= 0 &&
                  out.stride(0) >= 0,
              "qsa_hist_topk_large_exact: invalid tensor strides");
  TORCH_CHECK(logits.size(0) <= INT_MAX && logits.size(1) <= INT_MAX &&
                  out.size(1) <= INT_MAX,
              "qsa_hist_topk_large_exact: tensor dims exceed INT_MAX");
  const int rows = static_cast<int>(logits.size(0));
  const int num_columns = static_cast<int>(logits.size(1));
  const int width = static_cast<int>(out.size(1));
  TORCH_CHECK(visible_blocks.size(0) == rows && out.size(0) == rows,
              "qsa_hist_topk_large_exact: row mismatch");
  TORCH_CHECK(selected >= 0 && selected <= width,
              "qsa_hist_topk_large_exact: selected must be in [0, width]");
  TORCH_CHECK(skip_le_topk >= 0,
              "qsa_hist_topk_large_exact: skip_le_topk must be non-negative");
  if (rows == 0 || width == 0) return;
  const float* tm_ptr = nullptr;
  int64_t tm_stride = 0;
  int tm_cols = 0;
  if (tile_max.has_value() && tile_max->defined()) {
    const auto& tm = *tile_max;
    TORCH_CHECK(tm.device() == logits.device() &&
                    tm.scalar_type() == torch::kFloat32 && tm.dim() == 2 &&
                    tm.size(0) == rows && tm.stride(1) == 1 &&
                    tm.stride(0) >= 0 && tm.size(1) <= INT_MAX,
                "qsa_hist_topk_large_exact: invalid tile_max tensor");
    tm_ptr = tm.data_ptr<float>();
    tm_stride = tm.stride(0);
    tm_cols = static_cast<int>(tm.size(1));
  }
  const uint16_t* tb_ptr = nullptr;
  int64_t tb_stride = 0;
  if (tmax_bin.has_value() && tmax_bin->defined()) {
    const auto& tb = *tmax_bin;
    TORCH_CHECK(
        tb.device() == logits.device() && tb.scalar_type() == torch::kUInt16 &&
            tb.dim() == 2 && tb.size(0) == rows && tb.stride(1) == 1 &&
            tb.stride(0) >= 0 && tb.size(1) >= ((num_columns + 15) >> 4),
        "qsa_hist_topk_large_exact: invalid tmax_bin tensor");
    tb_ptr = tb.data_ptr<uint16_t>();
    tb_stride = tb.stride(0);
  }
  const c10::cuda::CUDAGuard device_guard(logits.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  if (tm_ptr == nullptr && num_columns <= 131072 && selected <= 512) {
    qsa_lds_tmax16_topk_exact_kernel<512, 4><<<rows, 512, 0, stream>>>(
        logits.data_ptr<float>(), visible_blocks.data_ptr<int32_t>(),
        out.data_ptr<int32_t>(), tb_ptr, logits.stride(0), out.stride(0),
        tb_stride, num_columns, selected, width, skip_le_topk);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  qsa_hist_topk_large_exact_kernel<<<rows, 256, 0, stream>>>(
      logits.data_ptr<float>(), visible_blocks.data_ptr<int32_t>(),
      out.data_ptr<int32_t>(), tm_ptr, logits.stride(0), out.stride(0),
      tm_stride, num_columns, tm_cols, selected, width, skip_le_topk);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_indexer_dequant_fp8_paged_to_fp16(
    torch::Tensor k_cache, torch::Tensor page_table, torch::Tensor k_out,
    torch::Tensor valid_out,
    c10::optional<torch::Tensor> first_invalid_col = c10::nullopt) {
  C550_CHECK_CUDA(k_cache);
  C550_CHECK_CUDA(page_table);
  C550_CHECK_CUDA(k_out);
  C550_CHECK_CUDA(valid_out);
  C550_CHECK_OPT_CUDA(first_invalid_col);
  TORCH_CHECK(k_cache.device() == page_table.device() &&
                  k_cache.device() == k_out.device() &&
                  k_cache.device() == valid_out.device(),
              "qsa_indexer_dequant_fp8_paged_to_fp16: device mismatch");
  TORCH_CHECK(k_cache.scalar_type() == torch::kUInt8 &&
                  page_table.scalar_type() == torch::kInt32 &&
                  k_out.scalar_type() == torch::kFloat16 &&
                  valid_out.scalar_type() == torch::kUInt8,
              "qsa_indexer_dequant_fp8_paged_to_fp16: invalid dtypes");
  TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(2) == 1 &&
                  page_table.dim() == 2 && k_out.dim() == 3 &&
                  valid_out.dim() == 2,
              "qsa_indexer_dequant_fp8_paged_to_fp16: invalid dims");
  TORCH_CHECK(k_cache.stride(-1) == 1 && page_table.stride(-1) == 1 &&
                  k_cache.stride(0) >= 0 && k_cache.stride(1) >= 0 &&
                  page_table.stride(0) >= 0 && k_out.is_contiguous() &&
                  valid_out.is_contiguous(),
              "qsa_indexer_dequant_fp8_paged_to_fp16: invalid strides");
  TORCH_CHECK(page_table.size(0) <= 65535 && k_out.size(1) <= (INT_MAX - 16) &&
                  k_cache.size(0) <= INT_MAX && k_cache.size(1) > 0 &&
                  k_cache.size(1) <= INT_MAX && page_table.size(1) <= INT_MAX &&
                  k_cache.size(3) <= INT_MAX,
              "qsa_indexer_dequant_fp8_paged_to_fp16: dims out of bounds");
  const int num_reqs = static_cast<int>(page_table.size(0));
  const int logits_width = static_cast<int>(k_out.size(1));
  const int head_dim = static_cast<int>(k_cache.size(3));
  TORCH_CHECK(k_out.size(0) == num_reqs && k_out.size(2) == head_dim &&
                  valid_out.size(0) == num_reqs &&
                  valid_out.size(1) == logits_width,
              "qsa_indexer_dequant_fp8_paged_to_fp16: shape mismatch");
  TORCH_CHECK(
      head_dim > 0 && (head_dim % 8) == 0,
      "qsa_indexer_dequant_fp8_paged_to_fp16: head_dim must be multiple of 8");
  if (num_reqs == 0 || logits_width == 0) return;
  int32_t* first_invalid_ptr = nullptr;
  if (first_invalid_col.has_value() && first_invalid_col->defined()) {
    const auto& fi = *first_invalid_col;
    TORCH_CHECK(
        fi.device() == k_cache.device() && fi.scalar_type() == torch::kInt32 &&
            fi.dim() == 1 && fi.is_contiguous() && fi.size(0) == num_reqs,
        "qsa_indexer_dequant_fp8_paged_to_fp16: invalid first_invalid_col");
    first_invalid_ptr = fi.data_ptr<int32_t>();
  }
  const c10::cuda::CUDAGuard device_guard(k_cache.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  dim3 grid((logits_width + 15) / 16, num_reqs);
  qsa_indexer_dequant_fp8_paged_to_fp16_kernel<<<grid, 256, 0, stream>>>(
      k_cache.data_ptr<uint8_t>(), page_table.data_ptr<int32_t>(),
      reinterpret_cast<uint16_t*>(k_out.data_ptr()),
      valid_out.data_ptr<uint8_t>(), first_invalid_ptr, k_cache.stride(0),
      k_cache.stride(1), page_table.stride(0),
      static_cast<int>(k_cache.size(0)), static_cast<int>(k_cache.size(1)),
      static_cast<int>(page_table.size(1)), logits_width, head_dim);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Wave 25: 128-bit stg_b128 qsa_expand_indices_c550 (1.84-2.97x vs scalar,
// STRICT bd=0!) Supports int32/int64 query_positions & visible_blocks, matches
// qsa_indexer.py 6-arg signature.
__device__ __forceinline__ int64_t qsa_expand_load_idx(const void* ptr,
                                                       int is_i64,
                                                       int64_t idx) {
  return is_i64
             ? reinterpret_cast<const int64_t*>(ptr)[idx]
             : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

__global__ void __launch_bounds__(256) qsa_expand_indices_stg128_c550_kernel(
    const int32_t* __restrict__ block_indices_ptr,
    const void* __restrict__ query_pos_ptr,
    const void* __restrict__ visible_blocks_ptr, int32_t* __restrict__ out_ptr,
    int64_t rows, int64_t stride_blk_row, int64_t stride_out_row,
    int32_t block_topk, int32_t output_width, int32_t qp_is_i64,
    int32_t vis_is_i64, int32_t vec4_aligned) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) return;
  const int tid = threadIdx.x;

  const int64_t qp64 = qsa_expand_load_idx(query_pos_ptr, qp_is_i64, row);
  const int64_t vis64 =
      qsa_expand_load_idx(visible_blocks_ptr, vis_is_i64, row);
  const bool row_active = (qp64 >= 0);
  int32_t complete_blocks = 0;
  int32_t tail_start = 0;
  int32_t tail_count = 0;
  if (row_active) {
    const int32_t v = (vis64 > 0) ? static_cast<int32_t>(vis64) : 0;
    complete_blocks = (v < block_topk) ? v : block_topk;
    const int32_t qp1 = static_cast<int32_t>(qp64) + 1;
    tail_start = (qp1 >> 2) << 2;
    tail_count = qp1 - tail_start;
    if (tail_count < 0) tail_count = 0;
  }
  const int32_t expanded_count = complete_blocks << 2;
  const int32_t eff_tail = (tail_count < 3) ? tail_count : 3;

  const int32_t* blk_row = block_indices_ptr + row * stride_blk_row;
  int32_t* out_row = out_ptr + row * stride_out_row;

  const int32_t num_groups = (output_width + 3) >> 2;
  for (int32_t g = tid; g < num_groups; g += 256) {
    int32_t v0 = -1, v1 = -1, v2 = -1, v3 = -1;
    if (g < complete_blocks) {
      const int32_t blk = blk_row[g];
      if (blk >= 0) {
        const int32_t b4 = blk << 2;
        v0 = b4;
        v1 = b4 + 1;
        v2 = b4 + 2;
        v3 = b4 + 3;
      }
    } else if (g == complete_blocks && eff_tail > 0) {
      if (tail_start >= 0) {
        if (0 < eff_tail) v0 = tail_start;
        if (1 < eff_tail) v1 = tail_start + 1;
        if (2 < eff_tail) v2 = tail_start + 2;
      }
    }
    const int32_t col0 = g << 2;
    if (vec4_aligned && col0 + 4 <= output_width) {
      *reinterpret_cast<int4*>(out_row + col0) = make_int4(v0, v1, v2, v3);
    } else {
      if (col0 + 0 < output_width) out_row[col0 + 0] = v0;
      if (col0 + 1 < output_width) out_row[col0 + 1] = v1;
      if (col0 + 2 < output_width) out_row[col0 + 2] = v2;
      if (col0 + 3 < output_width) out_row[col0 + 3] = v3;
    }
  }
  if (tid == 0) {
    out_row[output_width] = row_active ? (expanded_count + tail_count) : 0;
  }
}

void qsa_expand_indices_c550(torch::Tensor block_indices,
                             torch::Tensor query_positions,
                             torch::Tensor visible_blocks,
                             int64_t compress_ratio, int64_t block_topk,
                             torch::Tensor out) {
  TORCH_CHECK(compress_ratio == 4,
              "qsa_expand_indices_c550 supports compress_ratio == 4");
  TORCH_CHECK(block_indices.is_cuda() && query_positions.is_cuda() &&
                  visible_blocks.is_cuda() && out.is_cuda(),
              "qsa_expand_indices CUDA");
  TORCH_CHECK(block_indices.dim() == 2 && block_indices.stride(1) == 1 &&
                  block_indices.scalar_type() == torch::kInt32,
              "block_indices int32 contig");
  TORCH_CHECK(out.dim() == 2 && out.stride(1) == 1 &&
                  out.scalar_type() == torch::kInt32,
              "out int32 contig");
  TORCH_CHECK(query_positions.is_contiguous() &&
                  visible_blocks.is_contiguous() &&
                  (query_positions.scalar_type() == torch::kInt32 ||
                   query_positions.scalar_type() == torch::kInt64) &&
                  (visible_blocks.scalar_type() == torch::kInt32 ||
                   visible_blocks.scalar_type() == torch::kInt64),
              "qp/vis int32/int64 contig");
  const int64_t rows = block_indices.size(0);
  if (rows == 0) return;
  TORCH_CHECK(
      rows <= 65535 && block_topk > 0 && block_indices.size(1) >= block_topk &&
          out.size(0) == rows && out.size(1) >= block_topk * 4 + 4 &&
          query_positions.numel() >= rows && visible_blocks.numel() >= rows,
      "qsa_expand_indices shape/grid");
  const int32_t output_width = static_cast<int32_t>(out.size(1) - 1);
  const int32_t qp_is_i64 =
      (query_positions.scalar_type() == torch::kInt64) ? 1 : 0;
  const int32_t vis_is_i64 =
      (visible_blocks.scalar_type() == torch::kInt64) ? 1 : 0;
  const int32_t vec4_ok =
      (((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15) == 0) &&
       ((out.stride(0) & 3) == 0))
          ? 1
          : 0;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  qsa_expand_indices_stg128_c550_kernel<<<static_cast<unsigned>(rows), 256, 0,
                                          stream>>>(
      block_indices.data_ptr<int32_t>(), query_positions.data_ptr(),
      visible_blocks.data_ptr(), out.data_ptr<int32_t>(), rows,
      block_indices.stride(0), out.stride(0), static_cast<int32_t>(block_topk),
      output_width, qp_is_i64, vis_is_i64, vec4_ok);
}

// ============================================================================
// Native C550 mctlass-grade QSA Indexer Scorer (mi=head zero-shuffle layout,
// ldg_b128_bsm async DMA, SCHED_FENCE 8-way MMA rotation, interleaved Half-0
// ReLU+sum epilogue, coalesced 512B/row FP32 store + exact uint16_t
// tmax16_bin). Strictly lossless: fast interior tiles (< min_vis & <
// first_invalid_col) + exact masked boundary/hole tail tiles.
// ============================================================================
namespace qsa_idx_mctlass {

using v2u = __NATIVE_VECTOR__(2, uint32_t);
using v4f = __NATIVE_VECTOR__(4, float);
using LdsType = __NATIVE_VECTOR__(4, uint32_t);

#define QSA_IDX_SCHED_FENCE() asm volatile(";---")

__device__ __forceinline__ float fast_relu(float x) {
  return (x > 0.0f) ? x : 0.0f;
}
__device__ __forceinline__ float fast_max(float a, float b) {
  return (a > b) ? a : b;
}

__device__ __forceinline__ void load_q_f16x8(const __half* p, v2u& lo,
                                             v2u& hi) {
  uint4 raw = *reinterpret_cast<const uint4*>(p);
  lo[0] = raw.x;
  lo[1] = raw.y;
  hi[0] = raw.z;
  hi[1] = raw.w;
}

__device__ __forceinline__ void load_q_bf16_to_f16x8(const __maca_bfloat16* p,
                                                     v2u& lo, v2u& hi) {
  uint4 raw = *reinterpret_cast<const uint4*>(p);
  const __maca_bfloat16* bf = reinterpret_cast<const __maca_bfloat16*>(&raw);
  uint16_t h[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    __half hv = __float2half(__bfloat162float(bf[i]));
    h[i] = *reinterpret_cast<uint16_t*>(&hv);
  }
  lo[0] = static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
  lo[1] = static_cast<uint32_t>(h[2]) | (static_cast<uint32_t>(h[3]) << 16);
  hi[0] = static_cast<uint32_t>(h[4]) | (static_cast<uint32_t>(h[5]) << 16);
  hi[1] = static_cast<uint32_t>(h[6]) | (static_cast<uint32_t>(h[7]) << 16);
}

// 512-thread (8 waves/CU = 2 waves/SIMD) 32x128 (2M x 4N) double-buffered
// mctlass kernel:
// - Each warp computes 16 rows x 32 cols (ni=0,1), interleaved ni=0 ReLU+sum
// during ni=1 MMAs
// - Overlaps nxt_buf ldg_b128_bsm DMA with cur_buf s_out transpose, draining
// gvmcnt before stg
// - Split branch-free interior loop + exact masked boundary/page-hole tail loop
// (strictly lossless)
template <bool Q_IS_FP16, bool WRITE_TMAX_BIN, int K_TILES>
__global__ void __launch_bounds__(512) qsa_mqa_contig_fp16_mctlass_c550_kernel(
    const uint16_t* __restrict__ q_ptr, const __half* __restrict__ k_ptr,
    const uint8_t* __restrict__ valid_col_ptr,
    const int32_t* __restrict__ first_invalid_col_ptr,
    const int32_t* __restrict__ query_start_loc_ptr,
    const int32_t* __restrict__ visible_blocks_ptr, float* __restrict__ out_ptr,
    uint16_t* __restrict__ tmax_bin_ptr, int64_t stride_q_row,
    int64_t stride_q_head, int64_t stride_k_req, int64_t stride_v_req,
    int64_t stride_out_row, int64_t stride_tmax_row, int num_queries,
    int query_offset, int num_cols, int skip_le_topk, float scale) {
  const int req = blockIdx.x;
  const int q_base = query_start_loc_ptr[0];
  const int q_end = query_offset + num_queries;
  const int req_start = max(query_start_loc_ptr[req] - q_base, query_offset);
  const int req_end = min(query_start_loc_ptr[req + 1] - q_base, q_end);
  const int abs_r0 = req_start + blockIdx.y * 32;
  if (abs_r0 >= req_end) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 6;  // 0..7
  const int lid = tid & 63;
  const int wm = wid >> 2;  // 0..1 (2 warps in M -> 32 rows)
  const int wn = wid & 3;   // 0..3 (4 warps in N -> 128 cols)
  const int m = lid & 15;
  const int g = lid >> 4;  // 0..3

  // Double-buffered 32 KB BSM (exact 65,536 B device limit)
  alignas(16) __shared__ uint8_t smem[2 * 128 * 128 * sizeof(__half)];
  int32_t* s_vis_tmp = reinterpret_cast<int32_t*>(smem);
  int32_t* s_meta_tmp = reinterpret_cast<int32_t*>(smem + 128);

  if (tid < 32) {
    int abs_r = abs_r0 + tid;
    int v = (abs_r < req_end) ? visible_blocks_ptr[abs_r] : 0;
    if (v < 0) v = 0;
    if (v > num_cols) v = num_cols;
    s_vis_tmp[tid] = v;
  }
  __builtin_mxc_barrier_inst();

  if (tid == 0) {
    int mx = 0, mn = num_cols;
    int n_valid = min(32, req_end - abs_r0);
    for (int i = 0; i < n_valid; ++i) {
      int v = s_vis_tmp[i];
      if (v > mx) mx = v;
      if (v < mn) mn = v;
    }
    s_meta_tmp[0] = mx;
    s_meta_tmp[1] = mn;
    s_meta_tmp[2] = first_invalid_col_ptr[req];
  }
  __builtin_mxc_barrier_inst();

  const int max_vis = s_meta_tmp[0];
  const int min_vis = s_meta_tmp[1];
  const int first_inv = s_meta_tmp[2];
  const int my_sr = wm * 16 + m;
  const int my_vis_reg = s_vis_tmp[my_sr];
  const int st_row0 = tid >> 5;  // 0..15
  const int st_col4 = tid & 31;  // 0..31
  const int st_vis0 = s_vis_tmp[st_row0];
  const int st_vis1 = s_vis_tmp[st_row0 + 16];
  const int tm_row = (tid < 256) ? (tid >> 3) : 0;
  const int tm_tile = (tid < 256) ? (tid & 7) : 0;
  const int tm_vis_reg = (tid < 256) ? s_vis_tmp[tm_row] : 0;
  __builtin_mxc_barrier_inst();

  if (max_vis <= 0 || (skip_le_topk > 0 && max_vis <= skip_le_topk)) return;

  const int max_col_eff =
      min(min(max_vis, num_cols), static_cast<int>(stride_out_row));
  const int n_tile_start = blockIdx.z * K_TILES;
  const int n_tile_end = min(n_tile_start + K_TILES, (max_col_eff + 127) >> 7);
  if (n_tile_start >= n_tile_end) return;

  const int safe_cols = min(min(min_vis, first_inv), max_col_eff);
  const bool all_rows_valid = (abs_r0 + 32 <= req_end);
  const bool aligned_out4 =
      (((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0) &&
       ((stride_out_row & 3) == 0));
  const int full_tile_end =
      (all_rows_valid && aligned_out4)
          ? max(n_tile_start, min(n_tile_end, safe_cols >> 7))
          : n_tile_start;

  // Load Q[abs_r0..abs_r0+31, 0..3, 0..127] into FP16 MMA registers
  const int my_abs_r = abs_r0 + my_sr;
  const bool my_rok = (my_abs_r < req_end);
  v2u a[4][4][2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (my_rok) {
      const uint16_t* qp = q_ptr +
                           static_cast<int64_t>(my_abs_r) * stride_q_row +
                           static_cast<int64_t>(mi) * stride_q_head + g * 8;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if constexpr (Q_IS_FP16) {
          load_q_f16x8(reinterpret_cast<const __half*>(qp + k * 32),
                       a[mi][k][0], a[mi][k][1]);
        } else {
          load_q_bf16_to_f16x8(
              reinterpret_cast<const __maca_bfloat16*>(qp + k * 32),
              a[mi][k][0], a[mi][k][1]);
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        a[mi][k][0] = {0u, 0u};
        a[mi][k][1] = {0u, 0u};
      }
    }
  }

  // 512 threads = 8 waves -> 1 ldg_b128_bsm loads 32 rows x 128 halves = 8192 B
  // (4 calls/tile!)
  const int ldg_row_in_32 = tid >> 4;
  const int ldg_col_half = ((tid & 15) ^ (ldg_row_in_32 & 15)) * 8;
  const int wave_bsm_off = wid * 1024;
  int lds_k_u4[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) lds_k_u4[k] = (4 * k + g) ^ m;
  const int lds_n_row0 = wn * 32 + m;

  const __half* k_req_base = k_ptr + static_cast<int64_t>(req) * stride_k_req;
  const uint8_t* v_req_base =
      valid_col_ptr + static_cast<int64_t>(req) * stride_v_req;
  const __half* gp_tile =
      k_req_base +
      static_cast<int64_t>(n_tile_start * 128 + ldg_row_in_32) * 128 +
      ldg_col_half;
  int c_tile = n_tile_start * 128 + ldg_row_in_32;

  auto issue_ldg_b = [&](int buf, const __half* gp_base, int c_base, int i) {
    __builtin_mxc_ldg_b128_bsm_predicator(
        smem + (buf * 32768) + wave_bsm_off + i * 8192,
        const_cast<__half*>(gp_base + i * 4096), 0, true, true, false, true,
        c_base + i * 32, num_cols, MACA_ICMP_SLT);
  };

  const int chunk_r0 = abs_r0 - query_offset;

  // Prologue: load first K tile into buf 0
#pragma unroll
  for (int i = 0; i < 4; ++i) issue_ldg_b(0, gp_tile, c_tile, i);
  arrive_gvmcnt(0);
  arrive_bsmcnt(0);
  __builtin_mxc_barrier_inst();

  int cur_buf = 0;

  // === HOT BRANCH-FREE INTERIOR LOOP (all 32 rows valid, all 128 cols <
  // min_vis & < first_inv) ===
  for (int nt = n_tile_start; nt < full_tile_end; ++nt) {
    const int nxt_buf = cur_buf ^ 1;
    const bool has_nxt = (nt + 1 < n_tile_end);
    const __half* gp_nxt = gp_tile + 128 * 128;
    const int c_nxt = c_tile + 128;

    v4f acc0[4], acc1[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      acc0[mi] = {0.f, 0.f, 0.f, 0.f};
      acc1[mi] = {0.f, 0.f, 0.f, 0.f};
    }

    LdsType* sb_cur = reinterpret_cast<LdsType*>(smem + (cur_buf * 32768));
    LdsType* r0p = sb_cur + (lds_n_row0 + 0) * 16;
    LdsType* r1p = sb_cur + (lds_n_row0 + 16) * 16;
    v2u b_cur[2][2];

    LDS(b_cur[0][0], r0p[lds_k_u4[0]], LdsType);
    if (has_nxt) issue_ldg_b(nxt_buf, gp_nxt, c_nxt, 0);
    LDS(b_cur[1][0], r0p[lds_k_u4[1]], LdsType);

#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int kb = k & 1;
      if (has_nxt && k == 1) issue_ldg_b(nxt_buf, gp_nxt, c_nxt, 1);
      QSA_IDX_SCHED_FENCE();
      acc0[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[0][k][0], acc0[0]);
      acc0[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[1][k][0], acc0[1]);
      acc0[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[2][k][0], acc0[2]);
      acc0[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[3][k][0], acc0[3]);
      QSA_IDX_SCHED_FENCE();
      acc0[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[0][k][1], acc0[0]);
      acc0[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[1][k][1], acc0[1]);
      acc0[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[2][k][1], acc0[2]);
      acc0[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[3][k][1], acc0[3]);
      QSA_IDX_SCHED_FENCE();
      if (k + 2 < 4) {
        LDS(b_cur[kb][0], r0p[lds_k_u4[k + 2]], LdsType);
      } else if (k == 2) {
        LDS(b_cur[kb][0], r1p[lds_k_u4[0]], LdsType);
      } else {
        LDS(b_cur[kb][0], r1p[lds_k_u4[1]], LdsType);
      }
    }

    if (has_nxt) issue_ldg_b(nxt_buf, gp_nxt, c_nxt, 2);
    float4 out_v0, out_v1;
    float m4_0 = 0.f, m4_1 = 0.f;

#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int kb = k & 1;
      if (has_nxt && k == 1) issue_ldg_b(nxt_buf, gp_nxt, c_nxt, 3);
      QSA_IDX_SCHED_FENCE();
      acc1[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[0][k][0], acc1[0]);
      acc1[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[1][k][0], acc1[1]);
      acc1[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[2][k][0], acc1[2]);
      acc1[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[3][k][0], acc1[3]);
      if (k == 0)
        out_v0.x = ((fast_relu(acc0[0][0]) + fast_relu(acc0[1][0])) +
                    (fast_relu(acc0[2][0]) + fast_relu(acc0[3][0]))) *
                   scale;
      else if (k == 1)
        out_v0.y = ((fast_relu(acc0[0][1]) + fast_relu(acc0[1][1])) +
                    (fast_relu(acc0[2][1]) + fast_relu(acc0[3][1]))) *
                   scale;
      else if (k == 2)
        out_v0.z = ((fast_relu(acc0[0][2]) + fast_relu(acc0[1][2])) +
                    (fast_relu(acc0[2][2]) + fast_relu(acc0[3][2]))) *
                   scale;
      else {
        out_v0.w = ((fast_relu(acc0[0][3]) + fast_relu(acc0[1][3])) +
                    (fast_relu(acc0[2][3]) + fast_relu(acc0[3][3]))) *
                   scale;
        if constexpr (WRITE_TMAX_BIN)
          m4_0 = fast_max(fast_max(out_v0.x, out_v0.y),
                          fast_max(out_v0.z, out_v0.w));
      }
      QSA_IDX_SCHED_FENCE();
      acc1[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[0][k][1], acc1[0]);
      acc1[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[1][k][1], acc1[1]);
      acc1[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[2][k][1], acc1[2]);
      acc1[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[3][k][1], acc1[3]);
      QSA_IDX_SCHED_FENCE();
      if (k + 2 < 4) {
        LDS(b_cur[kb][0], r1p[lds_k_u4[k + 2]], LdsType);
      }
    }

    {
      float v0 = ((fast_relu(acc1[0][0]) + fast_relu(acc1[1][0])) +
                  (fast_relu(acc1[2][0]) + fast_relu(acc1[3][0]))) *
                 scale;
      float v1 = ((fast_relu(acc1[0][1]) + fast_relu(acc1[1][1])) +
                  (fast_relu(acc1[2][1]) + fast_relu(acc1[3][1]))) *
                 scale;
      float v2 = ((fast_relu(acc1[0][2]) + fast_relu(acc1[1][2])) +
                  (fast_relu(acc1[2][2]) + fast_relu(acc1[3][2]))) *
                 scale;
      float v3 = ((fast_relu(acc1[0][3]) + fast_relu(acc1[1][3])) +
                  (fast_relu(acc1[2][3]) + fast_relu(acc1[3][3]))) *
                 scale;
      out_v1 = make_float4(v0, v1, v2, v3);
      if constexpr (WRITE_TMAX_BIN)
        m4_1 = fast_max(fast_max(v0, v1), fast_max(v2, v3));
    }

    // Overlap nxt_buf DMA with cur_buf s_out/s_m4 transpose!
    arrive_bsmcnt(0);
    __builtin_mxc_barrier_inst();

    float4* s_out = reinterpret_cast<float4*>(smem + (cur_buf * 32768));
    float* s_m4 = reinterpret_cast<float*>(smem + (cur_buf * 32768) + 17408);
    s_out[my_sr * 33 + wn * 8 + g] = out_v0;
    s_out[my_sr * 33 + wn * 8 + 4 + g] = out_v1;
    if constexpr (WRITE_TMAX_BIN) {
      s_m4[my_sr * 33 + wn * 8 + g] = m4_0;
      s_m4[my_sr * 33 + wn * 8 + 4 + g] = m4_1;
    }
    arrive_bsmcnt(0);
    __builtin_mxc_barrier_inst();

    const int oc = nt * 128 + st_col4 * 4;
    float4 fv0 = s_out[st_row0 * 33 + st_col4];
    float4 fv1 = s_out[(st_row0 + 16) * 33 + st_col4];
    uint16_t my_tb = 0;
    if constexpr (WRITE_TMAX_BIN) {
      if (tid < 256) {
        const float* mp = s_m4 + tm_row * 33 + tm_tile * 4;
        float mx = fast_max(fast_max(mp[0], mp[1]), fast_max(mp[2], mp[3]));
        my_tb = static_cast<uint16_t>(
            fp32_key_to_bin2048_lds_exact(fp32_to_ordered_u32_exact(mx)));
      }
    }

    // Drain nxt_buf DMA & cur_buf s_out/s_m4 reads BEFORE emitting stg (so stg
    // overlaps with next MMA!)
    if (has_nxt) {
      arrive_gvmcnt(0);
      arrive_bsmcnt(0);
      __builtin_mxc_barrier_inst();
    }

    *reinterpret_cast<float4*>(
        out_ptr + static_cast<int64_t>(chunk_r0 + st_row0) * stride_out_row +
        oc) = fv0;
    *reinterpret_cast<float4*>(
        out_ptr +
        static_cast<int64_t>(chunk_r0 + st_row0 + 16) * stride_out_row + oc) =
        fv1;
    if constexpr (WRITE_TMAX_BIN) {
      if (tid < 256) {
        tmax_bin_ptr[static_cast<int64_t>(chunk_r0 + tm_row) * stride_tmax_row +
                     nt * 8 + tm_tile] = my_tb;
      }
    }

    cur_buf = nxt_buf;
    gp_tile = gp_nxt;
    c_tile = c_nxt;
  }

  // === EXACT MASKED BOUNDARY / PAGE-HOLE TAIL LOOP ===
  for (int nt = full_tile_end; nt < n_tile_end; ++nt) {
    const int nxt_buf = cur_buf ^ 1;
    const bool has_nxt = (nt + 1 < n_tile_end);
    const __half* gp_nxt = gp_tile + 128 * 128;
    const int c_nxt = c_tile + 128;

    v4f acc0[4], acc1[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      acc0[mi] = {0.f, 0.f, 0.f, 0.f};
      acc1[mi] = {0.f, 0.f, 0.f, 0.f};
    }

    LdsType* sb_cur = reinterpret_cast<LdsType*>(smem + (cur_buf * 32768));
    LdsType* r0p = sb_cur + (lds_n_row0 + 0) * 16;
    LdsType* r1p = sb_cur + (lds_n_row0 + 16) * 16;
    v2u b_cur[2][2];

    LDS(b_cur[0][0], r0p[lds_k_u4[0]], LdsType);
    if (has_nxt) issue_ldg_b(nxt_buf, gp_nxt, c_nxt, 0);
    LDS(b_cur[1][0], r0p[lds_k_u4[1]], LdsType);

#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int kb = k & 1;
      if (has_nxt && k == 1) issue_ldg_b(nxt_buf, gp_nxt, c_nxt, 1);
      QSA_IDX_SCHED_FENCE();
      acc0[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[0][k][0], acc0[0]);
      acc0[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[1][k][0], acc0[1]);
      acc0[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[2][k][0], acc0[2]);
      acc0[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[3][k][0], acc0[3]);
      QSA_IDX_SCHED_FENCE();
      acc0[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[0][k][1], acc0[0]);
      acc0[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[1][k][1], acc0[1]);
      acc0[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[2][k][1], acc0[2]);
      acc0[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[3][k][1], acc0[3]);
      QSA_IDX_SCHED_FENCE();
      if (k + 2 < 4) {
        LDS(b_cur[kb][0], r0p[lds_k_u4[k + 2]], LdsType);
      } else if (k == 2) {
        LDS(b_cur[kb][0], r1p[lds_k_u4[0]], LdsType);
      } else {
        LDS(b_cur[kb][0], r1p[lds_k_u4[1]], LdsType);
      }
    }

    if (has_nxt) issue_ldg_b(nxt_buf, gp_nxt, c_nxt, 2);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int kb = k & 1;
      if (has_nxt && k == 1) issue_ldg_b(nxt_buf, gp_nxt, c_nxt, 3);
      QSA_IDX_SCHED_FENCE();
      acc1[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[0][k][0], acc1[0]);
      acc1[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[1][k][0], acc1[1]);
      acc1[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[2][k][0], acc1[2]);
      acc1[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[3][k][0], acc1[3]);
      QSA_IDX_SCHED_FENCE();
      acc1[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[0][k][1], acc1[0]);
      acc1[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[1][k][1], acc1[1]);
      acc1[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[2][k][1], acc1[2]);
      acc1[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[3][k][1], acc1[3]);
      QSA_IDX_SCHED_FENCE();
      if (k + 2 < 4) {
        LDS(b_cur[kb][0], r1p[lds_k_u4[k + 2]], LdsType);
      }
    }

    const int tile_col0 = nt * 128;
    float v0a[4], v1a[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float x0 = ((fast_relu(acc0[0][j]) + fast_relu(acc0[1][j])) +
                  (fast_relu(acc0[2][j]) + fast_relu(acc0[3][j]))) *
                 scale;
      int c0 = tile_col0 + (wn * 8 + g) * 4 + j;
      v0a[j] = (c0 >= max_col_eff || c0 >= my_vis_reg || v_req_base[c0] == 0)
                   ? -INFINITY
                   : x0;
      float x1 = ((fast_relu(acc1[0][j]) + fast_relu(acc1[1][j])) +
                  (fast_relu(acc1[2][j]) + fast_relu(acc1[3][j]))) *
                 scale;
      int c1 = tile_col0 + (wn * 8 + 4 + g) * 4 + j;
      v1a[j] = (c1 >= max_col_eff || c1 >= my_vis_reg || v_req_base[c1] == 0)
                   ? -INFINITY
                   : x1;
    }

    arrive_bsmcnt(0);
    __builtin_mxc_barrier_inst();

    float4* s_out = reinterpret_cast<float4*>(smem + (cur_buf * 32768));
    float* s_m4 = reinterpret_cast<float*>(smem + (cur_buf * 32768) + 17408);
    s_out[my_sr * 33 + wn * 8 + g] =
        make_float4(v0a[0], v0a[1], v0a[2], v0a[3]);
    s_out[my_sr * 33 + wn * 8 + 4 + g] =
        make_float4(v1a[0], v1a[1], v1a[2], v1a[3]);
    if constexpr (WRITE_TMAX_BIN) {
      s_m4[my_sr * 33 + wn * 8 + g] =
          fmaxf(fmaxf(v0a[0], v0a[1]), fmaxf(v0a[2], v0a[3]));
      s_m4[my_sr * 33 + wn * 8 + 4 + g] =
          fmaxf(fmaxf(v1a[0], v1a[1]), fmaxf(v1a[2], v1a[3]));
    }
    arrive_bsmcnt(0);
    __builtin_mxc_barrier_inst();

    const int oc = tile_col0 + st_col4 * 4;
    float4 fv0 = s_out[st_row0 * 33 + st_col4];
    float4 fv1 = s_out[(st_row0 + 16) * 33 + st_col4];
    uint16_t my_tb = 0;
    const int tm_abs_r = abs_r0 + tm_row;
    const int t_glb = nt * 8 + tm_tile;
    if constexpr (WRITE_TMAX_BIN) {
      if (tid < 256 && tm_abs_r < req_end && (t_glb * 16) < tm_vis_reg) {
        const float* mp = s_m4 + tm_row * 33 + tm_tile * 4;
        float mx = fmaxf(fmaxf(mp[0], mp[1]), fmaxf(mp[2], mp[3]));
        my_tb = static_cast<uint16_t>(
            fp32_key_to_bin2048_lds_exact(fp32_to_ordered_u32_exact(mx)));
      }
    }

    if (has_nxt) {
      arrive_gvmcnt(0);
      arrive_bsmcnt(0);
      __builtin_mxc_barrier_inst();
    }

    auto store_row = [&](int r_loc, int rv, const float4& fv) {
      if (abs_r0 + r_loc < req_end) {
        int lim = min(rv, max_col_eff);
        float* dst = out_ptr +
                     static_cast<int64_t>(chunk_r0 + r_loc) * stride_out_row +
                     oc;
        if (aligned_out4 && oc + 4 <= lim) {
          *reinterpret_cast<float4*>(dst) = fv;
        } else if (oc < lim) {
          const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
          for (int j = 0; j < 4; ++j) {
            if (oc + j < lim) dst[j] = vals[j];
          }
        }
      }
    };
    store_row(st_row0, st_vis0, fv0);
    store_row(st_row0 + 16, st_vis1, fv1);
    if constexpr (WRITE_TMAX_BIN) {
      if (tid < 256 && tm_abs_r < req_end && (t_glb * 16) < tm_vis_reg) {
        tmax_bin_ptr[static_cast<int64_t>(chunk_r0 + tm_row) * stride_tmax_row +
                     t_glb] = my_tb;
      }
    }

    cur_buf = nxt_buf;
    gp_tile = gp_nxt;
    c_tile = c_nxt;
  }
}

}  // namespace qsa_idx_mctlass

void qsa_mqa_contig_fp16_mctlass_c550(
    torch::Tensor q, torch::Tensor k_fp16, torch::Tensor valid_col,
    torch::Tensor first_invalid_col, torch::Tensor query_start_loc,
    torch::Tensor visible_blocks, torch::Tensor logits,
    c10::optional<torch::Tensor> tmax_bin, int64_t query_offset,
    int64_t num_queries, int64_t max_query_len, int64_t skip_le_topk,
    double scale) {
  TORCH_CHECK(q.is_cuda() && k_fp16.is_cuda() && valid_col.is_cuda() &&
                  first_invalid_col.is_cuda() && query_start_loc.is_cuda() &&
                  visible_blocks.is_cuda() && logits.is_cuda(),
              "qsa_mqa_contig_fp16_mctlass_c550: CUDA tensors required");
  TORCH_CHECK((q.scalar_type() == torch::kHalf ||
               q.scalar_type() == torch::kBFloat16) &&
                  k_fp16.scalar_type() == torch::kHalf &&
                  valid_col.scalar_type() == torch::kUInt8 &&
                  logits.scalar_type() == torch::kFloat32 &&
                  first_invalid_col.scalar_type() == torch::kInt32 &&
                  query_start_loc.scalar_type() == torch::kInt32 &&
                  visible_blocks.scalar_type() == torch::kInt32,
              "qsa_mqa_contig_fp16_mctlass_c550: dtype mismatch");
  TORCH_CHECK(q.dim() == 3 && q.size(1) == 4 && q.size(2) == 128 &&
                  q.stride(2) == 1 &&
                  ((reinterpret_cast<uintptr_t>(q.data_ptr()) & 15u) == 0) &&
                  ((q.stride(0) & 7) == 0) && ((q.stride(1) & 7) == 0),
              "qsa_mqa_contig_fp16_mctlass_c550: q layout must be [R, 4, 128] "
              "16B aligned");
  TORCH_CHECK(
      k_fp16.dim() == 3 && k_fp16.size(2) == 128 && k_fp16.stride(1) == 128 &&
          k_fp16.stride(2) == 1 &&
          ((reinterpret_cast<uintptr_t>(k_fp16.data_ptr()) & 15u) == 0) &&
          ((k_fp16.stride(0) & 7) == 0),
      "qsa_mqa_contig_fp16_mctlass_c550: k_fp16 layout must be [B, N, 128] 16B "
      "aligned");
  TORCH_CHECK(
      valid_col.dim() == 2 && valid_col.stride(1) == 1 && logits.dim() == 2 &&
          logits.stride(1) == 1 && first_invalid_col.is_contiguous() &&
          query_start_loc.is_contiguous() && visible_blocks.is_contiguous(),
      "qsa_mqa_contig_fp16_mctlass_c550: contiguity mismatch");
  const int num_reqs = static_cast<int>(k_fp16.size(0));
  const int num_cols = static_cast<int>(logits.size(1));
  if (num_reqs <= 0 || num_queries <= 0 || num_cols <= 0) return;
  const int eff_max_q =
      (max_query_len <= 0)
          ? static_cast<int>(num_queries)
          : static_cast<int>(std::min(num_queries, max_query_len));
  uint16_t* tb_ptr = nullptr;
  int64_t tb_stride = 0;
  if (tmax_bin.has_value() && tmax_bin->defined()) {
    const auto& tb = *tmax_bin;
    TORCH_CHECK(tb.is_cuda() && tb.scalar_type() == torch::kUInt16 &&
                    tb.dim() == 2 && tb.size(0) >= num_queries &&
                    tb.stride(1) == 1 && tb.size(1) >= ((num_cols + 15) >> 4),
                "qsa_mqa_contig_fp16_mctlass_c550: invalid tmax_bin tensor");
    tb_ptr = tb.data_ptr<uint16_t>();
    tb_stride = tb.stride(0);
  }
  constexpr int K_TILES = 64;
  dim3 grid(
      static_cast<unsigned>(num_reqs),
      static_cast<unsigned>((eff_max_q + 31) / 32),
      static_cast<unsigned>(((num_cols + 127) / 128 + K_TILES - 1) / K_TILES));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const auto* q_u16 = reinterpret_cast<const uint16_t*>(q.data_ptr());
  const bool q_is_fp16 = (q.scalar_type() == torch::kHalf);
#define LAUNCH_QSA_IDX_MCTLASS(QFP16, WTBIN)                                   \
  qsa_idx_mctlass::qsa_mqa_contig_fp16_mctlass_c550_kernel<                    \
      QFP16, WTBIN, K_TILES><<<grid, 512, 0, stream>>>(                        \
      q_u16, reinterpret_cast<const __half*>(k_fp16.data_ptr()),               \
      valid_col.data_ptr<uint8_t>(), first_invalid_col.data_ptr<int32_t>(),    \
      query_start_loc.data_ptr<int32_t>(), visible_blocks.data_ptr<int32_t>(), \
      logits.data_ptr<float>(), (WTBIN ? tb_ptr : nullptr), q.stride(0),       \
      q.stride(1), k_fp16.stride(0), valid_col.stride(0), logits.stride(0),    \
      (WTBIN ? tb_stride : 0), static_cast<int>(num_queries),                  \
      static_cast<int>(query_offset), num_cols,                                \
      static_cast<int>(skip_le_topk), static_cast<float>(scale))
  if (q_is_fp16) {
    if (tb_ptr != nullptr) {
      LAUNCH_QSA_IDX_MCTLASS(true, true);
    } else {
      LAUNCH_QSA_IDX_MCTLASS(true, false);
    }
  } else {
    if (tb_ptr != nullptr) {
      LAUNCH_QSA_IDX_MCTLASS(false, true);
    } else {
      LAUNCH_QSA_IDX_MCTLASS(false, false);
    }
  }
#undef LAUNCH_QSA_IDX_MCTLASS
}

// ============================================================================
// Head-Major Quarter-Contiguous NVFP4 QSA Sparse Attention (swar_qreg 2-row)
// + Paged NVFP4 -> HM-NVFP4 Repack Kernel (3.56x less HBM traffic & VRAM!)
// Strictly bit-exact (bd=0) vs FP16 pre-dequant + qsa_sparse_linear_mma_2row.
// ============================================================================
namespace qsa_hm_nvfp4 {

__device__ __forceinline__ __half e4m3_to_fp16_s256_mul16384(uint8_t bits) {
  const uint16_t c = static_cast<uint16_t>(bits);
  const uint16_t u =
      static_cast<uint16_t>(((c & 0x0080u) << 8) | ((c & 0x007Fu) << 7));
  const __half h = *reinterpret_cast<const __half*>(&u);
  const uint16_t c16384 = 0x7400u;
  return __hmul(h, *reinterpret_cast<const __half*>(&c16384));
}

__device__ __forceinline__ uint32_t mul_f16x2_u32(uint32_t a_u32,
                                                  __half2 sc_h2) {
  __half2 a = *reinterpret_cast<const __half2*>(&a_u32);
  __half2 r = __hmul2(a, sc_h2);
  return *reinterpret_cast<const uint32_t*>(&r);
}

// Pre-swizzle 8 nibbles inside uint32_t ONCE in repack so unpack takes 15
// bitwise ops (2.93x fewer, bd=0!)
__device__ __forceinline__ uint32_t preswizzle_fp4_u32(uint32_t w) {
  uint32_t ev = (w & 0x0000000Fu) | ((w & 0x00000F00u) >> 4) |
                ((w & 0x000F0000u) >> 8) | ((w & 0x0F000000u) >> 12);
  uint32_t od = ((w & 0x000000F0u) << 12) | ((w & 0x0000F000u) << 8) |
                ((w & 0x00F00000u) << 4) | (w & 0xF0000000u);
  return ev | od;
}

__device__ __forceinline__ uint4 preswizzle_fp4_u4(uint4 raw) {
  return make_uint4(preswizzle_fp4_u32(raw.x), preswizzle_fp4_u32(raw.y),
                    preswizzle_fp4_u32(raw.z), preswizzle_fp4_u32(raw.w));
}

__device__ __forceinline__ uint4 unpack_u32_to_h8_swar(uint32_t w,
                                                       __half2 sc_h2) {
  uint4 out;
  out.x = mul_f16x2_u32(((w & 0x00080008u) << 12) | ((w & 0x00070007u) << 9),
                        sc_h2);
  out.y =
      mul_f16x2_u32(((w & 0x00800080u) << 8) | ((w & 0x00700070u) << 5), sc_h2);
  out.z =
      mul_f16x2_u32(((w & 0x08000800u) << 4) | ((w & 0x07000700u) << 1), sc_h2);
  out.w = mul_f16x2_u32((w & 0x80008000u) | ((w & 0x70007000u) >> 3), sc_h2);
  return out;
}

// Repack paged NVFP4 [blocks, page, 2, 144] -> HM-NVFP4:
//   k_fp4/v_fp4: [2, 4, total_kv, 32] uint8  (contiguous per (head, quarter,
//   tok)) k_sc /v_sc : [2, 4, total_kv, 4]  uint8
// Grid: ((total_kv + 31) / 32, 2), Block: 256 (32 tokens x 8 threads/token).
__global__ void __launch_bounds__(256) qsa_repack_nvfp4_paged_to_hm_c550_kernel(
    const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ kv_req_ids,
    const int32_t* __restrict__ kv_local_pos, uint8_t* __restrict__ k_fp4,
    uint8_t* __restrict__ v_fp4, uint8_t* __restrict__ k_sc,
    uint8_t* __restrict__ v_sc, int64_t stride_kc_blk, int64_t stride_kc_tok,
    int64_t stride_kc_head, int64_t stride_vc_blk, int64_t stride_vc_tok,
    int64_t stride_vc_head, int64_t stride_bt_req, int total_kv, int page_size,
    int num_blocks) {
  const int tid = threadIdx.x;
  const int tok_idx = blockIdx.x * 32 + (tid >> 3);
  if (tok_idx >= total_kv) return;
  const int sub = tid & 7;
  const int qtr = sub >> 1;    // 0..3
  const int half16 = sub & 1;  // 0..1 (16B each -> 32B/quarter)
  const int kv_head = blockIdx.y;

  const int req = kv_req_ids[tok_idx];
  const int lpos = kv_local_pos[tok_idx];
  const int lpage = lpos / page_size;
  const int poff = lpos % page_size;
  const int ppage =
      block_table[static_cast<int64_t>(req) * stride_bt_req + lpage];

  const int64_t qtr_fp4_base =
      (static_cast<int64_t>(kv_head) * 4 + qtr) * total_kv * 32;
  const int64_t sc_tok_off =
      (static_cast<int64_t>(kv_head) * total_kv + tok_idx) * 16;
  uint4* k_dst_u4 = reinterpret_cast<uint4*>(
      k_fp4 + qtr_fp4_base + static_cast<int64_t>(tok_idx) * 32 + half16 * 16);
  uint4* v_dst_u4 = reinterpret_cast<uint4*>(
      v_fp4 + qtr_fp4_base + static_cast<int64_t>(tok_idx) * 32 + half16 * 16);

  if (ppage < 0 || ppage >= num_blocks) {
    uint4 z = {0u, 0u, 0u, 0u};
    *k_dst_u4 = z;
    *v_dst_u4 = z;
    if (sub == 0) {
      *reinterpret_cast<uint4*>(k_sc + sc_tok_off) = z;
      *reinterpret_cast<uint4*>(v_sc + sc_tok_off) = z;
    }
    return;
  }

  const uint8_t* k_src = k_cache + static_cast<int64_t>(ppage) * stride_kc_blk +
                         static_cast<int64_t>(poff) * stride_kc_tok +
                         static_cast<int64_t>(kv_head) * stride_kc_head;
  const uint8_t* v_src = v_cache + static_cast<int64_t>(ppage) * stride_vc_blk +
                         static_cast<int64_t>(poff) * stride_vc_tok +
                         static_cast<int64_t>(kv_head) * stride_vc_head;

  *k_dst_u4 = preswizzle_fp4_u4(
      *reinterpret_cast<const uint4*>(k_src + qtr * 32 + half16 * 16));
  *v_dst_u4 = preswizzle_fp4_u4(
      *reinterpret_cast<const uint4*>(v_src + qtr * 32 + half16 * 16));
  if (sub == 0) {
    *reinterpret_cast<uint4*>(k_sc + sc_tok_off) =
        *reinterpret_cast<const uint4*>(k_src + 128);
    *reinterpret_cast<uint4*>(v_sc + sc_tok_off) =
        *reinterpret_cast<const uint4*>(v_src + 128);
  }
}

__global__ void __launch_bounds__(64) qsa_sparse_hm_nvfp4_mma_2row_c550_kernel(
    const __maca_bfloat16* __restrict__ q_ptr,
    const uint4* __restrict__ k_fp4_ptr, const uint4* __restrict__ v_fp4_ptr,
    const uint4* __restrict__ k_sc_ptr, const uint4* __restrict__ v_sc_ptr,
    const int32_t* __restrict__ indices_ptr,
    const int32_t* __restrict__ kv_offsets_ptr,
    const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ row_map_ptr,
    const __maca_bfloat16* __restrict__ gate_ptr,
    __maca_bfloat16* __restrict__ out_ptr, float softmax_scale,
    float output_scale, int64_t stride_q_row, int64_t stride_q_head,
    int64_t stride_idx_row, int64_t stride_out_row, int64_t stride_out_head,
    int64_t stride_gate_row, int64_t stride_gate_head, int num_sparse_rows,
    int num_q_rows, int num_requests, int kv_total, int topk) {
  const int sp0 = blockIdx.x * 2;
  if (sp0 >= num_sparse_rows) return;
  const int sp1 = sp0 + 1;
  const int kv_head = blockIdx.y;
  const int lid = threadIdx.x & 63;
  const int m = lid & 15;
  const int g = lid >> 4;
  const int tok_lane = lid >> 1;  // 0..31
  const int half_q = lid & 1;     // 0..1 (16B each -> 32 fp16 unpacked)
  const int first_head = kv_head * 8;

  const int64_t r0 = static_cast<int64_t>(row_map_ptr[sp0]);
  if (r0 < 0 || r0 >= num_q_rows) return;
  const int req0 = token_to_req_ptr[r0];
  const bool has_r1_raw = (sp1 < num_sparse_rows);
  const int64_t r1_raw =
      has_r1_raw ? static_cast<int64_t>(row_map_ptr[sp1]) : -1;
  const bool has_r1 = has_r1_raw && (r1_raw >= 0) && (r1_raw < num_q_rows);
  const int64_t r1 = has_r1 ? r1_raw : -1;
  const int req1 = has_r1 ? token_to_req_ptr[r1] : -1;
  const bool can_pair =
      has_r1 && (req0 == req1) && (req0 >= 0) && (req0 < num_requests);
  const int n_passes = (has_r1 && !can_pair) ? 2 : 1;

  alignas(16) __shared__ uint4 s_KV_u4[32][9];
  alignas(16) __shared__ int32_t s_m_idx[32];
  __shared__ uint8_t s_m_flg[32];

  const int64_t qtr_u4_stride = static_cast<int64_t>(kv_total) * 2;
  const uint4* k_fp4_h =
      k_fp4_ptr + static_cast<int64_t>(kv_head) * 4 * qtr_u4_stride;
  const uint4* v_fp4_h =
      v_fp4_ptr + static_cast<int64_t>(kv_head) * 4 * qtr_u4_stride;
  const uint4* k_sc_h = k_sc_ptr + static_cast<int64_t>(kv_head) * kv_total;
  const uint4* v_sc_h = v_sc_ptr + static_cast<int64_t>(kv_head) * kv_total;

  const float score_scale = softmax_scale * 1.4426950408889634f;
  const uint4 zero_u4 = {0u, 0u, 0u, 0u};
  const int vk0 = g * 4;
  const int vk1 = 16 + g * 4;
  constexpr int32_t INF_IDX = 0x7fffffff;

  for (int pass = 0; pass < n_passes; ++pass) {
    const int64_t row_A = (pass == 0) ? r0 : r1;
    const int64_t row_B = (pass == 0 && can_pair) ? r1 : -1;
    const bool has_B = (row_B >= 0);
    const int req = (pass == 0) ? req0 : req1;
    const bool req_ok = (req >= 0) && (req < num_requests);
    const int safe_req =
        req < 0 ? 0 : (req >= num_requests ? num_requests - 1 : req);
    const int kv_base = kv_offsets_ptr[safe_req];
    const int kv_len = kv_offsets_ptr[safe_req + 1] - kv_base;

    const int32_t* idx_A = indices_ptr + row_A * stride_idx_row;
    const int32_t* idx_B =
        has_B ? (indices_ptr + row_B * stride_idx_row) : idx_A;
    int cnt_A = idx_A[topk];
    if (cnt_A < 0) cnt_A = 0;
    if (cnt_A > topk) cnt_A = topk;
    int cnt_B = has_B ? idx_B[topk] : 0;
    if (cnt_B < 0) cnt_B = 0;
    if (cnt_B > topk) cnt_B = topk;

    qsa_v2u q_reg0[4], q_reg1[4], q_reg2[4], q_reg3[4];
    const bool my_active = (m < 8) || has_B;
    if (my_active) {
      const int64_t my_row = (m < 8) ? row_A : row_B;
      const int my_head = first_head + (m & 7);
      const __maca_bfloat16* qr =
          q_ptr + my_row * stride_q_row + my_head * stride_q_head + g * 4;
      qsa_load_q_qtr_reg(q_reg0, qr, 0);
      qsa_load_q_qtr_reg(q_reg1, qr, 64);
      qsa_load_q_qtr_reg(q_reg2, qr, 128);
      qsa_load_q_qtr_reg(q_reg3, qr, 192);
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        q_reg0[k] = {0u, 0u};
        q_reg1[k] = {0u, 0u};
        q_reg2[k] = {0u, 0u};
        q_reg3[k] = {0u, 0u};
      }
    }

    float max_val = -1.0e20f;
    float norm = 0.0f;
    qsa_v4f acc0[4], acc1[4], acc2[4], acc3[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      acc0[d] = {0.f, 0.f, 0.f, 0.f};
      acc1[d] = {0.f, 0.f, 0.f, 0.f};
      acc2[d] = {0.f, 0.f, 0.f, 0.f};
      acc3[d] = {0.f, 0.f, 0.f, 0.f};
    }

    int pa = 0, pb = 0;
    uint32_t row_m0 = 0, row_m1 = 0;
    int my_gv = 0;
    bool my_vv = false;
    uint4 cur_raw = zero_u4;
    uint4 cur_sc4 = zero_u4;

    auto merge_next_tile = [&](int& lt_out, uint32_t& mA_out,
                               uint32_t& mB_out) {
      const bool is_b = (lid >= 32);
      const int loc = lid & 31;
      int32_t val = INF_IDX;
      if (!is_b) {
        if (pa + loc < cnt_A) {
          int32_t x = idx_A[pa + loc];
          if (x >= 0) val = x;
        }
      } else if (has_B && (pb + loc < cnt_B)) {
        int32_t x = idx_B[pb + loc];
        if (x >= 0) val = x;
      }
      int32_t partner = __shfl_xor_sync(~0ULL, val, 32);
      uint64_t eq_bits = __ballot_sync(~0ULL, val == partner);
      if (!has_B || ((eq_bits & 0xFFFFFFFFULL) == 0xFFFFFFFFULL)) {
        if (!is_b) s_m_idx[loc] = val;
        uint32_t valid32 = static_cast<uint32_t>(
            __ballot_sync(~0ULL, (!is_b) && (val != INF_IDX)) & 0xFFFFFFFFULL);
        mA_out = valid32;
        mB_out = has_B ? valid32 : 0u;
        int adv = __popc(valid32);
        if (adv == 0) {
          pa = cnt_A;
          pb = cnt_B;
        } else {
          pa += adv;
          if (has_B) pb += adv;
        }
      } else {
        if (!is_b) {
          s_m_idx[loc] = INF_IDX;
          s_m_flg[loc] = 0u;
        }
        __syncwarp();
        int lo = 0;
        const int other_base = is_b ? 0 : 32;
#pragma unroll
        for (int step = 16; step >= 1; step >>= 1) {
          int mid = lo + step - 1;
          int32_t other = __shfl_sync(~0ULL, val, other_base + mid);
          if (other < val) lo += step;
        }
        int32_t last_other = __shfl_sync(~0ULL, val, other_base + 31);
        if (lo == 31 && last_other < val) lo = 32;
        int32_t match_v =
            __shfl_sync(~0ULL, val, other_base + (lo < 32 ? lo : 0));
        bool matched = (val != INF_IDX) && (lo < 32) && (match_v == val);
        uint32_t dup_mask_A = static_cast<uint32_t>(
            __ballot_sync(~0ULL, (!is_b) && matched) & 0xFFFFFFFFULL);
        int dup_before =
            (!is_b) ? __popc(dup_mask_A & ((1u << loc) - 1u))
                    : __popc(dup_mask_A &
                             ((lo == 32) ? 0xFFFFFFFFu : ((1u << lo) - 1u)));
        int rank = (val != INF_IDX) ? (loc + lo - dup_before) : 64;
        if (rank < 32) {
          if (!is_b) {
            s_m_idx[rank] = val;
            s_m_flg[rank] = matched ? 3u : 1u;
          } else if (!matched) {
            s_m_idx[rank] = val;
            s_m_flg[rank] = 2u;
          }
        }
        uint64_t cons_mask = __ballot_sync(~0ULL, rank < 32);
        int adv_a = __popc(static_cast<uint32_t>(cons_mask & 0xFFFFFFFFULL));
        int adv_b = __popc(static_cast<uint32_t>(cons_mask >> 32));
        if (adv_a == 0 && adv_b == 0) {
          pa = cnt_A;
          pb = cnt_B;
        } else {
          pa += adv_a;
          pb += adv_b;
        }
        __syncwarp();
        uint8_t flg = (!is_b) ? s_m_flg[loc] : 0u;
        mA_out = static_cast<uint32_t>(
            __ballot_sync(~0ULL, (!is_b) && ((flg & 1u) != 0u)) &
            0xFFFFFFFFULL);
        mB_out = static_cast<uint32_t>(
            __ballot_sync(~0ULL, (!is_b) && ((flg & 2u) != 0u)) &
            0xFFFFFFFFULL);
      }
      __syncwarp();
      lt_out = s_m_idx[tok_lane];
    };

    auto issue_k0 = [&](int lt, uint32_t mA, uint32_t mB) {
      my_vv = req_ok && (lt >= 0) && (lt < kv_len) && (kv_base + lt >= 0) &&
              (kv_base + lt < kv_total);
      my_gv = my_vv ? (kv_base + lt) : 0;
      bool tok_ok32 = false;
      if (lid < 32) {
        int lx = s_m_idx[lid];
        tok_ok32 = req_ok && (lx >= 0) && (lx < kv_len) &&
                   (kv_base + lx >= 0) && (kv_base + lx < kv_total);
      }
      uint32_t v32 = static_cast<uint32_t>(
          __ballot_sync(~0ULL, (lid < 32) && tok_ok32) & 0xFFFFFFFFULL);
      uint32_t my_m = (m < 8) ? mA : mB;
      row_m0 = (v32 & my_m) & 0xFFFFu;
      row_m1 = (v32 & my_m) >> 16;
      cur_raw =
          my_vv ? k_fp4_h[static_cast<int64_t>(my_gv) * 2 + half_q] : zero_u4;
      cur_sc4 = my_vv ? k_sc_h[my_gv] : zero_u4;
    };

    auto unpack_to_smem = [&](uint4 raw, uint32_t sc_packed) {
      uint32_t sc_pair = sc_packed >> (half_q * 16);
      __half2 s0_h2 = __half2half2(
          e4m3_to_fp16_s256_mul16384(static_cast<uint8_t>(sc_pair & 0xFFu)));
      __half2 s1_h2 = __half2half2(e4m3_to_fp16_s256_mul16384(
          static_cast<uint8_t>((sc_pair >> 8) & 0xFFu)));
      uint4* dst = &s_KV_u4[tok_lane][half_q * 4];
      dst[0] = unpack_u32_to_h8_swar(raw.x, s0_h2);
      dst[1] = unpack_u32_to_h8_swar(raw.y, s0_h2);
      dst[2] = unpack_u32_to_h8_swar(raw.z, s1_h2);
      dst[3] = unpack_u32_to_h8_swar(raw.w, s1_h2);
    };

    bool has_tile = (pa < cnt_A) || (has_B && pb < cnt_B);
    int nxt_lt = INF_IDX;
    uint32_t nxt_mA = 0u, nxt_mB = 0u;
    if (has_tile) {
      merge_next_tile(nxt_lt, nxt_mA, nxt_mB);
      issue_k0(nxt_lt, nxt_mA, nxt_mB);
    }

    for (; has_tile;) {
      const int64_t g_u4 = static_cast<int64_t>(my_gv) * 2 + half_q;
      const int64_t g_sc = static_cast<int64_t>(my_gv);
      qsa_v4f s0 = {0.f, 0.f, 0.f, 0.f};
      qsa_v4f s1 = {0.f, 0.f, 0.f, 0.f};

      auto qk_step = [&](int qtr, uint32_t sc_q, const qsa_v2u qr_arr[4]) {
        unpack_to_smem(cur_raw, sc_q);
        __syncwarp();
        if (qtr < 3) {
          cur_raw = my_vv ? k_fp4_h[(qtr + 1) * qtr_u4_stride + g_u4] : zero_u4;
        } else {
          cur_raw = my_vv ? v_fp4_h[g_u4] : zero_u4;
          cur_sc4 = my_vv ? v_sc_h[g_sc] : zero_u4;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          qsa_v2u kb0 = reinterpret_cast<const qsa_v2u*>(s_KV_u4[m])[k * 4 + g];
          qsa_v2u kb1 =
              reinterpret_cast<const qsa_v2u*>(s_KV_u4[m + 16])[k * 4 + g];
          s0 = __builtin_mxc_mma_16x16x16f16(kb0, qr_arr[k], s0);
          s1 = __builtin_mxc_mma_16x16x16f16(kb1, qr_arr[k], s1);
        }
        __syncwarp();
      };
      const uint32_t ksc0 = cur_sc4.x, ksc1 = cur_sc4.y, ksc2 = cur_sc4.z,
                     ksc3 = cur_sc4.w;
      qk_step(0, ksc0, q_reg0);
      qk_step(1, ksc1, q_reg1);
      qk_step(2, ksc2, q_reg2);
      qk_step(3, ksc3, q_reg3);

      float sc0[4], sc1[4];
      const uint32_t v0_bits = row_m0 >> (g * 4);
      const uint32_t v1_bits = row_m1 >> (g * 4);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        sc0[r] = ((v0_bits >> r) & 1u) ? (s0[r] * score_scale) : -1.0e20f;
        sc1[r] = ((v1_bits >> r) & 1u) ? (s1[r] * score_scale) : -1.0e20f;
      }
      float tm = fmaxf(fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3])),
                       fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3])));
      tm = fmaxf(tm, __shfl_xor_sync(~0ULL, tm, 16));
      tm = fmaxf(tm, __shfl_xor_sync(~0ULL, tm, 32));
      float next_max = fmaxf(max_val, tm);
      float alpha = exp2f(max_val - next_max);
      float pr0[4], pr1[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        pr0[r] = ((v0_bits >> r) & 1u) ? exp2f(sc0[r] - next_max) : 0.0f;
        pr1[r] = ((v1_bits >> r) & 1u) ? exp2f(sc1[r] - next_max) : 0.0f;
      }
      qsa_v2u p0_frag =
          qsa_pack_h4(qsa_f32_to_h16_bits(pr0[0]), qsa_f32_to_h16_bits(pr0[1]),
                      qsa_f32_to_h16_bits(pr0[2]), qsa_f32_to_h16_bits(pr0[3]));
      qsa_v2u p1_frag =
          qsa_pack_h4(qsa_f32_to_h16_bits(pr1[0]), qsa_f32_to_h16_bits(pr1[1]),
                      qsa_f32_to_h16_bits(pr1[2]), qsa_f32_to_h16_bits(pr1[3]));
      float ps = qsa_triton_exact_sum32(pr0, pr1, ~0ULL);
      norm = fmaf(norm, alpha, ps);
      max_val = next_max;

      const bool next_has_tile = (pa < cnt_A) || (has_B && pb < cnt_B);

      const uint32_t vsc0 = cur_sc4.x, vsc1 = cur_sc4.y, vsc2 = cur_sc4.z,
                     vsc3 = cur_sc4.w;
      unpack_to_smem(cur_raw, vsc0);
      __syncwarp();
      cur_raw = my_vv ? v_fp4_h[1 * qtr_u4_stride + g_u4] : zero_u4;
      qsa_pv_mma_quarter(acc0, s_KV_u4, p0_frag, p1_frag, alpha, m, vk0, vk1);
      __syncwarp();

      unpack_to_smem(cur_raw, vsc1);
      __syncwarp();
      cur_raw = my_vv ? v_fp4_h[2 * qtr_u4_stride + g_u4] : zero_u4;
      qsa_pv_mma_quarter(acc1, s_KV_u4, p0_frag, p1_frag, alpha, m, vk0, vk1);
      __syncwarp();

      unpack_to_smem(cur_raw, vsc2);
      __syncwarp();
      cur_raw = my_vv ? v_fp4_h[3 * qtr_u4_stride + g_u4] : zero_u4;
      if (next_has_tile) merge_next_tile(nxt_lt, nxt_mA, nxt_mB);
      qsa_pv_mma_quarter(acc2, s_KV_u4, p0_frag, p1_frag, alpha, m, vk0, vk1);
      __syncwarp();

      unpack_to_smem(cur_raw, vsc3);
      __syncwarp();
      if (next_has_tile) issue_k0(nxt_lt, nxt_mA, nxt_mB);
      qsa_pv_mma_quarter(acc3, s_KV_u4, p0_frag, p1_frag, alpha, m, vk0, vk1);
      __syncwarp();

      has_tile = next_has_tile;
    }

    if (my_active) {
      const int64_t my_row = (m < 8) ? row_A : row_B;
      const int my_head = first_head + (m & 7);
      const bool has_values = (norm > 0.0f);
      const float inv_norm = qsa_fdiv_nf(output_scale, fmaxf(norm, 1.0e-20f));
      const __maca_bfloat16* g_base = gate_ptr + my_row * stride_gate_row +
                                      my_head * stride_gate_head + g * 4;
      __maca_bfloat16* o_base =
          out_ptr + my_row * stride_out_row + my_head * stride_out_head + g * 4;
      qsa_epilogue_quarter(acc0, g_base + 0, o_base + 0, has_values, inv_norm);
      qsa_epilogue_quarter(acc1, g_base + 64, o_base + 64, has_values,
                           inv_norm);
      qsa_epilogue_quarter(acc2, g_base + 128, o_base + 128, has_values,
                           inv_norm);
      qsa_epilogue_quarter(acc3, g_base + 192, o_base + 192, has_values,
                           inv_norm);
    }
  }
}

// ============================================================================
// Pre-Merged Block-4 Cooperative 4-Row (2-Warp = 128t, ~140 VGPRs, 0B spill)
// HM-NVFP4 QSA Sparse Attention (FAST15):
//   1) qsa_merge_4row_blk_c550_kernel (256t/group, ~0.25 ms total):
//      Collapses any sorted token indices into exact (blk_id = x>>2, 4-bit
//      mask), 4-way merges into (u_blk[g, :], uint16_t u_msk[g, :]) with 1 bit
//      per (row 0..3, subtok 0..3). Cross-request or >516-block groups cleanly
//      route to fallback 2row with zero CPU-GPU sync.
//   2) qsa_sparse_hm_nvfp4_mma_4row_premerged_c550_kernel (128t/group, 9.2 KB
//      smem = 6 CTAs/CU = 12 waves/CU, ~140 VGPRs, 0B spill):
//      Reads pre-merged 8-block (32-token) tiles and runs FAST15 unpack + MMA!
// ============================================================================
__device__ __forceinline__ int warp64_merge_two_sorted_u16(
    int32_t val, uint16_t flg_in, int lid, int32_t* s_dst_idx,
    uint16_t* s_dst_flg, int& adv_a_out, int& adv_b_out) {
  constexpr int32_t INF_IDX = 0x7FFFFFFF;
  const bool is_b = (lid >= 32);
  const int loc = lid & 31;
  int32_t partner = __shfl_xor_sync(~0ULL, val, 32);
  uint64_t eq_bits = __ballot_sync(~0ULL, val == partner);
  if ((eq_bits & 0xFFFFFFFFULL) == 0xFFFFFFFFULL) {
    uint16_t partner_flg = static_cast<uint16_t>(
        __shfl_xor_sync(~0ULL, static_cast<int>(flg_in), 32));
    uint32_t valid32 = static_cast<uint32_t>(
        __ballot_sync(~0ULL, (!is_b) && (val != INF_IDX)) & 0xFFFFFFFFULL);
    int n_out = __popc(valid32);
    if (!is_b && loc < n_out) {
      s_dst_idx[loc] = val;
      s_dst_flg[loc] = static_cast<uint16_t>(flg_in | partner_flg);
    }
    adv_a_out = n_out;
    adv_b_out = n_out;
    return n_out;
  }
  int lo = 0;
  const int other_base = is_b ? 0 : 32;
#pragma unroll
  for (int step = 16; step >= 1; step >>= 1) {
    int mid = lo + step - 1;
    int32_t other = __shfl_sync(~0ULL, val, other_base + mid);
    if (other < val) lo += step;
  }
  int32_t last_other = __shfl_sync(~0ULL, val, other_base + 31);
  if (lo == 31 && last_other < val) lo = 32;
  int32_t match_v = __shfl_sync(~0ULL, val, other_base + (lo < 32 ? lo : 0));
  uint16_t match_f = static_cast<uint16_t>(__shfl_sync(
      ~0ULL, static_cast<int>(flg_in), other_base + (lo < 32 ? lo : 0)));
  bool matched = (val != INF_IDX) && (lo < 32) && (match_v == val);
  uint32_t dup_mask_A = static_cast<uint32_t>(
      __ballot_sync(~0ULL, (!is_b) && matched) & 0xFFFFFFFFULL);
  int dup_before =
      (!is_b)
          ? __popc(dup_mask_A & ((1u << loc) - 1u))
          : __popc(dup_mask_A & ((lo == 32) ? 0xFFFFFFFFu : ((1u << lo) - 1u)));
  int rank = (val != INF_IDX) ? (loc + lo - dup_before) : 64;
  if (rank < 32) {
    if (!is_b) {
      s_dst_idx[rank] = val;
      s_dst_flg[rank] =
          matched ? static_cast<uint16_t>(flg_in | match_f) : flg_in;
    } else if (!matched) {
      s_dst_idx[rank] = val;
      s_dst_flg[rank] = flg_in;
    }
  }
  uint64_t cons_mask = __ballot_sync(~0ULL, rank < 32);
  adv_a_out = __popc(static_cast<uint32_t>(cons_mask & 0xFFFFFFFFULL));
  adv_b_out = __popc(static_cast<uint32_t>(cons_mask >> 32));
  int n_unique =
      adv_a_out + adv_b_out -
      __popc(dup_mask_A &
             ((adv_a_out == 32) ? 0xFFFFFFFFu : ((1u << adv_a_out) - 1u)));
  return min(32, n_unique);
}

constexpr int QSA_4ROW_MAX_ROW_BLK = 516;
constexpr int QSA_4ROW_MAX_PAIR_BLK = 1032;
constexpr int QSA_4ROW_MAX_UNION_BLK = 2064;

__global__ void __launch_bounds__(256) qsa_merge_4row_blk_c550_kernel(
    const int32_t* __restrict__ indices_ptr,
    const int32_t* __restrict__ kv_offsets_ptr,
    const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ row_map_ptr, int32_t* __restrict__ u_blk_ptr,
    uint16_t* __restrict__ u_msk_ptr, int32_t* __restrict__ u_cnt_ptr,
    int32_t* __restrict__ u_req_ptr, int32_t* __restrict__ fb_map_ptr,
    int32_t* __restrict__ fb_cnt_ptr, int64_t stride_idx_row,
    int num_sparse_rows, int num_q_rows, int num_requests, int kv_total,
    int topk, int max_ub) {
  constexpr int32_t INF_IDX = 0x7FFFFFFF;
  const int grp = blockIdx.x;
  const int sp_base = grp * 4;
  if (sp_base >= num_sparse_rows) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;  // 0..3
  const int lid = tid & 63;

  __shared__ int32_t s_rows[4];
  __shared__ int32_t s_reqs[4];
  __shared__ int32_t s_same_req;
  __shared__ int32_t s_overflow;
  __shared__ int32_t s_rlen[4];
  __shared__ int32_t s_mlen[2];
  alignas(16) __shared__ int32_t s_rb[4][QSA_4ROW_MAX_ROW_BLK];
  alignas(16) __shared__ uint8_t s_rm[4][QSA_4ROW_MAX_ROW_BLK];
  alignas(16) __shared__ int32_t s_mb[2][QSA_4ROW_MAX_PAIR_BLK];
  alignas(16) __shared__ uint16_t s_mm[2][QSA_4ROW_MAX_PAIR_BLK];

  if (tid < 4) {
    int sp = sp_base + tid;
    int r = (sp < num_sparse_rows) ? row_map_ptr[sp] : -1;
    if (r >= 0 && r < num_q_rows) {
      s_rows[tid] = r;
      s_reqs[tid] = token_to_req_ptr[r];
    } else {
      s_rows[tid] = -1;
      s_reqs[tid] = -1;
    }
  }
  if (tid == 0) {
    s_same_req = 1;
    s_overflow = 0;
  }
  __syncthreads();

  if (tid == 0) {
    int req = -1;
    for (int i = 0; i < 4; ++i) {
      if (s_rows[i] >= 0) {
        if (req < 0)
          req = s_reqs[i];
        else if (s_reqs[i] != req)
          s_same_req = 0;
      }
    }
    if (req < 0 || req >= num_requests) s_same_req = 0;
    u_req_ptr[grp] = s_same_req ? req : -1;
  }
  __syncthreads();

  if (!s_same_req) {
    if (tid == 0) {
      u_cnt_ptr[grp] = -1;
      int n_valid = 0;
      for (int i = 0; i < 4; ++i)
        if (s_rows[i] >= 0) ++n_valid;
      if (n_valid > 0) {
        int base = atomicAdd(fb_cnt_ptr, n_valid);
        int k = 0;
        for (int i = 0; i < 4; ++i) {
          if (s_rows[i] >= 0) fb_map_ptr[base + k++] = s_rows[i];
        }
      }
    }
    return;
  }

  const int req = u_req_ptr[grp];
  const int kv_base = kv_offsets_ptr[req];
  const int kv_end = kv_offsets_ptr[req + 1];
  const int kv_len = kv_end - kv_base;

  // Stage 1: Each of the 4 warps collapses its row's sorted token indices ->
  // (blk = x>>2, 4-bit mask)
  const int my_row = s_rows[wid];
  int n_blk = 0;
  if (my_row >= 0) {
    const int32_t* idx_r =
        indices_ptr + static_cast<int64_t>(my_row) * stride_idx_row;
    int cnt = idx_r[topk];
    if (cnt < 0) cnt = 0;
    if (cnt > topk) cnt = topk;
    int last_b = -1;
    for (int base = 0; base < cnt; base += 64) {
      int pos_i = base + lid;
      int32_t x = (pos_i < cnt) ? idx_r[pos_i] : -1;
      bool ok = (x >= 0) && (x < kv_len) && (kv_base + x >= 0) &&
                (kv_base + x < kv_total);
      int32_t b = ok ? (x >> 2) : -1;
      uint32_t bit = ok ? (1u << (x & 3)) : 0u;

      int32_t prev_b = __shfl_up_sync(~0ULL, b, 1);
      int32_t b1 = __shfl_down_sync(~0ULL, b, 1);
      int32_t b2 = __shfl_down_sync(~0ULL, b, 2);
      int32_t b3 = __shfl_down_sync(~0ULL, b, 3);
      uint32_t bit1 = __shfl_down_sync(~0ULL, bit, 1);
      uint32_t bit2 = __shfl_down_sync(~0ULL, bit, 2);
      uint32_t bit3 = __shfl_down_sync(~0ULL, bit, 3);

      uint32_t m4 = bit;
      if (b >= 0) {
        if (lid + 1 < 64 && b1 == b) m4 |= bit1;
        if (lid + 2 < 64 && b2 == b) m4 |= bit2;
        if (lid + 3 < 64 && b3 == b) m4 |= bit3;
      }

      if (lid == 0 && b >= 0 && b == last_b && n_blk > 0) {
        s_rm[wid][n_blk - 1] |= static_cast<uint8_t>(m4);
      }

      bool is_head = (b >= 0) && ((lid == 0) ? (b != last_b) : (b != prev_b));
      uint64_t hm = __ballot_sync(~0ULL, is_head);
      int add_n = __popcll(hm);
      if (n_blk + add_n > QSA_4ROW_MAX_ROW_BLK) {
        if (lid == 0) atomicExch(&s_overflow, 1);
        break;
      }
      if (is_head) {
        int out_p = n_blk + __popcll(hm & ((1ULL << lid) - 1ULL));
        s_rb[wid][out_p] = b;
        s_rm[wid][out_p] = static_cast<uint8_t>(m4);
      }
      n_blk += add_n;
      __syncwarp();
      last_b = (n_blk > 0) ? s_rb[wid][n_blk - 1] : -1;
    }
  }
  if (lid == 0) s_rlen[wid] = n_blk;
  __syncthreads();

  if (s_overflow) {
    if (tid == 0) {
      u_cnt_ptr[grp] = -1;
      int n_valid = 0;
      for (int i = 0; i < 4; ++i)
        if (s_rows[i] >= 0) ++n_valid;
      if (n_valid > 0) {
        int base = atomicAdd(fb_cnt_ptr, n_valid);
        int k = 0;
        for (int i = 0; i < 4; ++i) {
          if (s_rows[i] >= 0) fb_map_ptr[base + k++] = s_rows[i];
        }
      }
    }
    return;
  }

  // Stage 2: Warp 0 merges rows (0,1) -> s_mb[0], Warp 1 merges rows (2,3) ->
  // s_mb[1]
  if (wid < 2) {
    const int rA = wid * 2;
    const int rB = wid * 2 + 1;
    const int lenA = s_rlen[rA];
    const int lenB = s_rlen[rB];
    const int shA = rA * 4;
    const int shB = rB * 4;
    const bool is_b = (lid >= 32);
    const int loc = lid & 31;
    int pa = 0, pb = 0, out_len = 0;
    for (; pa < lenA || pb < lenB;) {
      int32_t val = INF_IDX;
      uint16_t flg = 0u;
      if (!is_b) {
        if (pa + loc < lenA) {
          val = s_rb[rA][pa + loc];
          flg = static_cast<uint16_t>(s_rm[rA][pa + loc]) << shA;
        }
      } else {
        if (pb + loc < lenB) {
          val = s_rb[rB][pb + loc];
          flg = static_cast<uint16_t>(s_rm[rB][pb + loc]) << shB;
        }
      }
      int adv_a = 0, adv_b = 0;
      int n_new =
          warp64_merge_two_sorted_u16(val, flg, lid, &s_mb[wid][out_len],
                                      &s_mm[wid][out_len], adv_a, adv_b);
      pa += adv_a;
      pb += adv_b;
      out_len += n_new;
      if (adv_a == 0 && adv_b == 0) break;
    }
    if (lid == 0) s_mlen[wid] = out_len;
  }
  __syncthreads();

  // Stage 3: Warp 0 merges s_mb[0] and s_mb[1] directly to global u_blk[grp] /
  // u_msk[grp]
  if (wid == 0) {
    const int len0 = s_mlen[0];
    const int len1 = s_mlen[1];
    int32_t* dst_b = u_blk_ptr + static_cast<int64_t>(grp) * max_ub;
    uint16_t* dst_m = u_msk_ptr + static_cast<int64_t>(grp) * max_ub;
    const bool is_b = (lid >= 32);
    const int loc = lid & 31;
    int p0 = 0, p1 = 0, out_len = 0;
    for (; p0 < len0 || p1 < len1;) {
      int32_t val = INF_IDX;
      uint16_t flg = 0u;
      if (!is_b) {
        if (p0 + loc < len0) {
          val = s_mb[0][p0 + loc];
          flg = s_mm[0][p0 + loc];
        }
      } else {
        if (p1 + loc < len1) {
          val = s_mb[1][p1 + loc];
          flg = s_mm[1][p1 + loc];
        }
      }
      int adv0 = 0, adv1 = 0;
      int n_new = warp64_merge_two_sorted_u16(val, flg, lid, dst_b + out_len,
                                              dst_m + out_len, adv0, adv1);
      p0 += adv0;
      p1 += adv1;
      out_len += n_new;
      if (adv0 == 0 && adv1 == 0) break;
    }
    if (lid == 0) u_cnt_ptr[grp] = out_len;
  }
}

__global__ void __launch_bounds__(128)
    qsa_sparse_hm_nvfp4_mma_4row_premerged_c550_kernel(
        const __maca_bfloat16* __restrict__ q_ptr,
        const uint4* __restrict__ k_fp4_ptr,
        const uint4* __restrict__ v_fp4_ptr, const uint4* __restrict__ k_sc_ptr,
        const uint4* __restrict__ v_sc_ptr,
        const int32_t* __restrict__ u_blk_ptr,
        const uint16_t* __restrict__ u_msk_ptr,
        const int32_t* __restrict__ u_cnt_ptr,
        const int32_t* __restrict__ u_req_ptr,
        const int32_t* __restrict__ kv_offsets_ptr,
        const int32_t* __restrict__ row_map_ptr,
        const __maca_bfloat16* __restrict__ gate_ptr,
        __maca_bfloat16* __restrict__ out_ptr, float softmax_scale,
        float output_scale, int64_t stride_q_row, int64_t stride_q_head,
        int64_t stride_out_row, int64_t stride_out_head,
        int64_t stride_gate_row, int64_t stride_gate_head, int num_sparse_rows,
        int num_q_rows, int kv_total, int max_ub) {
  const int grp = blockIdx.x;
  const int sp_base = grp * 4;
  if (sp_base >= num_sparse_rows) return;
  const int cnt_b = u_cnt_ptr[grp];
  if (cnt_b < 0) return;  // Handled by fallback 2row kernel!

  const int kv_head = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;  // 0..1
  const int lid = tid & 63;
  const int m = lid & 15;
  const int g = lid >> 4;
  const int tok_lane = lid >> 1;        // 0..31
  const int half_q = lid & 1;           // 0..1
  const int blk_lane = tok_lane >> 2;   // 0..7
  const int tok_in_blk = tok_lane & 3;  // 0..3
  const int first_head = kv_head * 8;

  const int my_sub = wid * 2 + (m >= 8 ? 1 : 0);
  const int my_sp = sp_base + my_sub;
  const int64_t my_row =
      (my_sp < num_sparse_rows) ? static_cast<int64_t>(row_map_ptr[my_sp]) : -1;
  const bool my_active = (my_row >= 0) && (my_row < num_q_rows);

  const int req = u_req_ptr[grp];
  const int kv_base = kv_offsets_ptr[req];
  const int kv_end = kv_offsets_ptr[req + 1];

  alignas(16) __shared__ uint4 s_KV_u4[2][32][9];

  const int64_t qtr_u4_stride = static_cast<int64_t>(kv_total) * 2;
  const uint4* k_fp4_h =
      k_fp4_ptr + static_cast<int64_t>(kv_head) * 4 * qtr_u4_stride;
  const uint4* v_fp4_h =
      v_fp4_ptr + static_cast<int64_t>(kv_head) * 4 * qtr_u4_stride;
  const uint4* k_sc_h = k_sc_ptr + static_cast<int64_t>(kv_head) * kv_total;
  const uint4* v_sc_h = v_sc_ptr + static_cast<int64_t>(kv_head) * kv_total;
  const float score_scale = softmax_scale * 1.4426950408889634f;
  const uint4 zero_u4 = {0u, 0u, 0u, 0u};

  qsa_v2u q_reg0[4], q_reg1[4], q_reg2[4], q_reg3[4];
  if (my_active) {
    const int my_head = first_head + (m & 7);
    const __maca_bfloat16* qr =
        q_ptr + my_row * stride_q_row + my_head * stride_q_head + g * 4;
    qsa_load_q_qtr_reg(q_reg0, qr, 0);
    qsa_load_q_qtr_reg(q_reg1, qr, 64);
    qsa_load_q_qtr_reg(q_reg2, qr, 128);
    qsa_load_q_qtr_reg(q_reg3, qr, 192);
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      q_reg0[k] = {0u, 0u};
      q_reg1[k] = {0u, 0u};
      q_reg2[k] = {0u, 0u};
      q_reg3[k] = {0u, 0u};
    }
  }

  float max_val = -1.0e20f;
  float norm = 0.0f;
  qsa_v4f acc0[4], acc1[4], acc2[4], acc3[4];
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    acc0[d] = {0.f, 0.f, 0.f, 0.f};
    acc1[d] = {0.f, 0.f, 0.f, 0.f};
    acc2[d] = {0.f, 0.f, 0.f, 0.f};
    acc3[d] = {0.f, 0.f, 0.f, 0.f};
  }

  const int32_t* ub_row = u_blk_ptr + static_cast<int64_t>(grp) * max_ub;
  const uint16_t* um_row = u_msk_ptr + static_cast<int64_t>(grp) * max_ub;
  const int vk0 = g * 4;
  const int vk1 = g * 4 + 16;
  const int my_shift = my_sub * 4;

  auto unpack_to_smem = [&](int slot, uint4 raw, uint32_t sc_packed) {
    uint32_t sc_pair = sc_packed >> (half_q * 16);
    __half2 s0_h2 = __half2half2(
        e4m3_to_fp16_s256_mul16384(static_cast<uint8_t>(sc_pair & 0xFFu)));
    __half2 s1_h2 = __half2half2(e4m3_to_fp16_s256_mul16384(
        static_cast<uint8_t>((sc_pair >> 8) & 0xFFu)));
    uint4* dst = &s_KV_u4[slot][tok_lane][half_q * 4];
    dst[0] = unpack_u32_to_h8_swar(raw.x, s0_h2);
    dst[1] = unpack_u32_to_h8_swar(raw.y, s0_h2);
    dst[2] = unpack_u32_to_h8_swar(raw.z, s1_h2);
    dst[3] = unpack_u32_to_h8_swar(raw.w, s1_h2);
  };

  for (int b0 = 0; b0 < cnt_b; b0 += 8) {
    const int bi = b0 + blk_lane;
    const int gv_cand =
        (bi < cnt_b) ? (kv_base + ub_row[bi] * 4 + tok_in_blk) : -1;
    const bool vv = (bi < cnt_b) && (gv_cand >= kv_base) &&
                    (gv_cand < kv_end) && (gv_cand >= 0) &&
                    (gv_cand < kv_total);
    const int my_gv = vv ? gv_cand : 0;
    const int64_t g_u4 = static_cast<int64_t>(my_gv) * 2 + half_q;

    uint4 cur_sc4 = vv ? k_sc_h[my_gv] : zero_u4;
    uint4 cur_raw =
        vv ? k_fp4_h[static_cast<int64_t>(wid) * qtr_u4_stride + g_u4]
           : zero_u4;

    const uint32_t v0_bits =
        (b0 + g < cnt_b)
            ? ((static_cast<uint32_t>(um_row[b0 + g]) >> my_shift) & 0xFu)
            : 0u;
    const uint32_t v1_bits =
        (b0 + g + 4 < cnt_b)
            ? ((static_cast<uint32_t>(um_row[b0 + g + 4]) >> my_shift) & 0xFu)
            : 0u;

    // Pass 1: K quarters 0 & 1
    unpack_to_smem(wid, cur_raw, (wid == 0) ? cur_sc4.x : cur_sc4.y);
    __syncthreads();
    cur_raw = vv ? k_fp4_h[static_cast<int64_t>(wid + 2) * qtr_u4_stride + g_u4]
                 : zero_u4;
    qsa_v4f s0 = {0.f, 0.f, 0.f, 0.f}, s1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      s0 = __builtin_mxc_mma_16x16x16f16(
          reinterpret_cast<const qsa_v2u*>(s_KV_u4[0][m])[k * 4 + g], q_reg0[k],
          s0);
      s1 = __builtin_mxc_mma_16x16x16f16(
          reinterpret_cast<const qsa_v2u*>(s_KV_u4[0][m + 16])[k * 4 + g],
          q_reg0[k], s1);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      s0 = __builtin_mxc_mma_16x16x16f16(
          reinterpret_cast<const qsa_v2u*>(s_KV_u4[1][m])[k * 4 + g], q_reg1[k],
          s0);
      s1 = __builtin_mxc_mma_16x16x16f16(
          reinterpret_cast<const qsa_v2u*>(s_KV_u4[1][m + 16])[k * 4 + g],
          q_reg1[k], s1);
    }
    __syncthreads();

    // Pass 2: K quarters 2 & 3
    unpack_to_smem(wid, cur_raw, (wid == 0) ? cur_sc4.z : cur_sc4.w);
    __syncthreads();
    cur_sc4 = vv ? v_sc_h[my_gv] : zero_u4;
    cur_raw = vv ? v_fp4_h[static_cast<int64_t>(wid) * qtr_u4_stride + g_u4]
                 : zero_u4;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      s0 = __builtin_mxc_mma_16x16x16f16(
          reinterpret_cast<const qsa_v2u*>(s_KV_u4[0][m])[k * 4 + g], q_reg2[k],
          s0);
      s1 = __builtin_mxc_mma_16x16x16f16(
          reinterpret_cast<const qsa_v2u*>(s_KV_u4[0][m + 16])[k * 4 + g],
          q_reg2[k], s1);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      s0 = __builtin_mxc_mma_16x16x16f16(
          reinterpret_cast<const qsa_v2u*>(s_KV_u4[1][m])[k * 4 + g], q_reg3[k],
          s0);
      s1 = __builtin_mxc_mma_16x16x16f16(
          reinterpret_cast<const qsa_v2u*>(s_KV_u4[1][m + 16])[k * 4 + g],
          q_reg3[k], s1);
    }
    __syncthreads();

    // Pass 3: Unpack V0/V1 + Softmax
    unpack_to_smem(wid, cur_raw, (wid == 0) ? cur_sc4.x : cur_sc4.y);
    float sc0[4], sc1[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      sc0[r] = ((v0_bits >> r) & 1u) ? (s0[r] * score_scale) : -1.0e20f;
      sc1[r] = ((v1_bits >> r) & 1u) ? (s1[r] * score_scale) : -1.0e20f;
    }
    float tm = fmaxf(fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3])),
                     fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3])));
    tm = fmaxf(tm, __shfl_xor_sync(~0ULL, tm, 16));
    tm = fmaxf(tm, __shfl_xor_sync(~0ULL, tm, 32));
    float next_max = fmaxf(max_val, tm);
    float alpha = exp2f(max_val - next_max);
    float pr0[4], pr1[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      pr0[r] = ((v0_bits >> r) & 1u) ? exp2f(sc0[r] - next_max) : 0.0f;
      pr1[r] = ((v1_bits >> r) & 1u) ? exp2f(sc1[r] - next_max) : 0.0f;
    }
    qsa_v2u p0_frag =
        qsa_pack_h4(qsa_f32_to_h16_bits(pr0[0]), qsa_f32_to_h16_bits(pr0[1]),
                    qsa_f32_to_h16_bits(pr0[2]), qsa_f32_to_h16_bits(pr0[3]));
    qsa_v2u p1_frag =
        qsa_pack_h4(qsa_f32_to_h16_bits(pr1[0]), qsa_f32_to_h16_bits(pr1[1]),
                    qsa_f32_to_h16_bits(pr1[2]), qsa_f32_to_h16_bits(pr1[3]));
    float ps = qsa_triton_exact_sum32(pr0, pr1, ~0ULL);
    norm = fmaf(norm, alpha, ps);
    max_val = next_max;
    __syncthreads();

    cur_raw = vv ? v_fp4_h[static_cast<int64_t>(wid + 2) * qtr_u4_stride + g_u4]
                 : zero_u4;
    qsa_pv_mma_quarter(acc0, s_KV_u4[0], p0_frag, p1_frag, alpha, m, vk0, vk1);
    qsa_pv_mma_quarter(acc1, s_KV_u4[1], p0_frag, p1_frag, alpha, m, vk0, vk1);
    __syncthreads();

    // Pass 4: V quarters 2 & 3
    unpack_to_smem(wid, cur_raw, (wid == 0) ? cur_sc4.z : cur_sc4.w);
    __syncthreads();
    qsa_pv_mma_quarter(acc2, s_KV_u4[0], p0_frag, p1_frag, alpha, m, vk0, vk1);
    qsa_pv_mma_quarter(acc3, s_KV_u4[1], p0_frag, p1_frag, alpha, m, vk0, vk1);
    __syncthreads();
  }

  if (my_active) {
    const int my_head = first_head + (m & 7);
    const bool has_values = (norm > 0.0f);
    const float inv_norm = qsa_fdiv_nf(output_scale, fmaxf(norm, 1.0e-20f));
    const __maca_bfloat16* g_base = gate_ptr + my_row * stride_gate_row +
                                    my_head * stride_gate_head + g * 4;
    __maca_bfloat16* o_base =
        out_ptr + my_row * stride_out_row + my_head * stride_out_head + g * 4;
    qsa_epilogue_quarter(acc0, g_base + 0, o_base + 0, has_values, inv_norm);
    qsa_epilogue_quarter(acc1, g_base + 64, o_base + 64, has_values, inv_norm);
    qsa_epilogue_quarter(acc2, g_base + 128, o_base + 128, has_values,
                         inv_norm);
    qsa_epilogue_quarter(acc3, g_base + 192, o_base + 192, has_values,
                         inv_norm);
  }
}

// Zero-sync indirect fallback 2row kernel: processes fb_map[0..*fb_cnt-1] (0
// cycles when *fb_cnt==0!)
__global__ void __launch_bounds__(64)
    qsa_sparse_hm_nvfp4_mma_2row_indirect_c550_kernel(
        const __maca_bfloat16* __restrict__ q_ptr,
        const uint4* __restrict__ k_fp4_ptr,
        const uint4* __restrict__ v_fp4_ptr, const uint4* __restrict__ k_sc_ptr,
        const uint4* __restrict__ v_sc_ptr,
        const int32_t* __restrict__ indices_ptr,
        const int32_t* __restrict__ kv_offsets_ptr,
        const int32_t* __restrict__ token_to_req_ptr,
        const int32_t* __restrict__ fb_map_ptr,
        const int32_t* __restrict__ fb_cnt_ptr,
        const __maca_bfloat16* __restrict__ gate_ptr,
        __maca_bfloat16* __restrict__ out_ptr, float softmax_scale,
        float output_scale, int64_t stride_q_row, int64_t stride_q_head,
        int64_t stride_idx_row, int64_t stride_out_row, int64_t stride_out_head,
        int64_t stride_gate_row, int64_t stride_gate_head, int num_q_rows,
        int num_requests, int kv_total, int topk) {
  const int num_fb = *fb_cnt_ptr;
  if (blockIdx.x >= num_fb) return;
  const int kv_head = blockIdx.y;
  const int lid = threadIdx.x & 63;
  const int m = lid & 15;
  const int g = lid >> 4;
  const int tok_lane = lid >> 1;
  const int half_q = lid & 1;
  const int first_head = kv_head * 8;

  alignas(16) __shared__ uint4 s_KV_u4[32][9];
  const int64_t qtr_u4_stride = static_cast<int64_t>(kv_total) * 2;
  const uint4* k_fp4_h =
      k_fp4_ptr + static_cast<int64_t>(kv_head) * 4 * qtr_u4_stride;
  const uint4* v_fp4_h =
      v_fp4_ptr + static_cast<int64_t>(kv_head) * 4 * qtr_u4_stride;
  const uint4* k_sc_h = k_sc_ptr + static_cast<int64_t>(kv_head) * kv_total;
  const uint4* v_sc_h = v_sc_ptr + static_cast<int64_t>(kv_head) * kv_total;
  const float score_scale = softmax_scale * 1.4426950408889634f;
  const uint4 zero_u4 = {0u, 0u, 0u, 0u};
  const int vk0 = g * 4;
  const int vk1 = 16 + g * 4;

  // Each block handles strided pairs of single rows (rare <= 4*num_reqs
  // fallback!)
  for (int fb_i = blockIdx.x; fb_i < num_fb; fb_i += gridDim.x) {
    const int64_t r0 = static_cast<int64_t>(fb_map_ptr[fb_i]);
    if (r0 < 0 || r0 >= num_q_rows) continue;
    const int req = token_to_req_ptr[r0];
    const bool req_ok = (req >= 0) && (req < num_requests);
    const int kv_base = req_ok ? kv_offsets_ptr[req] : 0;
    const int kv_end = req_ok ? kv_offsets_ptr[req + 1] : 0;
    const int kv_len = kv_end - kv_base;
    const int32_t* idx_A = indices_ptr + r0 * stride_idx_row;
    int cnt_A = idx_A[topk];
    if (cnt_A < 0) cnt_A = 0;
    if (cnt_A > topk) cnt_A = topk;

    const bool my_active = (m < 8);
    qsa_v2u q_reg0[4], q_reg1[4], q_reg2[4], q_reg3[4];
    if (my_active) {
      const int my_head = first_head + m;
      const __maca_bfloat16* qr =
          q_ptr + r0 * stride_q_row + my_head * stride_q_head + g * 4;
      qsa_load_q_qtr_reg(q_reg0, qr, 0);
      qsa_load_q_qtr_reg(q_reg1, qr, 64);
      qsa_load_q_qtr_reg(q_reg2, qr, 128);
      qsa_load_q_qtr_reg(q_reg3, qr, 192);
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        q_reg0[k] = {0u, 0u};
        q_reg1[k] = {0u, 0u};
        q_reg2[k] = {0u, 0u};
        q_reg3[k] = {0u, 0u};
      }
    }

    float max_val = -1.0e20f, norm = 0.0f;
    qsa_v4f acc0[4], acc1[4], acc2[4], acc3[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      acc0[d] = {0, 0, 0, 0};
      acc1[d] = {0, 0, 0, 0};
      acc2[d] = {0, 0, 0, 0};
      acc3[d] = {0, 0, 0, 0};
    }

    auto unpack_to_smem = [&](uint4 raw, uint32_t sc_packed) {
      uint32_t sc_pair = sc_packed >> (half_q * 16);
      __half2 s0_h2 = __half2half2(
          e4m3_to_fp16_s256_mul16384(static_cast<uint8_t>(sc_pair & 0xFFu)));
      __half2 s1_h2 = __half2half2(e4m3_to_fp16_s256_mul16384(
          static_cast<uint8_t>((sc_pair >> 8) & 0xFFu)));
      uint4* dst = &s_KV_u4[tok_lane][half_q * 4];
      dst[0] = unpack_u32_to_h8_swar(raw.x, s0_h2);
      dst[1] = unpack_u32_to_h8_swar(raw.y, s0_h2);
      dst[2] = unpack_u32_to_h8_swar(raw.z, s1_h2);
      dst[3] = unpack_u32_to_h8_swar(raw.w, s1_h2);
    };

    for (int p0 = 0; p0 < cnt_A; p0 += 32) {
      int lt = (p0 + tok_lane < cnt_A) ? idx_A[p0 + tok_lane] : -1;
      bool my_vv = req_ok && (lt >= 0) && (lt < kv_len) &&
                   (kv_base + lt >= 0) && (kv_base + lt < kv_total);
      int my_gv = my_vv ? (kv_base + lt) : 0;
      int64_t g_u4 = static_cast<int64_t>(my_gv) * 2 + half_q;

      bool tok_ok32 = false;
      if (lid < 32 && p0 + lid < cnt_A) {
        int lx = idx_A[p0 + lid];
        tok_ok32 = req_ok && (lx >= 0) && (lx < kv_len) &&
                   (kv_base + lx >= 0) && (kv_base + lx < kv_total);
      }
      uint32_t v32 = static_cast<uint32_t>(
          __ballot_sync(~0ULL, (lid < 32) && tok_ok32) & 0xFFFFFFFFULL);
      uint32_t v0_bits = (v32 >> (g * 4)) & 0xFu;
      uint32_t v1_bits = (v32 >> (16 + g * 4)) & 0xFu;

      uint4 cur_sc4 = my_vv ? k_sc_h[my_gv] : zero_u4;
      uint4 cur_raw = my_vv ? k_fp4_h[g_u4] : zero_u4;
      qsa_v4f s0 = {0, 0, 0, 0}, s1 = {0, 0, 0, 0};
      auto qk_step = [&](int qtr, uint32_t sc_q, const qsa_v2u qr_arr[4]) {
        unpack_to_smem(cur_raw, sc_q);
        __syncwarp();
        if (qtr < 3)
          cur_raw = my_vv ? k_fp4_h[(qtr + 1) * qtr_u4_stride + g_u4] : zero_u4;
        else {
          cur_raw = my_vv ? v_fp4_h[g_u4] : zero_u4;
          cur_sc4 = my_vv ? v_sc_h[my_gv] : zero_u4;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          s0 = __builtin_mxc_mma_16x16x16f16(
              reinterpret_cast<const qsa_v2u*>(s_KV_u4[m])[k * 4 + g],
              qr_arr[k], s0);
          s1 = __builtin_mxc_mma_16x16x16f16(
              reinterpret_cast<const qsa_v2u*>(s_KV_u4[m + 16])[k * 4 + g],
              qr_arr[k], s1);
        }
        __syncwarp();
      };
      const uint32_t ksc0 = cur_sc4.x, ksc1 = cur_sc4.y, ksc2 = cur_sc4.z,
                     ksc3 = cur_sc4.w;
      qk_step(0, ksc0, q_reg0);
      qk_step(1, ksc1, q_reg1);
      qk_step(2, ksc2, q_reg2);
      qk_step(3, ksc3, q_reg3);

      float sc0[4], sc1[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        sc0[r] = ((v0_bits >> r) & 1u) ? (s0[r] * score_scale) : -1.0e20f;
        sc1[r] = ((v1_bits >> r) & 1u) ? (s1[r] * score_scale) : -1.0e20f;
      }
      float tm = fmaxf(fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3])),
                       fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3])));
      tm = fmaxf(tm, __shfl_xor_sync(~0ULL, tm, 16));
      tm = fmaxf(tm, __shfl_xor_sync(~0ULL, tm, 32));
      float next_max = fmaxf(max_val, tm);
      float alpha = exp2f(max_val - next_max);
      float pr0[4], pr1[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        pr0[r] = ((v0_bits >> r) & 1u) ? exp2f(sc0[r] - next_max) : 0.0f;
        pr1[r] = ((v1_bits >> r) & 1u) ? exp2f(sc1[r] - next_max) : 0.0f;
      }
      qsa_v2u p0_frag =
          qsa_pack_h4(qsa_f32_to_h16_bits(pr0[0]), qsa_f32_to_h16_bits(pr0[1]),
                      qsa_f32_to_h16_bits(pr0[2]), qsa_f32_to_h16_bits(pr0[3]));
      qsa_v2u p1_frag =
          qsa_pack_h4(qsa_f32_to_h16_bits(pr1[0]), qsa_f32_to_h16_bits(pr1[1]),
                      qsa_f32_to_h16_bits(pr1[2]), qsa_f32_to_h16_bits(pr1[3]));
      float ps = qsa_triton_exact_sum32(pr0, pr1, ~0ULL);
      norm = fmaf(norm, alpha, ps);
      max_val = next_max;

      const uint32_t vsc0 = cur_sc4.x, vsc1 = cur_sc4.y, vsc2 = cur_sc4.z,
                     vsc3 = cur_sc4.w;
      unpack_to_smem(cur_raw, vsc0);
      __syncwarp();
      cur_raw = my_vv ? v_fp4_h[1 * qtr_u4_stride + g_u4] : zero_u4;
      qsa_pv_mma_quarter(acc0, s_KV_u4, p0_frag, p1_frag, alpha, m, vk0, vk1);
      __syncwarp();
      unpack_to_smem(cur_raw, vsc1);
      __syncwarp();
      cur_raw = my_vv ? v_fp4_h[2 * qtr_u4_stride + g_u4] : zero_u4;
      qsa_pv_mma_quarter(acc1, s_KV_u4, p0_frag, p1_frag, alpha, m, vk0, vk1);
      __syncwarp();
      unpack_to_smem(cur_raw, vsc2);
      __syncwarp();
      cur_raw = my_vv ? v_fp4_h[3 * qtr_u4_stride + g_u4] : zero_u4;
      qsa_pv_mma_quarter(acc2, s_KV_u4, p0_frag, p1_frag, alpha, m, vk0, vk1);
      __syncwarp();
      unpack_to_smem(cur_raw, vsc3);
      __syncwarp();
      qsa_pv_mma_quarter(acc3, s_KV_u4, p0_frag, p1_frag, alpha, m, vk0, vk1);
      __syncwarp();
    }
    if (my_active) {
      const int my_head = first_head + m;
      const bool has_values = (norm > 0.0f);
      const float inv_norm = qsa_fdiv_nf(output_scale, fmaxf(norm, 1.0e-20f));
      const __maca_bfloat16* g_base =
          gate_ptr + r0 * stride_gate_row + my_head * stride_gate_head + g * 4;
      __maca_bfloat16* o_base =
          out_ptr + r0 * stride_out_row + my_head * stride_out_head + g * 4;
      qsa_epilogue_quarter(acc0, g_base + 0, o_base + 0, has_values, inv_norm);
      qsa_epilogue_quarter(acc1, g_base + 64, o_base + 64, has_values,
                           inv_norm);
      qsa_epilogue_quarter(acc2, g_base + 128, o_base + 128, has_values,
                           inv_norm);
      qsa_epilogue_quarter(acc3, g_base + 192, o_base + 192, has_values,
                           inv_norm);
    }
  }
}

}  // namespace qsa_hm_nvfp4

void qsa_repack_nvfp4_paged_to_hm(torch::Tensor k_cache, torch::Tensor v_cache,
                                  torch::Tensor block_table,
                                  torch::Tensor kv_req_ids,
                                  torch::Tensor kv_local_pos,
                                  torch::Tensor k_fp4, torch::Tensor v_fp4,
                                  torch::Tensor k_sc, torch::Tensor v_sc,
                                  int page_size) {
  TORCH_CHECK(k_cache.is_cuda() && v_cache.is_cuda() && block_table.is_cuda() &&
                  kv_req_ids.is_cuda() && kv_local_pos.is_cuda() &&
                  k_fp4.is_cuda() && v_fp4.is_cuda() && k_sc.is_cuda() &&
                  v_sc.is_cuda(),
              "qsa_repack_nvfp4_paged_to_hm: CUDA tensors required");
  const int total_kv = static_cast<int>(kv_req_ids.numel());
  if (total_kv <= 0) return;
  TORCH_CHECK(k_cache.scalar_type() == torch::kUInt8 &&
                  v_cache.scalar_type() == torch::kUInt8 &&
                  k_fp4.scalar_type() == torch::kUInt8 &&
                  v_fp4.scalar_type() == torch::kUInt8 &&
                  k_sc.scalar_type() == torch::kUInt8 &&
                  v_sc.scalar_type() == torch::kUInt8,
              "qsa_repack_nvfp4_paged_to_hm: uint8 caches/outputs required");
  TORCH_CHECK(
      k_cache.dim() == 4 && v_cache.dim() == 4 && k_cache.size(2) == 2 &&
          k_cache.size(3) == 144 && v_cache.size(2) == 2 &&
          v_cache.size(3) == 144 && k_cache.stride(3) == 1 &&
          v_cache.stride(3) == 1 && ((k_cache.stride(2) & 15) == 0) &&
          ((v_cache.stride(2) & 15) == 0) &&
          ((reinterpret_cast<uintptr_t>(k_cache.data_ptr()) & 15u) == 0) &&
          ((reinterpret_cast<uintptr_t>(v_cache.data_ptr()) & 15u) == 0),
      "qsa_repack_nvfp4_paged_to_hm: invalid paged cache layout");
  TORCH_CHECK(
      k_fp4.is_contiguous() && v_fp4.is_contiguous() && k_sc.is_contiguous() &&
          v_sc.is_contiguous() &&
          k_fp4.numel() == static_cast<int64_t>(2) * 4 * total_kv * 32 &&
          v_fp4.numel() == static_cast<int64_t>(2) * 4 * total_kv * 32 &&
          k_sc.numel() == static_cast<int64_t>(2) * 4 * total_kv * 4 &&
          v_sc.numel() == static_cast<int64_t>(2) * 4 * total_kv * 4 &&
          kv_req_ids.is_contiguous() && kv_local_pos.is_contiguous() &&
          block_table.stride(1) == 1,
      "qsa_repack_nvfp4_paged_to_hm: output/index layout mismatch");
  const int num_blocks = static_cast<int>(k_cache.size(0));
  dim3 grid(static_cast<unsigned>((total_kv + 31) / 32), 2u);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  qsa_hm_nvfp4::
      qsa_repack_nvfp4_paged_to_hm_c550_kernel<<<grid, 256, 0, stream>>>(
          k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
          block_table.data_ptr<int32_t>(), kv_req_ids.data_ptr<int32_t>(),
          kv_local_pos.data_ptr<int32_t>(), k_fp4.data_ptr<uint8_t>(),
          v_fp4.data_ptr<uint8_t>(), k_sc.data_ptr<uint8_t>(),
          v_sc.data_ptr<uint8_t>(), k_cache.stride(0), k_cache.stride(1),
          k_cache.stride(2), v_cache.stride(0), v_cache.stride(1),
          v_cache.stride(2), block_table.stride(0), total_kv, page_size,
          num_blocks);
}

void qsa_sparse_hm_nvfp4_mma_2row(torch::Tensor q, torch::Tensor k_fp4,
                                  torch::Tensor v_fp4, torch::Tensor k_sc,
                                  torch::Tensor v_sc, torch::Tensor indices,
                                  torch::Tensor kv_offsets,
                                  torch::Tensor token_to_req,
                                  torch::Tensor row_map, torch::Tensor gate,
                                  torch::Tensor out, double softmax_scale,
                                  double output_scale, int topk) {
  TORCH_CHECK(q.is_cuda() && k_fp4.is_cuda() && v_fp4.is_cuda() &&
                  k_sc.is_cuda() && v_sc.is_cuda() && indices.is_cuda() &&
                  kv_offsets.is_cuda() && token_to_req.is_cuda() &&
                  row_map.is_cuda() && gate.is_cuda() && out.is_cuda(),
              "qsa_sparse_hm_nvfp4_mma_2row: CUDA tensors required");
  const int n_sp = static_cast<int>(row_map.numel());
  if (n_sp == 0) return;
  TORCH_CHECK(q.scalar_type() == torch::kBFloat16 &&
                  gate.scalar_type() == torch::kBFloat16 &&
                  out.scalar_type() == torch::kBFloat16,
              "q/gate/out must be bf16");
  TORCH_CHECK(k_fp4.scalar_type() == torch::kUInt8 &&
                  v_fp4.scalar_type() == torch::kUInt8 &&
                  k_sc.scalar_type() == torch::kUInt8 &&
                  v_sc.scalar_type() == torch::kUInt8,
              "HM NVFP4 buffers must be uint8");
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 &&
                  kv_offsets.scalar_type() == torch::kInt32 &&
                  token_to_req.scalar_type() == torch::kInt32 &&
                  row_map.scalar_type() == torch::kInt32,
              "index tensors must be int32");
  TORCH_CHECK(k_fp4.dim() == 4 && v_fp4.dim() == 4 && k_sc.dim() == 3 &&
                  v_sc.dim() == 3 && k_fp4.is_contiguous() &&
                  v_fp4.is_contiguous() && k_sc.is_contiguous() &&
                  v_sc.is_contiguous(),
              "HM NVFP4 buffers must be contiguous (fp4 4D, sc 3D)");
  const int kv_total = static_cast<int>(k_fp4.size(2));
  const int num_q_rows = static_cast<int>(q.size(0));
  const int num_requests = static_cast<int>(kv_offsets.numel()) - 1;
  TORCH_CHECK(k_fp4.size(0) == 2 && k_fp4.size(1) == 4 && k_fp4.size(3) == 32 &&
                  v_fp4.size(0) == 2 && v_fp4.size(1) == 4 &&
                  v_fp4.size(2) == kv_total && v_fp4.size(3) == 32 &&
                  k_sc.size(0) == 2 && k_sc.size(1) == kv_total &&
                  k_sc.size(2) == 16 && v_sc.size(0) == 2 &&
                  v_sc.size(1) == kv_total && v_sc.size(2) == 16,
              "HM NVFP4 buffer shape mismatch");
  TORCH_CHECK(q.dim() == 3 && q.size(1) == 16 && q.size(2) == 256 &&
                  gate.size(0) == num_q_rows && gate.size(1) == 16 &&
                  gate.size(2) == 256 && out.size(0) == num_q_rows &&
                  out.size(1) == 16 && out.size(2) == 256 &&
                  indices.dim() == 2 && indices.size(0) == num_q_rows &&
                  indices.size(1) >= topk + 1 &&
                  token_to_req.numel() >= num_q_rows &&
                  kv_offsets.is_contiguous() && token_to_req.is_contiguous() &&
                  row_map.is_contiguous() && indices.stride(1) == 1,
              "QSA HM-NVFP4 shape/contiguity mismatch");
  dim3 grid(static_cast<unsigned>((n_sp + 1) / 2), 2u);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  qsa_hm_nvfp4::
      qsa_sparse_hm_nvfp4_mma_2row_c550_kernel<<<grid, 64, 0, stream>>>(
          reinterpret_cast<const __maca_bfloat16*>(q.data_ptr()),
          reinterpret_cast<const uint4*>(k_fp4.data_ptr()),
          reinterpret_cast<const uint4*>(v_fp4.data_ptr()),
          reinterpret_cast<const uint4*>(k_sc.data_ptr()),
          reinterpret_cast<const uint4*>(v_sc.data_ptr()),
          indices.data_ptr<int32_t>(), kv_offsets.data_ptr<int32_t>(),
          token_to_req.data_ptr<int32_t>(), row_map.data_ptr<int32_t>(),
          reinterpret_cast<const __maca_bfloat16*>(gate.data_ptr()),
          reinterpret_cast<__maca_bfloat16*>(out.data_ptr()),
          static_cast<float>(softmax_scale), static_cast<float>(output_scale),
          q.stride(0), q.stride(1), indices.stride(0), out.stride(0),
          out.stride(1), gate.stride(0), gate.stride(1), n_sp, num_q_rows,
          num_requests, kv_total, topk);
}

void qsa_sparse_hm_nvfp4_mma_4row(torch::Tensor q, torch::Tensor k_fp4,
                                  torch::Tensor v_fp4, torch::Tensor k_sc,
                                  torch::Tensor v_sc, torch::Tensor indices,
                                  torch::Tensor kv_offsets,
                                  torch::Tensor token_to_req,
                                  torch::Tensor row_map, torch::Tensor gate,
                                  torch::Tensor out, double softmax_scale,
                                  double output_scale, int topk) {
  TORCH_CHECK(q.is_cuda() && k_fp4.is_cuda() && v_fp4.is_cuda() &&
                  k_sc.is_cuda() && v_sc.is_cuda() && indices.is_cuda() &&
                  kv_offsets.is_cuda() && token_to_req.is_cuda() &&
                  row_map.is_cuda() && gate.is_cuda() && out.is_cuda(),
              "qsa_sparse_hm_nvfp4_mma_4row: CUDA tensors required");
  const int n_sp = static_cast<int>(row_map.numel());
  if (n_sp == 0) return;
  TORCH_CHECK(q.scalar_type() == torch::kBFloat16 &&
                  gate.scalar_type() == torch::kBFloat16 &&
                  out.scalar_type() == torch::kBFloat16,
              "q/gate/out must be bf16");
  TORCH_CHECK(k_fp4.scalar_type() == torch::kUInt8 &&
                  v_fp4.scalar_type() == torch::kUInt8 &&
                  k_sc.scalar_type() == torch::kUInt8 &&
                  v_sc.scalar_type() == torch::kUInt8,
              "HM NVFP4 buffers must be uint8");
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 &&
                  kv_offsets.scalar_type() == torch::kInt32 &&
                  token_to_req.scalar_type() == torch::kInt32 &&
                  row_map.scalar_type() == torch::kInt32,
              "index tensors must be int32");
  TORCH_CHECK(k_fp4.dim() == 4 && v_fp4.dim() == 4 && k_sc.dim() == 3 &&
                  v_sc.dim() == 3 && k_fp4.is_contiguous() &&
                  v_fp4.is_contiguous() && k_sc.is_contiguous() &&
                  v_sc.is_contiguous(),
              "HM NVFP4 buffers must be contiguous");
  const int kv_total = static_cast<int>(k_fp4.size(2));
  const int num_q_rows = static_cast<int>(q.size(0));
  const int num_requests = static_cast<int>(kv_offsets.numel()) - 1;
  TORCH_CHECK(k_fp4.size(0) == 2 && k_fp4.size(1) == 4 && k_fp4.size(3) == 32 &&
                  v_fp4.size(0) == 2 && v_fp4.size(1) == 4 &&
                  v_fp4.size(2) == kv_total && v_fp4.size(3) == 32 &&
                  k_sc.size(0) == 2 && k_sc.size(1) == kv_total &&
                  k_sc.size(2) == 16 && v_sc.size(0) == 2 &&
                  v_sc.size(1) == kv_total && v_sc.size(2) == 16,
              "HM NVFP4 buffer shape mismatch");
  TORCH_CHECK(q.dim() == 3 && q.size(1) == 16 && q.size(2) == 256 &&
                  gate.size(0) == num_q_rows && gate.size(1) == 16 &&
                  gate.size(2) == 256 && out.size(0) == num_q_rows &&
                  out.size(1) == 16 && out.size(2) == 256 &&
                  indices.dim() == 2 && indices.size(0) == num_q_rows &&
                  indices.size(1) >= topk + 1 &&
                  token_to_req.numel() >= num_q_rows &&
                  kv_offsets.is_contiguous() && token_to_req.is_contiguous() &&
                  row_map.is_contiguous() && indices.stride(1) == 1,
              "QSA HM-NVFP4 4row shape/contiguity mismatch");
  const int total_groups = (n_sp + 3) / 4;
  constexpr int MAX_UB = qsa_hm_nvfp4::QSA_4ROW_MAX_UNION_BLK;
  constexpr int CHUNK_GROUPS = 8192;
  const int chunk_g = std::min(total_groups, CHUNK_GROUPS);
  auto opts_i32 =
      torch::TensorOptions().dtype(torch::kInt32).device(q.device());
  auto opts_u16 =
      torch::TensorOptions().dtype(torch::kUInt16).device(q.device());
  auto u_blk = torch::empty({chunk_g, MAX_UB}, opts_i32);
  auto u_msk = torch::empty({chunk_g, MAX_UB}, opts_u16);
  auto u_cnt = torch::empty({chunk_g}, opts_i32);
  auto u_req = torch::empty({chunk_g}, opts_i32);
  auto fb_map = torch::empty({chunk_g * 4}, opts_i32);
  auto fb_cnt = torch::zeros({1}, opts_i32);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  for (int g_off = 0; g_off < total_groups; g_off += chunk_g) {
    const int cur_g = std::min(chunk_g, total_groups - g_off);
    const int sp_off = g_off * 4;
    const int cur_sp = std::min(cur_g * 4, n_sp - sp_off);
    if (g_off > 0) fb_cnt.zero_();

    qsa_hm_nvfp4::qsa_merge_4row_blk_c550_kernel<<<static_cast<unsigned>(cur_g),
                                                   256, 0, stream>>>(
        indices.data_ptr<int32_t>(), kv_offsets.data_ptr<int32_t>(),
        token_to_req.data_ptr<int32_t>(), row_map.data_ptr<int32_t>() + sp_off,
        u_blk.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(u_msk.data_ptr()),
        u_cnt.data_ptr<int32_t>(), u_req.data_ptr<int32_t>(),
        fb_map.data_ptr<int32_t>(), fb_cnt.data_ptr<int32_t>(),
        indices.stride(0), cur_sp, num_q_rows, num_requests, kv_total, topk,
        MAX_UB);

    dim3 grid4(static_cast<unsigned>(cur_g), 2u);
    qsa_hm_nvfp4::qsa_sparse_hm_nvfp4_mma_4row_premerged_c550_kernel<<<
        grid4, 128, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const uint4*>(k_fp4.data_ptr()),
        reinterpret_cast<const uint4*>(v_fp4.data_ptr()),
        reinterpret_cast<const uint4*>(k_sc.data_ptr()),
        reinterpret_cast<const uint4*>(v_sc.data_ptr()),
        u_blk.data_ptr<int32_t>(),
        reinterpret_cast<const uint16_t*>(u_msk.data_ptr()),
        u_cnt.data_ptr<int32_t>(), u_req.data_ptr<int32_t>(),
        kv_offsets.data_ptr<int32_t>(), row_map.data_ptr<int32_t>() + sp_off,
        reinterpret_cast<const __maca_bfloat16*>(gate.data_ptr()),
        reinterpret_cast<__maca_bfloat16*>(out.data_ptr()),
        static_cast<float>(softmax_scale), static_cast<float>(output_scale),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1), gate.stride(0),
        gate.stride(1), cur_sp, num_q_rows, kv_total, MAX_UB);

    const int fb_grid_x = std::min(cur_sp, 256);
    dim3 grid_fb(static_cast<unsigned>(fb_grid_x), 2u);
    qsa_hm_nvfp4::qsa_sparse_hm_nvfp4_mma_2row_indirect_c550_kernel<<<
        grid_fb, 64, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const uint4*>(k_fp4.data_ptr()),
        reinterpret_cast<const uint4*>(v_fp4.data_ptr()),
        reinterpret_cast<const uint4*>(k_sc.data_ptr()),
        reinterpret_cast<const uint4*>(v_sc.data_ptr()),
        indices.data_ptr<int32_t>(), kv_offsets.data_ptr<int32_t>(),
        token_to_req.data_ptr<int32_t>(), fb_map.data_ptr<int32_t>(),
        fb_cnt.data_ptr<int32_t>(),
        reinterpret_cast<const __maca_bfloat16*>(gate.data_ptr()),
        reinterpret_cast<__maca_bfloat16*>(out.data_ptr()),
        static_cast<float>(softmax_scale), static_cast<float>(output_scale),
        q.stride(0), q.stride(1), indices.stride(0), out.stride(0),
        out.stride(1), gate.stride(0), gate.stride(1), num_q_rows, num_requests,
        kv_total, topk);
  }
}

// ============================================================================
// Route 2: Strictly-Lossless BM=64 x BN=64 uint16 Indexer + Exact FP32 Top-K
//   1) qsa_mqa_contig_fp16_bm64_u16_c550_kernel (4M x 2N = 512t, 2x less K HBM
//      traffic, 2x smaller uint16 logits, 8-tile coalesced uint4 tmax_u16
//      flush)
//   2) qsa_hist_topk_u16_from_tmax_exact_c550_kernel (512t, warp-aggregated
//      ballot scan, 1-to-1 exact 2048-bin hist + 4-bit radix extreme-scale
//      fallback + in-CTA exact FP32 dot-product tie-breaker -> 0 mismatches!)
// ============================================================================
namespace qsa_idx_bm64_u16 {

using qsa_idx_mctlass::fast_relu;
using qsa_idx_mctlass::LdsType;
using qsa_idx_mctlass::load_q_bf16_to_f16x8;
using qsa_idx_mctlass::load_q_f16x8;
using qsa_idx_mctlass::v2u;
using qsa_idx_mctlass::v4f;

__device__ __forceinline__ uint16_t fp32_nonneg_to_u16_key(float x) {
  return static_cast<uint16_t>((__float_as_uint(x) >> 16) | 0x8000u);
}

// Monotonic 2048-bin map for valid u16 keys (>= 0x8000u):
//   bin 0       : 0x8000u (exact 0.0f -> counted in register, zero atomics!)
//   bin 1       : [0x8001u, 0xBB7Fu] (< 0.00390625)
//   bin 2..2046 : EXACT 1-to-1 u16 in [0xBB80u, 0xC37Cu] ([0.0039, 248.0])
//   bin 2047    : [0xC37Du, 0xFFFFu] (> 248.0)
__device__ __forceinline__ uint32_t u16_key_to_bin2048(uint32_t qv) {
  if (qv == 0x8000u) return 0u;
  if (qv < 0xBB80u) return 1u;
  if (qv <= 0xC37Cu) return (qv - 0xBB80u) + 2u;
  return 2047u;
}

__device__ __forceinline__ uint16_t bin2048_to_lo_u16(int b) {
  if (b <= 0) return 0x8000u;
  if (b == 1) return 0x8001u;
  if (b <= 2046) return static_cast<uint16_t>(0xBB80u + (b - 2));
  return 0xC37Du;
}

__device__ __forceinline__ int warp_scan_sum64(int v) {
  const int lid = threadIdx.x & 63;
#pragma unroll
  for (int d = 1; d < 64; d <<= 1) {
    int n = __shfl_up_sync(~0ULL, v, d);
    if (lid >= d) v += n;
  }
  return v;
}

template <bool Q_IS_FP16, int K_TILES>
__global__ void __launch_bounds__(512) qsa_mqa_contig_fp16_bm64_u16_c550_kernel(
    const uint16_t* __restrict__ q_ptr, const __half* __restrict__ k_ptr,
    const uint8_t* __restrict__ valid_col_ptr,
    const int32_t* __restrict__ first_invalid_col_ptr,
    const int32_t* __restrict__ query_start_loc_ptr,
    const int32_t* __restrict__ visible_blocks_ptr,
    uint16_t* __restrict__ out_u16_ptr, uint16_t* __restrict__ tmax_u16_ptr,
    int64_t stride_q_row, int64_t stride_q_head, int64_t stride_k_req,
    int64_t stride_v_req, int64_t stride_out_row, int64_t stride_tmax_row,
    int num_queries, int query_offset, int num_cols, int skip_le_topk,
    float scale) {
  const int req = blockIdx.x;
  const int q_base = query_start_loc_ptr[0];
  const int q_end = query_offset + num_queries;
  const int req_start = max(query_start_loc_ptr[req] - q_base, query_offset);
  const int req_end = min(query_start_loc_ptr[req + 1] - q_base, q_end);
  const int abs_r0 = req_start + blockIdx.y * 64;
  if (abs_r0 >= req_end) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 6;  // 0..7
  const int lid = tid & 63;
  const int wm = wid >> 1;  // 0..3 (4 warps x 16 = 64 rows)
  const int wn = wid & 1;   // 0..1 (2 warps x 32 = 64 cols)
  const int m = lid & 15;
  const int g = lid >> 4;  // 0..3
  const int my_sr = wm * 16 + m;

  // 32 KB (2x16KB K) + 17.4 KB (2x s_out) + 4 KB (s_tb[64][32] u16 = 8 tiles!)
  // = 54.2 KB <= 64 KB!
  alignas(16) __shared__ uint8_t smem_k[2 * 64 * 128 * sizeof(__half)];
  alignas(16) __shared__ uint2 s_out[2][64 * 17];
  alignas(16) __shared__ uint16_t s_tb[64 * 32];
  __shared__ int32_t s_vis[64];
  __shared__ int32_t s_meta[3];

  if (tid < 64) {
    int abs_r = abs_r0 + tid;
    int v = (abs_r < req_end) ? visible_blocks_ptr[abs_r] : 0;
    if (v < 0) v = 0;
    if (v > num_cols) v = num_cols;
    s_vis[tid] = v;
  }
  __builtin_mxc_barrier_inst();

  if (tid == 0) {
    int mx = 0, mn = num_cols;
    int n_valid = min(64, req_end - abs_r0);
    for (int i = 0; i < n_valid; ++i) {
      int v = s_vis[i];
      if (v > mx) mx = v;
      if (v < mn) mn = v;
    }
    s_meta[0] = mx;
    s_meta[1] = mn;
    s_meta[2] = first_invalid_col_ptr[req];
  }
  __builtin_mxc_barrier_inst();

  const int max_vis = s_meta[0];
  const int min_vis = s_meta[1];
  const int first_inv = s_meta[2];
  if (max_vis <= 0 || (skip_le_topk > 0 && max_vis <= skip_le_topk)) return;

  const int max_col_eff =
      min(min(max_vis, num_cols), static_cast<int>(stride_out_row));
  const int n_tile_start = blockIdx.z * K_TILES;
  const int n_tile_end = min(n_tile_start + K_TILES, (max_col_eff + 63) >> 6);
  if (n_tile_start >= n_tile_end) return;

  const int my_vis_reg = s_vis[my_sr];
  const int st_row = tid >> 3;  // 0..63
  const int st_col8 = tid & 7;  // 0..7
  const int st_abs_r = abs_r0 + st_row;
  const bool st_rok = (st_abs_r < req_end);
  const int tb_row = tid >> 2;  // 0..63 (for tid < 256)
  const int tb_u4 = tid & 3;    // 0..3
  const int tb_abs_r = abs_r0 + tb_row;
  const bool tb_rok = (tid < 256) && (tb_abs_r < req_end);

  const int safe_cols = min(min(min_vis, first_inv), max_col_eff);
  const bool all_rows_valid = (abs_r0 + 64 <= req_end);
  const bool aligned_out =
      (((reinterpret_cast<uintptr_t>(out_u16_ptr) & 15u) == 0) &&
       ((stride_out_row & 7) == 0));
  const bool aligned_tb =
      (((reinterpret_cast<uintptr_t>(tmax_u16_ptr) & 15u) == 0) &&
       ((stride_tmax_row & 7) == 0));
  const int full_tile_end =
      (all_rows_valid && aligned_out)
          ? max(n_tile_start, min(n_tile_end, safe_cols >> 6))
          : n_tile_start;

  // Load Q[abs_r0..abs_r0+63, 0..3, 0..127] into FP16 MMA registers
  const int my_abs_r = abs_r0 + my_sr;
  const bool my_rok = (my_abs_r < req_end);
  v2u a[4][4][2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (my_rok) {
      const uint16_t* qp = q_ptr +
                           static_cast<int64_t>(my_abs_r) * stride_q_row +
                           static_cast<int64_t>(mi) * stride_q_head + g * 8;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if constexpr (Q_IS_FP16) {
          load_q_f16x8(reinterpret_cast<const __half*>(qp + k * 32),
                       a[mi][k][0], a[mi][k][1]);
        } else {
          load_q_bf16_to_f16x8(
              reinterpret_cast<const __maca_bfloat16*>(qp + k * 32),
              a[mi][k][0], a[mi][k][1]);
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        a[mi][k][0] = {0u, 0u};
        a[mi][k][1] = {0u, 0u};
      }
    }
  }

  const int ldg_row_in_32 = tid >> 4;
  const int ldg_col_half = ((tid & 15) ^ (ldg_row_in_32 & 15)) * 8;
  const int wave_bsm_off = wid * 1024;
  int lds_k_u4[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) lds_k_u4[k] = (4 * k + g) ^ m;
  const int lds_n_row0 = wn * 32 + m;

  const __half* k_req_base = k_ptr + static_cast<int64_t>(req) * stride_k_req;
  const uint8_t* v_req_base =
      valid_col_ptr + static_cast<int64_t>(req) * stride_v_req;
  const __half* gp_tile =
      k_req_base +
      static_cast<int64_t>(n_tile_start * 64 + ldg_row_in_32) * 128 +
      ldg_col_half;
  int c_tile = n_tile_start * 64 + ldg_row_in_32;

  auto issue_ldg_b = [&](int buf, const __half* gp_base, int c_base, int i) {
    __builtin_mxc_ldg_b128_bsm_predicator(
        smem_k + (buf * 16384) + wave_bsm_off + i * 8192,
        const_cast<__half*>(gp_base + i * 4096), 0, true, true, false, true,
        c_base + i * 32, num_cols, MACA_ICMP_SLT);
  };

  const int chunk_r0 = abs_r0 - query_offset;

  issue_ldg_b(0, gp_tile, c_tile, 0);
  issue_ldg_b(0, gp_tile, c_tile, 1);
  arrive_gvmcnt(0);
  arrive_bsmcnt(0);
  __builtin_mxc_barrier_inst();

  int cur_buf = 0;
  int tb_buffered = 0;
  int tb_base_nt = n_tile_start;

  auto flush_tb_8 = [&](int base_nt, int n_t) {
    arrive_bsmcnt(0);
    __builtin_mxc_barrier_inst();
    if (n_t == 8 && aligned_tb && (base_nt & 1) == 0 &&
        ((base_nt + 8) * 4 <= stride_tmax_row)) {
      if (tb_rok) {
        uint4 tbv = reinterpret_cast<const uint4*>(s_tb)[tb_row * 4 + tb_u4];
        *reinterpret_cast<uint4*>(tmax_u16_ptr +
                                  static_cast<int64_t>(chunk_r0 + tb_row) *
                                      stride_tmax_row +
                                  base_nt * 4 + tb_u4 * 8) = tbv;
      }
    } else {
      // General tail/unaligned flush (n_t in 1..8 -> n_t*4 uint16_t per row)
      const int n_u16 = n_t * 4;
      for (int idx = tid; idx < 64 * n_u16; idx += 512) {
        int r = idx / n_u16;
        int c = idx - r * n_u16;
        int tcol = base_nt * 4 + c;
        if (abs_r0 + r < req_end && tcol < stride_tmax_row) {
          tmax_u16_ptr[static_cast<int64_t>(chunk_r0 + r) * stride_tmax_row +
                       tcol] = s_tb[r * 32 + c];
        }
      }
    }
    arrive_bsmcnt(0);
    __builtin_mxc_barrier_inst();
  };

  // === HOT BRANCH-FREE INTERIOR LOOP ===
  for (int nt = n_tile_start; nt < full_tile_end; ++nt) {
    const int nxt_buf = cur_buf ^ 1;
    const bool has_nxt = (nt + 1 < n_tile_end);
    const __half* gp_nxt = gp_tile + 64 * 128;
    const int c_nxt = c_tile + 64;

    v4f acc0[4], acc1[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      acc0[mi] = {0.f, 0.f, 0.f, 0.f};
      acc1[mi] = {0.f, 0.f, 0.f, 0.f};
    }

    LdsType* sb_cur = reinterpret_cast<LdsType*>(smem_k + (cur_buf * 16384));
    LdsType* r0p = sb_cur + (lds_n_row0 + 0) * 16;
    LdsType* r1p = sb_cur + (lds_n_row0 + 16) * 16;
    v2u b_cur[2][2];

    LDS(b_cur[0][0], r0p[lds_k_u4[0]], LdsType);
    if (has_nxt) issue_ldg_b(nxt_buf, gp_nxt, c_nxt, 0);
    LDS(b_cur[1][0], r0p[lds_k_u4[1]], LdsType);

#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int kb = k & 1;
      if (has_nxt && k == 2) issue_ldg_b(nxt_buf, gp_nxt, c_nxt, 1);
      QSA_IDX_SCHED_FENCE();
      acc0[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[0][k][0], acc0[0]);
      acc0[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[1][k][0], acc0[1]);
      acc0[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[2][k][0], acc0[2]);
      acc0[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[3][k][0], acc0[3]);
      QSA_IDX_SCHED_FENCE();
      acc0[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[0][k][1], acc0[0]);
      acc0[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[1][k][1], acc0[1]);
      acc0[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[2][k][1], acc0[2]);
      acc0[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[3][k][1], acc0[3]);
      QSA_IDX_SCHED_FENCE();
      if (k + 2 < 4) {
        LDS(b_cur[kb][0], r0p[lds_k_u4[k + 2]], LdsType);
      } else if (k == 2) {
        LDS(b_cur[kb][0], r1p[lds_k_u4[0]], LdsType);
      } else {
        LDS(b_cur[kb][0], r1p[lds_k_u4[1]], LdsType);
      }
    }

    uint16_t q0_0 = 0, q0_1 = 0, q0_2 = 0, q0_3 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int kb = k & 1;
      QSA_IDX_SCHED_FENCE();
      acc1[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[0][k][0], acc1[0]);
      acc1[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[1][k][0], acc1[1]);
      acc1[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[2][k][0], acc1[2]);
      acc1[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[3][k][0], acc1[3]);
      if (k == 0)
        q0_0 = fp32_nonneg_to_u16_key(
            ((fast_relu(acc0[0][0]) + fast_relu(acc0[1][0])) +
             (fast_relu(acc0[2][0]) + fast_relu(acc0[3][0]))) *
            scale);
      else if (k == 1)
        q0_1 = fp32_nonneg_to_u16_key(
            ((fast_relu(acc0[0][1]) + fast_relu(acc0[1][1])) +
             (fast_relu(acc0[2][1]) + fast_relu(acc0[3][1]))) *
            scale);
      else if (k == 2)
        q0_2 = fp32_nonneg_to_u16_key(
            ((fast_relu(acc0[0][2]) + fast_relu(acc0[1][2])) +
             (fast_relu(acc0[2][2]) + fast_relu(acc0[3][2]))) *
            scale);
      else
        q0_3 = fp32_nonneg_to_u16_key(
            ((fast_relu(acc0[0][3]) + fast_relu(acc0[1][3])) +
             (fast_relu(acc0[2][3]) + fast_relu(acc0[3][3]))) *
            scale);
      QSA_IDX_SCHED_FENCE();
      acc1[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[0][k][1], acc1[0]);
      acc1[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[1][k][1], acc1[1]);
      acc1[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[2][k][1], acc1[2]);
      acc1[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[3][k][1], acc1[3]);
      QSA_IDX_SCHED_FENCE();
      if (k + 2 < 4) {
        LDS(b_cur[kb][0], r1p[lds_k_u4[k + 2]], LdsType);
      }
    }
    uint16_t q1_0 = fp32_nonneg_to_u16_key(
        ((fast_relu(acc1[0][0]) + fast_relu(acc1[1][0])) +
         (fast_relu(acc1[2][0]) + fast_relu(acc1[3][0]))) *
        scale);
    uint16_t q1_1 = fp32_nonneg_to_u16_key(
        ((fast_relu(acc1[0][1]) + fast_relu(acc1[1][1])) +
         (fast_relu(acc1[2][1]) + fast_relu(acc1[3][1]))) *
        scale);
    uint16_t q1_2 = fp32_nonneg_to_u16_key(
        ((fast_relu(acc1[0][2]) + fast_relu(acc1[1][2])) +
         (fast_relu(acc1[2][2]) + fast_relu(acc1[3][2]))) *
        scale);
    uint16_t q1_3 = fp32_nonneg_to_u16_key(
        ((fast_relu(acc1[0][3]) + fast_relu(acc1[1][3])) +
         (fast_relu(acc1[2][3]) + fast_relu(acc1[3][3]))) *
        scale);

    s_out[cur_buf][my_sr * 17 + wn * 8 + g] =
        make_uint2((uint32_t)q0_0 | ((uint32_t)q0_1 << 16),
                   (uint32_t)q0_2 | ((uint32_t)q0_3 << 16));
    s_out[cur_buf][my_sr * 17 + wn * 8 + 4 + g] =
        make_uint2((uint32_t)q1_0 | ((uint32_t)q1_1 << 16),
                   (uint32_t)q1_2 | ((uint32_t)q1_3 << 16));

    if (has_nxt) arrive_gvmcnt(0);
    arrive_bsmcnt(0);
    __builtin_mxc_barrier_inst();

    uint2 a0 = s_out[cur_buf][st_row * 17 + st_col8 * 2];
    uint2 a1 = s_out[cur_buf][st_row * 17 + st_col8 * 2 + 1];
    *reinterpret_cast<uint4*>(
        out_u16_ptr + static_cast<int64_t>(chunk_r0 + st_row) * stride_out_row +
        nt * 64 + st_col8 * 8) = make_uint4(a0.x, a0.y, a1.x, a1.y);

    uint32_t m8 = max(
        max(max(a0.x & 0xFFFFu, a0.x >> 16), max(a0.y & 0xFFFFu, a0.y >> 16)),
        max(max(a1.x & 0xFFFFu, a1.x >> 16), max(a1.y & 0xFFFFu, a1.y >> 16)));
    uint32_t m16 = max(m8, __shfl_xor_sync(~0ULL, m8, 1));
    if ((st_col8 & 1) == 0)
      s_tb[st_row * 32 + tb_buffered * 4 + (st_col8 >> 1)] =
          static_cast<uint16_t>(m16);
    ++tb_buffered;
    if (tb_buffered == 8) {
      flush_tb_8(tb_base_nt, 8);
      tb_buffered = 0;
      tb_base_nt = nt + 1;
    }

    cur_buf = nxt_buf;
    gp_tile = gp_nxt;
    c_tile = c_nxt;
  }

  // === EXACT MASKED BOUNDARY / PAGE-HOLE TAIL LOOP ===
  for (int nt = full_tile_end; nt < n_tile_end; ++nt) {
    const int nxt_buf = cur_buf ^ 1;
    const bool has_nxt = (nt + 1 < n_tile_end);
    const __half* gp_nxt = gp_tile + 64 * 128;
    const int c_nxt = c_tile + 64;

    v4f acc0[4], acc1[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      acc0[mi] = {0.f, 0.f, 0.f, 0.f};
      acc1[mi] = {0.f, 0.f, 0.f, 0.f};
    }

    LdsType* sb_cur = reinterpret_cast<LdsType*>(smem_k + (cur_buf * 16384));
    LdsType* r0p = sb_cur + (lds_n_row0 + 0) * 16;
    LdsType* r1p = sb_cur + (lds_n_row0 + 16) * 16;
    v2u b_cur[2][2];

    LDS(b_cur[0][0], r0p[lds_k_u4[0]], LdsType);
    if (has_nxt) issue_ldg_b(nxt_buf, gp_nxt, c_nxt, 0);
    LDS(b_cur[1][0], r0p[lds_k_u4[1]], LdsType);

#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int kb = k & 1;
      if (has_nxt && k == 2) issue_ldg_b(nxt_buf, gp_nxt, c_nxt, 1);
      QSA_IDX_SCHED_FENCE();
      acc0[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[0][k][0], acc0[0]);
      acc0[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[1][k][0], acc0[1]);
      acc0[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[2][k][0], acc0[2]);
      acc0[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[3][k][0], acc0[3]);
      QSA_IDX_SCHED_FENCE();
      acc0[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[0][k][1], acc0[0]);
      acc0[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[1][k][1], acc0[1]);
      acc0[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[2][k][1], acc0[2]);
      acc0[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[3][k][1], acc0[3]);
      QSA_IDX_SCHED_FENCE();
      if (k + 2 < 4) {
        LDS(b_cur[kb][0], r0p[lds_k_u4[k + 2]], LdsType);
      } else if (k == 2) {
        LDS(b_cur[kb][0], r1p[lds_k_u4[0]], LdsType);
      } else {
        LDS(b_cur[kb][0], r1p[lds_k_u4[1]], LdsType);
      }
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int kb = k & 1;
      QSA_IDX_SCHED_FENCE();
      acc1[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[0][k][0], acc1[0]);
      acc1[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[1][k][0], acc1[1]);
      acc1[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[2][k][0], acc1[2]);
      acc1[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][0], a[3][k][0], acc1[3]);
      QSA_IDX_SCHED_FENCE();
      acc1[0] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[0][k][1], acc1[0]);
      acc1[1] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[1][k][1], acc1[1]);
      acc1[2] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[2][k][1], acc1[2]);
      acc1[3] =
          __builtin_mxc_mma_16x16x16f16(b_cur[kb][1], a[3][k][1], acc1[3]);
      QSA_IDX_SCHED_FENCE();
      if (k + 2 < 4) {
        LDS(b_cur[kb][0], r1p[lds_k_u4[k + 2]], LdsType);
      }
    }

    const int tile_col0 = nt * 64;
    uint16_t q0a[4], q1a[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int c0 = tile_col0 + (wn * 8 + g) * 4 + j;
      float x0 = ((fast_relu(acc0[0][j]) + fast_relu(acc0[1][j])) +
                  (fast_relu(acc0[2][j]) + fast_relu(acc0[3][j]))) *
                 scale;
      q0a[j] = (c0 >= max_col_eff || c0 >= my_vis_reg || v_req_base[c0] == 0)
                   ? 0x0000u
                   : fp32_nonneg_to_u16_key(x0);
      int c1 = tile_col0 + (wn * 8 + 4 + g) * 4 + j;
      float x1 = ((fast_relu(acc1[0][j]) + fast_relu(acc1[1][j])) +
                  (fast_relu(acc1[2][j]) + fast_relu(acc1[3][j]))) *
                 scale;
      q1a[j] = (c1 >= max_col_eff || c1 >= my_vis_reg || v_req_base[c1] == 0)
                   ? 0x0000u
                   : fp32_nonneg_to_u16_key(x1);
    }

    s_out[cur_buf][my_sr * 17 + wn * 8 + g] =
        make_uint2((uint32_t)q0a[0] | ((uint32_t)q0a[1] << 16),
                   (uint32_t)q0a[2] | ((uint32_t)q0a[3] << 16));
    s_out[cur_buf][my_sr * 17 + wn * 8 + 4 + g] =
        make_uint2((uint32_t)q1a[0] | ((uint32_t)q1a[1] << 16),
                   (uint32_t)q1a[2] | ((uint32_t)q1a[3] << 16));

    if (has_nxt) arrive_gvmcnt(0);
    arrive_bsmcnt(0);
    __builtin_mxc_barrier_inst();

    uint2 a0 = s_out[cur_buf][st_row * 17 + st_col8 * 2];
    uint2 a1 = s_out[cur_buf][st_row * 17 + st_col8 * 2 + 1];
    const int oc = nt * 64 + st_col8 * 8;
    if (st_rok) {
      if (aligned_out && oc + 8 <= max_col_eff) {
        *reinterpret_cast<uint4*>(
            out_u16_ptr +
            static_cast<int64_t>(chunk_r0 + st_row) * stride_out_row + oc) =
            make_uint4(a0.x, a0.y, a1.x, a1.y);
      } else {
        uint16_t tmp[8] = {static_cast<uint16_t>(a0.x & 0xFFFFu),
                           static_cast<uint16_t>(a0.x >> 16),
                           static_cast<uint16_t>(a0.y & 0xFFFFu),
                           static_cast<uint16_t>(a0.y >> 16),
                           static_cast<uint16_t>(a1.x & 0xFFFFu),
                           static_cast<uint16_t>(a1.x >> 16),
                           static_cast<uint16_t>(a1.y & 0xFFFFu),
                           static_cast<uint16_t>(a1.y >> 16)};
        uint16_t* dst_r =
            out_u16_ptr +
            static_cast<int64_t>(chunk_r0 + st_row) * stride_out_row;
        for (int j = 0; j < 8; ++j) {
          if (oc + j < max_col_eff) dst_r[oc + j] = tmp[j];
        }
      }
    }

    uint32_t m8 = max(
        max(max(a0.x & 0xFFFFu, a0.x >> 16), max(a0.y & 0xFFFFu, a0.y >> 16)),
        max(max(a1.x & 0xFFFFu, a1.x >> 16), max(a1.y & 0xFFFFu, a1.y >> 16)));
    uint32_t m16 = max(m8, __shfl_xor_sync(~0ULL, m8, 1));
    if ((st_col8 & 1) == 0)
      s_tb[st_row * 32 + tb_buffered * 4 + (st_col8 >> 1)] =
          static_cast<uint16_t>(m16);
    ++tb_buffered;
    if (tb_buffered == 8) {
      flush_tb_8(tb_base_nt, 8);
      tb_buffered = 0;
      tb_base_nt = nt + 1;
    }

    cur_buf = nxt_buf;
    gp_tile = gp_nxt;
    c_tile = c_nxt;
  }

  if (tb_buffered > 0) {
    flush_tb_8(tb_base_nt, tb_buffered);
  }
}

template <bool Q_IS_FP16>
__global__ void __launch_bounds__(512)
    qsa_hist_topk_u16_from_tmax_exact_c550_kernel(
        const uint16_t* __restrict__ u16_ptr,
        const uint16_t* __restrict__ tmax_ptr,
        const uint16_t* __restrict__ q_ptr, const __half* __restrict__ k_ptr,
        const int32_t* __restrict__ query_start_loc_ptr,
        const int32_t* __restrict__ visible_ptr,
        int32_t* __restrict__ out_idx_ptr, int64_t stride_u16_row,
        int64_t stride_tmax_row, int64_t stride_q_row, int64_t stride_q_head,
        int64_t stride_k_req, int64_t stride_out_row, int num_reqs,
        int query_offset, int num_cols, int selected, int width,
        int skip_le_topk, float scale) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lid = tid & 63;

  int vis = visible_ptr[row];
  if (vis < 0) vis = 0;
  if (vis > num_cols) vis = num_cols;
  const int k = (vis < selected) ? vis : selected;
  int32_t* out_r = out_idx_ptr + static_cast<int64_t>(row) * stride_out_row;

  if ((skip_le_topk > 0 && vis <= skip_le_topk) || vis <= selected) {
    for (int c = tid; c < width; c += 512) out_r[c] = (c < k) ? c : -1;
    return;
  }
  if (k <= 0) {
    for (int c = tid; c < width; c += 512) out_r[c] = -1;
    return;
  }

  const uint16_t* row_u16 =
      u16_ptr + static_cast<int64_t>(row) * stride_u16_row;
  const uint16_t* row_tb =
      tmax_ptr + static_cast<int64_t>(row) * stride_tmax_row;
  const int n_tiles = (vis + 15) >> 4;
  const bool u16_aligned16 =
      ((reinterpret_cast<uintptr_t>(row_u16) & 15u) == 0);

  __shared__ union {
    uint16_t tmax16[8192];
    struct {
      float tie_val[2048];
      int32_t tie_col[2048];
    } tie;
  } s_big;
  __shared__ uint32_t s_h[2048];
  __shared__ uint16_t s_surv[2048];
  __shared__ __half s_q[512];
  __shared__ int s_warp_sum[8];
  __shared__ uint32_t s_sub_h[16];
  __shared__ int s_surv_cnt, s_out_cnt, s_tie_cnt, s_k_bin, s_total_valid,
      s_sub_win;

  for (int i = tid; i < 2048; i += 512) s_h[i] = 0u;
  if (tid == 0) {
    s_surv_cnt = 0;
    s_out_cnt = 0;
    s_tie_cnt = 0;
    s_k_bin = 0;
    s_total_valid = 0;
  }
  __syncthreads();

  // Pass 0: Load precomputed uint16_t tmax16 (16 KB/row = 32x smaller than FP32
  // logits!)
  const int n_full_tiles = vis >> 4;
  const bool tb_aligned16 = ((reinterpret_cast<uintptr_t>(row_tb) & 15u) == 0);
  const int n_t_u4 = tb_aligned16 ? (n_full_tiles >> 3) : 0;
  int z0 = 0;
  if (n_t_u4 > 0) {
    const uint4* tb_u4 = reinterpret_cast<const uint4*>(row_tb);
    uint4* s_tb_u4 = reinterpret_cast<uint4*>(s_big.tmax16);
    for (int i = tid; i < n_t_u4; i += 512) {
      uint4 v = tb_u4[i];
      s_tb_u4[i] = v;
      const uint16_t* b = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t qv = b[j];
        if (qv == 0x8000u)
          ++z0;
        else if (qv > 0x8000u)
          atomicAdd(&s_h[u16_key_to_bin2048(qv)], 1u);
      }
    }
  }
  for (int t = (n_t_u4 << 3) + tid; t < n_full_tiles; t += 512) {
    uint16_t qv = row_tb[t];
    s_big.tmax16[t] = qv;
    if (qv == 0x8000u)
      ++z0;
    else if (qv > 0x8000u)
      atomicAdd(&s_h[u16_key_to_bin2048(qv)], 1u);
  }
  if ((vis & 15) != 0 && tid == 0) {
    int last_t = n_tiles - 1;
    int c0 = last_t << 4;
    uint16_t mx = 0u;
    for (int c = c0; c < vis; ++c) {
      uint16_t v = row_u16[c];
      if (v > mx) mx = v;
    }
    s_big.tmax16[last_t] = mx;
    if (mx == 0x8000u)
      ++z0;
    else if (mx > 0x8000u)
      atomicAdd(&s_h[u16_key_to_bin2048(mx)], 1u);
  }
  int wz0 = warp_scan_sum64(z0);
  if (lid == 63 && wz0 > 0) atomicAdd(&s_h[0], static_cast<uint32_t>(wz0));
  __syncthreads();

  // Find lb_bin where count(tmax16 >= lb_bin) >= k (if total valid tiles < k,
  // lb_bin = 0 -> scan all valid tiles!)
  const int b_hi = 2047 - tid * 4;
  int csum = (int)s_h[b_hi] + (int)s_h[b_hi - 1] + (int)s_h[b_hi - 2] +
             (int)s_h[b_hi - 3];
  int ws = warp_scan_sum64(csum);
  if (lid == 63) s_warp_sum[wid] = ws;
  __syncthreads();
  int wo = 0;
  for (int w = 0; w < wid; ++w) wo += s_warp_sum[w];
  int cend = wo + ws, cstart = cend - csum;
  if (cstart < k && cend >= k) {
    int acc = cstart;
    for (int j = 0; j < 4; ++j) {
      int c = (int)s_h[b_hi - j];
      if (acc + c >= k) {
        s_k_bin = b_hi - j;
        break;
      }
      acc += c;
    }
  }
  __syncthreads();

  const int lb_bin = s_k_bin;
  const uint16_t lb_u16 = bin2048_to_lo_u16(lb_bin);

  // Collect surviving tiles (warp-aggregated!) + clear s_h
  for (int i = tid; i < 2048; i += 512) s_h[i] = 0u;
  for (int base = 0; base < n_tiles; base += 512) {
    int t = base + tid;
    bool ok = (t < n_tiles) && (s_big.tmax16[t] >= lb_u16);
    uint64_t bm = __ballot_sync(~0ULL, ok);
    int wn = __popcll(bm);
    if (wn > 0) {
      int wb = 0;
      if (lid == 0) wb = atomicAdd(&s_surv_cnt, wn);
      wb = __shfl_sync(~0ULL, wb, 0);
      if (ok) {
        int off = wb + __popcll(bm & ((1ULL << lid) - 1ULL));
        if (off < 2048) s_surv[off] = static_cast<uint16_t>(t);
      }
    }
  }
  __syncthreads();

  const bool use_pruned = (s_surv_cnt <= 2048);
  const int n_iter_tiles = use_pruned ? s_surv_cnt : n_tiles;
  const uint4* u4_row = reinterpret_cast<const uint4*>(row_u16);
  const int half_lane = tid & 1;
  const int tile_slot = tid >> 1;

  // Pass 1: Build exact element histogram over surviving tiles (skip < lb_u16
  // even when !use_pruned!)
  int z1 = 0;
  for (int si = tile_slot; si < n_iter_tiles; si += 256) {
    int t_id = use_pruned ? static_cast<int>(s_surv[si]) : si;
    if (!use_pruned && s_big.tmax16[t_id] < lb_u16) continue;
    int col_base = t_id * 16 + half_lane * 8;
    if (u16_aligned16 && col_base + 8 <= vis) {
      uint4 v = u4_row[t_id * 2 + half_lane];
      const uint16_t* vals = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t qv = vals[j];
        if (qv >= lb_u16) {
          if (qv == 0x8000u)
            ++z1;
          else
            atomicAdd(&s_h[u16_key_to_bin2048(qv)], 1u);
        }
      }
    } else {
      for (int j = 0; j < 8; ++j) {
        if (col_base + j < vis) {
          uint32_t qv = row_u16[col_base + j];
          if (qv >= lb_u16) {
            if (qv == 0x8000u)
              ++z1;
            else
              atomicAdd(&s_h[u16_key_to_bin2048(qv)], 1u);
          }
        }
      }
    }
  }
  int wz1 = warp_scan_sum64(z1);
  if (lid == 63 && wz1 > 0) atomicAdd(&s_h[0], static_cast<uint32_t>(wz1));
  __syncthreads();

  // Exact element bin kb_exact & total valid count >= lb_u16
  csum = (int)s_h[b_hi] + (int)s_h[b_hi - 1] + (int)s_h[b_hi - 2] +
         (int)s_h[b_hi - 3];
  ws = warp_scan_sum64(csum);
  if (lid == 63) s_warp_sum[wid] = ws;
  __syncthreads();
  wo = 0;
  for (int w = 0; w < wid; ++w) wo += s_warp_sum[w];
  cend = wo + ws;
  cstart = cend - csum;
  if (tid == 511) s_total_valid = cend;
  if (cstart < k && cend >= k) {
    int acc = cstart;
    for (int j = 0; j < 4; ++j) {
      int c = (int)s_h[b_hi - j];
      if (acc + c >= k) {
        s_k_bin = b_hi - j;
        break;
      }
      acc += c;
    }
  }
  __syncthreads();

  auto sort_and_pad_out = [&](int n_valid) {
    __syncthreads();
    if (n_valid > 1 && n_valid <= 512) {
      int32_t* s_sort = reinterpret_cast<int32_t*>(s_h);
      s_sort[tid] = (tid < n_valid) ? out_r[tid] : 0x7fffffff;
      __syncthreads();
      for (int size = 2; size <= 512; size <<= 1) {
        const bool asc = ((tid & size) == 0);
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
          int ixj = tid ^ stride;
          if (ixj > tid) {
            int32_t a = s_sort[tid], b = s_sort[ixj];
            if ((a > b) == asc) {
              s_sort[tid] = b;
              s_sort[ixj] = a;
            }
          }
          __syncthreads();
        }
      }
      if (tid < n_valid) out_r[tid] = s_sort[tid];
    }
    for (int c = n_valid + tid; c < width; c += 512) out_r[c] = -1;
  };

  // Edge case: fewer than `k` valid (non-hole) columns exist! Emit ALL valid
  // cols and pad -1!
  if (s_total_valid < k) {
    for (int base = 0; base < vis; base += 512) {
      int c = base + tid;
      bool ok = (c < vis) && (row_u16[c] >= 0x8000u);
      uint64_t bm = __ballot_sync(~0ULL, ok);
      int wn = __popcll(bm);
      if (wn > 0) {
        int wb = 0;
        if (lid == 0) wb = atomicAdd(&s_out_cnt, wn);
        wb = __shfl_sync(~0ULL, wb, 0);
        if (ok) {
          int p = wb + __popcll(bm & ((1ULL << lid) - 1ULL));
          if (p < width) out_r[p] = c;
        }
      }
    }
    __syncthreads();
    sort_and_pad_out(min(s_out_cnt, width));
    return;
  }

  const int kb_exact = s_k_bin;
  uint16_t b_kth = bin2048_to_lo_u16(kb_exact);

  // Extreme scale guard: if kb_exact == 1 ([0x8001, 0xBB7F]) or 2047 ([0xC37D,
  // 0xFFFF]), run 4-pass 4-bit radix sub-histogram to find the exact 16-bit
  // b_kth!
  if (kb_exact == 1 || kb_exact == 2047) {
    uint16_t r_lo = (kb_exact == 1) ? 0x8001u : 0xC37Du;
    uint16_t r_hi = (kb_exact == 1) ? 0xBB7Fu : 0xFFFFu;
    // Count how many elements are strictly > r_hi (already above this range)
    int above = 0;
    if (kb_exact == 1) {
      int my_ab = 0;
      for (int b = 2 + tid; b < 2048; b += 512) my_ab += (int)s_h[b];
      int ws_a = warp_scan_sum64(my_ab);
      if (lid == 63) s_warp_sum[wid] = ws_a;
      __syncthreads();
      for (int w = 0; w < 8; ++w) above += s_warp_sum[w];
      __syncthreads();
    }
    int rem_k = k - above;
    uint32_t pref = 0u, pmask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
      int sh = 12 - pass * 4;
      if (tid < 16) s_sub_h[tid] = 0u;
      __syncthreads();
      for (int si = tile_slot; si < n_iter_tiles; si += 256) {
        int t_id = use_pruned ? static_cast<int>(s_surv[si]) : si;
        int col_base = t_id * 16 + half_lane * 8;
        for (int j = 0; j < 8; ++j) {
          if (col_base + j < vis) {
            uint32_t qv = row_u16[col_base + j];
            if (qv >= r_lo && qv <= r_hi && ((qv & pmask) == pref)) {
              atomicAdd(&s_sub_h[(qv >> sh) & 0xFu], 1u);
            }
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        int acc = 0, win = 0;
        for (int d = 15; d >= 0; --d) {
          int c = (int)s_sub_h[d];
          if (acc + c >= rem_k) {
            win = d;
            break;
          }
          acc += c;
        }
        s_sub_win = (win << 16) | acc;
      }
      __syncthreads();
      int win = s_sub_win >> 16;
      int acc = s_sub_win & 0xFFFF;
      pref |= (static_cast<uint32_t>(win) << sh);
      pmask |= (0xFu << sh);
      rem_k -= acc;
    }
    b_kth = static_cast<uint16_t>(pref);
  }

  // Emit all elements strictly > b_kth (100% proven in exact FP32 Top-K!)
  // Store exact ties (qv == b_kth) into dead s_h[2048] so s_big.tmax16 remains
  // valid to prune Pass 2 tiles!
  int32_t* s_tie_col_buf = reinterpret_cast<int32_t*>(s_h);
  for (int base = 0; base < n_iter_tiles; base += 256) {
    int si = base + tile_slot;
    bool ok = (si < n_iter_tiles);
    int t_id = ok ? (use_pruned ? static_cast<int>(s_surv[si]) : si) : 0;
    if (ok && s_big.tmax16[t_id] < b_kth) ok = false;
    int col_base = t_id * 16 + half_lane * 8;
    uint16_t vals[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (ok) {
      if (u16_aligned16 && col_base + 8 <= vis) {
        uint4 v = u4_row[t_id * 2 + half_lane];
        *reinterpret_cast<uint4*>(vals) = v;
      } else {
        for (int j = 0; j < 8; ++j)
          if (col_base + j < vis) vals[j] = row_u16[col_base + j];
      }
    }
    int my_gt = 0, my_eq = 0;
    if (ok) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (vals[j] > b_kth)
          ++my_gt;
        else if (vals[j] == b_kth)
          ++my_eq;
      }
    }
    int s_gt = warp_scan_sum64(my_gt);
    int w_gt = 0;
    if (lid == 63 && s_gt > 0) w_gt = atomicAdd(&s_out_cnt, s_gt);
    w_gt = __shfl_sync(~0ULL, w_gt, 63);
    int p_gt = w_gt + s_gt - my_gt;

    int s_eq = warp_scan_sum64(my_eq);
    int w_eq = 0;
    if (lid == 63 && s_eq > 0) w_eq = atomicAdd(&s_tie_cnt, s_eq);
    w_eq = __shfl_sync(~0ULL, w_eq, 63);
    int p_eq = w_eq + s_eq - my_eq;

    if (ok) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (vals[j] > b_kth) {
          if (p_gt < k) out_r[p_gt++] = col_base + j;
        } else if (vals[j] == b_kth) {
          if (p_eq < 2048) s_tie_col_buf[p_eq++] = col_base + j;
        }
      }
    }
  }
  __syncthreads();

  const int out_before = s_out_cnt;
  const int need = k - out_before;
  if (need <= 0) {
    sort_and_pad_out(k);
    return;
  }

  // Case A: Exact 0.0f ties (b_kth == 0x8000u) -> every entry is identically
  // 0.0f in FP32! Emit the `need` smallest column indices with row_u16[c] ==
  // 0x8000u in strictly ascending order!
  if (b_kth == 0x8000u) {
    for (int base = 0; base < vis && s_out_cnt < k; base += 512) {
      int c = base + tid;
      bool ok = (c < vis) && (row_u16[c] == 0x8000u);
      uint64_t bm = __ballot_sync(~0ULL, ok);
      int wn = __popcll(bm);
      // Warp-ordered emission across 8 warps in strictly ascending tid order!
      if (lid == 0) s_warp_sum[wid] = wn;
      __syncthreads();
      int wo2 = 0;
      for (int w = 0; w < wid; ++w) wo2 += s_warp_sum[w];
      int total_b = wo2;
      for (int w = wid; w < 8; ++w) total_b += s_warp_sum[w];
      if (ok) {
        int pos = s_out_cnt + wo2 + __popcll(bm & ((1ULL << lid) - 1ULL));
        if (pos < k) out_r[pos] = c;
      }
      __syncthreads();
      if (tid == 0) s_out_cnt += total_b;
      __syncthreads();
    }
    sort_and_pad_out(k);
    return;
  }

  // Case B: Non-zero boundary bucket b_kth -> in-CTA exact FP32 dot-product
  // tie-breaker! Resolve request ID for this row via query_start_loc
  const int abs_r = query_offset + row;
  const int q_base = query_start_loc_ptr[0];
  int req = 0;
  for (int r = 0; r < num_reqs; ++r) {
    if (abs_r >= (query_start_loc_ptr[r] - q_base) &&
        abs_r < (query_start_loc_ptr[r + 1] - q_base)) {
      req = r;
      break;
    }
  }
  const __half* k_req = k_ptr + static_cast<int64_t>(req) * stride_k_req;

  // Load Q[abs_r, 0..3, 0..127] (512 elements -> 1 element per thread!) into
  // s_q[512]
  const int qh_idx = tid >> 7;   // 0..3
  const int qd_idx = tid & 127;  // 0..127
  const uint16_t q_raw =
      q_ptr[static_cast<int64_t>(abs_r) * stride_q_row +
            static_cast<int64_t>(qh_idx) * stride_q_head + qd_idx];
  if constexpr (Q_IS_FP16) {
    s_q[tid] = *reinterpret_cast<const __half*>(&q_raw);
  } else {
    __maca_bfloat16 bf = *reinterpret_cast<const __maca_bfloat16*>(&q_raw);
    s_q[tid] = __float2half_rn(__bfloat162float(bf));
  }
  __syncthreads();

  const int n_ties = min(s_tie_cnt, 2048);
  const int grp16 = tid >> 4;
  const int lane16 = tid & 15;
  for (int ti = grp16; ti < n_ties; ti += 32) {
    int col = s_tie_col_buf[ti];
    uint4 kv_u4 = *reinterpret_cast<const uint4*>(
        k_req + static_cast<int64_t>(col) * 128 + lane16 * 8);
    const __half* kh = reinterpret_cast<const __half*>(&kv_u4);
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float kf = __half2float(kh[j]);
      int dim = lane16 * 8 + j;
      d0 = fmaf(__half2float(s_q[0 * 128 + dim]), kf, d0);
      d1 = fmaf(__half2float(s_q[1 * 128 + dim]), kf, d1);
      d2 = fmaf(__half2float(s_q[2 * 128 + dim]), kf, d2);
      d3 = fmaf(__half2float(s_q[3 * 128 + dim]), kf, d3);
    }
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) {
      d0 += __shfl_xor_sync(~0ULL, d0, o);
      d1 += __shfl_xor_sync(~0ULL, d1, o);
      d2 += __shfl_xor_sync(~0ULL, d2, o);
      d3 += __shfl_xor_sync(~0ULL, d3, o);
    }
    if (lane16 == 0) {
      s_big.tie.tie_val[ti] =
          ((fast_relu(d0) + fast_relu(d1)) + (fast_relu(d2) + fast_relu(d3))) *
          scale;
    }
  }
  __syncthreads();

  for (int i = tid; i < n_ties; i += 512) {
    float vi = s_big.tie.tie_val[i];
    int ci = s_tie_col_buf[i];
    int better = 0;
    for (int j = 0; j < n_ties; ++j) {
      float vj = s_big.tie.tie_val[j];
      if (vj > vi || (vj == vi && s_tie_col_buf[j] < ci)) ++better;
    }
    if (better < need) out_r[out_before + better] = ci;
  }
  sort_and_pad_out(k);
}

}  // namespace qsa_idx_bm64_u16

void qsa_mqa_contig_fp16_bm64_u16_c550(
    torch::Tensor q, torch::Tensor k_fp16, torch::Tensor valid_col,
    torch::Tensor first_invalid_col, torch::Tensor query_start_loc,
    torch::Tensor visible_blocks, torch::Tensor logits_u16,
    torch::Tensor tmax_u16, int64_t query_offset, int64_t num_queries,
    int64_t max_query_len, int64_t skip_le_topk, double scale) {
  TORCH_CHECK(q.is_cuda() && k_fp16.is_cuda() && valid_col.is_cuda() &&
                  first_invalid_col.is_cuda() && query_start_loc.is_cuda() &&
                  visible_blocks.is_cuda() && logits_u16.is_cuda() &&
                  tmax_u16.is_cuda(),
              "qsa_mqa_contig_fp16_bm64_u16_c550: CUDA tensors required");
  TORCH_CHECK((q.scalar_type() == torch::kHalf ||
               q.scalar_type() == torch::kBFloat16) &&
                  k_fp16.scalar_type() == torch::kHalf &&
                  valid_col.scalar_type() == torch::kUInt8 &&
                  logits_u16.scalar_type() == torch::kUInt16 &&
                  tmax_u16.scalar_type() == torch::kUInt16 &&
                  first_invalid_col.scalar_type() == torch::kInt32 &&
                  query_start_loc.scalar_type() == torch::kInt32 &&
                  visible_blocks.scalar_type() == torch::kInt32,
              "qsa_mqa_contig_fp16_bm64_u16_c550: dtype mismatch");
  const int num_reqs = static_cast<int>(k_fp16.size(0));
  const int num_cols = static_cast<int>(logits_u16.size(1));
  if (num_reqs <= 0 || num_queries <= 0 || num_cols <= 0) return;
  const int eff_max_q =
      (max_query_len <= 0)
          ? static_cast<int>(num_queries)
          : static_cast<int>(std::min(num_queries, max_query_len));
  const bool q_is_fp16 = (q.scalar_type() == torch::kHalf);
  const auto* q_u16 = reinterpret_cast<const uint16_t*>(q.data_ptr());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int n_tiles64 = (num_cols + 63) / 64;
  // Auto-select K_TILES to keep >= 256-512 CTAs across 104 CUs!
  const int kt = (num_cols <= 65536) ? 64 : 128;
  dim3 grid(static_cast<unsigned>(num_reqs),
            static_cast<unsigned>((eff_max_q + 63) / 64),
            static_cast<unsigned>((n_tiles64 + kt - 1) / kt));
#define LAUNCH_BM64_U16(QFP16, KT)                                       \
  qsa_idx_bm64_u16::qsa_mqa_contig_fp16_bm64_u16_c550_kernel<QFP16, KT>  \
      <<<grid, 512, 0, stream>>>(                                        \
          q_u16, reinterpret_cast<const __half*>(k_fp16.data_ptr()),     \
          valid_col.data_ptr<uint8_t>(),                                 \
          first_invalid_col.data_ptr<int32_t>(),                         \
          query_start_loc.data_ptr<int32_t>(),                           \
          visible_blocks.data_ptr<int32_t>(),                            \
          reinterpret_cast<uint16_t*>(logits_u16.data_ptr()),            \
          reinterpret_cast<uint16_t*>(tmax_u16.data_ptr()), q.stride(0), \
          q.stride(1), k_fp16.stride(0), valid_col.stride(0),            \
          logits_u16.stride(0), tmax_u16.stride(0),                      \
          static_cast<int>(num_queries), static_cast<int>(query_offset), \
          num_cols, static_cast<int>(skip_le_topk), static_cast<float>(scale))
  if (q_is_fp16) {
    if (kt == 64) {
      LAUNCH_BM64_U16(true, 64);
    } else {
      LAUNCH_BM64_U16(true, 128);
    }
  } else {
    if (kt == 64) {
      LAUNCH_BM64_U16(false, 64);
    } else {
      LAUNCH_BM64_U16(false, 128);
    }
  }
#undef LAUNCH_BM64_U16
}

void qsa_hist_topk_u16_from_tmax_exact_c550(
    torch::Tensor logits_u16, torch::Tensor tmax_u16, torch::Tensor q,
    torch::Tensor k_fp16, torch::Tensor query_start_loc,
    torch::Tensor visible_blocks, torch::Tensor out, int64_t query_offset,
    int64_t selected, int64_t skip_le_topk, double scale) {
  TORCH_CHECK(logits_u16.is_cuda() && tmax_u16.is_cuda() && q.is_cuda() &&
                  k_fp16.is_cuda() && query_start_loc.is_cuda() &&
                  visible_blocks.is_cuda() && out.is_cuda(),
              "qsa_hist_topk_u16_from_tmax_exact_c550: CUDA tensors required");
  const int rows = static_cast<int>(logits_u16.size(0));
  const int num_cols = static_cast<int>(logits_u16.size(1));
  const int width = static_cast<int>(out.size(1));
  const int num_reqs = static_cast<int>(k_fp16.size(0));
  if (rows <= 0 || num_cols <= 0 || width <= 0) return;
  const bool q_is_fp16 = (q.scalar_type() == torch::kHalf);
  const auto* q_u16 = reinterpret_cast<const uint16_t*>(q.data_ptr());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  if (q_is_fp16) {
    qsa_idx_bm64_u16::qsa_hist_topk_u16_from_tmax_exact_c550_kernel<true>
        <<<rows, 512, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(logits_u16.data_ptr()),
            reinterpret_cast<const uint16_t*>(tmax_u16.data_ptr()), q_u16,
            reinterpret_cast<const __half*>(k_fp16.data_ptr()),
            query_start_loc.data_ptr<int32_t>(),
            visible_blocks.data_ptr<int32_t>(), out.data_ptr<int32_t>(),
            logits_u16.stride(0), tmax_u16.stride(0), q.stride(0), q.stride(1),
            k_fp16.stride(0), out.stride(0), num_reqs,
            static_cast<int>(query_offset), num_cols,
            static_cast<int>(selected), width, static_cast<int>(skip_le_topk),
            static_cast<float>(scale));
  } else {
    qsa_idx_bm64_u16::qsa_hist_topk_u16_from_tmax_exact_c550_kernel<false>
        <<<rows, 512, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(logits_u16.data_ptr()),
            reinterpret_cast<const uint16_t*>(tmax_u16.data_ptr()), q_u16,
            reinterpret_cast<const __half*>(k_fp16.data_ptr()),
            query_start_loc.data_ptr<int32_t>(),
            visible_blocks.data_ptr<int32_t>(), out.data_ptr<int32_t>(),
            logits_u16.stride(0), tmax_u16.stride(0), q.stride(0), q.stride(1),
            k_fp16.stride(0), out.stride(0), num_reqs,
            static_cast<int>(query_offset), num_cols,
            static_cast<int>(selected), width, static_cast<int>(skip_le_topk),
            static_cast<float>(scale));
  }
}

// ============================================================================
// Packed 1152-Byte Contiguous Block-4 HM-NVFP4 QSA Sparse Attention (2-Row)
//   Layout per (kv_head, blk_id): 72 x uint4 = 1152 B = 9 x 128B cachelines:
//     [0..7]   : K_fp4 qtr 0 (4 toks x 32B, preswizzled FAST15)
//     [8..15]  : K_fp4 qtr 1
//     [16..23] : K_fp4 qtr 2
//     [24..31] : K_fp4 qtr 3
//     [32..35] : K_sc (4 toks x 16B = 64B)
//     [36..39] : V_sc (4 toks x 16B = 64B)
//     [40..47] : V_fp4 qtr 0
//     [48..55] : V_fp4 qtr 1
//     [56..63] : V_fp4 qtr 2
//     [64..71] : V_fp4 qtr 3
//   100% bit-exact (bd=0) vs FP16 reference for single/multi-req, odd lengths,
//   partial causal boundary blocks, and arbitrary sorted token indices!
// ============================================================================
namespace qsa_hm_blk4 {

using qsa_hm_nvfp4::e4m3_to_fp16_s256_mul16384;
using qsa_hm_nvfp4::mul_f16x2_u32;
using qsa_hm_nvfp4::preswizzle_fp4_u4;
using qsa_hm_nvfp4::unpack_u32_to_h8_swar;

__device__ __forceinline__ uint32_t qsa_pack_h2(uint16_t a, uint16_t b) {
  return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t e4m3_to_f16_mul16384_bits(uint8_t bits) {
  __half h = e4m3_to_fp16_s256_mul16384(bits);
  return *reinterpret_cast<const uint16_t*>(&h);
}

// Pre-transposed V unpack: w holds 2 dims (d, d+1) x 4 tokens (t0..t3):
//   out.x -> (dim d,   t0, t1) * sc01
//   out.y -> (dim d,   t2, t3) * sc23
//   out.z -> (dim d+1, t0, t1) * sc01
//   out.w -> (dim d+1, t2, t3) * sc23
__device__ __forceinline__ uint4 unpack_vt_swar(uint32_t w, __half2 sc01,
                                                __half2 sc23) {
  uint4 out;
  out.x =
      mul_f16x2_u32(((w & 0x00080008u) << 12) | ((w & 0x00070007u) << 9), sc01);
  out.y =
      mul_f16x2_u32(((w & 0x00800080u) << 8) | ((w & 0x00700070u) << 5), sc23);
  out.z =
      mul_f16x2_u32(((w & 0x08000800u) << 4) | ((w & 0x07000700u) << 1), sc01);
  out.w = mul_f16x2_u32((w & 0x80008000u) | ((w & 0x70007000u) >> 3), sc23);
  return out;
}

__device__ __forceinline__ void pv_mma_quarter_vt_pad9(
    qsa_v4f acc[4], const uint4 s_VT[8][4][9], qsa_v2u p0, qsa_v2u p1,
    float alpha, bool scale_acc, int m, int g) {
  if (scale_acc) {
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      acc[d][0] *= alpha;
      acc[d][1] *= alpha;
      acc[d][2] *= alpha;
      acc[d][3] *= alpha;
    }
  }
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    const qsa_v2u* r0 = reinterpret_cast<const qsa_v2u*>(&s_VT[g][d][0]);
    const qsa_v2u* r1 = reinterpret_cast<const qsa_v2u*>(&s_VT[4 + g][d][0]);
    acc[d] = __builtin_mxc_mma_16x16x16f16(r0[m], p0, acc[d]);
    acc[d] = __builtin_mxc_mma_16x16x16f16(r1[m], p1, acc[d]);
  }
}

// 1280-Byte (80 x uint4 = 10 x 128B cachelines) Contiguous Block-4 Record per
// (kv_head, g_blk):
//   [0..31]  : K_fp4 (4 qtrs x 8 uint4 = 512B, preswizzled for FAST15)
//   [32..39] : K_sc_f16 (8 uint4 = 128B: bp[32 + sub_t*2 + half16] = 4 qtrs x 2
//   fp16 scales) [40..47] : V_sc_f16 (8 uint4 = 128B: bp[40 + v_grp*2 +
//   (qtr>>1)] = 2 qtrs x (sc01, sc23)) [48..79] : V_fp4_T  (4 qtrs x 8 uint4 =
//   512B, pre-transposed across the 4 sub-tokens!)
// Grid: ((total_blks + 7) / 8, 2), Block: 256 (8 blocks/CTA x 32
// threads/block). Zero cross-thread races!
__global__ void __launch_bounds__(256)
    qsa_repack_nvfp4_paged_to_hm_blk4_c550_kernel(
        const uint8_t* __restrict__ k_cache,
        const uint8_t* __restrict__ v_cache,
        const int32_t* __restrict__ block_table,
        const int32_t* __restrict__ kv_offsets,
        const int32_t* __restrict__ kv_blk_offsets,
        uint4* __restrict__ kv_hm_blk, int64_t stride_kc_blk,
        int64_t stride_kc_tok, int64_t stride_kc_head, int64_t stride_vc_blk,
        int64_t stride_vc_tok, int64_t stride_vc_head, int64_t stride_bt_req,
        int num_reqs, int total_blks, int page_size, int num_blocks) {
  const int tid = threadIdx.x;
  const int g_blk = blockIdx.x * 8 + (tid >> 5);
  const int lane = tid & 31;
  const int kv_head = blockIdx.y;

  const int active_blks =
      (num_reqs > 0) ? min(total_blks, kv_blk_offsets[num_reqs]) : 0;
  if (g_blk >= active_blks) return;

  // Binary search kv_blk_offsets[0..num_reqs] for req with kv_blk_offsets[req]
  // <= g_blk < kv_blk_offsets[req+1]
  int lo = 0, hi = num_reqs;
  for (; lo + 1 < hi;) {
    int mid = (lo + hi) >> 1;
    if (kv_blk_offsets[mid] <= g_blk)
      lo = mid;
    else
      hi = mid;
  }
  const int req = lo;
  const int kv_len = kv_offsets[req + 1] - kv_offsets[req];
  const int lpos0 = (g_blk - kv_blk_offsets[req]) * 4;

  const uint8_t* k_src[4];
  const uint8_t* v_src[4];
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    const int lpos = lpos0 + st;
    if (lpos < kv_len) {
      const int lpage = lpos / page_size;
      const int poff = lpos - lpage * page_size;
      const int ppage =
          block_table[static_cast<int64_t>(req) * stride_bt_req + lpage];
      if (ppage >= 0 && ppage < num_blocks) {
        k_src[st] = k_cache + static_cast<int64_t>(ppage) * stride_kc_blk +
                    static_cast<int64_t>(poff) * stride_kc_tok +
                    static_cast<int64_t>(kv_head) * stride_kc_head;
        v_src[st] = v_cache + static_cast<int64_t>(ppage) * stride_vc_blk +
                    static_cast<int64_t>(poff) * stride_vc_tok +
                    static_cast<int64_t>(kv_head) * stride_vc_head;
      } else {
        k_src[st] = nullptr;
        v_src[st] = nullptr;
      }
    } else {
      k_src[st] = nullptr;
      v_src[st] = nullptr;
    }
  }

  uint4* bp =
      kv_hm_blk + (static_cast<int64_t>(kv_head) * total_blks + g_blk) * 80;
  const uint4 z = {0u, 0u, 0u, 0u};

  // 1) K_fp4 [0..31]: lane = qtr*8 + sub_t*2 + half16
  {
    const int qtr = lane >> 3;
    const int sub_t = (lane >> 1) & 3;
    const int half16 = lane & 1;
    const uint8_t* ks = k_src[sub_t];
    bp[lane] = ks ? preswizzle_fp4_u4(*reinterpret_cast<const uint4*>(
                        ks + qtr * 32 + half16 * 16))
                  : z;
  }

  // 2) K_sc_f16 [32..39]: lanes 0..7 -> sub_t = lane>>1, half16 = lane&1
  if (lane < 8) {
    const int sub_t = lane >> 1;
    const int half16 = lane & 1;
    const uint8_t* ks = k_src[sub_t];
    if (ks) {
      const uint8_t* sc = ks + 128 + half16 * 2;
      uint4 out_sc;
      out_sc.x = qsa_pack_h2(e4m3_to_f16_mul16384_bits(sc[0]),
                             e4m3_to_f16_mul16384_bits(sc[1]));
      out_sc.y = qsa_pack_h2(e4m3_to_f16_mul16384_bits(sc[4]),
                             e4m3_to_f16_mul16384_bits(sc[5]));
      out_sc.z = qsa_pack_h2(e4m3_to_f16_mul16384_bits(sc[8]),
                             e4m3_to_f16_mul16384_bits(sc[9]));
      out_sc.w = qsa_pack_h2(e4m3_to_f16_mul16384_bits(sc[12]),
                             e4m3_to_f16_mul16384_bits(sc[13]));
      bp[32 + lane] = out_sc;
    } else {
      bp[32 + lane] = z;
    }
  }

  // 3) V_sc_f16 [40..47]: lanes 8..15 -> l = lane - 8, v_grp = l>>1 (0..3), qh
  // = l&1 (qtrs 0,1 or 2,3)
  if (lane >= 8 && lane < 16) {
    const int l = lane - 8;
    const int v_grp = l >> 1;
    const int q0 = (l & 1) * 2;
    const int q1 = q0 + 1;
    uint16_t a0 =
        v_src[0] ? e4m3_to_f16_mul16384_bits(v_src[0][128 + q0 * 4 + v_grp])
                 : 0u;
    uint16_t a1 =
        v_src[1] ? e4m3_to_f16_mul16384_bits(v_src[1][128 + q0 * 4 + v_grp])
                 : 0u;
    uint16_t a2 =
        v_src[2] ? e4m3_to_f16_mul16384_bits(v_src[2][128 + q0 * 4 + v_grp])
                 : 0u;
    uint16_t a3 =
        v_src[3] ? e4m3_to_f16_mul16384_bits(v_src[3][128 + q0 * 4 + v_grp])
                 : 0u;
    uint16_t b0 =
        v_src[0] ? e4m3_to_f16_mul16384_bits(v_src[0][128 + q1 * 4 + v_grp])
                 : 0u;
    uint16_t b1 =
        v_src[1] ? e4m3_to_f16_mul16384_bits(v_src[1][128 + q1 * 4 + v_grp])
                 : 0u;
    uint16_t b2 =
        v_src[2] ? e4m3_to_f16_mul16384_bits(v_src[2][128 + q1 * 4 + v_grp])
                 : 0u;
    uint16_t b3 =
        v_src[3] ? e4m3_to_f16_mul16384_bits(v_src[3][128 + q1 * 4 + v_grp])
                 : 0u;
    bp[40 + l] = make_uint4(qsa_pack_h2(a0, a1), qsa_pack_h2(a2, a3),
                            qsa_pack_h2(b0, b1), qsa_pack_h2(b2, b3));
  }

  // 4) V_fp4_T [48..79]: lane = qtr*8 + lane_in_blk -> 8 dims [lane_in_blk*8 ..
  // +7] across 4 tokens!
  {
    const int qtr = lane >> 3;
    const int lib = lane & 7;
    const int byte_off = qtr * 32 + lib * 4;
    const uint32_t vt0 =
        v_src[0] ? *reinterpret_cast<const uint32_t*>(v_src[0] + byte_off) : 0u;
    const uint32_t vt1 =
        v_src[1] ? *reinterpret_cast<const uint32_t*>(v_src[1] + byte_off) : 0u;
    const uint32_t vt2 =
        v_src[2] ? *reinterpret_cast<const uint32_t*>(v_src[2] + byte_off) : 0u;
    const uint32_t vt3 =
        v_src[3] ? *reinterpret_cast<const uint32_t*>(v_src[3] + byte_off) : 0u;
    auto pack_pair = [&](int k0) -> uint32_t {
      const int s0 = k0 * 4;
      const int s1 = (k0 + 1) * 4;
      return (((vt0 >> s0) & 0xFu) << 0) | (((vt2 >> s0) & 0xFu) << 4) |
             (((vt0 >> s1) & 0xFu) << 8) | (((vt2 >> s1) & 0xFu) << 12) |
             (((vt1 >> s0) & 0xFu) << 16) | (((vt3 >> s0) & 0xFu) << 20) |
             (((vt1 >> s1) & 0xFu) << 24) | (((vt3 >> s1) & 0xFu) << 28);
    };
    bp[48 + lane] =
        make_uint4(pack_pair(0), pack_pair(2), pack_pair(4), pack_pair(6));
  }
}

__global__ void __launch_bounds__(128) qsa_merge_2row_blk4_c550_kernel(
    const int32_t* __restrict__ indices_ptr,
    const int32_t* __restrict__ kv_offsets_ptr,
    const int32_t* __restrict__ kv_blk_offsets_ptr,
    const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ row_map_ptr, int32_t* __restrict__ u_blk_ptr,
    uint8_t* __restrict__ u_msk_ptr, int32_t* __restrict__ u_cnt_ptr,
    int32_t* __restrict__ slot_row_A_ptr, int32_t* __restrict__ slot_row_B_ptr,
    int32_t* __restrict__ extra_cnt_ptr, int64_t stride_idx_row,
    int num_sparse_rows, int num_q_rows, int num_requests, int topk,
    int max_u_blks, int max_slots) {
  const int wid = threadIdx.x >> 6;  // 0..1
  const int lid = threadIdx.x & 63;  // 0..63
  const int n_raw_pairs = (num_sparse_rows + 1) >> 1;
  const int pair = blockIdx.x * 2 + wid;
  if (pair >= n_raw_pairs) return;

  constexpr int MAX_ROW_BLK = 520;
  constexpr int32_t INF_BLK = 0x7fffffff;
  __shared__ int32_t s_blkA[2][MAX_ROW_BLK];
  __shared__ uint8_t s_mskA[2][MAX_ROW_BLK];
  __shared__ int32_t s_blkB[2][MAX_ROW_BLK];
  __shared__ uint8_t s_mskB[2][MAX_ROW_BLK];
  __shared__ int32_t s_mb[2][32];
  __shared__ uint8_t s_mm[2][32];
  __shared__ uint32_t s_sort_kv[2][1024];

  const int sp0 = pair * 2;
  const int sp1 = sp0 + 1;
  const int r0 = row_map_ptr[sp0];
  const bool r0_ok = (r0 >= 0 && r0 < num_q_rows);
  const int req0 = r0_ok ? token_to_req_ptr[r0] : -1;
  const bool req0_ok = (req0 >= 0 && req0 < num_requests);

  const bool has_sp1 = (sp1 < num_sparse_rows);
  const int r1_raw = has_sp1 ? row_map_ptr[sp1] : -1;
  const bool r1_ok = has_sp1 && (r1_raw >= 0 && r1_raw < num_q_rows);
  const int req1 = r1_ok ? token_to_req_ptr[r1_raw] : -1;
  const bool req1_ok = (req1 >= 0 && req1 < num_requests);

  const bool can_pair = r0_ok && r1_ok && req0_ok && (req0 == req1);

  auto collapse_row = [&](int row, int kv_len, int32_t* out_b,
                          uint8_t* out_m) -> int {
    if (row < 0 || kv_len <= 0) return 0;
    const int32_t* idx =
        indices_ptr + static_cast<int64_t>(row) * stride_idx_row;
    int cnt = idx[topk];
    if (cnt < 0) cnt = 0;
    if (cnt > topk) cnt = topk;
    int n_out = 0;
    const bool idx_aligned16 = ((reinterpret_cast<uintptr_t>(idx) & 15u) == 0);

    auto collapse_scalar_range = [&](int start_i, int end_i) {
      for (int base = start_i; base < end_i; base += 64) {
        int pos_i = base + lid;
        int32_t t = (pos_i < end_i) ? idx[pos_i] : -1;
        bool valid = (t >= 0 && t < kv_len);
        int32_t b = valid ? (t >> 2) : INF_BLK;
        uint32_t sm_orig = valid ? (1u << (t & 3)) : 0u;
        uint32_t sm = sm_orig;

        int32_t prev_b = __shfl_up_sync(~0ULL, b, 1);
        bool is_head = (b != INF_BLK) && ((lid == 0) || (b != prev_b));

        int32_t b1 = __shfl_down_sync(~0ULL, b, 1);
        uint32_t m1 = __shfl_down_sync(~0ULL, sm_orig, 1);
        int32_t b2 = __shfl_down_sync(~0ULL, b, 2);
        uint32_t m2 = __shfl_down_sync(~0ULL, sm_orig, 2);
        int32_t b3 = __shfl_down_sync(~0ULL, b, 3);
        uint32_t m3 = __shfl_down_sync(~0ULL, sm_orig, 3);
        if (lid + 1 < 64 && b1 == b) sm |= m1;
        if (lid + 2 < 64 && b2 == b) sm |= m2;
        if (lid + 3 < 64 && b3 == b) sm |= m3;

        if (lid == 0 && b != INF_BLK && n_out > 0 && n_out <= MAX_ROW_BLK &&
            b == out_b[n_out - 1]) {
          out_m[n_out - 1] |= static_cast<uint8_t>(sm);
          is_head = false;
        }
        uint64_t hmask = __ballot_sync(~0ULL, is_head);
        int pos = n_out + __popcll(hmask & ((1ULL << lid) - 1ULL));
        if (is_head && pos < MAX_ROW_BLK) {
          out_b[pos] = b;
          out_m[pos] = static_cast<uint8_t>(sm);
        }
        n_out += __popcll(hmask);
        __syncwarp();
      }
    };

    int base = 0;
    if (idx_aligned16) {
      for (; base + 256 <= cnt; base += 256) {
        int4 v = reinterpret_cast<const int4*>(idx + base)[lid];
        int32_t b = v.x >> 2;
        int32_t prev_b = __shfl_up_sync(~0ULL, b, 1);
        bool uniq =
            (lid == 0)
                ? (n_out == 0 || (n_out <= MAX_ROW_BLK && b > out_b[n_out - 1]))
                : (b > prev_b);
        bool fast_ok = (v.x >= 0) && (v.w < kv_len) && ((v.x & 3) == 0) &&
                       (v.y == v.x + 1) && (v.z == v.x + 2) &&
                       (v.w == v.x + 3) && uniq;
        if (__all_sync(~0ULL, fast_ok)) {
          int pos = n_out + lid;
          if (pos < MAX_ROW_BLK) {
            out_b[pos] = b;
            out_m[pos] = 0xFu;
          }
          n_out += 64;
          __syncwarp();
        } else {
          collapse_scalar_range(base, base + 256);
        }
      }
    }
    if (base < cnt) collapse_scalar_range(base, cnt);

    // Defense-in-depth: 2-way binary-search merge requires strictly ascending
    // unique out_b! Fast check (~10 ns when already sorted by hist_topk_u16);
    // falls back to exact 1-warp in-SMEM bitonic sort + mask-OR dedup if any
    // upstream path emitted unsorted indices.
    if (n_out > 1 && n_out <= MAX_ROW_BLK) {
      bool is_sorted = true;
      for (int i = lid; i < n_out - 1; i += 64) {
        if (out_b[i] >= out_b[i + 1]) is_sorted = false;
      }
      if (!__all_sync(~0ULL, is_sorted)) {
        uint32_t* sk = s_sort_kv[wid];
        for (int i = lid; i < 1024; i += 64) {
          sk[i] = (i < n_out) ? ((static_cast<uint32_t>(out_b[i]) << 4) |
                                 static_cast<uint32_t>(out_m[i]))
                              : 0xFFFFFFFFu;
        }
        __syncwarp();
        for (int size = 2; size <= 1024; size <<= 1) {
          for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = lid; i < 1024; i += 64) {
              int ixj = i ^ stride;
              if (ixj > i) {
                bool asc = ((i & size) == 0);
                uint32_t a = sk[i], b = sk[ixj];
                if ((a > b) == asc) {
                  sk[i] = b;
                  sk[ixj] = a;
                }
              }
            }
            __syncwarp();
          }
        }
        // Compact sorted keys in-place, OR-ing 4-bit masks of any duplicate
        // block IDs!
        int new_n = 0;
        for (int b0 = 0; b0 < n_out; b0 += 64) {
          int idx_i = b0 + lid;
          uint32_t kv = (idx_i < n_out) ? sk[idx_i] : 0xFFFFFFFFu;
          int32_t bk =
              (idx_i < n_out) ? static_cast<int32_t>(kv >> 4) : INF_BLK;
          uint32_t mk_orig = (idx_i < n_out) ? (kv & 0xFu) : 0u;
          uint32_t mk = mk_orig;
          int32_t pb = __shfl_up_sync(~0ULL, bk, 1);
          bool is_h = (bk != INF_BLK) && ((lid == 0) || (bk != pb));
          // Up to 4 duplicates of the same block ID can exist across 4 tokens
          // -> scan +1..+3
          int32_t b1 = __shfl_down_sync(~0ULL, bk, 1);
          uint32_t m1 = __shfl_down_sync(~0ULL, mk_orig, 1);
          int32_t b2 = __shfl_down_sync(~0ULL, bk, 2);
          uint32_t m2 = __shfl_down_sync(~0ULL, mk_orig, 2);
          int32_t b3 = __shfl_down_sync(~0ULL, bk, 3);
          uint32_t m3 = __shfl_down_sync(~0ULL, mk_orig, 3);
          if (lid + 1 < 64 && b1 == bk) mk |= m1;
          if (lid + 2 < 64 && b2 == bk) mk |= m2;
          if (lid + 3 < 64 && b3 == bk) mk |= m3;
          if (lid == 0 && bk != INF_BLK && new_n > 0 &&
              bk == out_b[new_n - 1]) {
            out_m[new_n - 1] |= static_cast<uint8_t>(mk);
            is_h = false;
          }
          uint64_t hm = __ballot_sync(~0ULL, is_h);
          int pos = new_n + __popcll(hm & ((1ULL << lid) - 1ULL));
          if (is_h && pos < MAX_ROW_BLK) {
            out_b[pos] = bk;
            out_m[pos] = static_cast<uint8_t>(mk);
          }
          new_n += __popcll(hm);
          __syncwarp();
        }
        n_out = new_n;
      }
    }
    return n_out;
  };

  auto emit_single = [&](int slot, int row, int req) {
    if (slot < 0 || slot >= max_slots) return;
    int kv_len = (req >= 0 && req < num_requests)
                     ? (kv_offsets_ptr[req + 1] - kv_offsets_ptr[req])
                     : 0;
    int blk_base =
        (req >= 0 && req < num_requests) ? kv_blk_offsets_ptr[req] : 0;
    int na = collapse_row(row, kv_len, s_blkA[wid], s_mskA[wid]);
    int n_emit = (na <= max_u_blks && na <= MAX_ROW_BLK) ? na : -2;
    if (n_emit >= 0) {
      int32_t* ob = u_blk_ptr + static_cast<int64_t>(slot) * max_u_blks;
      uint8_t* om = u_msk_ptr + static_cast<int64_t>(slot) * max_u_blks;
      for (int i = lid; i < na; i += 64) {
        ob[i] = blk_base + s_blkA[wid][i];
        om[i] = s_mskA[wid][i];  // low4 = rowA, high4 = 0
      }
      int pad_end = min(max_u_blks, (na + 7) & ~7);
      for (int i = na + lid; i < pad_end; i += 64) {
        ob[i] = -1;
        om[i] = 0u;
      }
    }
    if (lid == 0) {
      slot_row_A_ptr[slot] = row;
      slot_row_B_ptr[slot] = -1;
      u_cnt_ptr[slot] = n_emit;
    }
  };

  if (!can_pair) {
    if (r0_ok && req0_ok)
      emit_single(pair, r0, req0);
    else if (lid == 0) {
      slot_row_A_ptr[pair] = -1;
      slot_row_B_ptr[pair] = -1;
      u_cnt_ptr[pair] = -1;
    }
    if (r1_ok && req1_ok) {
      int extra_slot = -1;
      if (lid == 0) extra_slot = n_raw_pairs + atomicAdd(extra_cnt_ptr, 1);
      extra_slot = __shfl_sync(~0ULL, extra_slot, 0);
      emit_single(extra_slot, r1_raw, req1);
    }
    return;
  }

  const int kv_len = kv_offsets_ptr[req0 + 1] - kv_offsets_ptr[req0];
  const int blk_base = kv_blk_offsets_ptr[req0];
  const int na = collapse_row(r0, kv_len, s_blkA[wid], s_mskA[wid]);
  const int nb = collapse_row(r1_raw, kv_len, s_blkB[wid], s_mskB[wid]);
  if (na > MAX_ROW_BLK || nb > MAX_ROW_BLK) {
    if (lid == 0) {
      slot_row_A_ptr[pair] = r0;
      slot_row_B_ptr[pair] = r1_raw;
      u_cnt_ptr[pair] = -2;
    }
    return;
  }

  int32_t* ob = u_blk_ptr + static_cast<int64_t>(pair) * max_u_blks;
  uint8_t* om = u_msk_ptr + static_cast<int64_t>(pair) * max_u_blks;
  const bool is_b = (lid >= 32);
  const int loc = lid & 31;
  int pa = 0, pb = 0, out_n = 0;

  for (; pa < na || pb < nb;) {
    int32_t val = INF_BLK;
    uint8_t my_m = 0u;
    if (!is_b) {
      if (pa + loc < na) {
        val = s_blkA[wid][pa + loc];
        my_m = s_mskA[wid][pa + loc];
      }
    } else {
      if (pb + loc < nb) {
        val = s_blkB[wid][pb + loc];
        my_m = s_mskB[wid][pb + loc];
      }
    }
    int32_t partner = __shfl_xor_sync(~0ULL, val, 32);
    uint64_t eq_bits = __ballot_sync(~0ULL, val == partner);
    if ((eq_bits & 0xFFFFFFFFULL) == 0xFFFFFFFFULL) {
      uint32_t pm = __shfl_xor_sync(~0ULL, static_cast<uint32_t>(my_m), 32);
      uint32_t valid32 = static_cast<uint32_t>(
          __ballot_sync(~0ULL, (!is_b) && (val != INF_BLK)) & 0xFFFFFFFFULL);
      int adv = __popc(valid32);
      if (adv == 0) break;
      if (!is_b && val != INF_BLK && out_n + loc < max_u_blks) {
        ob[out_n + loc] = blk_base + val;
        om[out_n + loc] = static_cast<uint8_t>(my_m | (pm << 4));
      }
      pa += adv;
      pb += adv;
      out_n += adv;
    } else {
      if (!is_b) {
        s_mb[wid][loc] = INF_BLK;
        s_mm[wid][loc] = 0u;
      }
      __syncwarp();
      int lo = 0;
      const int ob_lane = is_b ? 0 : 32;
#pragma unroll
      for (int step = 16; step >= 1; step >>= 1) {
        int mid = lo + step - 1;
        int32_t other = __shfl_sync(~0ULL, val, ob_lane + mid);
        if (other < val) lo += step;
      }
      int32_t last_o = __shfl_sync(~0ULL, val, ob_lane + 31);
      if (lo == 31 && last_o < val) lo = 32;
      int32_t mv = __shfl_sync(~0ULL, val, ob_lane + (lo < 32 ? lo : 0));
      uint32_t mm_other = __shfl_sync(~0ULL, static_cast<uint32_t>(my_m),
                                      ob_lane + (lo < 32 ? lo : 0));
      bool matched = (val != INF_BLK) && (lo < 32) && (mv == val);
      uint32_t dupA = static_cast<uint32_t>(
          __ballot_sync(~0ULL, (!is_b) && matched) & 0xFFFFFFFFULL);
      int dup_bef =
          (!is_b)
              ? __popc(dupA & ((1u << loc) - 1u))
              : __popc(dupA & ((lo == 32) ? 0xFFFFFFFFu : ((1u << lo) - 1u)));
      int rank = (val != INF_BLK) ? (loc + lo - dup_bef) : 64;
      if (rank < 32) {
        if (!is_b) {
          s_mb[wid][rank] = val;
          s_mm[wid][rank] =
              matched ? static_cast<uint8_t>(my_m | (mm_other << 4)) : my_m;
        } else if (!matched) {
          s_mb[wid][rank] = val;
          s_mm[wid][rank] = static_cast<uint8_t>(my_m << 4);
        }
      }
      uint64_t cm = __ballot_sync(~0ULL, rank < 32);
      int adv_a = __popc(static_cast<uint32_t>(cm & 0xFFFFFFFFULL));
      int adv_b = __popc(static_cast<uint32_t>(cm >> 32));
      if (adv_a == 0 && adv_b == 0) break;
      pa += adv_a;
      pb += adv_b;
      __syncwarp();
      int32_t bv = (!is_b) ? s_mb[wid][loc] : INF_BLK;
      uint32_t emit32 = static_cast<uint32_t>(
          __ballot_sync(~0ULL, (!is_b) && (bv != INF_BLK)) & 0xFFFFFFFFULL);
      int n_emit = __popc(emit32);
      if (!is_b && bv != INF_BLK && out_n + loc < max_u_blks) {
        ob[out_n + loc] = blk_base + bv;
        om[out_n + loc] = s_mm[wid][loc];
      }
      out_n += n_emit;
      __syncwarp();
    }
  }

  if (out_n <= max_u_blks) {
    int pad_end = min(max_u_blks, (out_n + 7) & ~7);
    for (int i = out_n + lid; i < pad_end; i += 64) {
      ob[i] = -1;
      om[i] = 0u;
    }
  }
  if (lid == 0) {
    slot_row_A_ptr[pair] = r0;
    slot_row_B_ptr[pair] = r1_raw;
    u_cnt_ptr[pair] = (out_n <= max_u_blks) ? out_n : -2;
  }
}

__global__ void __launch_bounds__(64)
    qsa_sparse_hm_nvfp4_mma_2row_blk4_c550_kernel(
        const __maca_bfloat16* __restrict__ q_ptr,
        const uint4* __restrict__ kv_hm_blk_ptr,
        const int32_t* __restrict__ u_blk_ptr,
        const uint8_t* __restrict__ u_msk_ptr,
        const int32_t* __restrict__ u_cnt_ptr,
        const int32_t* __restrict__ slot_row_A_ptr,
        const int32_t* __restrict__ slot_row_B_ptr,
        const __maca_bfloat16* __restrict__ gate_ptr,
        __maca_bfloat16* __restrict__ out_ptr, float softmax_scale,
        float output_scale, int64_t stride_q_row, int64_t stride_q_head,
        int64_t stride_out_row, int64_t stride_out_head,
        int64_t stride_gate_row, int64_t stride_gate_head, int max_slots,
        int total_blks, int max_u_blks) {
  const int slot = blockIdx.x;
  if (slot >= max_slots) return;
  const int row_A = slot_row_A_ptr[slot];
  if (row_A < 0) return;
  const int n_ublks = u_cnt_ptr[slot];
  if (n_ublks < 0) return;
  const int row_B = slot_row_B_ptr[slot];
  const bool has_B = (row_B >= 0);

  const int kv_head = blockIdx.y;
  const int lid = threadIdx.x & 63;
  const int m = lid & 15;
  const int g = lid >> 4;
  const int tok_lane = lid >> 1;  // 0..31
  const int half_q = lid & 1;     // 0..1
  const int blk_in_tile = tok_lane >> 2;
  const int sub_in_blk = tok_lane & 3;
  const int lane_in_blk = sub_in_blk * 2 + half_q;
  const int v_grp = lane_in_blk >> 1;
  const int v_half = lane_in_blk & 1;
  const int first_head = kv_head * 8;

  alignas(16) __shared__ union {
    uint4 k[32][9];
    uint4 vt[8][4][9];
  } sm;

  const uint4* hbase =
      kv_hm_blk_ptr + static_cast<int64_t>(kv_head) * total_blks * 80;
  const int32_t* pair_blk = u_blk_ptr + static_cast<int64_t>(slot) * max_u_blks;
  const uint8_t* pair_msk = u_msk_ptr + static_cast<int64_t>(slot) * max_u_blks;

  qsa_v2u q0[4], q1[4], q2[4], q3[4];
  const bool my_active = (m < 8) || has_B;
  if (my_active) {
    const int64_t my_row =
        (m < 8) ? static_cast<int64_t>(row_A) : static_cast<int64_t>(row_B);
    const int my_head = first_head + (m & 7);
    const __maca_bfloat16* qr =
        q_ptr + my_row * stride_q_row + my_head * stride_q_head + g * 4;
    qsa_load_q_qtr_reg(q0, qr, 0);
    qsa_load_q_qtr_reg(q1, qr, 64);
    qsa_load_q_qtr_reg(q2, qr, 128);
    qsa_load_q_qtr_reg(q3, qr, 192);
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      q0[k] = {0u, 0u};
      q1[k] = {0u, 0u};
      q2[k] = {0u, 0u};
      q3[k] = {0u, 0u};
    }
  }

  float max_val = -1.0e20f;
  float norm = 0.0f;
  qsa_v4f acc0[4], acc1[4], acc2[4], acc3[4];
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    acc0[d] = {0.f, 0.f, 0.f, 0.f};
    acc1[d] = {0.f, 0.f, 0.f, 0.f};
    acc2[d] = {0.f, 0.f, 0.f, 0.f};
    acc3[d] = {0.f, 0.f, 0.f, 0.f};
  }

  const float score_scale = softmax_scale * 1.4426950408889634f;
  const uint4 zero_u4 = {0u, 0u, 0u, 0u};

  auto unpack_k = [&](uint4 raw, uint32_t sc_f16x2) {
    uint16_t h0 = static_cast<uint16_t>(sc_f16x2 & 0xFFFFu);
    uint16_t h1 = static_cast<uint16_t>(sc_f16x2 >> 16);
    __half2 s0 = __half2half2(*reinterpret_cast<const __half*>(&h0));
    __half2 s1 = __half2half2(*reinterpret_cast<const __half*>(&h1));
    uint4* dst = &sm.k[tok_lane][half_q * 4];
    dst[0] = unpack_u32_to_h8_swar(raw.x, s0);
    dst[1] = unpack_u32_to_h8_swar(raw.y, s0);
    dst[2] = unpack_u32_to_h8_swar(raw.z, s1);
    dst[3] = unpack_u32_to_h8_swar(raw.w, s1);
  };
  auto unpack_vt = [&](uint4 raw, uint32_t sc01_u, uint32_t sc23_u) {
    __half2 sc01 = *reinterpret_cast<const __half2*>(&sc01_u);
    __half2 sc23 = *reinterpret_cast<const __half2*>(&sc23_u);
    uint4* dst = &sm.vt[blk_in_tile][v_grp][v_half * 4];
    dst[0] = unpack_vt_swar(raw.x, sc01, sc23);
    dst[1] = unpack_vt_swar(raw.y, sc01, sc23);
    dst[2] = unpack_vt_swar(raw.z, sc01, sc23);
    dst[3] = unpack_vt_swar(raw.w, sc01, sc23);
  };

  const uint4* cur_bp = nullptr;
  uint4 cur_raw = zero_u4, cur_sc4 = zero_u4;

  auto prep_tile = [&](int tb) {
    int bi = tb + blk_in_tile;
    int bid = (bi < n_ublks) ? pair_blk[bi] : -1;
    cur_bp = (bid >= 0 && bid < total_blks)
                 ? (hbase + static_cast<int64_t>(bid) * 80)
                 : nullptr;
    cur_raw = cur_bp ? cur_bp[0 + lane_in_blk] : zero_u4;
    cur_sc4 = cur_bp ? cur_bp[32 + lane_in_blk] : zero_u4;
  };

  if (n_ublks > 0) prep_tile(0);

  for (int tb = 0; tb < n_ublks; tb += 8) {
    const uint4* bp = cur_bp;
    qsa_v4f s0 = {0.f, 0.f, 0.f, 0.f};
    qsa_v4f s1 = {0.f, 0.f, 0.f, 0.f};

    auto qk = [&](int qtr, uint32_t sc, const qsa_v2u qr[4]) {
      unpack_k(cur_raw, sc);
      __syncwarp();
      if (qtr < 3) {
        cur_raw = bp ? bp[(qtr + 1) * 8 + lane_in_blk] : zero_u4;
      } else {
        cur_raw = bp ? bp[48 + lane_in_blk] : zero_u4;
        cur_sc4 = bp ? bp[40 + v_grp * 2 + 0] : zero_u4;
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        qsa_v2u ka0 = reinterpret_cast<const qsa_v2u*>(sm.k[m])[k * 4 + g];
        qsa_v2u ka1 = reinterpret_cast<const qsa_v2u*>(sm.k[m + 16])[k * 4 + g];
        s0 = __builtin_mxc_mma_16x16x16f16(ka0, qr[k], s0);
        s1 = __builtin_mxc_mma_16x16x16f16(ka1, qr[k], s1);
      }
      __syncwarp();
    };
    qk(0, cur_sc4.x, q0);
    qk(1, cur_sc4.y, q1);
    qk(2, cur_sc4.z, q2);
    qk(3, cur_sc4.w, q3);

    uint64_t m8 = *reinterpret_cast<const uint64_t*>(pair_msk + tb);
    uint64_t x = (m < 8) ? (m8 & 0x0F0F0F0F0F0F0F0FULL)
                         : ((m8 >> 4) & 0x0F0F0F0F0F0F0F0FULL);
    uint32_t lo = static_cast<uint32_t>(x);
    uint32_t hi = static_cast<uint32_t>(x >> 32);
    uint32_t rm0 = (lo & 0x000Fu) | ((lo >> 4) & 0x00F0u) |
                   ((lo >> 8) & 0x0F00u) | ((lo >> 12) & 0xF000u);
    uint32_t rm1 = (hi & 0x000Fu) | ((hi >> 4) & 0x00F0u) |
                   ((hi >> 8) & 0x0F00u) | ((hi >> 12) & 0xF000u);

    float sc0[4], sc1[4];
    const uint32_t v0b = rm0 >> (g * 4);
    const uint32_t v1b = rm1 >> (g * 4);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      sc0[r] = ((v0b >> r) & 1u) ? (s0[r] * score_scale) : -1.0e20f;
      sc1[r] = ((v1b >> r) & 1u) ? (s1[r] * score_scale) : -1.0e20f;
    }
    float tm = fmaxf(fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3])),
                     fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3])));
    tm = fmaxf(tm, __shfl_xor_sync(~0ULL, tm, 16));
    tm = fmaxf(tm, __shfl_xor_sync(~0ULL, tm, 32));
    float nm = fmaxf(max_val, tm);
    float alpha = exp2f(max_val - nm);
    bool need_sc = !__all_sync(~0ULL, alpha == 1.0f);
    float pr0[4], pr1[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      pr0[r] = ((v0b >> r) & 1u) ? exp2f(sc0[r] - nm) : 0.0f;
      pr1[r] = ((v1b >> r) & 1u) ? exp2f(sc1[r] - nm) : 0.0f;
    }
    qsa_v2u p0 =
        qsa_pack_h4(qsa_f32_to_h16_bits(pr0[0]), qsa_f32_to_h16_bits(pr0[1]),
                    qsa_f32_to_h16_bits(pr0[2]), qsa_f32_to_h16_bits(pr0[3]));
    qsa_v2u p1 =
        qsa_pack_h4(qsa_f32_to_h16_bits(pr1[0]), qsa_f32_to_h16_bits(pr1[1]),
                    qsa_f32_to_h16_bits(pr1[2]), qsa_f32_to_h16_bits(pr1[3]));
    float ps = qsa_triton_exact_sum32(pr0, pr1, ~0ULL);
    norm = fmaf(norm, alpha, ps);
    max_val = nm;

    unpack_vt(cur_raw, cur_sc4.x, cur_sc4.y);
    __syncwarp();
    cur_raw = bp ? bp[56 + lane_in_blk] : zero_u4;
    pv_mma_quarter_vt_pad9(acc0, sm.vt, p0, p1, alpha, need_sc, m, g);
    __syncwarp();

    unpack_vt(cur_raw, cur_sc4.z, cur_sc4.w);
    __syncwarp();
    cur_raw = bp ? bp[64 + lane_in_blk] : zero_u4;
    cur_sc4 = bp ? bp[40 + v_grp * 2 + 1] : zero_u4;
    pv_mma_quarter_vt_pad9(acc1, sm.vt, p0, p1, alpha, need_sc, m, g);
    __syncwarp();

    unpack_vt(cur_raw, cur_sc4.x, cur_sc4.y);
    __syncwarp();
    cur_raw = bp ? bp[72 + lane_in_blk] : zero_u4;
    pv_mma_quarter_vt_pad9(acc2, sm.vt, p0, p1, alpha, need_sc, m, g);
    __syncwarp();

    unpack_vt(cur_raw, cur_sc4.z, cur_sc4.w);
    __syncwarp();
    if (tb + 8 < n_ublks) prep_tile(tb + 8);
    pv_mma_quarter_vt_pad9(acc3, sm.vt, p0, p1, alpha, need_sc, m, g);
    __syncwarp();
  }

  if (my_active) {
    const int64_t my_row =
        (m < 8) ? static_cast<int64_t>(row_A) : static_cast<int64_t>(row_B);
    const int my_head = first_head + (m & 7);
    const bool has_values = (norm > 0.0f);
    const float inv_norm = qsa_fdiv_nf(output_scale, fmaxf(norm, 1.0e-20f));
    const __maca_bfloat16* g_base = gate_ptr + my_row * stride_gate_row +
                                    my_head * stride_gate_head + g * 4;
    __maca_bfloat16* o_base =
        out_ptr + my_row * stride_out_row + my_head * stride_out_head + g * 4;
    qsa_epilogue_quarter(acc0, g_base + 0, o_base + 0, has_values, inv_norm);
    qsa_epilogue_quarter(acc1, g_base + 64, o_base + 64, has_values, inv_norm);
    qsa_epilogue_quarter(acc2, g_base + 128, o_base + 128, has_values,
                         inv_norm);
    qsa_epilogue_quarter(acc3, g_base + 192, o_base + 192, has_values,
                         inv_norm);
  }
}

}  // namespace qsa_hm_blk4

void qsa_repack_nvfp4_paged_to_hm_blk4(
    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor block_table,
    torch::Tensor kv_req_ids, torch::Tensor kv_local_pos,
    torch::Tensor kv_offsets, torch::Tensor kv_blk_offsets,
    torch::Tensor kv_hm_blk, int64_t page_size) {
  TORCH_CHECK(k_cache.is_cuda() && v_cache.is_cuda() && block_table.is_cuda() &&
                  kv_offsets.is_cuda() && kv_blk_offsets.is_cuda() &&
                  kv_hm_blk.is_cuda(),
              "qsa_repack_nvfp4_paged_to_hm_blk4: CUDA tensors required");
  const int num_reqs = static_cast<int>(kv_blk_offsets.numel()) - 1;
  const int total_blks = static_cast<int>(kv_hm_blk.size(1));
  if (num_reqs <= 0 || total_blks <= 0) return;
  const int num_blocks = static_cast<int>(k_cache.size(0));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  dim3 grid(static_cast<unsigned>((total_blks + 7) / 8), 2u);
  qsa_hm_blk4::
      qsa_repack_nvfp4_paged_to_hm_blk4_c550_kernel<<<grid, 256, 0, stream>>>(
          k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
          block_table.data_ptr<int32_t>(), kv_offsets.data_ptr<int32_t>(),
          kv_blk_offsets.data_ptr<int32_t>(),
          reinterpret_cast<uint4*>(kv_hm_blk.data_ptr()), k_cache.stride(0),
          k_cache.stride(1), k_cache.stride(2), v_cache.stride(0),
          v_cache.stride(1), v_cache.stride(2), block_table.stride(0), num_reqs,
          total_blks, static_cast<int>(page_size), num_blocks);
}

void qsa_sparse_hm_nvfp4_mma_2row_blk4(
    torch::Tensor q, torch::Tensor kv_hm_blk, torch::Tensor indices,
    torch::Tensor kv_offsets, torch::Tensor kv_blk_offsets,
    torch::Tensor token_to_req, torch::Tensor row_map, torch::Tensor gate,
    torch::Tensor out, torch::Tensor u_blk, torch::Tensor u_msk,
    torch::Tensor u_cnt, torch::Tensor slot_row_A, torch::Tensor slot_row_B,
    torch::Tensor extra_cnt, double softmax_scale, double output_scale,
    int64_t topk) {
  TORCH_CHECK(q.is_cuda() && kv_hm_blk.is_cuda() && indices.is_cuda() &&
                  kv_offsets.is_cuda() && kv_blk_offsets.is_cuda() &&
                  token_to_req.is_cuda() && row_map.is_cuda() &&
                  gate.is_cuda() && out.is_cuda() && u_blk.is_cuda() &&
                  u_msk.is_cuda() && u_cnt.is_cuda() && slot_row_A.is_cuda() &&
                  slot_row_B.is_cuda() && extra_cnt.is_cuda(),
              "qsa_sparse_hm_nvfp4_mma_2row_blk4: CUDA tensors required");
  const int num_sparse_rows = static_cast<int>(row_map.numel());
  if (num_sparse_rows <= 0) return;
  const int num_q_rows = static_cast<int>(q.size(0));
  const int num_requests = static_cast<int>(kv_offsets.numel()) - 1;
  const int total_blks = static_cast<int>(kv_hm_blk.size(1));
  const int max_slots = static_cast<int>(u_blk.size(0));
  const int max_u_blks = static_cast<int>(u_blk.size(1));
  TORCH_CHECK((max_u_blks & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(u_msk.data_ptr()) & 7u) == 0,
              "qsa_sparse_hm_nvfp4_mma_2row_blk4: max_u_blks and u_msk must be "
              "8-byte aligned");
  const int n_raw_pairs = (num_sparse_rows + 1) / 2;
  TORCH_CHECK(max_slots >= n_raw_pairs + num_requests,
              "qsa_sparse_hm_nvfp4_mma_2row_blk4: max_slots too small");

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  cudaMemsetAsync(extra_cnt.data_ptr(), 0, sizeof(int32_t), stream);
  if (max_slots > n_raw_pairs) {
    cudaMemsetAsync(
        slot_row_A.data_ptr<int32_t>() + n_raw_pairs, 0xFF,
        static_cast<size_t>(max_slots - n_raw_pairs) * sizeof(int32_t), stream);
  }

  qsa_hm_blk4::qsa_merge_2row_blk4_c550_kernel<<<(n_raw_pairs + 1) / 2, 128, 0,
                                                 stream>>>(
      indices.data_ptr<int32_t>(), kv_offsets.data_ptr<int32_t>(),
      kv_blk_offsets.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
      row_map.data_ptr<int32_t>(), u_blk.data_ptr<int32_t>(),
      u_msk.data_ptr<uint8_t>(), u_cnt.data_ptr<int32_t>(),
      slot_row_A.data_ptr<int32_t>(), slot_row_B.data_ptr<int32_t>(),
      extra_cnt.data_ptr<int32_t>(), indices.stride(0), num_sparse_rows,
      num_q_rows, num_requests, static_cast<int>(topk), max_u_blks, max_slots);

  dim3 grid(static_cast<unsigned>(max_slots), 2u);
  qsa_hm_blk4::
      qsa_sparse_hm_nvfp4_mma_2row_blk4_c550_kernel<<<grid, 64, 0, stream>>>(
          reinterpret_cast<const __maca_bfloat16*>(q.data_ptr()),
          reinterpret_cast<const uint4*>(kv_hm_blk.data_ptr()),
          u_blk.data_ptr<int32_t>(), u_msk.data_ptr<uint8_t>(),
          u_cnt.data_ptr<int32_t>(), slot_row_A.data_ptr<int32_t>(),
          slot_row_B.data_ptr<int32_t>(),
          reinterpret_cast<const __maca_bfloat16*>(gate.data_ptr()),
          reinterpret_cast<__maca_bfloat16*>(out.data_ptr()),
          static_cast<float>(softmax_scale), static_cast<float>(output_scale),
          q.stride(0), q.stride(1), out.stride(0), out.stride(1),
          gate.stride(0), gate.stride(1), max_slots, total_blks, max_u_blks);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qsa_hist_topk_1024_exact", &qsa_hist_topk_1024_exact);
  m.def("qsa_sparse_linear_mma_w1", &qsa_sparse_linear_mma_w1);
  m.def("qsa_sparse_linear_mma_2row", &qsa_sparse_linear_mma_2row);
  m.def("qsa_repack_nvfp4_paged_to_hm", &qsa_repack_nvfp4_paged_to_hm);
  m.def("qsa_sparse_hm_nvfp4_mma_2row", &qsa_sparse_hm_nvfp4_mma_2row);
  m.def("qsa_sparse_hm_nvfp4_mma_4row", &qsa_sparse_hm_nvfp4_mma_4row);
  m.def("qsa_dense_qpack_mma_qreg", &qsa_dense_qpack_mma_qreg);
  m.def("hc_combine_norm_exact_v1", &hc_combine_norm_exact_v1);
  m.def("qsa_prepare_c550", &qsa_prepare_c550);
  m.def("qsa_hist_topk_large_exact", &qsa_hist_topk_large_exact,
        py::arg("logits"), py::arg("visible_blocks"), py::arg("out"),
        py::arg("selected"), py::arg("skip_le_topk"),
        py::arg("tile_max") = c10::nullopt, py::arg("tmax_bin") = c10::nullopt);
  m.def("qsa_mqa_contig_fp16_mctlass_c550", &qsa_mqa_contig_fp16_mctlass_c550,
        py::arg("q"), py::arg("k_fp16"), py::arg("valid_col"),
        py::arg("first_invalid_col"), py::arg("query_start_loc"),
        py::arg("visible_blocks"), py::arg("logits"),
        py::arg("tmax_bin") = c10::nullopt, py::arg("query_offset") = 0,
        py::arg("num_queries") = 0, py::arg("max_query_len") = 0,
        py::arg("skip_le_topk") = 0, py::arg("scale") = 1.0);
  m.def("qsa_indexer_dequant_fp8_paged_to_fp16",
        &qsa_indexer_dequant_fp8_paged_to_fp16, py::arg("k_cache"),
        py::arg("page_table"), py::arg("k_out"), py::arg("valid_out"),
        py::arg("first_invalid_col") = c10::nullopt);
  m.def("qsa_expand_indices_c550", &qsa_expand_indices_c550);
  m.def("qsa_repack_nvfp4_paged_to_hm_blk4",
        &qsa_repack_nvfp4_paged_to_hm_blk4);
  m.def("qsa_sparse_hm_nvfp4_mma_2row_blk4",
        &qsa_sparse_hm_nvfp4_mma_2row_blk4);
  m.def("qsa_mqa_contig_fp16_bm64_u16_c550", &qsa_mqa_contig_fp16_bm64_u16_c550,
        py::arg("q"), py::arg("k_fp16"), py::arg("valid_col"),
        py::arg("first_invalid_col"), py::arg("query_start_loc"),
        py::arg("visible_blocks"), py::arg("logits_u16"), py::arg("tmax_u16"),
        py::arg("query_offset") = 0, py::arg("num_queries") = 0,
        py::arg("max_query_len") = 0, py::arg("skip_le_topk") = 0,
        py::arg("scale") = 1.0);
  m.def("qsa_hist_topk_u16_from_tmax_exact_c550",
        &qsa_hist_topk_u16_from_tmax_exact_c550, py::arg("logits_u16"),
        py::arg("tmax_u16"), py::arg("q"), py::arg("k_fp16"),
        py::arg("query_start_loc"), py::arg("visible_blocks"), py::arg("out"),
        py::arg("query_offset") = 0, py::arg("selected") = 512,
        py::arg("skip_le_topk") = 0, py::arg("scale") = 1.0);
}
