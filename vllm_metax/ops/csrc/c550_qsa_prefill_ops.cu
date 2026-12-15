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
    if ((x).has_value()) {                                                  \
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

// Sparse QSA MMA W1 + XPREF + Q_REG (lb4): 4.6 KB SMEM, 0
// __syncthreads(), 1.64-1.76x, bd=0!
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
    int64_t stride_gate_head, int num_sparse_rows, int num_requests, int topk,
    int num_tiles) {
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
  const uint4 zero_u4 = {0u, 0u, 0u, 0u};
  const int vk0 = g * 4;
  const int vk1 = 16 + g * 4;
  constexpr uint64_t MASK_M8 = 0x00ff00ff00ff00ffULL;

  uint64_t mask_v0 = 0, mask_v1 = 0;
  int gv0 = 0, gv1 = 0, gv2 = 0, gv3 = 0;
  uint4 buf0 = zero_u4, buf1 = zero_u4, buf2 = zero_u4, buf3 = zero_u4;
  int nxt_l0 = -1, nxt_l1 = -1;

  auto issue_k0_from_l = [&](int l0, int l1) {
    const bool v0 = req_ok && (l0 >= 0) && (l0 < kv_len);
    const bool v1 = req_ok && (l1 >= 0) && (l1 < kv_len);
    const int g0 = kv_base + (v0 ? l0 : 0);
    const int g1 = kv_base + (v1 ? l1 : 0);
    mask_v0 = __ballot_sync(~0ULL, v0);
    mask_v1 = __ballot_sync(~0ULL, v1);
    gv0 = __shfl_sync(~0ULL, g0, v_lane_row0);
    gv1 = __shfl_sync(~0ULL, g0, v_lane_row0 + 8);
    gv2 = __shfl_sync(~0ULL, g1, v_lane_row0);
    gv3 = __shfl_sync(~0ULL, g1, v_lane_row0 + 8);
    const bool vv0 = ((mask_v0 >> v_lane_row0) & 1ULL) != 0;
    const bool vv1 = ((mask_v0 >> (v_lane_row0 + 8)) & 1ULL) != 0;
    const bool vv2 = ((mask_v1 >> v_lane_row0) & 1ULL) != 0;
    const bool vv3 = ((mask_v1 >> (v_lane_row0 + 8)) & 1ULL) != 0;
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

  if (tile_end > 0) {
    int l0 = (m < topk) ? idx_row[m] : -1;
    int l1 = (m + 16 < topk) ? idx_row[m + 16] : -1;
    issue_k0_from_l(l0, l1);
  }

  for (int tile = 0; tile < tile_end; ++tile) {
    const bool vv0 = ((mask_v0 >> v_lane_row0) & 1ULL) != 0;
    const bool vv1 = ((mask_v0 >> (v_lane_row0 + 8)) & 1ULL) != 0;
    const bool vv2 = ((mask_v1 >> v_lane_row0) & 1ULL) != 0;
    const bool vv3 = ((mask_v1 >> (v_lane_row0 + 8)) & 1ULL) != 0;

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

    qsa_v2u p0_frag = {0u, 0u};
    qsa_v2u p1_frag = {0u, 0u};
    float alpha = 1.0f;
    if (m < 8) {
      float sc0[4], sc1[4];
      const uint32_t v0_bits = static_cast<uint32_t>(mask_v0 >> (g * 4));
      const uint32_t v1_bits = static_cast<uint32_t>(mask_v1 >> (g * 4));
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        sc0[r] = ((v0_bits >> r) & 1u) ? (s0[r] * score_scale) : -1.0e20f;
        sc1[r] = ((v1_bits >> r) & 1u) ? (s1[r] * score_scale) : -1.0e20f;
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
      p0_frag =
          qsa_pack_h4(qsa_f32_to_h16_bits(pr0[0]), qsa_f32_to_h16_bits(pr0[1]),
                      qsa_f32_to_h16_bits(pr0[2]), qsa_f32_to_h16_bits(pr0[3]));
      p1_frag =
          qsa_pack_h4(qsa_f32_to_h16_bits(pr1[0]), qsa_f32_to_h16_bits(pr1[1]),
                      qsa_f32_to_h16_bits(pr1[2]), qsa_f32_to_h16_bits(pr1[3]));

      float ps = qsa_triton_exact_sum32(pr0, pr1, MASK_M8);
      norm = fmaf(norm, alpha, ps);
      max_val = next_max;
    }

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
    if (tile + 1 < tile_end) {
      int c0 = (tile + 1) * 32 + m;
      nxt_l0 = (c0 < topk) ? idx_row[c0] : -1;
      nxt_l1 = (c0 + 16 < topk) ? idx_row[c0 + 16] : -1;
    }
    qsa_pv_mma_quarter(acc2, s_KV_u4, p0_frag, p1_frag, alpha, m, vk0, vk1);
    __syncwarp();

    s_KV_u4[v_lane_row0][v_lane_u4] = buf0;
    s_KV_u4[v_lane_row0 + 8][v_lane_u4] = buf1;
    s_KV_u4[v_lane_row0 + 16][v_lane_u4] = buf2;
    s_KV_u4[v_lane_row0 + 24][v_lane_u4] = buf3;
    __syncwarp();
    if (tile + 1 < tile_end) {
      issue_k0_from_l(nxt_l0, nxt_l1);
    }
    qsa_pv_mma_quarter(acc3, s_KV_u4, p0_frag, p1_frag, alpha, m, vk0, vk1);
    __syncwarp();
  }

  if (m < 8) {
    const bool has_values = (norm > 0.0f);
    const float inv_norm = qsa_fdiv_nf(output_scale, fmaxf(norm, 1.0e-20f));
    const __maca_bfloat16* g_base = gate_ptr + row * stride_gate_row +
                                    (first_head + m) * stride_gate_head + g * 4;
    __maca_bfloat16* o_base = out_ptr + row * stride_out_row +
                              (first_head + m) * stride_out_head + g * 4;
    qsa_epilogue_quarter(acc0, g_base + 0, o_base + 0, has_values, inv_norm);
    qsa_epilogue_quarter(acc1, g_base + 64, o_base + 64, has_values, inv_norm);
    qsa_epilogue_quarter(acc2, g_base + 128, o_base + 128, has_values,
                         inv_norm);
    qsa_epilogue_quarter(acc3, g_base + 192, o_base + 192, has_values,
                         inv_norm);
  }
}

// Dense Causal QSA MMA Q_REG (WARPS=4 -> Q_PACK=8, WARPS=2 -> Q_PACK=4): 9.2 KB
// SMEM, 1.34-1.70x, bd=0!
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

  alignas(16) __shared__ uint4 s_KV_u4[2][32][9];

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
  const uint4 zero_u4 = {0u, 0u, 0u, 0u};
  const int vk0 = g * 4;
  const int vk1 = 16 + g * 4;
  const int v_row0 = tid >> 3;
  const int v_u4 = tid & 7;
  const int v_col = v_u4 * 8;

  int stage = 0;
  uint4 lbuf0 = zero_u4, lbuf1 = zero_u4;

  auto issue_kv_load = [&](const __half* base, int tile_col0, int qtr_off) {
    const int c0 = tile_col0 + v_row0;
    lbuf0 = (c0 < max_k_pos)
                ? *reinterpret_cast<const uint4*>(
                      base + (int64_t)(k_start + c0) * 256 + qtr_off + v_col)
                : zero_u4;
    if constexpr (WARPS == 2) {
      const int c1 = c0 + 16;
      lbuf1 = (c1 < max_k_pos)
                  ? *reinterpret_cast<const uint4*>(
                        base + (int64_t)(k_start + c1) * 256 + qtr_off + v_col)
                  : zero_u4;
    }
  };
  auto store_kv_stage = [&](int st) {
    s_KV_u4[st][v_row0][v_u4] = lbuf0;
    if constexpr (WARPS == 2) {
      s_KV_u4[st][v_row0 + 16][v_u4] = lbuf1;
    }
  };

  if (tile_end > 0) issue_kv_load(k_head_base, 0, 0);

  for (int tile = 0; tile < tile_end; ++tile) {
    const int tile_col0 = tile * 32;
    qsa_v4f s0 = {0.f, 0.f, 0.f, 0.f};
    qsa_v4f s1 = {0.f, 0.f, 0.f, 0.f};

    auto qk_step = [&](int qtr, const qsa_v2u qr_arr[4]) {
      store_kv_stage(stage);
      __syncthreads();
      const int cur = stage;
      stage ^= 1;
      if (qtr < 3) {
        issue_kv_load(k_head_base, tile_col0, (qtr + 1) * 64);
      } else {
        issue_kv_load(v_head_base, tile_col0, 0);
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        qsa_v2u kb0 =
            reinterpret_cast<const qsa_v2u*>(s_KV_u4[cur][m])[k * 4 + g];
        qsa_v2u kb1 =
            reinterpret_cast<const qsa_v2u*>(s_KV_u4[cur][m + 16])[k * 4 + g];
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

    store_kv_stage(stage);
    __syncthreads();
    {
      int cur = stage;
      stage ^= 1;
      issue_kv_load(v_head_base, tile_col0, 64);
      qsa_pv_mma_quarter(acc0, s_KV_u4[cur], p0_frag, p1_frag, alpha, m, vk0,
                         vk1);
    }

    store_kv_stage(stage);
    __syncthreads();
    {
      int cur = stage;
      stage ^= 1;
      issue_kv_load(v_head_base, tile_col0, 128);
      qsa_pv_mma_quarter(acc1, s_KV_u4[cur], p0_frag, p1_frag, alpha, m, vk0,
                         vk1);
    }

    store_kv_stage(stage);
    __syncthreads();
    {
      int cur = stage;
      stage ^= 1;
      issue_kv_load(v_head_base, tile_col0, 192);
      qsa_pv_mma_quarter(acc2, s_KV_u4[cur], p0_frag, p1_frag, alpha, m, vk0,
                         vk1);
    }

    store_kv_stage(stage);
    __syncthreads();
    {
      int cur = stage;
      stage ^= 1;
      if (tile + 1 < tile_end) issue_kv_load(k_head_base, tile_col0 + 32, 0);
      qsa_pv_mma_quarter(acc3, s_KV_u4[cur], p0_frag, p1_frag, alpha, m, vk0,
                         vk1);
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
    qsa_epilogue_quarter(acc0, g_base + 0, o_base + 0, has_values, inv_norm);
    qsa_epilogue_quarter(acc1, g_base + 64, o_base + 64, has_values, inv_norm);
    qsa_epilogue_quarter(acc2, g_base + 128, o_base + 128, has_values,
                         inv_norm);
    qsa_epilogue_quarter(acc3, g_base + 192, o_base + 192, has_values,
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
// less HBM traffic at 512K). All loops are strictly bounded with CTA-uniform
// control flow around barriers/shuffles.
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
  int k = (vis < selected) ? vis : selected;
  if (k < 0) k = 0;
  if (k > width) k = width;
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
  // vis >= 1 guaranteed since k > 0
  const int n_tiles = ((vis - 1) >> 4) + 1;
  if (tile_max_ptr != nullptr && n_tiles > k && n_tiles <= num_tmax_cols &&
      n_tiles <= 65535) {
    const float* row_tmax =
        tile_max_ptr + static_cast<int64_t>(row) * stride_tmax_row;
    const bool tm_aligned16 =
        ((reinterpret_cast<uintptr_t>(row_tmax) & 15u) == 0);
    for (int i = tid; i < 4096; i += 256) smem.hist[i] = 0;
    if (tid == 0) {
      s_thr_bin = 0;
      s_n_gt = 0;
      s_n_eq = 0;
    }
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
    if (surv_tot >= k && surv_tot <= 2048 && surv_tot * 2 < n_tiles) {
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
              if (spos < 2048) {
                surv_tiles[spos] = static_cast<uint16_t>(t0 + j);
              }
              ++spos;
            }
          }
        }
        surv_off += chunk_tot;
        __syncthreads();
      }
      n_surv = (surv_off < 2048) ? surv_off : 2048;
      use_pruned = (n_surv >= k);
    }
  }

  // --- Pass 1: 4096-bin histogram (pruned surviving tiles OR full scan) ---
  for (int i = tid; i < 4096; i += 256) {
    smem.hist[i] = 0;
  }
  if (tid == 0) {
    s_thr_bin = 0;
    s_n_gt = 0;
    s_n_eq = 0;
    s_out_cnt = 0;
    s_eq_cnt = 0;
  }
  __syncthreads();

  int zero_cnt = 0;
  int neginf_cnt = 0;
  if (use_pruned) {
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
  __syncthreads();

  const int thr_bin = s_thr_bin;
  const int n_gt = s_n_gt;
  const int n_eq = s_n_eq;
  const int rem = k - n_gt;
  const bool is_singleton_bin =
      (thr_bin == 0 || thr_bin == 129 || thr_bin == 4095);

  const int num_chunks =
      use_pruned ? (((n_surv - 1) >> 6) + 1) : (((vis - 1) >> 10) + 1);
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
            if (g_pos < width) {
              out_row[g_pos] = (keys[j] > NEG_INF_KEY) ? (c0 + j) : -1;
            }
            ++g_pos;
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
            if (g_pos < width) {
              out_row[g_pos] = (keys[j] > NEG_INF_KEY) ? (c0 + j) : -1;
            }
            ++g_pos;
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
            if (e_pos < 2048) {
              smem.eq.eq_keys[e_pos] = keys[j];
              smem.eq.eq_cols[e_pos] = c0 + j;
            }
            ++e_pos;
          }
        }
      }
    }
    __syncthreads();

    const int n_eq_safe = (s_eq_cnt < 2048) ? s_eq_cnt : 2048;

    // In-SMEM 4-pass 8-bit exact radix over smem.eq.eq_keys[0..n_eq_safe-1]
    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    int k_rem = rem;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int shift = 24 - pass * 8;
      sub_hist[tid] = 0;
      if (tid == 0) {
        s_sub_thr = 0;
        s_sub_above = 0;
        s_sub_in = 0;
      }
      __syncthreads();
      for (int i = tid; i < n_eq_safe; i += 256) {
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
        if (tid == 0) {
          s_sub_thr = 0;
          s_sub_above = 0;
        }
        __syncthreads();
        for (int i = tid; i < n_eq_safe; i += 256) {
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
    for (int base = 0; base < n_eq_safe; base += 256) {
      const int i = base + tid;
      bool keep = false;
      int32_t out_val = -1;
      if (i < n_eq_safe) {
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
        const int pos = kb + ks - 1;
        if (pos < width) {
          out_row[pos] = out_val;
        }
      }
    }
  } else {
    // --- Case A2 (singleton bin: 0/-inf/+inf) & Case C (adversarial n_eq >
    // 2048) --- Note: surv_tiles is strictly ascending when use_pruned==true,
    // so columns are strictly ascending across (ch, tid, j) in both pruned and
    // full modes.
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
        if (tid == 0) {
          s_sub_thr = 0;
          s_sub_above = 0;
          if (pass == 0) {
            s_min_k = 0xFFFFFFFFu;
            s_max_k = 0u;
          }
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
            if (kp_pos < width) {
              out_row[kp_pos] = (keys[j] > NEG_INF_KEY) ? (c0 + j) : -1;
            }
            ++kp_pos;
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
        int64_t stride_cache_block, int64_t stride_cache_token,
        int64_t stride_table_req, int num_cache_blocks, int page_size,
        int page_table_width, int logits_width, int head_dim) {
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
  C550_CHECK_CUDA(logits);
  C550_CHECK_CUDA(visible_blocks);
  C550_CHECK_CUDA(out);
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
  C550_CHECK_CUDA(q);
  C550_CHECK_CUDA(k_hm);
  C550_CHECK_CUDA(v_hm);
  C550_CHECK_CUDA(indices);
  C550_CHECK_CUDA(kv_offsets);
  C550_CHECK_CUDA(token_to_req);
  C550_CHECK_CUDA(row_map);
  C550_CHECK_CUDA(gate);
  C550_CHECK_CUDA(out);
  const int n_sp = (int)row_map.numel();
  if (n_sp == 0) return;
  const int num_requests = (int)kv_offsets.numel() - 1;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  dim3 grid(n_sp, 2);
  qsa_sparse_linear_mma_w1_kernel<<<grid, 64, 0, stream>>>(
      reinterpret_cast<const __maca_bfloat16*>(q.data_ptr()),
      reinterpret_cast<const __half*>(k_hm.data_ptr()),
      reinterpret_cast<const __half*>(v_hm.data_ptr()),
      indices.data_ptr<int32_t>(), kv_offsets.data_ptr<int32_t>(),
      token_to_req.data_ptr<int32_t>(), row_map.data_ptr<int32_t>(),
      reinterpret_cast<const __maca_bfloat16*>(gate.data_ptr()),
      reinterpret_cast<__maca_bfloat16*>(out.data_ptr()), (float)softmax_scale,
      (float)output_scale, q.stride(0), q.stride(1), k_hm.stride(1),
      v_hm.stride(1), indices.stride(0), out.stride(0), out.stride(1),
      gate.stride(0), gate.stride(1), n_sp, num_requests, topk, num_tiles);
}

void qsa_dense_qpack_mma_qreg(torch::Tensor q, torch::Tensor k_hm,
                              torch::Tensor v_hm, torch::Tensor dq_starts,
                              torch::Tensor dq_lens, torch::Tensor dk_starts,
                              torch::Tensor dk_lens, torch::Tensor gate,
                              torch::Tensor out, double softmax_scale,
                              double output_scale, int num_dense_reqs,
                              int max_dq, int q_pack, bool reverse_qblk) {
  C550_CHECK_CUDA(q);
  C550_CHECK_CUDA(k_hm);
  C550_CHECK_CUDA(v_hm);
  C550_CHECK_CUDA(dq_starts);
  C550_CHECK_CUDA(dq_lens);
  C550_CHECK_CUDA(dk_starts);
  C550_CHECK_CUDA(dk_lens);
  C550_CHECK_CUDA(gate);
  C550_CHECK_CUDA(out);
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
  C550_CHECK_CUDA(block_out);
  C550_CHECK_CUDA(res);
  C550_CHECK_OPT_CUDA(inj);
  C550_CHECK_CUDA(w);
  C550_CHECK_CUDA(out);
  C550_CHECK_CUDA(y);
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
  C550_CHECK_CUDA(q);
  C550_CHECK_CUDA(k);
  C550_CHECK_CUDA(positions);
  C550_CHECK_CUDA(cos_sin_cache);
  C550_CHECK_CUDA(q_norm_weight);
  C550_CHECK_CUDA(k_norm_weight);
  C550_CHECK_CUDA(q_out);
  C550_CHECK_CUDA(state_cache);
  C550_CHECK_CUDA(state_slots);
  C550_CHECK_CUDA(state_block_table);
  C550_CHECK_CUDA(query_start_loc);
  C550_CHECK_CUDA(logical_positions);
  C550_CHECK_CUDA(compressed_cache);
  C550_CHECK_CUDA(compressed_slots);
  C550_CHECK_CUDA(k_work_metadata);
  C550_CHECK_CUDA(main_qkv);
  C550_CHECK_CUDA(main_q_norm_weight);
  C550_CHECK_CUDA(main_k_norm_weight);
  C550_CHECK_CUDA(main_q_out);
  C550_CHECK_CUDA(main_gate_out);
  C550_CHECK_CUDA(main_kv_cache);
  C550_CHECK_CUDA(main_slot_mapping);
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

void qsa_hist_topk_large_exact(
    torch::Tensor logits, torch::Tensor visible_blocks, torch::Tensor out,
    int selected, int skip_le_topk,
    c10::optional<torch::Tensor> tile_max = c10::nullopt) {
  C550_CHECK_CUDA(logits);
  C550_CHECK_CUDA(visible_blocks);
  C550_CHECK_CUDA(out);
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
    C550_CHECK_CUDA(tm);
    TORCH_CHECK(tm.device() == logits.device() &&
                    tm.scalar_type() == torch::kFloat32 && tm.dim() == 2 &&
                    tm.size(0) == rows && tm.stride(1) == 1 &&
                    tm.stride(0) >= 0 && tm.size(1) <= INT_MAX,
                "qsa_hist_topk_large_exact: invalid tile_max tensor");
    tm_ptr = tm.data_ptr<float>();
    tm_stride = tm.stride(0);
    tm_cols = static_cast<int>(tm.size(1));
  }
  const c10::cuda::CUDAGuard device_guard(logits.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  qsa_hist_topk_large_exact_kernel<<<rows, 256, 0, stream>>>(
      logits.data_ptr<float>(), visible_blocks.data_ptr<int32_t>(),
      out.data_ptr<int32_t>(), tm_ptr, logits.stride(0), out.stride(0),
      tm_stride, num_columns, tm_cols, selected, width, skip_le_topk);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_indexer_dequant_fp8_paged_to_fp16(torch::Tensor k_cache,
                                           torch::Tensor page_table,
                                           torch::Tensor k_out,
                                           torch::Tensor valid_out) {
  C550_CHECK_CUDA(k_cache);
  C550_CHECK_CUDA(page_table);
  C550_CHECK_CUDA(k_out);
  C550_CHECK_CUDA(valid_out);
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

  const c10::cuda::CUDAGuard device_guard(k_cache.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  dim3 grid((logits_width + 15) / 16, num_reqs);
  qsa_indexer_dequant_fp8_paged_to_fp16_kernel<<<grid, 256, 0, stream>>>(
      k_cache.data_ptr<uint8_t>(), page_table.data_ptr<int32_t>(),
      reinterpret_cast<uint16_t*>(k_out.data_ptr()),
      valid_out.data_ptr<uint8_t>(), k_cache.stride(0), k_cache.stride(1),
      page_table.stride(0), static_cast<int>(k_cache.size(0)),
      static_cast<int>(k_cache.size(1)), static_cast<int>(page_table.size(1)),
      logits_width, head_dim);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qsa_hist_topk_1024_exact", &qsa_hist_topk_1024_exact);
  m.def("qsa_sparse_linear_mma_w1", &qsa_sparse_linear_mma_w1);
  m.def("qsa_dense_qpack_mma_qreg", &qsa_dense_qpack_mma_qreg);
  m.def("hc_combine_norm_exact_v1", &hc_combine_norm_exact_v1);
  m.def("qsa_prepare_c550", &qsa_prepare_c550);
  m.def("qsa_hist_topk_large_exact", &qsa_hist_topk_large_exact,
        py::arg("logits"), py::arg("visible_blocks"), py::arg("out"),
        py::arg("selected"), py::arg("skip_le_topk"),
        py::arg("tile_max") = c10::nullopt);
  m.def("qsa_indexer_dequant_fp8_paged_to_fp16",
        &qsa_indexer_dequant_fp8_paged_to_fp16);
}
