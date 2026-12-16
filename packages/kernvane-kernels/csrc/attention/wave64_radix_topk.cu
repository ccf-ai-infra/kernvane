// SPDX-License-Identifier: Apache-2.0
// 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights
// Reserved.
//
// Multi-CTA Split-L Exact Wave64 Radix Top-K for MetaX C550 (xcore1000).
//
// Designed for long-context Sparse Attention Indexers (L = 8K..512K+,
// K in {512, 1024, 2048}, rows = B * next_n = 1..256):
//   - Pass 1 (Split-L, grid=(rows, P)): Saturates all 104 CUs with vectorized
//     float4 loads + LDS 11-bit coarse histogram (2048 bins = 8 KB LDS).
//     Optional: skipped when fused into int8_paged_mqa!
//   - Pass 2 (1 CTA/row): Finds exact 11-bit threshold bin T via wave64 prefix
//     scan, resets g_hist to 0 in-place (stateless across CUDAGraph replays),
//     and initializes row metadata.
//   - Pass 3 (Split-L, grid=(rows, P)): Single coalesced float4 pass across all
//     104 CUs writing strictly-greater (> T) indices directly into out_idx and
//     collecting only threshold-bin (== T) candidates into a compact buffer.
//   - Pass 4 (1 CTA/row): Exact 21-bit radix refinement on the small tie-bin
//     candidate set (with exact fallback if tie-bin overflows staging buffer).

#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>

#include <cstdint>

#include "arch.cuh"
#include "wave64_reduce.cuh"

namespace {

using kernvane_kernels::fp32_to_ordered_u32;
using kernvane_kernels::KK_FULL_WAVE_MASK;

constexpr int NUM_BINS_11 = 2048;
constexpr int SHIFT_11 = 21;  // Top 11 bits of ordered uint32_t
constexpr int NUM_BINS_11_MID = 2048;
constexpr int SHIFT_11_MID = 10;  // Middle 11 bits [20:10]
constexpr int NUM_BINS_10_LOW = 1024;
constexpr int MAX_TIE_CAP = 8192;

// Row metadata layout (8 int32_t per row, 32-byte aligned):
//   [0] thresh_bin   (0..2047)
//   [1] gt_target    (exact count of elements with bin > thresh_bin)
//   [2] eq_total     (exact count of elements with bin == thresh_bin)
//   [3] gt_write_cnt (atomic counter for > T writes)
//   [4] eq_write_cnt (atomic counter for == T writes)
//   [5] vis_clamped  (clamped valid length for this row)
//   [6] pad0
//   [7] pad1
constexpr int META_STRIDE = 8;

__device__ __forceinline__ int resolve_row_len(
    const int32_t* __restrict__ seq_lens, int row, int next_n, int ctx_2d,
    int max_cols) {
  int raw;
  if (ctx_2d) {
    raw = seq_lens[row];
  } else {
    int b = row / next_n;
    int ni = row - b * next_n;
    raw = seq_lens[b] - (next_n - 1 - ni);
  }
  if (raw < 0) raw = 0;
  if (raw > max_cols) raw = max_cols;
  return raw;
}

// Pass 1: Split-L 11-bit coarse histogram across all CUs.
__global__ void __launch_bounds__(256) radix_topk_hist11_splitl_kernel(
    const float* __restrict__ logits, const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ g_meta, uint32_t* __restrict__ g_hist,
    int64_t logits_stride, int rows, int max_cols, int topk, int next_n,
    int ctx_2d, int check_done) {
  const int row = blockIdx.x;
  const int part = blockIdx.y;
  const int num_parts = gridDim.y;
  if (row >= rows) return;
  if (check_done && g_meta[row * META_STRIDE + 6] != 0) return;

  const int vis = resolve_row_len(seq_lens, row, next_n, ctx_2d, max_cols);
  if (vis <= topk) return;

  __shared__ uint32_t s_hist[NUM_BINS_11];
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = tid; i < NUM_BINS_11; i += 256) {
    s_hist[i] = 0u;
  }
  __syncthreads();

  const int chunk = ((vis + num_parts - 1) / num_parts + 3) & ~3;
  const int start = part * chunk;
  const int end = min(vis, start + chunk);
  const float* row_ptr = logits + static_cast<int64_t>(row) * logits_stride;

  const int vec_end = start + ((end - start) & ~3);
  if ((reinterpret_cast<uintptr_t>(row_ptr + start) & 15u) == 0) {
    for (int c = start + tid * 4; c < vec_end; c += 256 * 4) {
      float4 v = *reinterpret_cast<const float4*>(row_ptr + c);
      atomicAdd(&s_hist[fp32_to_ordered_u32(v.x) >> SHIFT_11], 1u);
      atomicAdd(&s_hist[fp32_to_ordered_u32(v.y) >> SHIFT_11], 1u);
      atomicAdd(&s_hist[fp32_to_ordered_u32(v.z) >> SHIFT_11], 1u);
      atomicAdd(&s_hist[fp32_to_ordered_u32(v.w) >> SHIFT_11], 1u);
    }
    for (int c = vec_end + tid; c < end; c += 256) {
      atomicAdd(&s_hist[fp32_to_ordered_u32(row_ptr[c]) >> SHIFT_11], 1u);
    }
  } else {
    for (int c = start + tid; c < end; c += 256) {
      atomicAdd(&s_hist[fp32_to_ordered_u32(row_ptr[c]) >> SHIFT_11], 1u);
    }
  }
  __syncthreads();

  uint32_t* dst = g_hist + static_cast<int64_t>(row) * NUM_BINS_11;
#pragma unroll
  for (int i = tid; i < NUM_BINS_11; i += 256) {
    uint32_t cnt = s_hist[i];
    if (cnt != 0u) {
      atomicAdd(&dst[i], cnt);
    }
  }
}

// Pass 2: 1 CTA per row — descending prefix scan over 2048 bins to find exact
// threshold bin T, resets g_hist[row, :] = 0 for stateless CUDAGraph replay.
__global__ void __launch_bounds__(256)
    radix_topk_scan11_kernel(uint32_t* __restrict__ g_hist,
                             const int32_t* __restrict__ seq_lens,
                             int32_t* __restrict__ g_meta, int rows,
                             int max_cols, int topk, int next_n, int ctx_2d,
                             int check_done) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  if (check_done && g_meta[row * META_STRIDE + 6] != 0) return;

  const int tid = threadIdx.x;
  const int vis = resolve_row_len(seq_lens, row, next_n, ctx_2d, max_cols);
  int32_t* meta = g_meta + row * META_STRIDE;

  if (vis <= topk) {
    if (tid == 0) {
      meta[0] = 0;
      meta[1] = 0;
      meta[2] = 0;
      meta[3] = 0;
      meta[4] = 0;
      meta[5] = vis;
    }
    return;
  }

  // Descending order: thread tid owns 8 consecutive descending bins:
  // idx d = tid*8 + j corresponds to bin = 2047 - (tid*8 + j).
  __shared__ uint32_t s_counts[NUM_BINS_11];
  __shared__ uint32_t s_thread_sums[256];
  __shared__ uint32_t s_wave_totals[4];

  uint32_t* row_hist = g_hist + static_cast<int64_t>(row) * NUM_BINS_11;
  uint32_t local_sum = 0u;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int d = tid * 8 + j;
    int bin = (NUM_BINS_11 - 1) - d;
    uint32_t c = row_hist[bin];
    row_hist[bin] = 0u;  // Reset in-place for next replay.
    s_counts[d] = c;
    local_sum += c;
  }

  // Inclusive scan across 256 threads (4 wave64s).
  const int wid = tid >> 6;
  const int lane = tid & 63;
  uint32_t v = local_sum;
#pragma unroll
  for (int off = 1; off < 64; off <<= 1) {
    uint32_t up = __shfl_up_sync(KK_FULL_WAVE_MASK, v, off);
    if (lane >= off) v += up;
  }
  if (lane == 63) s_wave_totals[wid] = v;
  __syncthreads();

  uint32_t wave_prefix = 0u;
  if (wid > 0) wave_prefix += s_wave_totals[0];
  if (wid > 1) wave_prefix += s_wave_totals[1];
  if (wid > 2) wave_prefix += s_wave_totals[2];
  uint32_t excl_thread = (v - local_sum) + wave_prefix;
  uint32_t incl_thread = v + wave_prefix;
  s_thread_sums[tid] = incl_thread;

  // The unique thread where excl_thread < topk <= incl_thread holds T!
  if (excl_thread < static_cast<uint32_t>(topk) &&
      incl_thread >= static_cast<uint32_t>(topk)) {
    uint32_t acc = excl_thread;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int d = tid * 8 + j;
      uint32_t c = s_counts[d];
      if (acc + c >= static_cast<uint32_t>(topk)) {
        meta[0] = (NUM_BINS_11 - 1) - d;      // thresh_bin
        meta[1] = static_cast<int32_t>(acc);  // gt_target
        meta[2] = static_cast<int32_t>(c);    // eq_total
        meta[3] = 0;                          // gt_write_cnt
        meta[4] = 0;                          // eq_write_cnt
        meta[5] = vis;
        break;
      }
      acc += c;
    }
  }
}

// Pass 3: Split-L single-pass coalesced filter across all 104 CUs.
__global__ void __launch_bounds__(256) radix_topk_filter_splitl_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ g_meta,
    int32_t* __restrict__ out_idx, uint32_t* __restrict__ tie_keys,
    int32_t* __restrict__ tie_idx, int64_t logits_stride, int64_t out_stride,
    int rows, int topk, int tie_cap, int check_done) {
  const int row = blockIdx.x;
  const int part = blockIdx.y;
  const int num_parts = gridDim.y;
  if (row >= rows) return;
  if (check_done && g_meta[row * META_STRIDE + 6] != 0) return;

  int32_t* meta = g_meta + row * META_STRIDE;
  const int vis = meta[5];
  if (vis <= topk) return;

  const uint32_t thresh_bin = static_cast<uint32_t>(meta[0]);
  const uint32_t thresh_key_lo = thresh_bin << SHIFT_11;
  const uint32_t thresh_mask =
      (thresh_key_lo & 0x80000000u) ? 0x80000000u : 0xffffffffu;
  const float thresh_f_lo = __uint_as_float(thresh_key_lo ^ thresh_mask);
  const int gt_target = meta[1];
  const int eq_total = meta[2];
  const int rem = topk - gt_target;
  // When all tie-bin elements fit inside topk, write == T directly to out_idx!
  const bool direct_eq = (eq_total <= rem);
  const bool stage_eq = (!direct_eq && eq_total <= tie_cap);

  const int chunk = ((vis + num_parts - 1) / num_parts + 3) & ~3;
  const int start = part * chunk;
  const int end = min(vis, start + chunk);
  const int tid = threadIdx.x;

  const float* row_ptr = logits + static_cast<int64_t>(row) * logits_stride;
  int32_t* out_row = out_idx + static_cast<int64_t>(row) * out_stride;
  uint32_t* row_tk = tie_keys + static_cast<int64_t>(row) * tie_cap;
  int32_t* row_ti = tie_idx + static_cast<int64_t>(row) * tie_cap;

  auto handle_elem = [&](int col, float val) {
    if (thresh_bin > 0u && !(val >= thresh_f_lo)) return;
    uint32_t key = fp32_to_ordered_u32(val);
    uint32_t b = key >> SHIFT_11;
    if (b > thresh_bin) {
      int pos = atomicAdd(&meta[3], 1);
      if (pos < topk) out_row[pos] = col;
    } else if (b == thresh_bin) {
      if (direct_eq) {
        int pos = atomicAdd(&meta[4], 1);
        int dst_pos = gt_target + pos;
        if (dst_pos < topk) out_row[dst_pos] = col;
      } else if (stage_eq) {
        int pos = atomicAdd(&meta[4], 1);
        if (pos < tie_cap) {
          row_tk[pos] = key;
          row_ti[pos] = col;
        }
      }
    }
  };

  const int vec_end = start + ((end - start) & ~3);
  if ((reinterpret_cast<uintptr_t>(row_ptr + start) & 15u) == 0) {
    for (int c = start + tid * 4; c < vec_end; c += 256 * 4) {
      float4 v = *reinterpret_cast<const float4*>(row_ptr + c);
      handle_elem(c + 0, v.x);
      handle_elem(c + 1, v.y);
      handle_elem(c + 2, v.z);
      handle_elem(c + 3, v.w);
    }
    for (int c = vec_end + tid; c < end; c += 256) {
      handle_elem(c, row_ptr[c]);
    }
  } else {
    for (int c = start + tid; c < end; c += 256) {
      handle_elem(c, row_ptr[c]);
    }
  }
}

// Helper: 256-thread descending scan over N_BINS (1024 or 2048) in LDS.
template <int N_BINS>
__device__ __forceinline__ void lds_descending_find_thresh(
    const uint32_t* s_hist, int target_k, int& out_bin, int& out_gt,
    int& out_eq) {
  constexpr int PER_T = N_BINS / 256;
  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;

  __shared__ uint32_t s_wave[4];
  __shared__ int s_res[3];

  uint32_t local_sum = 0u;
#pragma unroll
  for (int j = 0; j < PER_T; ++j) {
    int bin = (N_BINS - 1) - (tid * PER_T + j);
    local_sum += s_hist[bin];
  }

  uint32_t v = local_sum;
#pragma unroll
  for (int off = 1; off < 64; off <<= 1) {
    uint32_t up = __shfl_up_sync(KK_FULL_WAVE_MASK, v, off);
    if (lane >= off) v += up;
  }
  if (lane == 63) s_wave[wid] = v;
  __syncthreads();

  uint32_t wp = 0u;
  if (wid > 0) wp += s_wave[0];
  if (wid > 1) wp += s_wave[1];
  if (wid > 2) wp += s_wave[2];
  uint32_t excl = (v - local_sum) + wp;
  uint32_t incl = v + wp;

  if (excl < static_cast<uint32_t>(target_k) &&
      incl >= static_cast<uint32_t>(target_k)) {
    uint32_t acc = excl;
#pragma unroll
    for (int j = 0; j < PER_T; ++j) {
      int bin = (N_BINS - 1) - (tid * PER_T + j);
      uint32_t c = s_hist[bin];
      if (acc + c >= static_cast<uint32_t>(target_k)) {
        s_res[0] = bin;
        s_res[1] = static_cast<int>(acc);
        s_res[2] = static_cast<int>(c);
        break;
      }
      acc += c;
    }
  }
  __syncthreads();
  out_bin = s_res[0];
  out_gt = s_res[1];
  out_eq = s_res[2];
}

// Pass 4: 1 CTA per row — short-context fill OR exact 21-bit tie refinement.
__global__ void __launch_bounds__(256) radix_topk_refine_kernel(
    const float* __restrict__ logits, const int32_t* __restrict__ g_meta,
    int32_t* __restrict__ out_idx, const uint32_t* __restrict__ tie_keys,
    const int32_t* __restrict__ tie_idx, int64_t logits_stride,
    int64_t out_stride, int rows, int topk, int width, int tie_cap,
    int check_done) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  if (check_done && g_meta[row * META_STRIDE + 6] != 0) return;

  const int tid = threadIdx.x;
  const int32_t* meta = g_meta + row * META_STRIDE;
  const int vis = meta[5];
  int32_t* out_row = out_idx + static_cast<int64_t>(row) * out_stride;

  // Case 0: short context (vis <= topk) — direct causal indices + -1 padding.
  if (vis <= topk) {
    for (int c = tid; c < width; c += 256) {
      out_row[c] = (c < vis) ? c : -1;
    }
    return;
  }

  // Always zero-fill any trailing columns beyond topk if width > topk.
  for (int c = topk + tid; c < width; c += 256) {
    out_row[c] = -1;
  }

  const uint32_t thresh11 = static_cast<uint32_t>(meta[0]);
  const int gt_target = meta[1];
  const int eq_total = meta[2];
  int rem = topk - gt_target;
  if (rem <= 0 || eq_total <= rem) {
    // Pass 3 already filled all topk elements directly!
    return;
  }

  __shared__ uint32_t s_hist[NUM_BINS_11_MID];  // 2048 bins = 8 KB
  __shared__ int s_out_pos;
  if (tid == 0) s_out_pos = gt_target;

  // Subcase A: Common case — all tie-bin candidates fit in staging buffer.
  if (eq_total <= tie_cap) {
    const int n_tie = min(meta[4], tie_cap);
    const uint32_t* row_tk = tie_keys + static_cast<int64_t>(row) * tie_cap;
    const int32_t* row_ti = tie_idx + static_cast<int64_t>(row) * tie_cap;

    // Radix pass over middle 11 bits [20:10].
#pragma unroll
    for (int i = tid; i < NUM_BINS_11_MID; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < n_tie; i += 256) {
      uint32_t b = (row_tk[i] >> SHIFT_11_MID) & 0x7ffu;
      atomicAdd(&s_hist[b], 1u);
    }
    __syncthreads();

    int mid_bin = 0, mid_gt = 0, mid_eq = 0;
    lds_descending_find_thresh<NUM_BINS_11_MID>(s_hist, rem, mid_bin, mid_gt,
                                                mid_eq);
    // Emit strictly greater in middle 11 bits.
    for (int i = tid; i < n_tie; i += 256) {
      uint32_t b = (row_tk[i] >> SHIFT_11_MID) & 0x7ffu;
      if (static_cast<int>(b) > mid_bin) {
        int pos = atomicAdd(&s_out_pos, 1);
        if (pos < topk) out_row[pos] = row_ti[i];
      }
    }
    __syncthreads();

    int rem2 = rem - mid_gt;
    if (rem2 <= 0) return;
    if (mid_eq <= rem2) {
      for (int i = tid; i < n_tie; i += 256) {
        uint32_t b = (row_tk[i] >> SHIFT_11_MID) & 0x7ffu;
        if (static_cast<int>(b) == mid_bin) {
          int pos = atomicAdd(&s_out_pos, 1);
          if (pos < topk) out_row[pos] = row_ti[i];
        }
      }
      return;
    }

    // Final radix pass over lowest 10 bits [9:0].
#pragma unroll
    for (int i = tid; i < NUM_BINS_10_LOW; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < n_tie; i += 256) {
      uint32_t k = row_tk[i];
      if (static_cast<int>((k >> SHIFT_11_MID) & 0x7ffu) == mid_bin) {
        atomicAdd(&s_hist[k & 0x3ffu], 1u);
      }
    }
    __syncthreads();

    int low_bin = 0, low_gt = 0, low_eq = 0;
    lds_descending_find_thresh<NUM_BINS_10_LOW>(s_hist, rem2, low_bin, low_gt,
                                                low_eq);
    for (int i = tid; i < n_tie; i += 256) {
      uint32_t k = row_tk[i];
      if (static_cast<int>((k >> SHIFT_11_MID) & 0x7ffu) == mid_bin) {
        int lb = static_cast<int>(k & 0x3ffu);
        if (lb > low_bin) {
          int pos = atomicAdd(&s_out_pos, 1);
          if (pos < topk) out_row[pos] = row_ti[i];
        }
      }
    }
    __syncthreads();
    // Remaining exact-equal-value ties (same full 32-bit float!).
    for (int i = tid; i < n_tie; i += 256) {
      uint32_t k = row_tk[i];
      if (static_cast<int>((k >> SHIFT_11_MID) & 0x7ffu) == mid_bin &&
          static_cast<int>(k & 0x3ffu) == low_bin) {
        int pos = atomicAdd(&s_out_pos, 1);
        if (pos < topk) out_row[pos] = row_ti[i];
      }
    }
    return;
  }

  // Subcase B: Overflow fallback (adversarial all-equal / huge tie bin).
  // Run exact 11-bit mid + 10-bit low radix directly over row_logits.
  const float* row_ptr = logits + static_cast<int64_t>(row) * logits_stride;
#pragma unroll
  for (int i = tid; i < NUM_BINS_11_MID; i += 256) s_hist[i] = 0u;
  __syncthreads();
  for (int c = tid; c < vis; c += 256) {
    uint32_t k = fp32_to_ordered_u32(row_ptr[c]);
    if ((k >> SHIFT_11) == thresh11) {
      atomicAdd(&s_hist[(k >> SHIFT_11_MID) & 0x7ffu], 1u);
    }
  }
  __syncthreads();
  int mid_bin = 0, mid_gt = 0, mid_eq = 0;
  lds_descending_find_thresh<NUM_BINS_11_MID>(s_hist, rem, mid_bin, mid_gt,
                                              mid_eq);
  for (int c = tid; c < vis; c += 256) {
    uint32_t k = fp32_to_ordered_u32(row_ptr[c]);
    if ((k >> SHIFT_11) == thresh11 &&
        static_cast<int>((k >> SHIFT_11_MID) & 0x7ffu) > mid_bin) {
      int pos = atomicAdd(&s_out_pos, 1);
      if (pos < topk) out_row[pos] = c;
    }
  }
  __syncthreads();
  int rem2 = rem - mid_gt;
  if (rem2 <= 0) return;

#pragma unroll
  for (int i = tid; i < NUM_BINS_10_LOW; i += 256) s_hist[i] = 0u;
  __syncthreads();
  for (int c = tid; c < vis; c += 256) {
    uint32_t k = fp32_to_ordered_u32(row_ptr[c]);
    if ((k >> SHIFT_11) == thresh11 &&
        static_cast<int>((k >> SHIFT_11_MID) & 0x7ffu) == mid_bin) {
      atomicAdd(&s_hist[k & 0x3ffu], 1u);
    }
  }
  __syncthreads();
  int low_bin = 0, low_gt = 0, low_eq = 0;
  lds_descending_find_thresh<NUM_BINS_10_LOW>(s_hist, rem2, low_bin, low_gt,
                                              low_eq);
  for (int c = tid; c < vis; c += 256) {
    uint32_t k = fp32_to_ordered_u32(row_ptr[c]);
    if ((k >> SHIFT_11) == thresh11 &&
        static_cast<int>((k >> SHIFT_11_MID) & 0x7ffu) == mid_bin) {
      int lb = static_cast<int>(k & 0x3ffu);
      if (lb > low_bin) {
        int pos = atomicAdd(&s_out_pos, 1);
        if (pos < topk) out_row[pos] = c;
      }
    }
  }
  __syncthreads();
  for (int c = tid; c < vis; c += 256) {
    uint32_t k = fp32_to_ordered_u32(row_ptr[c]);
    if ((k >> SHIFT_11) == thresh11 &&
        static_cast<int>((k >> SHIFT_11_MID) & 0x7ffu) == mid_bin &&
        static_cast<int>(k & 0x3ffu) == low_bin) {
      int pos = atomicAdd(&s_out_pos, 1);
      if (pos < topk) out_row[pos] = c;
    }
  }
}

// Pass 0 (Optional, zero-atomic Block-Max Pruned Exact Top-K):
// Uses per-64-token block_max written by int8_paged_mqa to derive a tight
// exact lower bound tau_f; if <= MAX_FAST_SURV blocks survive (typical on real
// LLM attention), finishes exact Top-K inside 1 CTA and sets
// g_meta[row].done=1. Otherwise sets done=0 in <8us so Split-L handles the row
// with zero worst-case blowup!
constexpr int MAX_FAST_SURV_BLKS = 256;

__device__ __forceinline__ float ordered_u32_to_fp32(uint32_t k) {
  uint32_t mask = (k & 0x80000000u) ? 0x80000000u : 0xffffffffu;
  return __uint_as_float(k ^ mask);
}

__global__ void __launch_bounds__(256) blkmax_prune_exact_topk_kernel(
    const float* __restrict__ logits, const float* __restrict__ block_max,
    const int32_t* __restrict__ seq_lens, int32_t* __restrict__ g_meta,
    int32_t* __restrict__ out_idx, int64_t logits_stride, int64_t bmax_stride,
    int64_t out_stride, int rows, int max_cols, int topk, int width, int next_n,
    int ctx_2d) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  int32_t* meta = g_meta + row * META_STRIDE;

  const int vis = resolve_row_len(seq_lens, row, next_n, ctx_2d, max_cols);
  int32_t* out_row = out_idx + static_cast<int64_t>(row) * out_stride;

  if (vis <= topk) {
    for (int c = tid; c < width; c += 256) out_row[c] = (c < vis) ? c : -1;
    if (tid == 0) meta[6] = 1;
    return;
  }

  const int nblk = (vis + 63) >> 6;
  const float* row_logits = logits + static_cast<int64_t>(row) * logits_stride;
  const float* row_bmax = block_max + static_cast<int64_t>(row) * bmax_stride;

  __shared__ uint32_t s_h[NUM_BINS_11];
  __shared__ int32_t s_surv[MAX_FAST_SURV_BLKS];
  __shared__ int s_cnt;
  __shared__ int s_out_pos;

  // Step 1: Select top S_seed blocks by block_max.
  const int seed_target = min(nblk, min(128, max(24, (topk >> 6) * 2)));
  if (nblk <= seed_target) {
    if (tid == 0) s_cnt = nblk;
    for (int b = tid; b < nblk; b += 256) s_surv[b] = b;
    __syncthreads();
  } else {
    for (int i = tid; i < NUM_BINS_11; i += 256) s_h[i] = 0u;
    __syncthreads();
    for (int b = tid; b < nblk; b += 256) {
      atomicAdd(&s_h[fp32_to_ordered_u32(row_bmax[b]) >> SHIFT_11], 1u);
    }
    __syncthreads();
    int tb = 0, gt = 0, eq = 0;
    lds_descending_find_thresh<NUM_BINS_11>(s_h, seed_target, tb, gt, eq);
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    float tb_f = ordered_u32_to_fp32(static_cast<uint32_t>(tb) << SHIFT_11);
    for (int b = tid; b < nblk; b += 256) {
      float mv = row_bmax[b];
      if (mv >= tb_f &&
          static_cast<int>(fp32_to_ordered_u32(mv) >> SHIFT_11) > tb) {
        int p = atomicAdd(&s_cnt, 1);
        if (p < seed_target) s_surv[p] = b;
      }
    }
    __syncthreads();
    for (int b = tid; b < nblk; b += 256) {
      float mv = row_bmax[b];
      if (mv >= tb_f &&
          static_cast<int>(fp32_to_ordered_u32(mv) >> SHIFT_11) == tb) {
        int p = atomicAdd(&s_cnt, 1);
        if (p < seed_target) s_surv[p] = b;
      }
    }
    __syncthreads();
  }
  const int n_seed = min(s_cnt, seed_target);

  // Step 2: Tight exact lower bound tau_f from n_seed * 64 tokens.
  for (int i = tid; i < NUM_BINS_11; i += 256) s_h[i] = 0u;
  __syncthreads();
  const int total_seed_toks = n_seed * 64;
  for (int idx = tid; idx < total_seed_toks; idx += 256) {
    int col = (s_surv[idx >> 6] << 6) + (idx & 63);
    if (col < vis) {
      atomicAdd(&s_h[fp32_to_ordered_u32(row_logits[col]) >> SHIFT_11], 1u);
    }
  }
  __syncthreads();
  int tau_bin = 0, tau_gt = 0, tau_eq = 0;
  lds_descending_find_thresh<NUM_BINS_11>(s_h, topk, tau_bin, tau_gt, tau_eq);
  const float tau_f =
      ordered_u32_to_fp32(static_cast<uint32_t>(tau_bin) << SHIFT_11);

  // Step 3: Collect surviving blocks into LDS; abort to Split-L if > 256.
  if (tid == 0) s_cnt = 0;
  __syncthreads();
  for (int b = tid; b < nblk; b += 256) {
    if (row_bmax[b] >= tau_f) {
      int p = atomicAdd(&s_cnt, 1);
      if (p < MAX_FAST_SURV_BLKS) s_surv[p] = b;
    }
  }
  __syncthreads();
  const int n_surv = s_cnt;
  if (n_surv > MAX_FAST_SURV_BLKS) {
    if (tid == 0) meta[6] = 0;  // Hand off to multi-CTA Split-L!
    return;
  }

  for (int c = topk + tid; c < width; c += 256) out_row[c] = -1;

  // Step 4: Exact 11-bit -> 11-bit -> 10-bit radix over ONLY
  // s_surv[0..n_surv-1]
  for (int i = tid; i < NUM_BINS_11; i += 256) s_h[i] = 0u;
  __syncthreads();
  for (int idx4 = tid; idx4 < (n_surv << 4); idx4 += 256) {
    int col = (s_surv[idx4 >> 4] << 6) + ((idx4 & 15) << 2);
    if (col + 4 <= vis) {
      float4 v = *reinterpret_cast<const float4*>(row_logits + col);
      if (v.x >= tau_f)
        atomicAdd(&s_h[fp32_to_ordered_u32(v.x) >> SHIFT_11], 1u);
      if (v.y >= tau_f)
        atomicAdd(&s_h[fp32_to_ordered_u32(v.y) >> SHIFT_11], 1u);
      if (v.z >= tau_f)
        atomicAdd(&s_h[fp32_to_ordered_u32(v.z) >> SHIFT_11], 1u);
      if (v.w >= tau_f)
        atomicAdd(&s_h[fp32_to_ordered_u32(v.w) >> SHIFT_11], 1u);
    } else {
      for (int j = 0; j < 4; ++j) {
        if (col + j < vis) {
          float vv = row_logits[col + j];
          if (vv >= tau_f) {
            atomicAdd(&s_h[fp32_to_ordered_u32(vv) >> SHIFT_11], 1u);
          }
        }
      }
    }
  }
  __syncthreads();

  int t11 = 0, gt11 = 0, eq11 = 0;
  lds_descending_find_thresh<NUM_BINS_11>(s_h, topk, t11, gt11, eq11);
  const float t11_f =
      ordered_u32_to_fp32(static_cast<uint32_t>(t11) << SHIFT_11);
  const int rem11 = topk - gt11;
  const bool need_mid = (eq11 > rem11);

  if (tid == 0) s_out_pos = 0;
  if (need_mid) {
    for (int i = tid; i < NUM_BINS_11_MID; i += 256) s_h[i] = 0u;
  }
  __syncthreads();

  auto emit11 = [&](int col, float val) {
    if (val < t11_f) return;
    uint32_t k = fp32_to_ordered_u32(val);
    int b = static_cast<int>(k >> SHIFT_11);
    if (b > t11) {
      int p = atomicAdd(&s_out_pos, 1);
      if (p < topk) out_row[p] = col;
    } else if (b == t11) {
      if (!need_mid) {
        int p = atomicAdd(&s_out_pos, 1);
        if (p < topk) out_row[p] = col;
      } else {
        atomicAdd(&s_h[(k >> SHIFT_11_MID) & 0x7ffu], 1u);
      }
    }
  };

  for (int idx4 = tid; idx4 < (n_surv << 4); idx4 += 256) {
    int col = (s_surv[idx4 >> 4] << 6) + ((idx4 & 15) << 2);
    if (col + 4 <= vis) {
      float4 v = *reinterpret_cast<const float4*>(row_logits + col);
      if (v.x >= t11_f) emit11(col + 0, v.x);
      if (v.y >= t11_f) emit11(col + 1, v.y);
      if (v.z >= t11_f) emit11(col + 2, v.z);
      if (v.w >= t11_f) emit11(col + 3, v.w);
    } else {
      for (int j = 0; j < 4; ++j)
        if (col + j < vis) emit11(col + j, row_logits[col + j]);
    }
  }
  __syncthreads();
  if (!need_mid) {
    if (tid == 0) meta[6] = 1;
    return;
  }

  int tmid = 0, gt_mid = 0, eq_mid = 0;
  lds_descending_find_thresh<NUM_BINS_11_MID>(s_h, rem11, tmid, gt_mid, eq_mid);
  const int rem_mid = rem11 - gt_mid;
  const bool need_low = (eq_mid > rem_mid);
  const uint32_t p22 =
      (static_cast<uint32_t>(t11) << 11) | static_cast<uint32_t>(tmid);
  const float tmid_f = ordered_u32_to_fp32(p22 << SHIFT_11_MID);

  if (need_low) {
    for (int i = tid; i < NUM_BINS_10_LOW; i += 256) s_h[i] = 0u;
    __syncthreads();
  }
  for (int idx4 = tid; idx4 < (n_surv << 4); idx4 += 256) {
    int col = (s_surv[idx4 >> 4] << 6) + ((idx4 & 15) << 2);
    for (int j = 0; j < 4; ++j) {
      if (col + j < vis) {
        float vv = row_logits[col + j];
        if (vv >= tmid_f) {
          uint32_t k = fp32_to_ordered_u32(vv);
          if (static_cast<int>(k >> SHIFT_11) == t11) {
            int mb = static_cast<int>((k >> SHIFT_11_MID) & 0x7ffu);
            if (mb > tmid) {
              int p = atomicAdd(&s_out_pos, 1);
              if (p < topk) out_row[p] = col + j;
            } else if (mb == tmid) {
              if (!need_low) {
                int p = atomicAdd(&s_out_pos, 1);
                if (p < topk) out_row[p] = col + j;
              } else {
                atomicAdd(&s_h[k & 0x3ffu], 1u);
              }
            }
          }
        }
      }
    }
  }
  __syncthreads();
  if (!need_low) {
    if (tid == 0) meta[6] = 1;
    return;
  }

  int tlow = 0, gt_low = 0, eq_low = 0;
  lds_descending_find_thresh<NUM_BINS_10_LOW>(s_h, rem_mid, tlow, gt_low,
                                              eq_low);
  const uint32_t full_k = (p22 << SHIFT_11_MID) | static_cast<uint32_t>(tlow);
  const float tlow_f = ordered_u32_to_fp32(full_k);
  for (int idx4 = tid; idx4 < (n_surv << 4); idx4 += 256) {
    int col = (s_surv[idx4 >> 4] << 6) + ((idx4 & 15) << 2);
    for (int j = 0; j < 4; ++j) {
      if (col + j < vis) {
        float vv = row_logits[col + j];
        if (vv >= tlow_f) {
          uint32_t k = fp32_to_ordered_u32(vv);
          if ((k >> SHIFT_11_MID) == p22 &&
              static_cast<int>(k & 0x3ffu) > tlow) {
            int p = atomicAdd(&s_out_pos, 1);
            if (p < topk) out_row[p] = col + j;
          }
        }
      }
    }
  }
  __syncthreads();
  for (int idx4 = tid; idx4 < (n_surv << 4); idx4 += 256) {
    int col = (s_surv[idx4 >> 4] << 6) + ((idx4 & 15) << 2);
    for (int j = 0; j < 4; ++j) {
      if (col + j < vis) {
        float vv = row_logits[col + j];
        if (vv >= tlow_f && fp32_to_ordered_u32(vv) == full_k) {
          int p = atomicAdd(&s_out_pos, 1);
          if (p < topk) out_row[p] = col + j;
        }
      }
    }
  }
  if (tid == 0) meta[6] = 1;
}

}  // namespace

extern "C" {

int launch_wave64_radix_topk_decode(
    const void* logits_ptr, const void* seq_lens_ptr, void* out_idx_ptr,
    void* g_hist_ptr, void* g_meta_ptr, void* tie_keys_ptr, void* tie_idx_ptr,
    int64_t logits_stride, int64_t out_stride, int rows, int max_cols, int topk,
    int width, int next_n, int ctx_2d, int tie_cap, int num_sms, int skip_hist,
    mcStream_t stream) {
  if (rows <= 0 || max_cols <= 0 || topk <= 0 || width < topk || next_n <= 0) {
    return -1;
  }
  int target_ctas = (num_sms > 0 ? num_sms : 104) * 2;
  int parts = (target_ctas + rows - 1) / rows;
  int max_useful_parts = (max_cols + 4095) / 4096;
  if (parts > max_useful_parts) parts = max_useful_parts;
  if (parts > 32) parts = 32;
  if (parts < 1) parts = 1;

  dim3 grid_split(static_cast<unsigned int>(rows),
                  static_cast<unsigned int>(parts), 1);

  if (!skip_hist) {
    radix_topk_hist11_splitl_kernel<<<grid_split, 256, 0, stream>>>(
        reinterpret_cast<const float*>(logits_ptr),
        reinterpret_cast<const int32_t*>(seq_lens_ptr),
        reinterpret_cast<const int32_t*>(g_meta_ptr),
        reinterpret_cast<uint32_t*>(g_hist_ptr), logits_stride, rows, max_cols,
        topk, next_n, ctx_2d, 0);
  }

  radix_topk_scan11_kernel<<<rows, 256, 0, stream>>>(
      reinterpret_cast<uint32_t*>(g_hist_ptr),
      reinterpret_cast<const int32_t*>(seq_lens_ptr),
      reinterpret_cast<int32_t*>(g_meta_ptr), rows, max_cols, topk, next_n,
      ctx_2d, 0);

  radix_topk_filter_splitl_kernel<<<grid_split, 256, 0, stream>>>(
      reinterpret_cast<const float*>(logits_ptr),
      reinterpret_cast<int32_t*>(g_meta_ptr),
      reinterpret_cast<int32_t*>(out_idx_ptr),
      reinterpret_cast<uint32_t*>(tie_keys_ptr),
      reinterpret_cast<int32_t*>(tie_idx_ptr), logits_stride, out_stride, rows,
      topk, tie_cap, 0);

  radix_topk_refine_kernel<<<rows, 256, 0, stream>>>(
      reinterpret_cast<const float*>(logits_ptr),
      reinterpret_cast<const int32_t*>(g_meta_ptr),
      reinterpret_cast<int32_t*>(out_idx_ptr),
      reinterpret_cast<const uint32_t*>(tie_keys_ptr),
      reinterpret_cast<const int32_t*>(tie_idx_ptr), logits_stride, out_stride,
      rows, topk, width, tie_cap, 0);

  return (mcGetLastError() == mcSuccess) ? 0 : -2;
}

int launch_wave64_radix_topk_with_blkmax(
    const void* logits_ptr, const void* block_max_ptr, const void* seq_lens_ptr,
    void* out_idx_ptr, void* g_hist_ptr, void* g_meta_ptr, void* tie_keys_ptr,
    void* tie_idx_ptr, int64_t logits_stride, int64_t bmax_stride,
    int64_t out_stride, int rows, int max_cols, int topk, int width, int next_n,
    int ctx_2d, int tie_cap, int num_sms, mcStream_t stream) {
  if (rows <= 0 || max_cols <= 0 || topk <= 0 || width < topk || next_n <= 0 ||
      block_max_ptr == nullptr) {
    return -1;
  }

  blkmax_prune_exact_topk_kernel<<<rows, 256, 0, stream>>>(
      reinterpret_cast<const float*>(logits_ptr),
      reinterpret_cast<const float*>(block_max_ptr),
      reinterpret_cast<const int32_t*>(seq_lens_ptr),
      reinterpret_cast<int32_t*>(g_meta_ptr),
      reinterpret_cast<int32_t*>(out_idx_ptr), logits_stride, bmax_stride,
      out_stride, rows, max_cols, topk, width, next_n, ctx_2d);

  int target_ctas = (num_sms > 0 ? num_sms : 104) * 2;
  int parts = (target_ctas + rows - 1) / rows;
  int max_useful_parts = (max_cols + 4095) / 4096;
  if (parts > max_useful_parts) parts = max_useful_parts;
  if (parts > 32) parts = 32;
  if (parts < 1) parts = 1;
  dim3 grid_split(static_cast<unsigned int>(rows),
                  static_cast<unsigned int>(parts), 1);

  radix_topk_hist11_splitl_kernel<<<grid_split, 256, 0, stream>>>(
      reinterpret_cast<const float*>(logits_ptr),
      reinterpret_cast<const int32_t*>(seq_lens_ptr),
      reinterpret_cast<const int32_t*>(g_meta_ptr),
      reinterpret_cast<uint32_t*>(g_hist_ptr), logits_stride, rows, max_cols,
      topk, next_n, ctx_2d, 1);

  radix_topk_scan11_kernel<<<rows, 256, 0, stream>>>(
      reinterpret_cast<uint32_t*>(g_hist_ptr),
      reinterpret_cast<const int32_t*>(seq_lens_ptr),
      reinterpret_cast<int32_t*>(g_meta_ptr), rows, max_cols, topk, next_n,
      ctx_2d, 1);

  radix_topk_filter_splitl_kernel<<<grid_split, 256, 0, stream>>>(
      reinterpret_cast<const float*>(logits_ptr),
      reinterpret_cast<int32_t*>(g_meta_ptr),
      reinterpret_cast<int32_t*>(out_idx_ptr),
      reinterpret_cast<uint32_t*>(tie_keys_ptr),
      reinterpret_cast<int32_t*>(tie_idx_ptr), logits_stride, out_stride, rows,
      topk, tie_cap, 1);

  radix_topk_refine_kernel<<<rows, 256, 0, stream>>>(
      reinterpret_cast<const float*>(logits_ptr),
      reinterpret_cast<const int32_t*>(g_meta_ptr),
      reinterpret_cast<int32_t*>(out_idx_ptr),
      reinterpret_cast<const uint32_t*>(tie_keys_ptr),
      reinterpret_cast<const int32_t*>(tie_idx_ptr), logits_stride, out_stride,
      rows, topk, width, tie_cap, 1);

  return (mcGetLastError() == mcSuccess) ? 0 : -2;
}

}  // extern "C"
