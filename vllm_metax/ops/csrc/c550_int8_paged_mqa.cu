// SPDX-License-Identifier: Apache-2.0
// 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights
// Reserved.
//
// Native MetaX C550 (xcore1000 / wave64) INT8 Paged MQA Logits Kernel.
//
// Solves the MTP / speculative-decoding KV re-read bottleneck where DeepGEMM's
// maca_c int8_paged_mqa_logits caps next_n <= 2 and vLLM MACA's varlen path
// flattens all speculative tokens into next_n = 1 rows (re-reading the entire
// 250K-480K indexer KV cache 4x-5x per request).
//
// Supports BOTH:
//   1. Varlen indices-grouped mode (q [M, 1, H, 128] + indices [M]):
//      On-device coalesces consecutive valid rows sharing the same request id
//      (up to MAX_GRP_N = 5 rows per group) with ZERO host sync — natively
//      compatible with FULL_DECODE_ONLY CUDAGraph capture & dynamic-k replay!
//   2. Direct 4D mode (q [B, next_n, H, 128], indices == nullptr):
//      Drop-in DeepGEMM-compatible API for standalone reuse across all DSA
//      models (Sage-S2.1, GLM-5.1/5.2/5.3, DeepSeek-V3.2/V4/V4.1).
//
// Hardware design ("One-Page-Per-Wave, Multi-KV-Tile MMA Reuse"):
//   - Each wave64 owns one 32- or 64-token KV page per iteration, loading all
//     tokens into b_frag[KV_TILES][8] via a wave-private 2.1 KB stride-33 LDS
//     buffer (0-way bank conflicts, zero cross-wave __syncthreads() in KV page
//     loop).
//   - Group Q is staged once per request group into stride-33 s_q.
//   - Computes 4 independent 16x16x16 INT8 MMAs (__builtin_mxc_mma_16x16x16i8)
//     per Q fragment + packed FLOAT2 __builtin_mxc_pk_fma_f32 epilogue.
//   - Safety: zero spin-waits, zero cross-CTA synchronization.

#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>

#include <cmath>
#include <cstdint>

namespace {

using i32x4 = __NATIVE_VECTOR__(4, int32_t);
using f32x2 = __NATIVE_VECTOR__(2, float);

constexpr int STRIDE_I32 =
    33;  // Odd stride -> 0-way bank conflict on write & read
constexpr int MAX_GRPS = 256;  // Max coalesced request groups (covers M <= 256)
constexpr int MAX_GRP_N =
    5;  // Supports up to MTP k=4 (next_n=5) in one KV pass

__device__ __forceinline__ i32x4 mma_16x16x16_i8(int32_t q_frag, int32_t k_frag,
                                                 i32x4 acc) {
#if defined(__MACA_ARCH__) && __MACA_ARCH__ < 1500
  return __builtin_mxc_mma_16x16x16i8(q_frag, k_frag, acc);
#else
  (void)q_frag;
  (void)k_frag;
  return acc;
#endif
}

__device__ __forceinline__ f32x2 pk_fma(f32x2 a, f32x2 b, f32x2 c) {
#if defined(__MACA_ARCH__)
  return __builtin_mxc_pk_fma_f32(a, b, c);
#else
  return f32x2{a[0] * b[0] + c[0], a[1] * b[1] + c[1]};
#endif
}

template <int NUM_HEADS, int WAVES_PER_CTA, int BLOCK_KV>
__global__
__launch_bounds__(WAVES_PER_CTA * 64) void fast_int8_paged_mqa_logits_v4_kernel(
    const int8_t* __restrict__ q_ptr,         // [B * next_n, H, 128] contiguous
    const int8_t* __restrict__ kv_cache_ptr,  // [num_blocks, BLOCK_KV, 1, 132]
    const float* __restrict__ weights_ptr,    // [B * next_n, H]
    const int32_t* __restrict__ context_lens,  // [M] / [B, next_n] / [B]
    const int32_t* __restrict__ block_table,  // [B, max_blks] (or [M, max_blks]
                                              // in varlen)
    const int32_t* __restrict__ req_indices,  // [M] optional request id per row
                                              // (varlen)
    float* __restrict__ logits_ptr,           // [B * next_n, max_context_len]
    int B, int next_n, int num_kv_blocks, int bt_cols, int bt_stride_0,
    int weights_stride_0, int64_t kv_stride_0_bytes, int max_context_len,
    int ctx_2d, int clean_logits) {
  static_assert(NUM_HEADS == 32 || NUM_HEADS == 64,
                "NUM_HEADS must be 32 or 64");
  static_assert(BLOCK_KV == 32 || BLOCK_KV == 64, "BLOCK_KV must be 32 or 64");
  constexpr int KV_TILES = BLOCK_KV / 16;
  constexpr int H_TILES = NUM_HEADS / 16;
  constexpr int THREADS = WAVES_PER_CTA * 64;

  const int tid = threadIdx.x;
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int g = lane >> 4;  // 0..3
  const int r = lane & 15;  // 0..15

  const int cta_id = blockIdx.x;
  const int num_ctas = gridDim.x;

  // Shared memory layout:
  //   H=32, W=4: 21120 + 640 + 8448 + 2320 = 32,528 B (2 CTAs/AP = 8 waves/AP)
  //   H=64, W=8: 42240 + 1280 + 16896 + 2320 = 62,736 B (1 CTA/AP = 8 waves/AP)
  __shared__ int32_t s_q[MAX_GRP_N * NUM_HEADS][STRIDE_I32];
  __shared__ float s_w[MAX_GRP_N][NUM_HEADS];
  __shared__ int32_t s_k[WAVES_PER_CTA][16][STRIDE_I32];

  __shared__ int16_t s_grp_qstart[MAX_GRPS];
  __shared__ int16_t s_grp_btrow[MAX_GRPS];
  __shared__ int8_t s_grp_len[MAX_GRPS];
  __shared__ int32_t s_grp_cap[MAX_GRPS];
  __shared__ int32_t s_num_grps;
  __shared__ int32_t s_total_cta_groups;

  // Step 0: On-device request grouping & balanced CTA-group counting (tid == 0)
  if (tid == 0) {
    int num_grps = 0;
    int total_cg = 0;
    const int total_rows = B * next_n;

    if (req_indices != nullptr && next_n == 1) {
      // Varlen mode: coalesce consecutive valid rows with equal
      // req_indices[row] into groups of up to MAX_GRP_N rows so each request's
      // KV is read once!
      int row = 0;
      while (row < total_rows && num_grps < MAX_GRPS) {
        int cl0 = context_lens[row];
        if (cl0 > max_context_len) cl0 = max_context_len;
        if (cl0 <= 0) {
          ++row;
          continue;
        }
        const int32_t req_id = req_indices[row];
        int grp_n = 1;
        int cap = cl0;
        while (row + grp_n < total_rows && grp_n < MAX_GRP_N) {
          if (req_indices[row + grp_n] != req_id) break;
          int cl = context_lens[row + grp_n];
          if (cl > max_context_len) cl = max_context_len;
          if (cl <= 0) break;
          if (cl > cap) cap = cl;
          ++grp_n;
        }
        s_grp_qstart[num_grps] = static_cast<int16_t>(row);
        s_grp_btrow[num_grps] = static_cast<int16_t>(row);
        s_grp_len[num_grps] = static_cast<int8_t>(grp_n);
        s_grp_cap[num_grps] = cap;
        int nb = (cap + BLOCK_KV - 1) / BLOCK_KV;
        total_cg += (nb + WAVES_PER_CTA - 1) / WAVES_PER_CTA;
        ++num_grps;
        row += grp_n;
      }
    } else {
      // Direct 4D mode: q [B, next_n, H, 128], block_table [B, max_blks]
      for (int b = 0; b < B && num_grps < MAX_GRPS; ++b) {
        for (int off = 0; off < next_n && num_grps < MAX_GRPS;
             off += MAX_GRP_N) {
          int grp_n = next_n - off;
          if (grp_n > MAX_GRP_N) grp_n = MAX_GRP_N;
          int cap = 0;
          if (ctx_2d) {
            for (int j = 0; j < grp_n; ++j) {
              int cl = context_lens[b * next_n + off + j];
              if (cl > max_context_len) cl = max_context_len;
              if (cl > cap) cap = cl;
            }
          } else {
            int cl = context_lens[b] - (next_n - 1 - (off + grp_n - 1));
            if (cl > max_context_len) cl = max_context_len;
            cap = cl;
          }
          if (cap <= 0) continue;
          s_grp_qstart[num_grps] = static_cast<int16_t>(b * next_n + off);
          s_grp_btrow[num_grps] = static_cast<int16_t>(b);
          s_grp_len[num_grps] = static_cast<int8_t>(grp_n);
          s_grp_cap[num_grps] = cap;
          int nb = (cap + BLOCK_KV - 1) / BLOCK_KV;
          total_cg += (nb + WAVES_PER_CTA - 1) / WAVES_PER_CTA;
          ++num_grps;
        }
      }
    }
    s_num_grps = num_grps;
    s_total_cta_groups = total_cg;
  }
  __syncthreads();

  const int num_grps = s_num_grps;
  const int total_cg = s_total_cta_groups;
  if (total_cg <= 0 || num_grps <= 0) return;

  // Balanced static partition of CTA-groups across num_ctas
  const int base_g = total_cg / num_ctas;
  const int rem_g = total_cg - base_g * num_ctas;
  const int cg_start = cta_id * base_g + (cta_id < rem_g ? cta_id : rem_g);
  const int cg_cnt = base_g + (cta_id < rem_g ? 1 : 0);
  if (cg_cnt == 0) return;

  // Locate starting (cur_g, cur_cg_in_g)
  int cur_g = 0;
  int cur_cg = cg_start;
  int cur_nb = 0;
  int cur_ng = 0;
  while (cur_g < num_grps) {
    int cap = s_grp_cap[cur_g];
    int nb = (cap + BLOCK_KV - 1) / BLOCK_KV;
    int ng = (nb + WAVES_PER_CTA - 1) / WAVES_PER_CTA;
    if (cur_cg < ng) {
      cur_nb = nb;
      cur_ng = ng;
      break;
    }
    cur_cg -= ng;
    ++cur_g;
  }

  const int k_ld_row = lane >> 2;      // 0..15
  const int k_ld_c4 = (lane & 3) * 8;  // 0, 8, 16, 24

  int loaded_g = -1;
  int cur_qstart = 0;
  int cur_btrow = 0;
  int cur_grp_n = 0;
  int32_t q_limits[MAX_GRP_N];

  for (int gi = 0; gi < cg_cnt; ++gi) {
    while (cur_cg >= cur_ng && cur_g < num_grps) {
      cur_cg -= cur_ng;
      ++cur_g;
      if (cur_g < num_grps) {
        int cap = s_grp_cap[cur_g];
        cur_nb = (cap + BLOCK_KV - 1) / BLOCK_KV;
        cur_ng = (cur_nb + WAVES_PER_CTA - 1) / WAVES_PER_CTA;
      }
    }
    if (cur_g >= num_grps) break;

    // Stage group Q & weights ONCE per request group (ONLY cross-wave sync in
    // kernel!)
    if (cur_g != loaded_g) {
      if (loaded_g >= 0) __syncthreads();
      loaded_g = cur_g;
      cur_qstart = static_cast<int>(s_grp_qstart[cur_g]);
      cur_btrow = static_cast<int>(s_grp_btrow[cur_g]);
      cur_grp_n = static_cast<int>(s_grp_len[cur_g]);

      for (int n = 0; n < cur_grp_n; ++n) {
        int cl;
        if (req_indices != nullptr && next_n == 1) {
          cl = context_lens[cur_qstart + n];
        } else if (ctx_2d) {
          cl = context_lens[cur_qstart + n];
        } else {
          int local_n = (cur_qstart + n) - cur_btrow * next_n;
          cl = context_lens[cur_btrow] - (next_n - 1 - local_n);
        }
        if (cl > max_context_len) cl = max_context_len;
        q_limits[n] = cl - 1;
      }

      // Coalesced uint4 load of Q[cur_qstart .. cur_qstart + cur_grp_n - 1]
      // into s_q
      const int total_q_u4 = cur_grp_n * NUM_HEADS * 8;
      const uint4* q_u4 = reinterpret_cast<const uint4*>(
          q_ptr + static_cast<int64_t>(cur_qstart) * NUM_HEADS * 128);
      for (int idx = tid; idx < total_q_u4; idx += THREADS) {
        int qrow = idx >> 3;
        int qcol = (idx & 7) * 4;
        uint4 v = q_u4[idx];
        s_q[qrow][qcol + 0] = static_cast<int32_t>(v.x);
        s_q[qrow][qcol + 1] = static_cast<int32_t>(v.y);
        s_q[qrow][qcol + 2] = static_cast<int32_t>(v.z);
        s_q[qrow][qcol + 3] = static_cast<int32_t>(v.w);
      }

      const int total_w = cur_grp_n * NUM_HEADS;
      for (int idx = tid; idx < total_w; idx += THREADS) {
        int n = idx / NUM_HEADS;
        int h = idx - n * NUM_HEADS;
        s_w[n][h] = weights_ptr[(cur_qstart + n) * weights_stride_0 + h];
      }
      __syncthreads();
    }

    // Each wave processes its own disjoint BLOCK_KV-token KV page (ZERO
    // cross-wave sync!)
    const int page_idx = cur_cg * WAVES_PER_CTA + wave_id;
    if (page_idx < cur_nb) {
      const int32_t phys_blk =
          (page_idx < bt_cols) ? block_table[cur_btrow * bt_stride_0 + page_idx]
                               : -1;
      const bool valid_blk = (phys_blk >= 0 && phys_blk < num_kv_blocks);
      const int tok_base = page_idx * BLOCK_KV;

      int32_t b_frag[KV_TILES][8];
      float ks[KV_TILES];

      if (valid_blk) {
        const int8_t* page_ptr =
            kv_cache_ptr + static_cast<int64_t>(phys_blk) * kv_stride_0_bytes;
        const uint4* kv_u4 = reinterpret_cast<const uint4*>(page_ptr);
        const float* scale_ptr =
            reinterpret_cast<const float*>(page_ptr + BLOCK_KV * 128);

        uint4 ld_lo[KV_TILES], ld_hi[KV_TILES];
#pragma unroll
        for (int t = 0; t < KV_TILES; ++t) {
          const int u4_base = (t * 16 + k_ld_row) * 8 + (lane & 3) * 2;
          ld_lo[t] = kv_u4[u4_base + 0];
          ld_hi[t] = kv_u4[u4_base + 1];
        }
#pragma unroll
        for (int t = 0; t < KV_TILES; ++t) {
          ks[t] = scale_ptr[t * 16 + r];
        }

#pragma unroll
        for (int t = 0; t < KV_TILES; ++t) {
          s_k[wave_id][k_ld_row][k_ld_c4 + 0] =
              static_cast<int32_t>(ld_lo[t].x);
          s_k[wave_id][k_ld_row][k_ld_c4 + 1] =
              static_cast<int32_t>(ld_lo[t].y);
          s_k[wave_id][k_ld_row][k_ld_c4 + 2] =
              static_cast<int32_t>(ld_lo[t].z);
          s_k[wave_id][k_ld_row][k_ld_c4 + 3] =
              static_cast<int32_t>(ld_lo[t].w);
          s_k[wave_id][k_ld_row][k_ld_c4 + 4] =
              static_cast<int32_t>(ld_hi[t].x);
          s_k[wave_id][k_ld_row][k_ld_c4 + 5] =
              static_cast<int32_t>(ld_hi[t].y);
          s_k[wave_id][k_ld_row][k_ld_c4 + 6] =
              static_cast<int32_t>(ld_hi[t].z);
          s_k[wave_id][k_ld_row][k_ld_c4 + 7] =
              static_cast<int32_t>(ld_hi[t].w);
          __syncwarp(0xffffffffffffffffULL);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            b_frag[t][k] = s_k[wave_id][r][k * 4 + g];
          }
          __syncwarp(0xffffffffffffffffULL);
        }
      } else {
#pragma unroll
        for (int t = 0; t < KV_TILES; ++t) {
          ks[t] = 0.0f;
#pragma unroll
          for (int k = 0; k < 8; ++k) b_frag[t][k] = 0;
        }
      }

      // Score all cur_grp_n query rows in this group against the same KV page!
      for (int n = 0; n < cur_grp_n; ++n) {
        f32x2 sum_lo = {0.0f, 0.0f};
        f32x2 sum_hi = {0.0f, 0.0f};

#pragma unroll
        for (int ht = 0; ht < H_TILES; ++ht) {
          const int qrow = n * NUM_HEADS + ht * 16 + r;
          int32_t a_frag[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            a_frag[k] = s_q[qrow][k * 4 + g];
          }

          i32x4 acc0 = {0, 0, 0, 0};
          i32x4 acc1 = {0, 0, 0, 0};
          i32x4 acc2 = {0, 0, 0, 0};
          i32x4 acc3 = {0, 0, 0, 0};

#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int32_t af = a_frag[k];
            acc0 = mma_16x16x16_i8(af, b_frag[0][k], acc0);
            acc1 = mma_16x16x16_i8(af, b_frag[1][k], acc1);
            if constexpr (KV_TILES == 4) {
              acc2 = mma_16x16x16_i8(af, b_frag[2][k], acc2);
              acc3 = mma_16x16x16_i8(af, b_frag[3][k], acc3);
            }
          }

          const float4 wv =
              *reinterpret_cast<const float4*>(&s_w[n][ht * 16 + g * 4]);
          const float w_arr[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float we = w_arr[e];
            f32x2 wp = {we, we};
            f32x2 r_lo = {
                static_cast<float>(acc0[e] > 0 ? acc0[e] : 0),
                static_cast<float>(acc1[e] > 0 ? acc1[e] : 0),
            };
            sum_lo = pk_fma(r_lo, wp, sum_lo);
            if constexpr (KV_TILES == 4) {
              f32x2 r_hi = {
                  static_cast<float>(acc2[e] > 0 ? acc2[e] : 0),
                  static_cast<float>(acc3[e] > 0 ? acc3[e] : 0),
              };
              sum_hi = pk_fma(r_hi, wp, sum_hi);
            }
          }
        }

        float v0 = sum_lo[0], v1 = sum_lo[1];
        v0 += __shfl_xor_sync(0xffffffffffffffffULL, v0, 16);
        v1 += __shfl_xor_sync(0xffffffffffffffffULL, v1, 16);
        v0 += __shfl_xor_sync(0xffffffffffffffffULL, v0, 32);
        v1 += __shfl_xor_sync(0xffffffffffffffffULL, v1, 32);

        float v2 = 0.0f, v3 = 0.0f;
        if constexpr (KV_TILES == 4) {
          v2 = sum_hi[0];
          v3 = sum_hi[1];
          v2 += __shfl_xor_sync(0xffffffffffffffffULL, v2, 16);
          v3 += __shfl_xor_sync(0xffffffffffffffffULL, v3, 16);
          v2 += __shfl_xor_sync(0xffffffffffffffffULL, v2, 32);
          v3 += __shfl_xor_sync(0xffffffffffffffffULL, v3, 32);
        }

        if (g == 0) {
          float* dst = logits_ptr +
                       static_cast<int64_t>(cur_qstart + n) * max_context_len +
                       tok_base;
          const int qlim = q_limits[n];
          const int t0 = tok_base + 0 + r;
          const int t1 = tok_base + 16 + r;
          if constexpr (KV_TILES == 4) {
            const int t2 = tok_base + 32 + r;
            const int t3 = tok_base + 48 + r;
            if (valid_blk && t3 <= qlim && t3 < max_context_len) {
              dst[0 + r] = v0 * ks[0];
              dst[16 + r] = v1 * ks[1];
              dst[32 + r] = v2 * ks[2];
              dst[48 + r] = v3 * ks[3];
            } else {
              if (t0 < max_context_len) {
                if (valid_blk && t0 <= qlim)
                  dst[0 + r] = v0 * ks[0];
                else if (clean_logits)
                  dst[0 + r] = -INFINITY;
              }
              if (t1 < max_context_len) {
                if (valid_blk && t1 <= qlim)
                  dst[16 + r] = v1 * ks[1];
                else if (clean_logits)
                  dst[16 + r] = -INFINITY;
              }
              if (t2 < max_context_len) {
                if (valid_blk && t2 <= qlim)
                  dst[32 + r] = v2 * ks[2];
                else if (clean_logits)
                  dst[32 + r] = -INFINITY;
              }
              if (t3 < max_context_len) {
                if (valid_blk && t3 <= qlim)
                  dst[48 + r] = v3 * ks[3];
                else if (clean_logits)
                  dst[48 + r] = -INFINITY;
              }
            }
          } else {
            if (valid_blk && t1 <= qlim && t1 < max_context_len) {
              dst[0 + r] = v0 * ks[0];
              dst[16 + r] = v1 * ks[1];
            } else {
              if (t0 < max_context_len) {
                if (valid_blk && t0 <= qlim)
                  dst[0 + r] = v0 * ks[0];
                else if (clean_logits)
                  dst[0 + r] = -INFINITY;
              }
              if (t1 < max_context_len) {
                if (valid_blk && t1 <= qlim)
                  dst[16 + r] = v1 * ks[1];
                else if (clean_logits)
                  dst[16 + r] = -INFINITY;
              }
            }
          }
        }
      }
    }

    ++cur_cg;
  }
}

}  // namespace

extern "C" {

int launch_fast_int8_paged_mqa_logits_v4_bs(
    const void* q_ptr, const void* kv_cache_ptr, const void* weights_ptr,
    const void* context_lens, const void* block_table, const void* req_indices,
    void* logits_ptr, int B, int next_n, int num_heads, int num_kv_blocks,
    int block_kv, int bt_cols, int bt_stride_0, int weights_stride_0,
    int64_t kv_stride_0_bytes, int max_context_len, int ctx_2d,
    int clean_logits, int num_sms, mcStream_t stream) {
  if (B <= 0 || next_n <= 0 || num_sms <= 0 || max_context_len <= 0 ||
      bt_cols < 0)
    return -1;
  if (block_kv != 32 && block_kv != 64) return -4;

  const auto* q = reinterpret_cast<const int8_t*>(q_ptr);
  const auto* kv = reinterpret_cast<const int8_t*>(kv_cache_ptr);
  const auto* w = reinterpret_cast<const float*>(weights_ptr);
  const auto* cl = reinterpret_cast<const int32_t*>(context_lens);
  const auto* bt = reinterpret_cast<const int32_t*>(block_table);
  const auto* ri = reinterpret_cast<const int32_t*>(req_indices);
  auto* lo = reinterpret_cast<float*>(logits_ptr);

  if (num_heads == 32) {
    // 4 waves/CTA x 2 CTAs/AP = 8 waves/AP (32.5 KB LDS <= 64 KB / 2)
    const int num_ctas = num_sms * 2;
    if (block_kv == 64) {
      fast_int8_paged_mqa_logits_v4_kernel<32, 4, 64>
          <<<num_ctas, 256, 0, stream>>>(q, kv, w, cl, bt, ri, lo, B, next_n,
                                         num_kv_blocks, bt_cols, bt_stride_0,
                                         weights_stride_0, kv_stride_0_bytes,
                                         max_context_len, ctx_2d, clean_logits);
    } else {
      fast_int8_paged_mqa_logits_v4_kernel<32, 4, 32>
          <<<num_ctas, 256, 0, stream>>>(q, kv, w, cl, bt, ri, lo, B, next_n,
                                         num_kv_blocks, bt_cols, bt_stride_0,
                                         weights_stride_0, kv_stride_0_bytes,
                                         max_context_len, ctx_2d, clean_logits);
    }
  } else if (num_heads == 64) {
    // 8 waves/CTA x 1 CTA/AP = 8 waves/AP (62.7 KB LDS <= 64 KB)
    const int num_ctas = num_sms;
    if (block_kv == 64) {
      fast_int8_paged_mqa_logits_v4_kernel<64, 8, 64>
          <<<num_ctas, 512, 0, stream>>>(q, kv, w, cl, bt, ri, lo, B, next_n,
                                         num_kv_blocks, bt_cols, bt_stride_0,
                                         weights_stride_0, kv_stride_0_bytes,
                                         max_context_len, ctx_2d, clean_logits);
    } else {
      fast_int8_paged_mqa_logits_v4_kernel<64, 8, 32>
          <<<num_ctas, 512, 0, stream>>>(q, kv, w, cl, bt, ri, lo, B, next_n,
                                         num_kv_blocks, bt_cols, bt_stride_0,
                                         weights_stride_0, kv_stride_0_bytes,
                                         max_context_len, ctx_2d, clean_logits);
    }
  } else {
    return -2;
  }
  return (mcGetLastError() == mcSuccess) ? 0 : -3;
}

int launch_fast_int8_paged_mqa_logits_v4(
    const void* q_ptr, const void* kv_cache_ptr, const void* weights_ptr,
    const void* context_lens, const void* block_table, const void* req_indices,
    void* logits_ptr, int B, int next_n, int num_heads, int num_kv_blocks,
    int bt_stride_0, int weights_stride_0, int64_t kv_stride_0_bytes,
    int max_context_len, int ctx_2d, int clean_logits, int num_sms,
    mcStream_t stream) {
  return launch_fast_int8_paged_mqa_logits_v4_bs(
      q_ptr, kv_cache_ptr, weights_ptr, context_lens, block_table, req_indices,
      logits_ptr, B, next_n, num_heads, num_kv_blocks, 64, bt_stride_0,
      bt_stride_0, weights_stride_0, kv_stride_0_bytes, max_context_len, ctx_2d,
      clean_logits, num_sms, stream);
}

}  // extern "C"
