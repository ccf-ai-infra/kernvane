// SPDX-License-Identifier: Apache-2.0
// 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights
// Reserved.
//
// MetaX C550 Native MX-GQA-K8V4 Paged KV Cache Kernels:
//   - Key:   per-32 symmetric INT8 + BF16 scale (resists post-RoPE K outliers)
//   - Value: per-32 symmetric INT4 + BF16 scale (SWAR 4-op nibble unpack)
//   - Slot:  208 B (D=128) / 416 B (D=256), 16B aligned -> 2.46x vs BF16 HBM
//
// Kernels:
//   1. mx_gqa_k8v4_write_kernel        : online K8 + V4 quantization & scatter
//   2. mx_gqa_k8v4_dequant_kv_kernel   : gather & dequant cached KV to BF16
//   3. mx_gqa_k8v4_paged_decode_kernel : 16-lane sub-warp Split-K FlashDecoding
//   4. mx_gqa_k8v4_reduce_splits_kernel: log-sum-exp Split-K reduction
//
// Zero unbounded device spin-waits; all loops bounded by seq_len / num_splits.

#include <cmath>
#include <cstdint>

#include "arch.cuh"
#include "kv_quant_atom.cuh"
#include "mma_atom.cuh"

#if defined(__MACACC__)
using kkStream_t = mcStream_t;
static inline int kk_last_error() { return static_cast<int>(mcGetLastError()); }
#else
using kkStream_t = cudaStream_t;
static inline int kk_last_error() { return static_cast<int>(cudaGetLastError()); }
#endif

namespace kernvane_kernels {

namespace {

template <int HEAD_DIM>
__global__ void mx_gqa_k8v4_write_kernel(
    const short* __restrict__ key_in,      // [T, H_kv, D] (strided)
    const short* __restrict__ val_in,      // [T, H_kv, D] (strided)
    uint8_t* __restrict__ kv_cache,        // [num_blocks, block_size, H_kv, slot_bytes]
    const int64_t* __restrict__ slot_mapping,
    int num_tokens,
    int num_kv_heads,
    int64_t k_stride_t,
    int64_t k_stride_h,
    int64_t v_stride_t,
    int64_t v_stride_h,
    int64_t total_slots,
    int64_t block_size,
    int64_t cache_stride_block,
    int64_t cache_stride_slot,
    int64_t cache_stride_head) {
  using Layout = MxGqaK8V4Layout<HEAD_DIM>;

  const int tok = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int d = threadIdx.x;
  if (tok >= num_tokens || kv_h >= num_kv_heads || d >= HEAD_DIM) return;

  const int64_t slot = slot_mapping[tok];
  if (slot < 0 || slot >= total_slots) return;

  const int64_t blk = slot / block_size;
  const int64_t off = slot - blk * block_size;
  uint8_t* dst = kv_cache + blk * cache_stride_block + off * cache_stride_slot +
                 static_cast<int64_t>(kv_h) * cache_stride_head;

  const int g = d >> 5;
  const int lane32 = d & 31;

  // 1. Key: per-32 symmetric INT8 + BF16 scale
  const float kf = bf16_bits_to_float(
      key_in[static_cast<int64_t>(tok) * k_stride_t +
             static_cast<int64_t>(kv_h) * k_stride_h + d]);
  float k_amax = fabsf(kf);
#pragma unroll
  for (int delta = 16; delta >= 1; delta >>= 1) {
    k_amax = fmaxf(k_amax, __shfl_xor_sync(KK_FULL_WAVE_MASK, k_amax, delta));
  }
  const short k_sc_bits = float_to_bf16_bits(fmaxf(k_amax, 1e-6f) * (1.0f / 127.0f));
  const float k_sc = bf16_bits_to_float(k_sc_bits);
  const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
  int kq = static_cast<int>(rintf(kf * k_inv));
  kq = (kq < -127) ? -127 : ((kq > 127) ? 127 : kq);
  reinterpret_cast<int8_t*>(dst + Layout::kKeyOffset)[d] =
      static_cast<int8_t>(kq);
  if (lane32 == 0) {
    reinterpret_cast<short*>(dst + Layout::kKeyScaleOffset)[g] = k_sc_bits;
  }

  // 2. Value: per-32 symmetric INT4 + BF16 scale
  const float vf = bf16_bits_to_float(
      val_in[static_cast<int64_t>(tok) * v_stride_t +
             static_cast<int64_t>(kv_h) * v_stride_h + d]);
  float v_amax = fabsf(vf);
#pragma unroll
  for (int delta = 16; delta >= 1; delta >>= 1) {
    v_amax = fmaxf(v_amax, __shfl_xor_sync(KK_FULL_WAVE_MASK, v_amax, delta));
  }
  const short v_sc_bits = float_to_bf16_bits(fmaxf(v_amax, 1e-6f) * (1.0f / 7.0f));
  const float v_sc = bf16_bits_to_float(v_sc_bits);
  const float v_inv = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;
  int vq = static_cast<int>(rintf(vf * v_inv));
  vq = (vq < -7) ? -7 : ((vq > 7) ? 7 : vq);
  const int vq_partner = __shfl_xor_sync(KK_FULL_WAVE_MASK, vq, 1);
  if ((d & 1) == 0) {
    dst[Layout::kValOffset + (d >> 1)] = pack_int4x2_sym(
        static_cast<int8_t>(vq), static_cast<int8_t>(vq_partner));
  }
  if (lane32 == 0) {
    reinterpret_cast<short*>(dst + Layout::kValScaleOffset)[g] = v_sc_bits;
  }
}

template <int HEAD_DIM>
__global__ void mx_gqa_k8v4_dequant_kv_kernel(
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cu_seqlens_k,
    short* __restrict__ k_out,  // [total_k, H_kv, D] contiguous BF16
    short* __restrict__ v_out,  // [total_k, H_kv, D] contiguous BF16
    int num_reqs,
    int total_k,
    int num_kv_heads,
    int block_table_stride,
    int block_size,
    int64_t cache_stride_block,
    int64_t cache_stride_slot,
    int64_t cache_stride_head) {
  using Layout = MxGqaK8V4Layout<HEAD_DIM>;

  const int tok = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int d = threadIdx.x;
  if (tok >= total_k || kv_h >= num_kv_heads || d >= HEAD_DIM) return;

  // Binary search request index in cu_seqlens_k[0..num_reqs]
  int lo = 0;
  int hi = num_reqs;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (cu_seqlens_k[mid] <= tok) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const int req_id = lo;
  const int pos = tok - cu_seqlens_k[req_id];
  const int blk_idx = pos / block_size;
  const int blk_off = pos - blk_idx * block_size;
  const int blk_id = block_table[req_id * block_table_stride + blk_idx];

  const uint8_t* src = kv_cache +
                       static_cast<int64_t>(blk_id) * cache_stride_block +
                       static_cast<int64_t>(blk_off) * cache_stride_slot +
                       static_cast<int64_t>(kv_h) * cache_stride_head;

  const int g = d >> 5;
  const float k_sc =
      bf16_bits_to_float(reinterpret_cast<const short*>(src + Layout::kKeyScaleOffset)[g]);
  const float v_sc =
      bf16_bits_to_float(reinterpret_cast<const short*>(src + Layout::kValScaleOffset)[g]);

  const int8_t kq = reinterpret_cast<const int8_t*>(src + Layout::kKeyOffset)[d];
  const uint8_t v_byte = src[Layout::kValOffset + (d >> 1)];
  const int32_t vq = sign_extend_nibble(static_cast<uint32_t>(v_byte), (d & 1) * 4);

  const int64_t out_off =
      (static_cast<int64_t>(tok) * num_kv_heads + kv_h) * HEAD_DIM + d;
  k_out[out_off] = float_to_bf16_bits(static_cast<float>(kq) * k_sc);
  v_out[out_off] = float_to_bf16_bits(static_cast<float>(vq) * v_sc);
}

// Helper: unpack 4 signed int8 bytes from uint32 into 4 floats
__device__ __forceinline__ void unpack_i8x4_to_f32(uint32_t w, float out[4]) {
  out[0] = static_cast<float>(static_cast<int8_t>(w & 0xFFu));
  out[1] = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu));
  out[2] = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu));
  out[3] = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu));
}

// ---------------------------------------------------------------------------
// Kernel 3a: Hybrid INT8-MMA (Q@K^T) + BF16-MMA (P@V) TensorCore FlashDecoding
//            for HEAD_DIM == 128 (4 independent Wave64s, 0 CTA barriers in loop,
//            handles up to G_TILE=16 query heads per KV head in ONE pass!).
// ---------------------------------------------------------------------------
template <bool DIRECT_OUT>
__global__ void __launch_bounds__(256) mx_gqa_k8v4_paged_decode_mma128_kernel(
    const short* __restrict__ q_in,            // [num_q, H_q, 128] BF16 (strided)
    const uint8_t* __restrict__ kv_cache,      // [num_blocks, block_size, H_kv, 208]
    const int32_t* __restrict__ block_table,   // [num_reqs, max_blocks]
    const int32_t* __restrict__ seq_lens,      // [num_reqs]
    const int32_t* __restrict__ q_req_ids,     // optional [num_q]
    const int32_t* __restrict__ q_ctx_lens,    // optional [num_q]
    float* __restrict__ partial_o,             // [num_q, H_q, num_splits, 128]
    float* __restrict__ partial_lse,           // [num_q, H_q, num_splits]
    short* __restrict__ direct_out,            // [num_q, H_q, 128] BF16
    float softmax_scale,
    int num_q,
    int num_heads,
    int num_kv_heads,
    int num_g_tiles,
    int num_splits,
    int sliding_window,
    int block_table_stride,
    int block_size,
    int bs_shift,
    int64_t q_stride_q,
    int64_t q_stride_h,
    int64_t out_stride_q,
    int64_t out_stride_h,
    int64_t cache_stride_block,
    int64_t cache_stride_slot,
    int64_t cache_stride_head) {
  using Layout = MxGqaK8V4Layout<128>;
  using MmaI8 = MmaAtom_Wave64_16x16x16_I8;
  using MmaBf16 = MmaAtom_Wave64_16x16x16_BF16;

  constexpr int kGTile = 16;
  constexpr int kBN = 16;
  constexpr int kStr = 136;  // 128 + 8 pad -> zero bank conflicts on C550
  constexpr float kLog2E = 1.4426950408889634074f;
  const float sm_scale_log2 = softmax_scale * kLog2E;

  const int q_idx = blockIdx.x;
  const int kv_h = blockIdx.y / num_g_tiles;
  const int g_tile_idx = blockIdx.y - kv_h * num_g_tiles;
  const int split_id = blockIdx.z;

  const int G = num_heads / num_kv_heads;
  const int g_start = g_tile_idx * kGTile;
  const int g_count = (g_start + kGTile <= G) ? kGTile : (G - g_start);
  const int h_base = kv_h * G + g_start;

  const int tid = threadIdx.x;   // 0..255
  const int wid = tid >> 6;      // 0..3 (independent Wave64 over 16-tok tiles!)
  const int lane = tid & 63;     // 0..63
  const int row = lane & 15;     // 0..15 (query head g in Q/S/P/O; tok/d in K/V)
  const int grp = lane >> 4;     // 0..3
  const int n0 = grp * 4;
  const int q_d_base = grp * 4;

  const bool valid_h = (row < g_count);
  const int h_global = h_base + row;

  const int req_idx = (q_req_ids != nullptr) ? q_req_ids[q_idx] : q_idx;
  const int seq_len = (q_ctx_lens != nullptr) ? q_ctx_lens[q_idx] : seq_lens[req_idx];

  // Empty / padded sequence fast exit
  if (seq_len <= 0) {
    if (wid == 0 && valid_h) {
      if constexpr (DIRECT_OUT) {
        short* dst = direct_out + static_cast<int64_t>(q_idx) * out_stride_q +
                     static_cast<int64_t>(h_global) * out_stride_h;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
          *reinterpret_cast<uint2*>(dst + dt * 16 + grp * 4) = make_uint2(0u, 0u);
        }
      } else if (grp == 0) {
        partial_lse[(static_cast<int64_t>(q_idx) * num_heads + h_global) * num_splits +
                    split_id] = -INFINITY;
      }
    }
    return;
  }

  const int win_start =
      (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
  const int active_len = seq_len - win_start;
  const int raw_tps = (active_len + num_splits - 1) / num_splits;
  const int tps = ((raw_tps + 63) / 64) * 64;
  const int t_start = win_start + split_id * tps;
  const int t_end = (t_start + tps < seq_len) ? (t_start + tps) : seq_len;

  if (t_start >= t_end) {
    if (wid == 0 && valid_h) {
      if constexpr (DIRECT_OUT) {
        short* dst = direct_out + static_cast<int64_t>(q_idx) * out_stride_q +
                     static_cast<int64_t>(h_global) * out_stride_h;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
          *reinterpret_cast<uint2*>(dst + dt * 16 + grp * 4) = make_uint2(0u, 0u);
        }
      } else if (grp == 0) {
        partial_lse[(static_cast<int64_t>(q_idx) * num_heads + h_global) * num_splits +
                    split_id] = -INFINITY;
      }
    }
    return;
  }

  // Dynamically quantize Q [g_count, 128] to per-head INT8 once per wave
  int32_t q_i8[8];
  float q_scale_log2 = 0.0f;
  if (valid_h) {
    const short* q_h = q_in + static_cast<int64_t>(q_idx) * q_stride_q +
                       static_cast<int64_t>(h_global) * q_stride_h;
    float qmax = 0.0f;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const uint2 raw = *reinterpret_cast<const uint2*>(q_h + q_d_base + kt * 16);
      qmax = fmaxf(qmax, fabsf(bf16_bits_to_float(static_cast<short>(raw.x & 0xFFFFu))));
      qmax = fmaxf(qmax, fabsf(bf16_bits_to_float(static_cast<short>(raw.x >> 16))));
      qmax = fmaxf(qmax, fabsf(bf16_bits_to_float(static_cast<short>(raw.y & 0xFFFFu))));
      qmax = fmaxf(qmax, fabsf(bf16_bits_to_float(static_cast<short>(raw.y >> 16))));
    }
    qmax = fmaxf(qmax, __shfl_xor_sync(KK_FULL_WAVE_MASK, qmax, 16));
    qmax = fmaxf(qmax, __shfl_xor_sync(KK_FULL_WAVE_MASK, qmax, 32));
    q_scale_log2 = qmax * (1.0f / 127.0f) * sm_scale_log2;
    const float q_inv = (qmax > 0.0f) ? (127.0f / qmax) : 0.0f;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const uint2 raw = *reinterpret_cast<const uint2*>(q_h + q_d_base + kt * 16);
      q_i8[kt] = pack_i8x4(
          f32_to_i8_sat(bf16_bits_to_float(static_cast<short>(raw.x & 0xFFFFu)) * q_inv),
          f32_to_i8_sat(bf16_bits_to_float(static_cast<short>(raw.x >> 16)) * q_inv),
          f32_to_i8_sat(bf16_bits_to_float(static_cast<short>(raw.y & 0xFFFFu)) * q_inv),
          f32_to_i8_sat(bf16_bits_to_float(static_cast<short>(raw.y >> 16)) * q_inv));
    }
  } else {
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) q_i8[kt] = 0;
  }

  // Per-wave private SMEM (19.9 KB total/CTA -> 0 CTA barriers inside KV loop!)
  // Epilogue reuses the same SMEM via union (0 extra bytes).
  union SharedBuf {
    struct {
      int8_t k_i8[4][kBN][kStr];
      int8_t v_i8[4][kBN][kStr];
      float k_sc[4][4][kBN + 4];
      float v_sc[4][4][kBN + 4];
    } kv;
    struct {
      float red_m[4][kGTile];
      float red_l[4][kGTile];
      float red_o[4][kGTile][32];  // 2 dt tiles (32 dims) per reduction pass
    } ep;
  };
  __shared__ SharedBuf smem;

  f32x4 o_acc[8];
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    o_acc[dt] = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
  }
  float m_max = -1e30f;
  float l_sum = 0.0f;

  // Per-wave coalesced loader: 64 lanes = 16 tokens x 4 groups (32 dims each!)
  const int r_ld = lane >> 2;  // 0..15 (token in tile)
  const int c_ld = lane & 3;   // 0..3  (32-dim group)
  const int bs_mask = block_size - 1;
  const int32_t* bt_row = block_table + static_cast<int64_t>(req_idx) * block_table_stride;
  const int64_t head_base_off = static_cast<int64_t>(kv_h) * cache_stride_head;

  auto prefetch_tok_group = [&](int t_base, uint4& k0, uint4& k1, uint4& v0,
                                short& ksc, short& vsc) {
    const int t = t_base + r_ld;
    if (t < t_end) {
      const int blk_idx = (bs_shift >= 0) ? (t >> bs_shift) : (t / block_size);
      const int blk_off = (bs_shift >= 0) ? (t & bs_mask) : (t - blk_idx * block_size);
      const int blk_id = bt_row[blk_idx];
      const uint8_t* ptr = kv_cache +
                           static_cast<int64_t>(blk_id) * cache_stride_block +
                           static_cast<int64_t>(blk_off) * cache_stride_slot +
                           head_base_off;
      k0 = *reinterpret_cast<const uint4*>(ptr + Layout::kKeyOffset + c_ld * 32);
      k1 = *reinterpret_cast<const uint4*>(ptr + Layout::kKeyOffset + c_ld * 32 + 16);
      v0 = *reinterpret_cast<const uint4*>(ptr + Layout::kValOffset + c_ld * 16);
      ksc = reinterpret_cast<const short*>(ptr + Layout::kKeyScaleOffset)[c_ld];
      vsc = reinterpret_cast<const short*>(ptr + Layout::kValScaleOffset)[c_ld];
    } else {
      k0 = make_uint4(0u, 0u, 0u, 0u);
      k1 = make_uint4(0u, 0u, 0u, 0u);
      v0 = make_uint4(0u, 0u, 0u, 0u);
      ksc = 0;
      vsc = 0;
    }
  };

  const int wave_t0_init = t_start + wid * kBN;
  if (wave_t0_init < t_end) {
    uint4 cur_k0, cur_k1, cur_v0;
    short cur_ksc, cur_vsc;
    prefetch_tok_group(wave_t0_init, cur_k0, cur_k1, cur_v0, cur_ksc, cur_vsc);

    // ZERO __syncthreads() inside this loop: each Wave64 streams independently!
    for (int t0 = wave_t0_init; t0 < t_end; t0 += 4 * kBN) {
      // 1. Store K_i8 + SWAR-unpack V_i4 -> V_i8 + transposed scales into wave SMEM
      int8_t* dst_k = &smem.kv.k_i8[wid][r_ld][c_ld * 32];
      *reinterpret_cast<uint4*>(dst_k + 0) = cur_k0;
      *reinterpret_cast<uint4*>(dst_k + 16) = cur_k1;

      int8_t* dst_v = &smem.kv.v_i8[wid][r_ld][c_ld * 32];
      const uint2 vu0 = unpack_int4x8_to_i8x8_u2(cur_v0.x);
      const uint2 vu1 = unpack_int4x8_to_i8x8_u2(cur_v0.y);
      const uint2 vu2 = unpack_int4x8_to_i8x8_u2(cur_v0.z);
      const uint2 vu3 = unpack_int4x8_to_i8x8_u2(cur_v0.w);
      *reinterpret_cast<uint4*>(dst_v + 0) = make_uint4(vu0.x, vu0.y, vu1.x, vu1.y);
      *reinterpret_cast<uint4*>(dst_v + 16) = make_uint4(vu2.x, vu2.y, vu3.x, vu3.y);

      smem.kv.k_sc[wid][c_ld][r_ld] = bf16_bits_to_float(cur_ksc);
      smem.kv.v_sc[wid][c_ld][r_ld] = bf16_bits_to_float(cur_vsc);
      __syncwarp();

      // Software-pipeline NEXT tile's HBM reads while running 16 TensorCore MMAs!
      uint4 nxt_k0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 nxt_k1 = make_uint4(0u, 0u, 0u, 0u);
      uint4 nxt_v0 = make_uint4(0u, 0u, 0u, 0u);
      short nxt_ksc = 0, nxt_vsc = 0;
      if (t0 + 4 * kBN < t_end) {
        prefetch_tok_group(t0 + 4 * kBN, nxt_k0, nxt_k1, nxt_v0, nxt_ksc, nxt_vsc);
      }

      // 2. Hybrid INT8-MMA Q @ K^T (8 TensorCore MMA instructions for all G<=16 heads!)
      f32x4 s0 = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        i32x4 sg = i32x4{0, 0, 0, 0};
        const int32_t kb0 = *reinterpret_cast<const int32_t*>(
            &smem.kv.k_i8[wid][row][q_d_base + (g * 2 + 0) * 16]);
        sg = MmaI8::mma(kb0, q_i8[g * 2 + 0], sg);
        const int32_t kb1 = *reinterpret_cast<const int32_t*>(
            &smem.kv.k_i8[wid][row][q_d_base + (g * 2 + 1) * 16]);
        sg = MmaI8::mma(kb1, q_i8[g * 2 + 1], sg);
        const float4 scv = *reinterpret_cast<const float4*>(&smem.kv.k_sc[wid][g][n0]);
        s0[0] = fmaf(static_cast<float>(sg[0]), scv.x, s0[0]);
        s0[1] = fmaf(static_cast<float>(sg[1]), scv.y, s0[1]);
        s0[2] = fmaf(static_cast<float>(sg[2]), scv.z, s0[2]);
        s0[3] = fmaf(static_cast<float>(sg[3]), scv.w, s0[3]);
      }

      // 3. In-register Wave64 online softmax (2 shfl_xor, 0 SMEM, exp2f)
      const int valid_toks = (t_end - t0 < kBN) ? (t_end - t0) : kBN;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        s0[j] = (n0 + j < valid_toks) ? (s0[j] * q_scale_log2) : -1e30f;
      }
      float m_tile = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3]));
      m_tile = fmaxf(m_tile, __shfl_xor_sync(KK_FULL_WAVE_MASK, m_tile, 16));
      m_tile = fmaxf(m_tile, __shfl_xor_sync(KK_FULL_WAVE_MASK, m_tile, 32));

      const float m_new = fmaxf(m_max, m_tile);
      const float alpha = (m_max > -1e29f && m_new > -1e29f) ? exp2f(m_max - m_new) : 0.0f;
      float e0[4];
      e0[0] = (s0[0] > -1e29f) ? exp2f(s0[0] - m_new) : 0.0f;
      e0[1] = (s0[1] > -1e29f) ? exp2f(s0[1] - m_new) : 0.0f;
      e0[2] = (s0[2] > -1e29f) ? exp2f(s0[2] - m_new) : 0.0f;
      e0[3] = (s0[3] > -1e29f) ? exp2f(s0[3] - m_new) : 0.0f;

      float l_tile = (e0[0] + e0[1]) + (e0[2] + e0[3]);
      l_tile += __shfl_xor_sync(KK_FULL_WAVE_MASK, l_tile, 16);
      l_tile += __shfl_xor_sync(KK_FULL_WAVE_MASK, l_tile, 32);

      l_sum = fmaf(l_sum, alpha, l_tile);
      m_max = m_new;
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt][0] *= alpha;
        o_acc[dt][1] *= alpha;
        o_acc[dt][2] *= alpha;
        o_acc[dt][3] *= alpha;
      }

      // 4. BF16-MMA P @ V with fused per-32 V_sc and 1-insn i8x2 -> bf16x2
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const float4 scv = *reinterpret_cast<const float4*>(&smem.kv.v_sc[wid][g][n0]);
        const uint32_t p01 = pack_f32x2_to_bf16x2_fast(e0[0] * scv.x, e0[1] * scv.y);
        const uint32_t p23 = pack_f32x2_to_bf16x2_fast(e0[2] * scv.z, e0[3] * scv.w);
        const bf16x4 pa = bf16x4{
            static_cast<short>(p01 & 0xFFFFu),
            static_cast<short>(p01 >> 16),
            static_cast<short>(p23 & 0xFFFFu),
            static_cast<short>(p23 >> 16),
        };
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int dt = g * 2 + sub;
          const int d_col = dt * 16 + row;
          const uint32_t v01 = i8x2_to_bf16x2_exact(
              smem.kv.v_i8[wid][n0 + 0][d_col], smem.kv.v_i8[wid][n0 + 1][d_col]);
          const uint32_t v23 = i8x2_to_bf16x2_exact(
              smem.kv.v_i8[wid][n0 + 2][d_col], smem.kv.v_i8[wid][n0 + 3][d_col]);
          const bf16x4 vb = bf16x4{
              static_cast<short>(v01 & 0xFFFFu),
              static_cast<short>(v01 >> 16),
              static_cast<short>(v23 & 0xFFFFu),
              static_cast<short>(v23 >> 16),
          };
          o_acc[dt] = MmaBf16::mma(vb, pa, o_acc[dt]);
        }
      }

      cur_k0 = nxt_k0;
      cur_k1 = nxt_k1;
      cur_v0 = nxt_v0;
      cur_ksc = nxt_ksc;
      cur_vsc = nxt_vsc;
      __syncwarp();
    }
  }

  // Epilogue: merge the 4 independent Wave64 accumulators (reusing SMEM union)
  __syncthreads();
  if (grp == 0 && valid_h) {
    smem.ep.red_m[wid][row] = m_max;
    smem.ep.red_l[wid][row] = l_sum;
  }
  __syncthreads();

  float w_wave[4];
  float m_glob = -1e30f;
  float l_glob = 0.0f;
  if (valid_h) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      m_glob = fmaxf(m_glob, smem.ep.red_m[w][row]);
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float mw = smem.ep.red_m[w][row];
      w_wave[w] = (mw > -1e29f && m_glob > -1e29f) ? exp2f(mw - m_glob) : 0.0f;
      l_glob = fmaf(smem.ep.red_l[w][row], w_wave[w], l_glob);
    }
  }
  const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;

  // Merge 2 dt tiles (32 dims) per pass across 4 passes -> 0 extra SMEM!
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    if (valid_h) {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int dt = pass * 2 + s;
        float* dst_r = &smem.ep.red_o[wid][row][s * 16 + grp * 4];
        *reinterpret_cast<float4*>(dst_r) =
            make_float4(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
      }
    }
    __syncthreads();
    if (wid == 0 && valid_h) {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int dt = pass * 2 + s;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const float4 ov = *reinterpret_cast<const float4*>(
              &smem.ep.red_o[w][row][s * 16 + grp * 4]);
          r0 = fmaf(ov.x, w_wave[w], r0);
          r1 = fmaf(ov.y, w_wave[w], r1);
          r2 = fmaf(ov.z, w_wave[w], r2);
          r3 = fmaf(ov.w, w_wave[w], r3);
        }
        r0 *= inv_l;
        r1 *= inv_l;
        r2 *= inv_l;
        r3 *= inv_l;
        if constexpr (DIRECT_OUT) {
          short* dst = direct_out + static_cast<int64_t>(q_idx) * out_stride_q +
                       static_cast<int64_t>(h_global) * out_stride_h +
                       dt * 16 + grp * 4;
          const uint32_t p01 = pack_f32x2_to_bf16x2_u32(r0, r1);
          const uint32_t p23 = pack_f32x2_to_bf16x2_u32(r2, r3);
          *reinterpret_cast<uint2*>(dst) = make_uint2(p01, p23);
        } else {
          const int64_t split_base =
              (static_cast<int64_t>(q_idx) * num_heads + h_global) * num_splits +
              split_id;
          float* po = partial_o + split_base * 128 + dt * 16 + grp * 4;
          *reinterpret_cast<float4*>(po) = make_float4(r0, r1, r2, r3);
        }
      }
    }
    __syncthreads();
  }

  if constexpr (!DIRECT_OUT) {
    if (wid == 0 && grp == 0 && valid_h) {
      const int64_t split_base =
          (static_cast<int64_t>(q_idx) * num_heads + h_global) * num_splits +
          split_id;
      partial_lse[split_base] =
          (l_glob > 0.0f) ? (m_glob + log2f(l_glob)) : -INFINITY;
    }
  }
}

template <int HEAD_DIM, bool DIRECT_OUT>
__global__ void __launch_bounds__(256) mx_gqa_k8v4_paged_decode_kernel(
    const short* __restrict__ q_in,            // [num_q, H_q, D] BF16 (strided)
    const uint8_t* __restrict__ kv_cache,      // [num_blocks, block_size, H_kv, slot_bytes]
    const int32_t* __restrict__ block_table,   // [num_reqs, max_blocks]
    const int32_t* __restrict__ seq_lens,      // [num_reqs]
    const int32_t* __restrict__ q_req_ids,     // optional [num_q] (nullptr in decode)
    const int32_t* __restrict__ q_ctx_lens,    // optional [num_q] (nullptr in decode)
    float* __restrict__ partial_o,             // [num_q, H_q, num_splits, D]
    float* __restrict__ partial_lse,           // [num_q, H_q, num_splits]
    short* __restrict__ direct_out,            // [num_q, H_q, D] BF16
    float softmax_scale,
    int num_q,
    int num_heads,
    int num_kv_heads,
    int num_g_tiles,
    int num_splits,
    int sliding_window,
    int block_table_stride,
    int block_size,
    int bs_shift,
    int64_t q_stride_q,
    int64_t q_stride_h,
    int64_t out_stride_q,
    int64_t out_stride_h,
    int64_t cache_stride_block,
    int64_t cache_stride_slot,
    int64_t cache_stride_head) {
  using Layout = MxGqaK8V4Layout<HEAD_DIM>;
  constexpr int kGTile = 4;                    // 4 Wave64s -> 1 Q head per Wave64
  constexpr int kVecsPerTok = Layout::kSlotBytes / 16;  // 13 (D=128) / 26 (D=256)
  constexpr int kTileTok = (HEAD_DIM == 128) ? 16 : 8;  // 16*13=208 or 8*26=208 uint4s!
  constexpr int kTileVecs = kTileTok * kVecsPerTok;     // 208 <= 256 threads!
  constexpr int kElems = HEAD_DIM / 16;                 // 8 (D=128) / 16 (D=256)
  constexpr float kLog2E = 1.4426950408889634074f;

  const int q_idx = blockIdx.x;
  const int kv_h = blockIdx.y / num_g_tiles;
  const int g_tile_idx = blockIdx.y - kv_h * num_g_tiles;
  const int split_id = blockIdx.z;

  const int G = num_heads / num_kv_heads;
  const int g_start = g_tile_idx * kGTile;
  const int g_count = (g_start + kGTile <= G) ? kGTile : (G - g_start);
  const int h_base = kv_h * G + g_start;

  const int tid = threadIdx.x;
  const int wid = tid >> 6;         // 0..3 (Wave64 index -> Q head offset)
  const int lane = tid & 63;        // 0..63
  const int sub = lane >> 4;        // 0..3 (4 parallel tokens per Wave64)
  const int lane16 = lane & 15;     // 0..15 (16 lanes cover HEAD_DIM)
  const int d_base = lane16 * kElems;
  const int grp_idx = d_base >> 5;  // single 32-dim group per lane!
  const bool active_head = (wid < g_count);
  const int h_global = h_base + wid;

  const int req_idx = (q_req_ids != nullptr) ? q_req_ids[q_idx] : q_idx;
  const int seq_len = (q_ctx_lens != nullptr) ? q_ctx_lens[q_idx] : seq_lens[req_idx];

  // Empty / padded sequence fast exit
  if (seq_len <= 0) {
    if (active_head) {
      if constexpr (DIRECT_OUT) {
        if (sub == 0) {
          short* dst = direct_out + static_cast<int64_t>(q_idx) * out_stride_q +
                       static_cast<int64_t>(h_global) * out_stride_h + d_base;
#pragma unroll
          for (int i = 0; i < kElems; ++i) dst[i] = 0;
        }
      } else if (lane == 0) {
        partial_lse[(static_cast<int64_t>(q_idx) * num_heads + h_global) * num_splits +
                    split_id] = -INFINITY;
      }
    }
    return;
  }

  const int win_start =
      (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
  const int active_len = seq_len - win_start;
  // Align split chunk to kTileTok for cleaner tile boundaries
  const int raw_tps = (active_len + num_splits - 1) / num_splits;
  const int tps = ((raw_tps + kTileTok - 1) / kTileTok) * kTileTok;
  const int t_start = win_start + split_id * tps;
  const int t_end = (t_start + tps < seq_len) ? (t_start + tps) : seq_len;

  if (t_start >= t_end) {
    if (active_head) {
      if constexpr (DIRECT_OUT) {
        if (sub == 0) {
          short* dst = direct_out + static_cast<int64_t>(q_idx) * out_stride_q +
                       static_cast<int64_t>(h_global) * out_stride_h + d_base;
#pragma unroll
          for (int i = 0; i < kElems; ++i) dst[i] = 0;
        }
      } else if (lane == 0) {
        partial_lse[(static_cast<int64_t>(q_idx) * num_heads + h_global) * num_splits +
                    split_id] = -INFINITY;
      }
    }
    return;
  }

  // Each Wave64 holds ONLY ONE query head -> tiny VGPR footprint (~40 VGPRs)!
  // Pre-scale Q by softmax_scale * LOG2E so softmax uses 1-cycle exp2f.
  float q_reg[kElems];
  float o_acc[kElems];
  float m_val = -INFINITY;
  float l_val = 0.0f;
  const float q_scale = softmax_scale * kLog2E;

  if (active_head) {
    const short* q_ptr = q_in + static_cast<int64_t>(q_idx) * q_stride_q +
                         static_cast<int64_t>(h_global) * q_stride_h + d_base;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      q_reg[i] = bf16_bits_to_float(q_ptr[i]) * q_scale;
      o_acc[i] = 0.0f;
    }
  }

  // Precompute constant loader coordinates for coalesced 128-bit tile loads
  const bool is_loader = (tid < kTileVecs);
  const int load_tok = is_loader ? (tid / kVecsPerTok) : 0;
  const int load_vec = is_loader ? (tid - load_tok * kVecsPerTok) : 0;
  const int bs_mask = block_size - 1;
  const int32_t* bt_row = block_table + static_cast<int64_t>(req_idx) * block_table_stride;
  const int64_t head_byte_off =
      static_cast<int64_t>(kv_h) * cache_stride_head + load_vec * 16;

  auto fetch_tile_vec = [&](int t_base) -> uint4 {
    if (!is_loader) return make_uint4(0u, 0u, 0u, 0u);
    const int t = t_base + load_tok;
    if (t >= t_end) return make_uint4(0u, 0u, 0u, 0u);
    const int blk_idx = (bs_shift >= 0) ? (t >> bs_shift) : (t / block_size);
    const int blk_off = (bs_shift >= 0) ? (t & bs_mask) : (t - blk_idx * block_size);
    const int blk_id = bt_row[blk_idx];
    const uint8_t* ptr = kv_cache +
                         static_cast<int64_t>(blk_id) * cache_stride_block +
                         static_cast<int64_t>(blk_off) * cache_stride_slot +
                         head_byte_off;
    return *reinterpret_cast<const uint4*>(ptr);
  };

  // Only 3,328 bytes of SMEM -> maximum CU occupancy!
  __shared__ uint4 tile_s[kTileTok][kVecsPerTok];

  // Prologue: issue first HBM prefetch
  uint4 pref = fetch_tile_vec(t_start);

  for (int t0 = t_start; t0 < t_end; t0 += kTileTok) {
    if (is_loader) {
      tile_s[load_tok][load_vec] = pref;
    }
    __syncthreads();  // Barrier 1: tile_s ready

    // Software-pipeline NEXT tile's HBM load while computing current tile
    uint4 next_pref = make_uint4(0u, 0u, 0u, 0u);
    if (t0 + kTileTok < t_end) {
      next_pref = fetch_tile_vec(t0 + kTileTok);
    }

    if (active_head) {
      const int valid_toks = (t_end - t0 < kTileTok) ? (t_end - t0) : kTileTok;
#pragma unroll
      for (int step = 0; step < kTileTok / 4; ++step) {
        const int r = step * 4 + sub;
        if (r >= valid_toks) break;

        const uint8_t* slot_ptr = reinterpret_cast<const uint8_t*>(&tile_s[r][0]);
        const float k_sc = bf16_bits_to_float(
            reinterpret_cast<const short*>(slot_ptr + Layout::kKeyScaleOffset)[grp_idx]);
        const float v_sc = bf16_bits_to_float(
            reinterpret_cast<const short*>(slot_ptr + Layout::kValScaleOffset)[grp_idx]);

        float kf[kElems];
        float vf[kElems];
        if constexpr (HEAD_DIM == 128) {
          const uint2 k_u2 =
              *reinterpret_cast<const uint2*>(slot_ptr + Layout::kKeyOffset + lane16 * 8);
          unpack_i8x4_to_f32(k_u2.x, &kf[0]);
          unpack_i8x4_to_f32(k_u2.y, &kf[4]);

          const uint32_t v_u32 = *reinterpret_cast<const uint32_t*>(
              slot_ptr + Layout::kValOffset + lane16 * 4);
          const uint2 v_i8 = unpack_int4x8_to_i8x8_u2(v_u32);
          unpack_i8x4_to_f32(v_i8.x, &vf[0]);
          unpack_i8x4_to_f32(v_i8.y, &vf[4]);
        } else {
          const uint4 k_u4 =
              *reinterpret_cast<const uint4*>(slot_ptr + Layout::kKeyOffset + lane16 * 16);
          unpack_i8x4_to_f32(k_u4.x, &kf[0]);
          unpack_i8x4_to_f32(k_u4.y, &kf[4]);
          unpack_i8x4_to_f32(k_u4.z, &kf[8]);
          unpack_i8x4_to_f32(k_u4.w, &kf[12]);

          const uint2 v_u2 =
              *reinterpret_cast<const uint2*>(slot_ptr + Layout::kValOffset + lane16 * 8);
          const uint2 v_i8_lo = unpack_int4x8_to_i8x8_u2(v_u2.x);
          const uint2 v_i8_hi = unpack_int4x8_to_i8x8_u2(v_u2.y);
          unpack_i8x4_to_f32(v_i8_lo.x, &vf[0]);
          unpack_i8x4_to_f32(v_i8_lo.y, &vf[4]);
          unpack_i8x4_to_f32(v_i8_hi.x, &vf[8]);
          unpack_i8x4_to_f32(v_i8_hi.y, &vf[12]);
        }

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kElems; ++i) {
          dot = fmaf(q_reg[i], kf[i], dot);
        }
        dot *= k_sc;
        dot += __shfl_xor_sync(KK_FULL_WAVE_MASK, dot, 1);
        dot += __shfl_xor_sync(KK_FULL_WAVE_MASK, dot, 2);
        dot += __shfl_xor_sync(KK_FULL_WAVE_MASK, dot, 4);
        dot += __shfl_xor_sync(KK_FULL_WAVE_MASK, dot, 8);

        const float m_new = fmaxf(m_val, dot);
        const float alpha = (m_val > -1e30f) ? exp2f(m_val - m_new) : 0.0f;
        const float p = exp2f(dot - m_new);
        const float pv = p * v_sc;
        m_val = m_new;
        l_val = fmaf(l_val, alpha, p);
#pragma unroll
        for (int i = 0; i < kElems; ++i) {
          o_acc[i] = fmaf(o_acc[i], alpha, pv * vf[i]);
        }
      }
    }

    pref = next_pref;
    __syncthreads();  // Barrier 2: safe to overwrite tile_s next iter
  }

  // Zero-SMEM, zero-barrier in-Wave64 reduction across the 4 sub-warps (delta 16 & 32)
  if (active_head) {
    float m_glob = fmaxf(m_val, __shfl_xor_sync(KK_FULL_WAVE_MASK, m_val, 16));
    m_glob = fmaxf(m_glob, __shfl_xor_sync(KK_FULL_WAVE_MASK, m_glob, 32));
    const float w = (m_val > -1e30f && m_glob > -1e30f) ? exp2f(m_val - m_glob) : 0.0f;
    float l_glob = l_val * w;
    l_glob += __shfl_xor_sync(KK_FULL_WAVE_MASK, l_glob, 16);
    l_glob += __shfl_xor_sync(KK_FULL_WAVE_MASK, l_glob, 32);
    const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;

    float o_final[kElems];
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      float oi = o_acc[i] * w;
      oi += __shfl_xor_sync(KK_FULL_WAVE_MASK, oi, 16);
      oi += __shfl_xor_sync(KK_FULL_WAVE_MASK, oi, 32);
      o_final[i] = oi * inv_l;
    }

    if (sub == 0) {
      if constexpr (DIRECT_OUT) {
        short* dst = direct_out + static_cast<int64_t>(q_idx) * out_stride_q +
                     static_cast<int64_t>(h_global) * out_stride_h + d_base;
#pragma unroll
        for (int i = 0; i < kElems; i += 2) {
          const uint32_t packed = pack_f32x2_to_bf16x2_u32(o_final[i], o_final[i + 1]);
          *reinterpret_cast<uint32_t*>(dst + i) = packed;
        }
      } else {
        const int64_t split_base =
            (static_cast<int64_t>(q_idx) * num_heads + h_global) * num_splits +
            split_id;
        float* po_dst = partial_o + split_base * HEAD_DIM + d_base;
#pragma unroll
        for (int i = 0; i < kElems; i += 4) {
          *reinterpret_cast<float4*>(po_dst + i) =
              make_float4(o_final[i], o_final[i + 1], o_final[i + 2], o_final[i + 3]);
        }
        if (lane16 == 0) {
          partial_lse[split_base] =
              (l_glob > 0.0f) ? (m_glob + log2f(l_glob)) : -INFINITY;
        }
      }
    }
  }
}

template <int HEAD_DIM>
__global__ void mx_gqa_k8v4_reduce_splits_kernel(
    const float* __restrict__ partial_o,    // [num_q, H_q, num_splits, D]
    const float* __restrict__ partial_lse,  // [num_q, H_q, num_splits] (base-2 LSE)
    short* __restrict__ out,                // [num_q, H_q, D] BF16
    int num_heads,
    int num_splits,
    int64_t out_stride_q,
    int64_t out_stride_h) {
  const int q_idx = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  if (d >= HEAD_DIM) return;

  const int64_t base = (static_cast<int64_t>(q_idx) * num_heads + h) * num_splits;
  float m_max = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    m_max = fmaxf(m_max, partial_lse[base + s]);
  }
  float sum_w = 0.0f;
  float acc = 0.0f;
  if (m_max > -1e30f) {
    for (int s = 0; s < num_splits; ++s) {
      const float lse = partial_lse[base + s];
      if (lse > -1e30f) {
        const float w = exp2f(lse - m_max);
        sum_w += w;
        acc = fmaf(partial_o[(base + s) * HEAD_DIM + d], w, acc);
      }
    }
  }
  const float res = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f;
  out[static_cast<int64_t>(q_idx) * out_stride_q +
      static_cast<int64_t>(h) * out_stride_h + d] = float_to_bf16_bits(res);
}

}  // namespace

}  // namespace kernvane_kernels

extern "C" {

int launch_mx_gqa_k8v4_write(
    const void* key_ptr,
    const void* val_ptr,
    void* kv_cache_ptr,
    const void* slot_mapping_ptr,
    int num_tokens,
    int num_kv_heads,
    int head_dim,
    int64_t k_stride_t,
    int64_t k_stride_h,
    int64_t v_stride_t,
    int64_t v_stride_h,
    int64_t total_slots,
    int64_t block_size,
    int64_t cache_stride_block,
    int64_t cache_stride_slot,
    int64_t cache_stride_head,
    void* stream_ptr) {
  if (num_tokens <= 0 || num_kv_heads <= 0) return 0;
  auto stream = reinterpret_cast<kkStream_t>(stream_ptr);
  dim3 grid(num_tokens, num_kv_heads, 1);
  if (head_dim == 128) {
    kernvane_kernels::mx_gqa_k8v4_write_kernel<128><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const short*>(key_ptr),
        reinterpret_cast<const short*>(val_ptr),
        reinterpret_cast<uint8_t*>(kv_cache_ptr),
        reinterpret_cast<const int64_t*>(slot_mapping_ptr),
        num_tokens, num_kv_heads,
        k_stride_t, k_stride_h, v_stride_t, v_stride_h,
        total_slots, block_size,
        cache_stride_block, cache_stride_slot, cache_stride_head);
  } else if (head_dim == 256) {
    kernvane_kernels::mx_gqa_k8v4_write_kernel<256><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const short*>(key_ptr),
        reinterpret_cast<const short*>(val_ptr),
        reinterpret_cast<uint8_t*>(kv_cache_ptr),
        reinterpret_cast<const int64_t*>(slot_mapping_ptr),
        num_tokens, num_kv_heads,
        k_stride_t, k_stride_h, v_stride_t, v_stride_h,
        total_slots, block_size,
        cache_stride_block, cache_stride_slot, cache_stride_head);
  } else {
    return -1;
  }
  return kk_last_error();
}

int launch_mx_gqa_k8v4_dequant_kv(
    const void* kv_cache_ptr,
    const void* block_table_ptr,
    const void* cu_seqlens_k_ptr,
    void* k_out_ptr,
    void* v_out_ptr,
    int num_reqs,
    int total_k,
    int num_kv_heads,
    int head_dim,
    int block_table_stride,
    int block_size,
    int64_t cache_stride_block,
    int64_t cache_stride_slot,
    int64_t cache_stride_head,
    void* stream_ptr) {
  if (total_k <= 0 || num_reqs <= 0 || num_kv_heads <= 0) return 0;
  auto stream = reinterpret_cast<kkStream_t>(stream_ptr);
  dim3 grid(total_k, num_kv_heads, 1);
  if (head_dim == 128) {
    kernvane_kernels::mx_gqa_k8v4_dequant_kv_kernel<128><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(kv_cache_ptr),
        reinterpret_cast<const int32_t*>(block_table_ptr),
        reinterpret_cast<const int32_t*>(cu_seqlens_k_ptr),
        reinterpret_cast<short*>(k_out_ptr),
        reinterpret_cast<short*>(v_out_ptr),
        num_reqs, total_k, num_kv_heads, block_table_stride, block_size,
        cache_stride_block, cache_stride_slot, cache_stride_head);
  } else if (head_dim == 256) {
    kernvane_kernels::mx_gqa_k8v4_dequant_kv_kernel<256><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(kv_cache_ptr),
        reinterpret_cast<const int32_t*>(block_table_ptr),
        reinterpret_cast<const int32_t*>(cu_seqlens_k_ptr),
        reinterpret_cast<short*>(k_out_ptr),
        reinterpret_cast<short*>(v_out_ptr),
        num_reqs, total_k, num_kv_heads, block_table_stride, block_size,
        cache_stride_block, cache_stride_slot, cache_stride_head);
  } else {
    return -1;
  }
  return kk_last_error();
}

int launch_mx_gqa_k8v4_paged_decode(
    const void* q_ptr,
    const void* kv_cache_ptr,
    const void* block_table_ptr,
    const void* seq_lens_ptr,
    const void* q_req_ids_ptr,
    const void* q_ctx_lens_ptr,
    void* partial_o_ptr,
    void* partial_lse_ptr,
    void* out_ptr,
    float softmax_scale,
    int num_q,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int num_splits,
    int sliding_window,
    int block_table_stride,
    int block_size,
    int64_t q_stride_q,
    int64_t q_stride_h,
    int64_t out_stride_q,
    int64_t out_stride_h,
    int64_t cache_stride_block,
    int64_t cache_stride_slot,
    int64_t cache_stride_head,
    void* stream_ptr) {
  if (num_q <= 0 || num_heads <= 0 || num_kv_heads <= 0) return 0;
  auto stream = reinterpret_cast<kkStream_t>(stream_ptr);
  const int G = num_heads / num_kv_heads;
  const int bs_shift =
      (block_size > 0 && (block_size & (block_size - 1)) == 0)
          ? __builtin_ctz(block_size)
          : -1;

  if (head_dim == 128) {
    constexpr int kGTile = 16;
    const int num_g_tiles = (G + kGTile - 1) / kGTile;
    dim3 grid(num_q, num_kv_heads * num_g_tiles, num_splits);
    if (num_splits == 1) {
      kernvane_kernels::mx_gqa_k8v4_paged_decode_mma128_kernel<true>
          <<<grid, 256, 0, stream>>>(
              reinterpret_cast<const short*>(q_ptr),
              reinterpret_cast<const uint8_t*>(kv_cache_ptr),
              reinterpret_cast<const int32_t*>(block_table_ptr),
              reinterpret_cast<const int32_t*>(seq_lens_ptr),
              reinterpret_cast<const int32_t*>(q_req_ids_ptr),
              reinterpret_cast<const int32_t*>(q_ctx_lens_ptr),
              nullptr, nullptr,
              reinterpret_cast<short*>(out_ptr),
              softmax_scale, num_q, num_heads, num_kv_heads, num_g_tiles, 1,
              sliding_window, block_table_stride, block_size, bs_shift,
              q_stride_q, q_stride_h, out_stride_q, out_stride_h,
              cache_stride_block, cache_stride_slot, cache_stride_head);
    } else {
      kernvane_kernels::mx_gqa_k8v4_paged_decode_mma128_kernel<false>
          <<<grid, 256, 0, stream>>>(
              reinterpret_cast<const short*>(q_ptr),
              reinterpret_cast<const uint8_t*>(kv_cache_ptr),
              reinterpret_cast<const int32_t*>(block_table_ptr),
              reinterpret_cast<const int32_t*>(seq_lens_ptr),
              reinterpret_cast<const int32_t*>(q_req_ids_ptr),
              reinterpret_cast<const int32_t*>(q_ctx_lens_ptr),
              reinterpret_cast<float*>(partial_o_ptr),
              reinterpret_cast<float*>(partial_lse_ptr),
              nullptr,
              softmax_scale, num_q, num_heads, num_kv_heads, num_g_tiles, num_splits,
              sliding_window, block_table_stride, block_size, bs_shift,
              q_stride_q, q_stride_h, out_stride_q, out_stride_h,
              cache_stride_block, cache_stride_slot, cache_stride_head);
      dim3 rgrid(num_q, num_heads, 1);
      kernvane_kernels::mx_gqa_k8v4_reduce_splits_kernel<128>
          <<<rgrid, 128, 0, stream>>>(
              reinterpret_cast<const float*>(partial_o_ptr),
              reinterpret_cast<const float*>(partial_lse_ptr),
              reinterpret_cast<short*>(out_ptr),
              num_heads, num_splits, out_stride_q, out_stride_h);
    }
  } else if (head_dim == 256) {
    constexpr int kGTile = 4;
    const int num_g_tiles = (G + kGTile - 1) / kGTile;
    dim3 grid(num_q, num_kv_heads * num_g_tiles, num_splits);
    if (num_splits == 1) {
      kernvane_kernels::mx_gqa_k8v4_paged_decode_kernel<256, true>
          <<<grid, 256, 0, stream>>>(
              reinterpret_cast<const short*>(q_ptr),
              reinterpret_cast<const uint8_t*>(kv_cache_ptr),
              reinterpret_cast<const int32_t*>(block_table_ptr),
              reinterpret_cast<const int32_t*>(seq_lens_ptr),
              reinterpret_cast<const int32_t*>(q_req_ids_ptr),
              reinterpret_cast<const int32_t*>(q_ctx_lens_ptr),
              nullptr, nullptr,
              reinterpret_cast<short*>(out_ptr),
              softmax_scale, num_q, num_heads, num_kv_heads, num_g_tiles, 1,
              sliding_window, block_table_stride, block_size, bs_shift,
              q_stride_q, q_stride_h, out_stride_q, out_stride_h,
              cache_stride_block, cache_stride_slot, cache_stride_head);
    } else {
      kernvane_kernels::mx_gqa_k8v4_paged_decode_kernel<256, false>
          <<<grid, 256, 0, stream>>>(
              reinterpret_cast<const short*>(q_ptr),
              reinterpret_cast<const uint8_t*>(kv_cache_ptr),
              reinterpret_cast<const int32_t*>(block_table_ptr),
              reinterpret_cast<const int32_t*>(seq_lens_ptr),
              reinterpret_cast<const int32_t*>(q_req_ids_ptr),
              reinterpret_cast<const int32_t*>(q_ctx_lens_ptr),
              reinterpret_cast<float*>(partial_o_ptr),
              reinterpret_cast<float*>(partial_lse_ptr),
              nullptr,
              softmax_scale, num_q, num_heads, num_kv_heads, num_g_tiles, num_splits,
              sliding_window, block_table_stride, block_size, bs_shift,
              q_stride_q, q_stride_h, out_stride_q, out_stride_h,
              cache_stride_block, cache_stride_slot, cache_stride_head);
      dim3 rgrid(num_q, num_heads, 1);
      kernvane_kernels::mx_gqa_k8v4_reduce_splits_kernel<256>
          <<<rgrid, 256, 0, stream>>>(
              reinterpret_cast<const float*>(partial_o_ptr),
              reinterpret_cast<const float*>(partial_lse_ptr),
              reinterpret_cast<short*>(out_ptr),
              num_heads, num_splits, out_stride_q, out_stride_h);
    }
  } else {
    return -1;
  }
  return kk_last_error();
}

}  // extern "C"
