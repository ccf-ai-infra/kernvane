// SPDX-License-Identifier: Apache-2.0
// 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights
// Reserved.
//
// Native MetaX C550 (xcore1000 / wave64) MX-MLA-INT4 KV Cache Kernels:
//   - MX-MLA-288 (GROUP_SIZE=32): 256 B INT4 NoPE + 32 B BF16 scales (56%
//   smaller vs 656 B)
//   - MX-MLA-320 (GROUP_SIZE=16): 256 B INT4 NoPE + 64 B BF16 scales (51%
//   smaller vs 656 B)
//
// Kernels:
//   1. launch_mx_mla_int4_write: online INT4+BF16-scale quantize & cache write
//   2. launch_mx_mla_int4_gather_upconvert: paged gather & BF16 upconvert
//   (Prefill)
//   3. launch_mx_mla_int4_sparse_decode: Wave64 BF16-MMA Split-K sparse decode
//
// Safety: strictly bounded loops, zero spin-waits, zero cross-CTA atomics,
// 100% static-shape CUDAGraph compatible.

#include "arch.cuh"
#include "launch_guard.cuh"
#include "kv_quant_atom.cuh"
#include "mma_atom.cuh"

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace kernvane_kernels {

// ---------------------------------------------------------------------------
// Kernel 1: Online MX-MLA-INT4 Write (1 wave64 per token, 8 dims per lane)
// ---------------------------------------------------------------------------
template <int GROUP_SIZE>
__global__ void mx_mla_int4_write_kernel(
    const __maca_bfloat16* __restrict__ kv_c,  // [T, 512]
    uint8_t* __restrict__ kv_cache,  // [num_blocks, block_size, kRowBytes]
                                     // (possibly block-strided)
    const int64_t* __restrict__ slot_mapping,  // [T]
    int num_tokens, int kv_c_stride_t, int64_t total_slots, int64_t block_size,
    int64_t cache_stride_block) {
  using Layout = MxMlaInt4Layout<GROUP_SIZE>;
  const int tok = blockIdx.x;
  if (tok >= num_tokens) return;

  const int64_t slot = slot_mapping[tok];
  if (slot < 0 || slot >= total_slots) return;

  const int lane = threadIdx.x;  // 0..63, handles 8 dims [lane*8 .. lane*8+7]
  const __maca_bfloat16* src =
      kv_c + static_cast<int64_t>(tok) * kv_c_stride_t + lane * 8;

  // Coalesced 128-bit load of 8 BF16 values
  const uint4 raw = *reinterpret_cast<const uint4*>(src);
  const short* raw_s = reinterpret_cast<const short*>(&raw);
  float vals[8];
  float local_amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    vals[i] = bf16_bits_to_float(raw_s[i]);
    local_amax = fmaxf(local_amax, fabsf(vals[i]));
  }

  // Group-level amax reduction across 2 lanes (g16) or 4 lanes (g32)
  local_amax =
      fmaxf(local_amax, __shfl_xor_sync(KK_FULL_WAVE_MASK, local_amax, 1));
  if constexpr (GROUP_SIZE == 32) {
    local_amax =
        fmaxf(local_amax, __shfl_xor_sync(KK_FULL_WAVE_MASK, local_amax, 2));
  }

  const float raw_scale = fmaxf(local_amax, 1e-6f) / 7.0f;
  const short scale_bf16 = float_to_bf16_bits(raw_scale);
  const float q_scale = fmaxf(bf16_bits_to_float(scale_bf16), 1e-6f);
  const float inv_scale = 1.0f / q_scale;

  uint8_t b0 = pack_int4x2_sym(quant_float_to_int4_sym(vals[0], inv_scale),
                               quant_float_to_int4_sym(vals[1], inv_scale));
  uint8_t b1 = pack_int4x2_sym(quant_float_to_int4_sym(vals[2], inv_scale),
                               quant_float_to_int4_sym(vals[3], inv_scale));
  uint8_t b2 = pack_int4x2_sym(quant_float_to_int4_sym(vals[4], inv_scale),
                               quant_float_to_int4_sym(vals[5], inv_scale));
  uint8_t b3 = pack_int4x2_sym(quant_float_to_int4_sym(vals[6], inv_scale),
                               quant_float_to_int4_sym(vals[7], inv_scale));
  const uint32_t packed8 =
      static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
      (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);

  const int64_t blk = slot / block_size;
  const int64_t off = slot - blk * block_size;
  uint8_t* dst = kv_cache + blk * cache_stride_block + off * Layout::kRowBytes;
  reinterpret_cast<uint32_t*>(dst)[lane] = packed8;

  constexpr int kLanesPerGroup = GROUP_SIZE / 8;  // 2 (g16) or 4 (g32)
  if ((lane & (kLanesPerGroup - 1)) == 0) {
    short* dst_scales = reinterpret_cast<short*>(dst + Layout::kDataBytes);
    dst_scales[lane / kLanesPerGroup] = scale_bf16;
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Gather & Upconvert MX-MLA-INT4 -> BF16 (Prefill workspace)
// ---------------------------------------------------------------------------
template <int GROUP_SIZE>
__global__ void mx_mla_int4_gather_upconvert_kernel(
    const uint8_t* __restrict__ kv_cache,      // [num_blocks, block_size,
                                               // kRowBytes]
    __maca_bfloat16* __restrict__ dst_bf16,    // [num_tokens, 512]
    const int64_t* __restrict__ slot_indices,  // [num_tokens]
    int num_tokens, int dst_stride_t, int64_t total_slots, int64_t block_size,
    int64_t cache_stride_block) {
  using Layout = MxMlaInt4Layout<GROUP_SIZE>;
  const int tok = blockIdx.x;
  if (tok >= num_tokens) return;

  const int64_t slot = slot_indices[tok];
  const int lane = threadIdx.x;  // 0..63, handles 8 dims
  __maca_bfloat16* out =
      dst_bf16 + static_cast<int64_t>(tok) * dst_stride_t + lane * 8;

  if (slot < 0 || slot >= total_slots) {
    *reinterpret_cast<uint4*>(out) = make_uint4(0, 0, 0, 0);
    return;
  }

  const int64_t blk = slot / block_size;
  const int64_t off = slot - blk * block_size;
  const uint8_t* row =
      kv_cache + blk * cache_stride_block + off * Layout::kRowBytes;
  const uint32_t packed8 = reinterpret_cast<const uint32_t*>(row)[lane];
  constexpr int kLanesPerGroup = GROUP_SIZE / 8;
  const short scale_bf16 = reinterpret_cast<const short*>(
      row + Layout::kDataBytes)[lane / kLanesPerGroup];
  const float scale = bf16_bits_to_float(scale_bf16);

  const bf16x4 lo4 =
      unpack_int4x4_to_bf16x4(static_cast<uint16_t>(packed8 & 0xFFFFu), scale);
  const bf16x4 hi4 =
      unpack_int4x4_to_bf16x4(static_cast<uint16_t>(packed8 >> 16), scale);

  const uint32_t w0 =
      static_cast<uint32_t>(static_cast<uint16_t>(lo4[0])) |
      (static_cast<uint32_t>(static_cast<uint16_t>(lo4[1])) << 16);
  const uint32_t w1 =
      static_cast<uint32_t>(static_cast<uint16_t>(lo4[2])) |
      (static_cast<uint32_t>(static_cast<uint16_t>(lo4[3])) << 16);
  const uint32_t w2 =
      static_cast<uint32_t>(static_cast<uint16_t>(hi4[0])) |
      (static_cast<uint32_t>(static_cast<uint16_t>(hi4[1])) << 16);
  const uint32_t w3 =
      static_cast<uint32_t>(static_cast<uint16_t>(hi4[2])) |
      (static_cast<uint32_t>(static_cast<uint16_t>(hi4[3])) << 16);
  *reinterpret_cast<uint4*>(out) = make_uint4(w0, w1, w2, w3);
}

// ---------------------------------------------------------------------------
// Kernel 3 (v3): Native MetaX C550 Hybrid INT8-MMA Q@K^T + BF16-MMA P@V
//   - Grid: (num_splits, num_q, cdiv(H_q, H_TILE))
//   - Block: 256 threads (4 waves of 64 lanes)
//   - Cooperative 128-bit coalesced HBM loader (16 tokens x 16 threads/token):
//       1 x uint4 (256B = 2 cachelines/tok) + 1 x coalesced scale load,
//       software-pipelined in 5 VGPRs across tiles.
//   - SWAR INT4->INT8 unpack into bank-conflict-free PaddedTile LDS (8.1 KB),
//       total LDS ~11.2 KB (H=8) / ~13.2 KB (H=16) -> high AP occupancy.
//   - Q dynamically quantized per-128-dim wave to INT8 once before loop;
//       Q @ K^T uses 2x-throughput mma_16x16x16i8 (per-32 or per-16 scales).
//   - Transposed MMA layout keeps head in lane_r across Q, S, P, O:
//       in-register Wave64 softmax (2 shfl_xor, 0 LDS, only 3 barriers/tile!).
//   - Per-group KV scale folded into P before BF16-MMA P @ V with exact
//       1-insn i8x2 -> bf16x2 conversion (byte_perm).
//   - Direct BF16 epilogue when num_splits == 1 (skips combine kernel).
// ---------------------------------------------------------------------------
template <int GROUP_SIZE, bool HAS_BLOCK_GAP>
__device__ __forceinline__ void prefetch_kv_chunk(
    const uint8_t* __restrict__ kv_cache, int32_t slot, int block_size,
    int block_shift, int64_t block_gap, int chunk16, uint4& data_out,
    uint32_t& scale_out) {
  using Layout = MxMlaInt4Layout<GROUP_SIZE>;
  if (slot >= 0) {
    // Top-k indices never include other layers' rows between pages.
    int64_t offset = static_cast<int64_t>(slot) * Layout::kRowBytes;
    if constexpr (HAS_BLOCK_GAP) {
      const int64_t blk =
          (block_shift >= 0) ? (slot >> block_shift) : (slot / block_size);
      offset += blk * block_gap;
    }
    const uint8_t* row = kv_cache + offset;
    data_out = reinterpret_cast<const uint4*>(row)[chunk16];
    if constexpr (GROUP_SIZE == 32) {
      const uint16_t s =
          reinterpret_cast<const uint16_t*>(row + Layout::kDataBytes)[chunk16];
      scale_out = static_cast<uint32_t>(s);
    } else {
      scale_out =
          reinterpret_cast<const uint32_t*>(row + Layout::kDataBytes)[chunk16];
    }
  } else {
    data_out = make_uint4(0u, 0u, 0u, 0u);
    scale_out = 0u;
  }
}

template <int GROUP_SIZE, int H_TILE, bool DIRECT_OUT, bool HAS_BLOCK_GAP,
          int Q_PACK = 1>
__global__ void mx_mla_int4_sparse_decode_splitk_kernel(
    const __maca_bfloat16* __restrict__ q,     // [num_q, H_q, 512+]
    const uint8_t* __restrict__ kv_cache,      // [num_slots, kRowBytes]
    const int32_t* __restrict__ indices,       // [num_q or B, topk]
    float* __restrict__ partial_o,             // [num_q, num_splits, H_q, 512]
    float* __restrict__ partial_lse,           // [num_q, num_splits, H_q]
    __maca_bfloat16* __restrict__ direct_out,  // [num_q, H_q, 512]
    float* __restrict__ direct_lse,            // [num_q, H_q]
    float softmax_scale, int num_q, int num_heads, int topk, int num_splits,
    int q_stride_q, int q_stride_h, int64_t total_slots, int block_size,
    int block_shift, int64_t block_gap, int seq_len_q, int idx_stride_req) {
  static_assert(Q_PACK == 1 || (Q_PACK == 2 && H_TILE == 8),
                "Q_PACK=2 requires H_TILE=8 (2 x 8 = 16 MMA rows)");
  using Layout = MxMlaInt4Layout<GROUP_SIZE>;
  using MmaI8 = MmaAtom_Wave64_16x16x16_I8;
  using MmaBf16 = MmaAtom_Wave64_16x16x16_BF16;

  constexpr int BN = 16;
  constexpr int KV_STRIDE = 520;  // 512 + 8 pad -> zero bank conflicts on C550
  constexpr int H_ROWS = H_TILE * Q_PACK;  // 8 or 16
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2 = 0.6931471805599453f;
  const float sm_scale_log2 = softmax_scale * kLog2E;

  const int split_id = blockIdx.y;
  const int h_base = blockIdx.z * H_TILE;
  if (h_base >= num_heads) return;

  const int tid = threadIdx.x;  // 0..255
  const int wid = tid >> 6;     // 0..3 (owns 128 dims of D=512)
  const int lane = tid & 63;    // 0..63
  const int row = lane & 15;    // 0..15 (head h for Q/S/P/O, tok/d for K/V)
  const int grp = lane >> 4;    // 0..3
  const int n0 = grp * 4;
  const int d_wave_base = wid * 128;
  const int q_d_base = d_wave_base + grp * 4;

  // Cooperative 16x16 loader coordinates
  const int r_ld = tid >> 4;  // 0..15 (token in tile)
  const int c_ld = tid & 15;  // 0..15 (16B chunk = 32 INT4 dims)

  int my_q = 0;
  int h_global = 0;
  bool valid_h = false;
  const int32_t* idx_row = nullptr;
  if constexpr (Q_PACK == 1) {
    const int q_idx = blockIdx.x;
    if (q_idx >= num_q) return;
    my_q = q_idx;
    h_global = h_base + row;
    valid_h = (row < H_TILE) && (h_global < num_heads);
    const int idx_row_id = (seq_len_q > 1 && idx_stride_req != topk * seq_len_q)
                               ? (q_idx / seq_len_q)
                               : q_idx;
    const int64_t idx_off =
        (seq_len_q > 1 && idx_stride_req != topk * seq_len_q)
            ? (static_cast<int64_t>(idx_row_id) * idx_stride_req)
            : (static_cast<int64_t>(q_idx) * topk);
    idx_row = indices + idx_off;
  } else {
    // Q_PACK == 2: pack 2 shared-index queries (s0, s1) of the same request
    // into rows 0..7 and 8..15 of a single M=16 MMA tile.
    const int pairs_per_req = (seq_len_q + 1) >> 1;
    const int req_id = blockIdx.x / pairs_per_req;
    const int pair_in_req = blockIdx.x - req_id * pairs_per_req;
    const int s0 = pair_in_req * 2;
    const int my_s = s0 + (row >> 3);
    my_q = req_id * seq_len_q + my_s;
    h_global = row & 7;
    valid_h = (my_s < seq_len_q) && (my_q < num_q) && (h_global < num_heads);
    if (req_id * seq_len_q + s0 >= num_q) return;
    idx_row = indices + static_cast<int64_t>(req_id) * idx_stride_req;
  }

  // Shared memory: ~11.2 KB (H_ROWS=8, g32) / ~13.2 KB (H_ROWS=16, g32)
  // sc_s is [group][tok] so all 16 row-lanes broadcast 1 aligned float4 per
  // group!
  __shared__ int8_t kv_i8_s[BN][KV_STRIDE];
  __shared__ float sc_s[Layout::kNumGroups][BN + 4];
  __shared__ float red_s[4][H_ROWS][BN];
  __shared__ int32_t idx_s[BN];

  // Dynamically quantize Q slice [H_ROWS, 128] to per-head per-wave INT8 once
  // (2-pass L1-cached read avoids keeping 32 extra FP32 VGPRs alive -> higher
  // occupancy!)
  int32_t q_i8[8];
  float q_scale = 0.0f;

  if (valid_h) {
    const __maca_bfloat16* q_h = q + static_cast<int64_t>(my_q) * q_stride_q +
                                 static_cast<int64_t>(h_global) * q_stride_h;
    float qmax = 0.0f;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const uint2 raw =
          *reinterpret_cast<const uint2*>(q_h + q_d_base + kt * 16);
      qmax = fmaxf(
          qmax, fabsf(bf16_bits_to_float(static_cast<short>(raw.x & 0xFFFFu))));
      qmax = fmaxf(qmax,
                   fabsf(bf16_bits_to_float(static_cast<short>(raw.x >> 16))));
      qmax = fmaxf(
          qmax, fabsf(bf16_bits_to_float(static_cast<short>(raw.y & 0xFFFFu))));
      qmax = fmaxf(qmax,
                   fabsf(bf16_bits_to_float(static_cast<short>(raw.y >> 16))));
    }
    qmax = fmaxf(qmax, __shfl_xor_sync(KK_FULL_WAVE_MASK, qmax, 16));
    qmax = fmaxf(qmax, __shfl_xor_sync(KK_FULL_WAVE_MASK, qmax, 32));
    q_scale = qmax * (1.0f / 127.0f);
    const float q_inv = (qmax > 0.0f) ? (127.0f / qmax) : 0.0f;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const uint2 raw =
          *reinterpret_cast<const uint2*>(q_h + q_d_base + kt * 16);
      q_i8[kt] = pack_i8x4(
          f32_to_i8_sat(
              bf16_bits_to_float(static_cast<short>(raw.x & 0xFFFFu)) * q_inv),
          f32_to_i8_sat(bf16_bits_to_float(static_cast<short>(raw.x >> 16)) *
                        q_inv),
          f32_to_i8_sat(
              bf16_bits_to_float(static_cast<short>(raw.y & 0xFFFFu)) * q_inv),
          f32_to_i8_sat(bf16_bits_to_float(static_cast<short>(raw.y >> 16)) *
                        q_inv));
    }
  } else {
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) q_i8[kt] = 0;
  }

  // Wave-owned FP32 output accumulators + in-register online softmax state
  f32x4 o_acc[8];
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    o_acc[dt] = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
  }
  float m_max = -1e30f;
  float l_sum = 0.0f;

  const int k_stride = num_splits * BN;

  // Prologue: prefetch first tile from HBM into 5 VGPRs
  int32_t cur_slot = -1;
  uint4 cur_data = make_uint4(0u, 0u, 0u, 0u);
  uint32_t cur_scale = 0u;
  if (split_id * BN < topk) {
    const int ki = split_id * BN + r_ld;
    int32_t s = (ki < topk) ? idx_row[ki] : -1;
    if (s < 0 || static_cast<int64_t>(s) >= total_slots) s = -1;
    cur_slot = s;
    prefetch_kv_chunk<GROUP_SIZE, HAS_BLOCK_GAP>(kv_cache, cur_slot, block_size,
                                                 block_shift, block_gap, c_ld,
                                                 cur_data, cur_scale);
  }

  for (int k0 = split_id * BN; k0 < topk; k0 += k_stride) {
    // 1. Branchless SWAR unpack 32 INT4 -> 32 signed INT8 into kv_i8_s +
    // transposed sc_s
    //    (cur_data and cur_scale are already 0 when cur_slot < 0!)
    if (c_ld == 0) {
      idx_s[r_ld] = cur_slot;
    }
    int8_t* dst_i8 = &kv_i8_s[r_ld][c_ld * 32];
    const uint2 u0 = unpack_int4x8_to_i8x8_u2(cur_data.x);
    const uint2 u1 = unpack_int4x8_to_i8x8_u2(cur_data.y);
    const uint2 u2 = unpack_int4x8_to_i8x8_u2(cur_data.z);
    const uint2 u3 = unpack_int4x8_to_i8x8_u2(cur_data.w);
    *reinterpret_cast<uint4*>(dst_i8 + 0) = make_uint4(u0.x, u0.y, u1.x, u1.y);
    *reinterpret_cast<uint4*>(dst_i8 + 16) = make_uint4(u2.x, u2.y, u3.x, u3.y);
    if constexpr (GROUP_SIZE == 32) {
      sc_s[c_ld][r_ld] =
          bf16_bits_to_float(static_cast<short>(cur_scale & 0xFFFFu));
    } else {
      sc_s[c_ld * 2 + 0][r_ld] =
          bf16_bits_to_float(static_cast<short>(cur_scale & 0xFFFFu));
      sc_s[c_ld * 2 + 1][r_ld] =
          bf16_bits_to_float(static_cast<short>(cur_scale >> 16));
    }
    __syncthreads();  // Barrier 1: kv_i8_s, sc_s, idx_s ready

    // Issue HBM coalesced prefetch for NEXT tile while running MMA + Softmax
    int32_t next_slot = -1;
    uint4 next_data = make_uint4(0u, 0u, 0u, 0u);
    uint32_t next_scale = 0u;
    if (k0 + k_stride < topk) {
      const int next_ki = k0 + k_stride + r_ld;
      int32_t ns = (next_ki < topk) ? idx_row[next_ki] : -1;
      if (ns < 0 || static_cast<int64_t>(ns) >= total_slots) ns = -1;
      next_slot = ns;
      prefetch_kv_chunk<GROUP_SIZE, HAS_BLOCK_GAP>(
          kv_cache, next_slot, block_size, block_shift, block_gap, c_ld,
          next_data, next_scale);
    }

    // Zero-barrier all-(-1) tile detection via broadcast int4 + 2 shfl_xor:
    // sign bit of (a & b & c & d) is 1 iff all 16 slots in idx_s are negative.
    // All 4 waves read the exact same post-Barrier-1 idx_s[0..15] uniformly.
    const int4 iv = *reinterpret_cast<const int4*>(&idx_s[n0]);
    int all_neg = iv.x & iv.y & iv.z & iv.w;
    all_neg &= __shfl_xor_sync(KK_FULL_WAVE_MASK, all_neg, 16);
    all_neg &= __shfl_xor_sync(KK_FULL_WAVE_MASK, all_neg, 32);
    if (all_neg < 0) {
      __syncthreads();  // Guard idx_s read before next iteration overwrites it
      cur_slot = next_slot;
      cur_data = next_data;
      cur_scale = next_scale;
      continue;
    }

    // 2. Branchless Hybrid INT8-MMA Q @ K^T with broadcast float4 per-group
    // scales
    f32x4 s0 = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (GROUP_SIZE == 32) {
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        i32x4 sg = i32x4{0, 0, 0, 0};
        const int32_t kb0 = *reinterpret_cast<const int32_t*>(
            &kv_i8_s[row][q_d_base + (g * 2 + 0) * 16]);
        sg = MmaI8::mma(kb0, q_i8[g * 2 + 0], sg);
        const int32_t kb1 = *reinterpret_cast<const int32_t*>(
            &kv_i8_s[row][q_d_base + (g * 2 + 1) * 16]);
        sg = MmaI8::mma(kb1, q_i8[g * 2 + 1], sg);
        const float4 scv =
            *reinterpret_cast<const float4*>(&sc_s[wid * 4 + g][n0]);
        s0[0] = fmaf(static_cast<float>(sg[0]), scv.x, s0[0]);
        s0[1] = fmaf(static_cast<float>(sg[1]), scv.y, s0[1]);
        s0[2] = fmaf(static_cast<float>(sg[2]), scv.z, s0[2]);
        s0[3] = fmaf(static_cast<float>(sg[3]), scv.w, s0[3]);
      }
    } else {
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        i32x4 sg = i32x4{0, 0, 0, 0};
        const int32_t kb =
            *reinterpret_cast<const int32_t*>(&kv_i8_s[row][q_d_base + g * 16]);
        sg = MmaI8::mma(kb, q_i8[g], sg);
        const float4 scv =
            *reinterpret_cast<const float4*>(&sc_s[wid * 8 + g][n0]);
        s0[0] = fmaf(static_cast<float>(sg[0]), scv.x, s0[0]);
        s0[1] = fmaf(static_cast<float>(sg[1]), scv.y, s0[1]);
        s0[2] = fmaf(static_cast<float>(sg[2]), scv.z, s0[2]);
        s0[3] = fmaf(static_cast<float>(sg[3]), scv.w, s0[3]);
      }
    }

    if (valid_h) {
      *reinterpret_cast<float4*>(&red_s[wid][row][n0]) = make_float4(
          s0[0] * q_scale, s0[1] * q_scale, s0[2] * q_scale, s0[3] * q_scale);
    }
    __syncthreads();  // Barrier 2: red_s ready across all 4 waves

    // 3. In-Register Wave64 Online Softmax (0 extra LDS, 0 extra barrier!)
    float sc[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    if (valid_h) {
      const float4 p0 = *reinterpret_cast<const float4*>(&red_s[0][row][n0]);
      const float4 p1 = *reinterpret_cast<const float4*>(&red_s[1][row][n0]);
      const float4 p2 = *reinterpret_cast<const float4*>(&red_s[2][row][n0]);
      const float4 p3 = *reinterpret_cast<const float4*>(&red_s[3][row][n0]);
      sc[0] = (idx_s[n0 + 0] >= 0) ? (p0.x + p1.x + p2.x + p3.x) * sm_scale_log2
                                   : -1e30f;
      sc[1] = (idx_s[n0 + 1] >= 0) ? (p0.y + p1.y + p2.y + p3.y) * sm_scale_log2
                                   : -1e30f;
      sc[2] = (idx_s[n0 + 2] >= 0) ? (p0.z + p1.z + p2.z + p3.z) * sm_scale_log2
                                   : -1e30f;
      sc[3] = (idx_s[n0 + 3] >= 0) ? (p0.w + p1.w + p2.w + p3.w) * sm_scale_log2
                                   : -1e30f;
    }

    float tile_max = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
    tile_max =
        fmaxf(tile_max, __shfl_xor_sync(KK_FULL_WAVE_MASK, tile_max, 16));
    tile_max =
        fmaxf(tile_max, __shfl_xor_sync(KK_FULL_WAVE_MASK, tile_max, 32));
    const float new_m = fmaxf(m_max, tile_max);
    const float alpha = (m_max > -1e20f) ? exp2f(m_max - new_m) : 0.0f;

    float e0[4];
    float tile_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float ev = (sc[j] > -1e20f) ? exp2f(sc[j] - new_m) : 0.0f;
      e0[j] = ev;
      tile_sum += ev;
    }
    tile_sum += __shfl_xor_sync(KK_FULL_WAVE_MASK, tile_sum, 16);
    tile_sum += __shfl_xor_sync(KK_FULL_WAVE_MASK, tile_sum, 32);
    l_sum = fmaf(l_sum, alpha, tile_sum);

    if (new_m > m_max) {
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt][0] *= alpha;
        o_acc[dt][1] *= alpha;
        o_acc[dt][2] *= alpha;
        o_acc[dt][3] *= alpha;
      }
    }
    m_max = new_m;

    // 4. BF16-MMA P @ V: broadcast float4 per-group scale + fast byte_perm BF16
    // pack
    if constexpr (GROUP_SIZE == 32) {
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const float4 scv =
            *reinterpret_cast<const float4*>(&sc_s[wid * 4 + g][n0]);
        const uint32_t p01 =
            pack_f32x2_to_bf16x2_fast(e0[0] * scv.x, e0[1] * scv.y);
        const uint32_t p23 =
            pack_f32x2_to_bf16x2_fast(e0[2] * scv.z, e0[3] * scv.w);
        const bf16x4 pa = bf16x4{
            static_cast<short>(p01 & 0xFFFFu),
            static_cast<short>(p01 >> 16),
            static_cast<short>(p23 & 0xFFFFu),
            static_cast<short>(p23 >> 16),
        };
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int dt = g * 2 + sub;
          const int d_col = d_wave_base + dt * 16 + row;
          const uint32_t v01 = i8x2_to_bf16x2_exact(kv_i8_s[n0 + 0][d_col],
                                                    kv_i8_s[n0 + 1][d_col]);
          const uint32_t v23 = i8x2_to_bf16x2_exact(kv_i8_s[n0 + 2][d_col],
                                                    kv_i8_s[n0 + 3][d_col]);
          const bf16x4 vb = bf16x4{
              static_cast<short>(v01 & 0xFFFFu),
              static_cast<short>(v01 >> 16),
              static_cast<short>(v23 & 0xFFFFu),
              static_cast<short>(v23 >> 16),
          };
          o_acc[dt] = MmaBf16::mma(vb, pa, o_acc[dt]);
        }
      }
    } else {
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        const float4 scv =
            *reinterpret_cast<const float4*>(&sc_s[wid * 8 + dt][n0]);
        const uint32_t p01 =
            pack_f32x2_to_bf16x2_fast(e0[0] * scv.x, e0[1] * scv.y);
        const uint32_t p23 =
            pack_f32x2_to_bf16x2_fast(e0[2] * scv.z, e0[3] * scv.w);
        const bf16x4 pa = bf16x4{
            static_cast<short>(p01 & 0xFFFFu),
            static_cast<short>(p01 >> 16),
            static_cast<short>(p23 & 0xFFFFu),
            static_cast<short>(p23 >> 16),
        };
        const int d_col = d_wave_base + dt * 16 + row;
        const uint32_t v01 = i8x2_to_bf16x2_exact(kv_i8_s[n0 + 0][d_col],
                                                  kv_i8_s[n0 + 1][d_col]);
        const uint32_t v23 = i8x2_to_bf16x2_exact(kv_i8_s[n0 + 2][d_col],
                                                  kv_i8_s[n0 + 3][d_col]);
        const bf16x4 vb = bf16x4{
            static_cast<short>(v01 & 0xFFFFu),
            static_cast<short>(v01 >> 16),
            static_cast<short>(v23 & 0xFFFFu),
            static_cast<short>(v23 >> 16),
        };
        o_acc[dt] = MmaBf16::mma(vb, pa, o_acc[dt]);
      }
    }

    __syncthreads();  // Barrier 3: safe to overwrite kv_i8_s / sc_s next iter
    cur_slot = next_slot;
    cur_data = next_data;
    cur_scale = next_scale;
  }

  // Epilogue: vectorized coalesced writes (uint2 BF16 or float4 FP32)
  if (valid_h) {
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if constexpr (DIRECT_OUT) {
      short* dst_o = reinterpret_cast<short*>(
          direct_out +
          (static_cast<int64_t>(my_q) * num_heads + h_global) * 512 +
          d_wave_base);
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        const uint32_t w0 = pack_f32x2_to_bf16x2_u32(o_acc[dt][0] * inv_l,
                                                     o_acc[dt][1] * inv_l);
        const uint32_t w1 = pack_f32x2_to_bf16x2_u32(o_acc[dt][2] * inv_l,
                                                     o_acc[dt][3] * inv_l);
        *reinterpret_cast<uint2*>(dst_o + dt * 16 + grp * 4) =
            make_uint2(w0, w1);
      }
      if (wid == 0 && grp == 0 && direct_lse != nullptr) {
        direct_lse[static_cast<int64_t>(my_q) * num_heads + h_global] =
            (l_sum > 0.0f) ? ((m_max + log2f(l_sum)) * kLn2) : -INFINITY;
      }
    } else {
      const int64_t split_base =
          (static_cast<int64_t>(my_q) * num_splits + split_id) * num_heads;
      float* dst_o = partial_o + (split_base + h_global) * 512 + d_wave_base;
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        *reinterpret_cast<float4*>(dst_o + dt * 16 + grp * 4) =
            make_float4(o_acc[dt][0] * inv_l, o_acc[dt][1] * inv_l,
                        o_acc[dt][2] * inv_l, o_acc[dt][3] * inv_l);
      }
      if (wid == 0 && grp == 0) {
        // Keep partial_lse in log2 space for fast exp2f in combine kernel
        partial_lse[split_base + h_global] =
            (l_sum > 0.0f) ? (m_max + log2f(l_sum)) : -1e30f;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 4: Vectorized Split-K Combine -> BF16 output [num_q, H_q, 512] + LSE
//   - Block: 128 threads, each handles float4 (4 dims) -> 1 iter for D=512!
//   - partial_lse is in log2 space -> single-instruction exp2f weights.
// ---------------------------------------------------------------------------
__global__ void mx_mla_int4_splitk_combine_kernel(
    const float* __restrict__ partial_o,    // [num_q, num_splits, H_q, 512]
    const float* __restrict__ partial_lse,  // [num_q, num_splits, H_q] (log2)
    __maca_bfloat16* __restrict__ out,      // [num_q, H_q, 512]
    float* __restrict__ out_lse,            // [num_q, H_q] (natural log)
    int num_q, int num_heads, int num_splits) {
  constexpr float kLn2 = 0.6931471805599453f;
  const int q_idx = blockIdx.x;
  const int h = blockIdx.y;
  if (q_idx >= num_q || h >= num_heads) return;

  __shared__ float s_weights[64];
  __shared__ float s_inv_sum;

  if (threadIdx.x < 64) {
    const int s = threadIdx.x;
    const float v =
        (s < num_splits)
            ? partial_lse[(static_cast<int64_t>(q_idx) * num_splits + s) *
                              num_heads +
                          h]
            : -1e30f;
    float max_lse = v;
    max_lse = fmaxf(max_lse, __shfl_xor_sync(KK_FULL_WAVE_MASK, max_lse, 32));
    max_lse = fmaxf(max_lse, __shfl_xor_sync(KK_FULL_WAVE_MASK, max_lse, 16));
    max_lse = fmaxf(max_lse, __shfl_xor_sync(KK_FULL_WAVE_MASK, max_lse, 8));
    max_lse = fmaxf(max_lse, __shfl_xor_sync(KK_FULL_WAVE_MASK, max_lse, 4));
    max_lse = fmaxf(max_lse, __shfl_xor_sync(KK_FULL_WAVE_MASK, max_lse, 2));
    max_lse = fmaxf(max_lse, __shfl_xor_sync(KK_FULL_WAVE_MASK, max_lse, 1));

    const float w = (s < num_splits && max_lse > -1e20f && v > -1e20f)
                        ? exp2f(v - max_lse)
                        : 0.0f;
    s_weights[s] = w;
    float sum_exp = w;
    sum_exp += __shfl_xor_sync(KK_FULL_WAVE_MASK, sum_exp, 32);
    sum_exp += __shfl_xor_sync(KK_FULL_WAVE_MASK, sum_exp, 16);
    sum_exp += __shfl_xor_sync(KK_FULL_WAVE_MASK, sum_exp, 8);
    sum_exp += __shfl_xor_sync(KK_FULL_WAVE_MASK, sum_exp, 4);
    sum_exp += __shfl_xor_sync(KK_FULL_WAVE_MASK, sum_exp, 2);
    sum_exp += __shfl_xor_sync(KK_FULL_WAVE_MASK, sum_exp, 1);

    if (s == 0) {
      s_inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
      if (out_lse != nullptr) {
        out_lse[static_cast<int64_t>(q_idx) * num_heads + h] =
            (sum_exp > 0.0f) ? ((max_lse + log2f(sum_exp)) * kLn2) : -INFINITY;
      }
    }
  }
  __syncthreads();

  const float inv_sum = s_inv_sum;
  const int d4 = threadIdx.x * 4;  // 128 threads x 4 = 512 dims
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const int64_t base_q = static_cast<int64_t>(q_idx) * num_splits;
  for (int s = 0; s < num_splits; ++s) {
    const float w = s_weights[s];
    if (w > 0.0f) {
      const int64_t off = ((base_q + s) * num_heads + h) * 512 + d4;
      const float4 po = *reinterpret_cast<const float4*>(partial_o + off);
      acc.x = fmaf(w, po.x, acc.x);
      acc.y = fmaf(w, po.y, acc.y);
      acc.z = fmaf(w, po.z, acc.z);
      acc.w = fmaf(w, po.w, acc.w);
    }
  }
  short* dst = reinterpret_cast<short*>(
      out + (static_cast<int64_t>(q_idx) * num_heads + h) * 512 + d4);
  const uint32_t w0 =
      pack_f32x2_to_bf16x2_u32(acc.x * inv_sum, acc.y * inv_sum);
  const uint32_t w1 =
      pack_f32x2_to_bf16x2_u32(acc.z * inv_sum, acc.w * inv_sum);
  *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
}

}  // namespace kernvane_kernels

extern "C" {

int launch_mx_mla_int4_write(const void* kv_c_ptr, void* kv_cache_ptr,
                             const void* slot_mapping_ptr, int num_tokens,
                             int kv_c_stride_t, int64_t total_slots,
                             int64_t block_size, int64_t cache_stride_block,
                             int group_size, void* stream_ptr) {
  if (num_tokens <= 0) return 0;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  if (const int err = kernvane_kernels::check_maca_prelaunch(stream))
    return err;
  const dim3 grid(num_tokens);
  const dim3 block(64);
  if (group_size == 32) {
    kernvane_kernels::mx_mla_int4_write_kernel<32><<<grid, block, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(kv_c_ptr),
        reinterpret_cast<uint8_t*>(kv_cache_ptr),
        reinterpret_cast<const int64_t*>(slot_mapping_ptr), num_tokens,
        kv_c_stride_t, total_slots, block_size, cache_stride_block);
  } else if (group_size == 16) {
    kernvane_kernels::mx_mla_int4_write_kernel<16><<<grid, block, 0, stream>>>(
        reinterpret_cast<const __maca_bfloat16*>(kv_c_ptr),
        reinterpret_cast<uint8_t*>(kv_cache_ptr),
        reinterpret_cast<const int64_t*>(slot_mapping_ptr), num_tokens,
        kv_c_stride_t, total_slots, block_size, cache_stride_block);
  } else {
    return -1;
  }
  return static_cast<int>(mcGetLastError());
}

int launch_mx_mla_int4_gather_upconvert(
    const void* kv_cache_ptr, void* dst_bf16_ptr, const void* slot_indices_ptr,
    int num_tokens, int dst_stride_t, int64_t total_slots, int64_t block_size,
    int64_t cache_stride_block, int group_size, void* stream_ptr) {
  if (num_tokens <= 0) return 0;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  if (const int err = kernvane_kernels::check_maca_prelaunch(stream))
    return err;
  const dim3 grid(num_tokens);
  const dim3 block(64);
  if (group_size == 32) {
    kernvane_kernels::mx_mla_int4_gather_upconvert_kernel<32>
        <<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(kv_cache_ptr),
            reinterpret_cast<__maca_bfloat16*>(dst_bf16_ptr),
            reinterpret_cast<const int64_t*>(slot_indices_ptr), num_tokens,
            dst_stride_t, total_slots, block_size, cache_stride_block);
  } else if (group_size == 16) {
    kernvane_kernels::mx_mla_int4_gather_upconvert_kernel<16>
        <<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(kv_cache_ptr),
            reinterpret_cast<__maca_bfloat16*>(dst_bf16_ptr),
            reinterpret_cast<const int64_t*>(slot_indices_ptr), num_tokens,
            dst_stride_t, total_slots, block_size, cache_stride_block);
  } else {
    return -1;
  }
  return static_cast<int>(mcGetLastError());
}

int launch_mx_mla_int4_sparse_decode_v3(
    const void* q_ptr, const void* kv_cache_ptr, const void* indices_ptr,
    void* partial_o_ptr, void* partial_lse_ptr, void* out_ptr,
    void* out_lse_ptr, float softmax_scale, int num_q, int num_heads, int topk,
    int num_splits, int q_stride_q, int q_stride_h, int64_t total_slots,
    int block_size, int64_t block_gap, int group_size, int q_pack,
    int seq_len_q, int idx_stride_req, void* stream_ptr) {
  if (num_q <= 0 || num_heads <= 0) return 0;
  if (num_splits < 1 || num_splits > 64) return -2;
  if (group_size != 32 && group_size != 16) return -1;
  if (q_pack != 1 && q_pack != 2) return -3;
  mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
  if (const int err = kernvane_kernels::check_maca_prelaunch(stream))
    return err;
  const bool use_h8 = (num_heads <= 8);
  const int eff_q_pack = (q_pack == 2 && use_h8 && seq_len_q >= 2) ? 2 : 1;
  const int h_tile = use_h8 ? 8 : 16;
  const int head_groups = (num_heads + h_tile - 1) / h_tile;
  const int eff_seq_q = (seq_len_q >= 1) ? seq_len_q : 1;
  const int grid_x = (eff_q_pack == 2)
                         ? ((num_q / eff_seq_q) * ((eff_seq_q + 1) >> 1))
                         : num_q;
  const dim3 grid_split(grid_x, num_splits, head_groups);
  const dim3 block_split(256);
  const bool has_gap = (block_gap != 0);
  const int block_shift =
      (block_size > 0 && (block_size & (block_size - 1)) == 0)
          ? __builtin_ctz(static_cast<unsigned int>(block_size))
          : -1;

#define KK_LAUNCH_SPLITK(G, H, D, GAP, QP)                                    \
  kernvane_kernels::mx_mla_int4_sparse_decode_splitk_kernel<G, H, D, GAP, QP> \
      <<<grid_split, block_split, 0, stream>>>(                               \
          reinterpret_cast<const __maca_bfloat16*>(q_ptr),                    \
          reinterpret_cast<const uint8_t*>(kv_cache_ptr),                     \
          reinterpret_cast<const int32_t*>(indices_ptr),                      \
          reinterpret_cast<float*>(partial_o_ptr),                            \
          reinterpret_cast<float*>(partial_lse_ptr),                          \
          reinterpret_cast<__maca_bfloat16*>(out_ptr),                        \
          reinterpret_cast<float*>(out_lse_ptr), softmax_scale, num_q,        \
          num_heads, topk, num_splits, q_stride_q, q_stride_h, total_slots,   \
          block_size, block_shift, block_gap, eff_seq_q, idx_stride_req)

#define KK_LAUNCH_GAP(G, H, D, QP)          \
  do {                                      \
    if (has_gap) {                          \
      KK_LAUNCH_SPLITK(G, H, D, true, QP);  \
    } else {                                \
      KK_LAUNCH_SPLITK(G, H, D, false, QP); \
    }                                       \
  } while (0)

#define KK_LAUNCH_DIR(G, H, QP)       \
  do {                                \
    if (num_splits == 1) {            \
      KK_LAUNCH_GAP(G, H, true, QP);  \
    } else {                          \
      KK_LAUNCH_GAP(G, H, false, QP); \
    }                                 \
  } while (0)

  if (group_size == 32) {
    if (use_h8) {
      if (eff_q_pack == 2) {
        KK_LAUNCH_DIR(32, 8, 2);
      } else {
        KK_LAUNCH_DIR(32, 8, 1);
      }
    } else {
      KK_LAUNCH_DIR(32, 16, 1);
    }
  } else {
    if (use_h8) {
      if (eff_q_pack == 2) {
        KK_LAUNCH_DIR(16, 8, 2);
      } else {
        KK_LAUNCH_DIR(16, 8, 1);
      }
    } else {
      KK_LAUNCH_DIR(16, 16, 1);
    }
  }
#undef KK_LAUNCH_DIR
#undef KK_LAUNCH_GAP
#undef KK_LAUNCH_SPLITK

  if (num_splits > 1) {
    const dim3 grid_comb(num_q, num_heads);
    const dim3 block_comb(128);
    kernvane_kernels::
        mx_mla_int4_splitk_combine_kernel<<<grid_comb, block_comb, 0, stream>>>(
            reinterpret_cast<const float*>(partial_o_ptr),
            reinterpret_cast<const float*>(partial_lse_ptr),
            reinterpret_cast<__maca_bfloat16*>(out_ptr),
            reinterpret_cast<float*>(out_lse_ptr), num_q, num_heads,
            num_splits);
  }

  return static_cast<int>(mcGetLastError());
}

int launch_mx_mla_int4_sparse_decode_v2(
    const void* q_ptr, const void* kv_cache_ptr, const void* indices_ptr,
    void* partial_o_ptr, void* partial_lse_ptr, void* out_ptr,
    void* out_lse_ptr, float softmax_scale, int num_q, int num_heads, int topk,
    int num_splits, int q_stride_q, int q_stride_h, int64_t total_slots,
    int block_size, int64_t block_gap, int group_size, void* stream_ptr) {
  return launch_mx_mla_int4_sparse_decode_v3(
      q_ptr, kv_cache_ptr, indices_ptr, partial_o_ptr, partial_lse_ptr, out_ptr,
      out_lse_ptr, softmax_scale, num_q, num_heads, topk, num_splits,
      q_stride_q, q_stride_h, total_slots, block_size, block_gap, group_size, 1,
      1, topk, stream_ptr);
}

}  // extern "C"
