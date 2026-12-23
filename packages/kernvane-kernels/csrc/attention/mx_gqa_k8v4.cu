// SPDX-License-Identifier: Apache-2.0
// 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights
// Reserved.
//
// MetaX C550 Native MX-GQA-K8V4 Paged KV Cache Kernels:
//   - Key:   per-32 symmetric INT8 + BF16 scale (resists post-RoPE K outliers)
//   - Value: per-32 symmetric INT4 + BF16 scale (SWAR 4-op nibble unpack)
//   - Optional V-Only BF16 Shield (Sink + Local blocks): exact BF16 V in P@V
//     with zero extra kernel launches, zero extra SMEM, and 0 overhead when
//     off.
//   - Slot:  208 B (D=128) / 416 B (D=256), 16B aligned -> 2.46x vs BF16 HBM.
//
// Kernels:
//   1. mx_gqa_k8v4_write_vec_kernel         : vectorized 16B K8+V4 write (+
//   V-Shield)
//   2. mx_gqa_k8v4_dequant_kv_kernel        : vectorized varlen gather &
//   dequant (+ SW trim)
//   3. mx_gqa_k8v4_paged_decode_mma128_kernel: 4-Wave64 Hybrid MmaI8+MmaBf16
//   (D=128)
//   4. mx_gqa_k8v4_paged_decode_mma256_kernel: 4-Wave64 Hybrid MmaI8+MmaBf16
//   (D=256)
//   5. mx_gqa_k8v4_paged_qpack_kernel       : M=16 empty-row multi-Q packed
//   decode/MTP
//   6. mx_gqa_k8v4_reduce_splits_kernel     : base-2 log-sum-exp Split-K
//   reduction
//
// Zero unbounded device spin-waits; all loops strictly bounded; CUDAGraph-safe.

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "arch.cuh"
#include "kv_quant_atom.cuh"
#include "mma_atom.cuh"

#if defined(__MACACC__)
  #include "launch_guard.cuh"
using kkStream_t = mcStream_t;
static inline int kk_last_error() { return static_cast<int>(mcGetLastError()); }
#else
using kkStream_t = cudaStream_t;
static inline int kk_last_error() {
  return static_cast<int>(cudaGetLastError());
}
#endif

namespace kernvane_kernels {

namespace {

// ---------------------------------------------------------------------------
// Kernel 1: Online K8-G32 + V4-G32 Write (+ optional exact BF16 V-Shield copy)
// ---------------------------------------------------------------------------
template <int HEAD_DIM>
__global__ void mx_gqa_k8v4_write_kernel(
    const short* __restrict__ key_in,          // [T, H_kv, D] (strided)
    const short* __restrict__ val_in,          // [T, H_kv, D] (strided)
    uint8_t* __restrict__ kv_cache,            // [num_blocks, block_size, H_kv,
                                               // slot_bytes]
    const int64_t* __restrict__ slot_mapping,  // [T]
    const int32_t* __restrict__ blk_to_vshield,  // optional [num_blocks]
    short* __restrict__ vshield_pool,  // optional [num_shield, block_size,
                                       // H_kv, D]
    int num_tokens, int num_kv_heads, int64_t k_stride_t, int64_t k_stride_h,
    int64_t v_stride_t, int64_t v_stride_h, int64_t total_slots,
    int shield_size, int64_t block_size, int64_t cache_stride_block,
    int64_t cache_stride_slot, int64_t cache_stride_head) {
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
  const float kf =
      bf16_bits_to_float(key_in[static_cast<int64_t>(tok) * k_stride_t +
                                static_cast<int64_t>(kv_h) * k_stride_h + d]);
  float k_amax = fabsf(kf);
#pragma unroll
  for (int delta = 16; delta >= 1; delta >>= 1) {
    k_amax = fmaxf(k_amax, __shfl_xor_sync(KK_FULL_WAVE_MASK, k_amax, delta));
  }
  const short k_sc_bits =
      float_to_bf16_bits(fmaxf(k_amax, 1e-6f) * (1.0f / 127.0f));
  const float k_sc = bf16_bits_to_float(k_sc_bits);
  const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
  int kq = static_cast<int>(rintf(kf * k_inv));
  kq = (kq < -127) ? -127 : ((kq > 127) ? 127 : kq);
  reinterpret_cast<int8_t*>(dst + Layout::kKeyOffset)[d] =
      static_cast<int8_t>(kq);
  if (lane32 == 0) {
    reinterpret_cast<short*>(dst + Layout::kKeyScaleOffset)[g] = k_sc_bits;
  }

  // 2. Value: per-32 symmetric INT4 + BF16 scale (+ optional exact BF16
  // V-Shield mirror)
  const short v_raw = val_in[static_cast<int64_t>(tok) * v_stride_t +
                             static_cast<int64_t>(kv_h) * v_stride_h + d];
  if (blk_to_vshield != nullptr) {
    const int32_t vs_id = blk_to_vshield[blk];
    if (vs_id >= 0 && vs_id < shield_size) {
      const int64_t vs_off =
          ((static_cast<int64_t>(vs_id) * block_size + off) * num_kv_heads +
           kv_h) *
              HEAD_DIM +
          d;
      vshield_pool[vs_off] = v_raw;
    }
  }

  const float vf = bf16_bits_to_float(v_raw);
  float v_amax = fabsf(vf);
#pragma unroll
  for (int delta = 16; delta >= 1; delta >>= 1) {
    v_amax = fmaxf(v_amax, __shfl_xor_sync(KK_FULL_WAVE_MASK, v_amax, delta));
  }
  const short v_sc_bits =
      float_to_bf16_bits(fmaxf(v_amax, 1e-6f) * (1.0f / 7.0f));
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

// Vectorized 256-thread block-granular K8-G32 + V4-G32 write (16B uint4 loads,
// 8B uint2 INT8 Key stores, 4B uint32 INT4 Value stores, 8-16x fewer CTAs).
// Uses exact rintf rounding so output is 0-byte bit-exact vs scalar write.
template <int HEAD_DIM>
__global__ void __launch_bounds__(256) mx_gqa_k8v4_write_vec_kernel(
    const short* __restrict__ key_in, const short* __restrict__ val_in,
    uint8_t* __restrict__ kv_cache, const int64_t* __restrict__ slot_mapping,
    const int32_t* __restrict__ blk_to_vshield,
    short* __restrict__ vshield_pool, int num_tokens, int num_kv_heads,
    int64_t k_stride_t, int64_t k_stride_h, int64_t v_stride_t,
    int64_t v_stride_h, int64_t total_slots, int shield_size,
    int64_t block_size, int64_t cache_stride_block, int64_t cache_stride_slot,
    int64_t cache_stride_head) {
  using Layout = MxGqaK8V4Layout<HEAD_DIM>;
  constexpr int kThreadsPerTok = HEAD_DIM / 8;       // 16 (D=128) or 32 (D=256)
  constexpr int kToksPerCta = 256 / kThreadsPerTok;  // 16 (D=128) or 8 (D=256)

  const int kv_h = blockIdx.y;
  if (kv_h >= num_kv_heads) return;

  const int tid = threadIdx.x;
  const int tok_in_cta = tid / kThreadsPerTok;
  const int t_lane = tid & (kThreadsPerTok - 1);
  const int tok = blockIdx.x * kToksPerCta + tok_in_cta;
  if (tok >= num_tokens) return;

  const int64_t slot = slot_mapping[tok];
  if (slot < 0 || slot >= total_slots) return;

  const int d0 = t_lane * 8;
  const int g = d0 >> 5;
  const int lane4 = t_lane & 3;  // 4 consecutive lanes share one G=32 group

  const int64_t blk = slot / block_size;
  const int64_t off = slot - blk * block_size;
  uint8_t* dst = kv_cache + blk * cache_stride_block + off * cache_stride_slot +
                 static_cast<int64_t>(kv_h) * cache_stride_head;

  // 1. Key: 16B uint4 BF16 load -> 4-lane warp amax -> 8B uint2 INT8 store
  const uint4 kraw = *reinterpret_cast<const uint4*>(
      key_in + static_cast<int64_t>(tok) * k_stride_t +
      static_cast<int64_t>(kv_h) * k_stride_h + d0);
  const short* ks = reinterpret_cast<const short*>(&kraw);
  float kf[8];
  float k_amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    kf[i] = bf16_bits_to_float(ks[i]);
    k_amax = fmaxf(k_amax, fabsf(kf[i]));
  }
  k_amax = fmaxf(k_amax, __shfl_xor_sync(KK_FULL_WAVE_MASK, k_amax, 1));
  k_amax = fmaxf(k_amax, __shfl_xor_sync(KK_FULL_WAVE_MASK, k_amax, 2));
  const short k_sc_bits =
      float_to_bf16_bits(fmaxf(k_amax, 1e-6f) * (1.0f / 127.0f));
  const float k_sc = bf16_bits_to_float(k_sc_bits);
  const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;

  int8_t kq[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int q = static_cast<int>(rintf(kf[i] * k_inv));
    kq[i] = static_cast<int8_t>((q < -127) ? -127 : ((q > 127) ? 127 : q));
  }
  const uint32_t kp0 =
      static_cast<uint32_t>(pack_i8x4(kq[0], kq[1], kq[2], kq[3]));
  const uint32_t kp1 =
      static_cast<uint32_t>(pack_i8x4(kq[4], kq[5], kq[6], kq[7]));
  *reinterpret_cast<uint2*>(dst + Layout::kKeyOffset + d0) =
      make_uint2(kp0, kp1);
  if (lane4 == 0) {
    reinterpret_cast<short*>(dst + Layout::kKeyScaleOffset)[g] = k_sc_bits;
  }

  // 2. Value: 16B uint4 BF16 load -> optional 16B V-Shield -> 4B uint32 INT4
  // store
  const uint4 vraw = *reinterpret_cast<const uint4*>(
      val_in + static_cast<int64_t>(tok) * v_stride_t +
      static_cast<int64_t>(kv_h) * v_stride_h + d0);
  if (blk_to_vshield != nullptr && vshield_pool != nullptr) {
    const int32_t vs_id = blk_to_vshield[blk];
    if (vs_id >= 0 && vs_id < shield_size) {
      const int64_t vs_off =
          ((static_cast<int64_t>(vs_id) * block_size + off) * num_kv_heads +
           kv_h) *
              HEAD_DIM +
          d0;
      *reinterpret_cast<uint4*>(vshield_pool + vs_off) = vraw;
    }
  }
  const short* vs = reinterpret_cast<const short*>(&vraw);
  float vf[8];
  float v_amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    vf[i] = bf16_bits_to_float(vs[i]);
    v_amax = fmaxf(v_amax, fabsf(vf[i]));
  }
  v_amax = fmaxf(v_amax, __shfl_xor_sync(KK_FULL_WAVE_MASK, v_amax, 1));
  v_amax = fmaxf(v_amax, __shfl_xor_sync(KK_FULL_WAVE_MASK, v_amax, 2));
  const short v_sc_bits =
      float_to_bf16_bits(fmaxf(v_amax, 1e-6f) * (1.0f / 7.0f));
  const float v_sc = bf16_bits_to_float(v_sc_bits);
  const float v_inv = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;

  int8_t vq[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int q = static_cast<int>(rintf(vf[i] * v_inv));
    vq[i] = static_cast<int8_t>((q < -7) ? -7 : ((q > 7) ? 7 : q));
  }
  const uint8_t b0 = pack_int4x2_sym(vq[0], vq[1]);
  const uint8_t b1 = pack_int4x2_sym(vq[2], vq[3]);
  const uint8_t b2 = pack_int4x2_sym(vq[4], vq[5]);
  const uint8_t b3 = pack_int4x2_sym(vq[6], vq[7]);
  const uint32_t vp =
      static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
      (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
  *reinterpret_cast<uint32_t*>(dst + Layout::kValOffset + (d0 >> 1)) = vp;
  if (lane4 == 0) {
    reinterpret_cast<short*>(dst + Layout::kValScaleOffset)[g] = v_sc_bits;
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Vectorized Varlen Gather & Dequantize Cached K8V4 -> BF16
//   - 256 threads/CTA processing kToksPerCta tokens (16 for D=128, 8 for D=256)
//   - 1 thread = 8 consecutive elements inside one G=32 quant group:
//       * Coalesced 8B uint2 INT8 Key load -> 16B uint4 BF16 store
//       * Coalesced 4B uint32 INT4 Value load (or 16B uint4 V-Shield copy) ->
//       16B uint4 BF16 store
//   - Binary search & block_table lookup done once per token in LDS (16-32x
//   fewer lookups)
//   - Grid reduced 8-16x vs 1-CTA-per-token scalar kernel (~3.5-4x higher HBM
//   bandwidth)
// ---------------------------------------------------------------------------
template <int HEAD_DIM>
__global__ void __launch_bounds__(256) mx_gqa_k8v4_dequant_kv_kernel(
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cu_seqlens_k,
    const int32_t* __restrict__ req_win_start,  // optional [num_reqs] SW start
                                                // pos
    const int32_t* __restrict__ blk_to_vshield,
    const short* __restrict__ vshield_pool,
    short* __restrict__ k_out,  // [total_k, H_kv, D] contiguous BF16
    short* __restrict__ v_out,  // [total_k, H_kv, D] contiguous BF16
    int num_reqs, int total_k, int num_kv_heads, int num_blocks, int table_rows,
    int table_width, int shield_size, int block_table_stride, int block_size,
    int64_t cache_stride_block, int64_t cache_stride_slot,
    int64_t cache_stride_head) {
  using Layout = MxGqaK8V4Layout<HEAD_DIM>;
  constexpr int kThreadsPerTok = HEAD_DIM / 8;       // 16 (D=128) or 32 (D=256)
  constexpr int kToksPerCta = 256 / kThreadsPerTok;  // 16 (D=128) or 8 (D=256)

  __shared__ int32_t s_blk_id[kToksPerCta];
  __shared__ int32_t s_blk_off[kToksPerCta];
  __shared__ int32_t s_vs_id[kToksPerCta];

  const int kv_h = blockIdx.y;
  if (kv_h >= num_kv_heads) return;

  const int tid = threadIdx.x;
  const int base_tok = blockIdx.x * kToksPerCta;
  if (tid < kToksPerCta) {
    const int t = base_tok + tid;
    if (t < total_k) {
      int lo = 0;
      int hi = num_reqs;
      while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu_seqlens_k[mid] <= t) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      const int pos = (req_win_start != nullptr ? req_win_start[lo] : 0) +
                      (t - cu_seqlens_k[lo]);
      const int blk_idx = pos / block_size;
      const int blk_off = pos - blk_idx * block_size;
      const int blk_id =
          (pos >= 0 && lo < table_rows && blk_idx < table_width)
              ? block_table[static_cast<int64_t>(lo) * block_table_stride +
                            blk_idx]
              : -1;
      s_blk_id[tid] = blk_id;
      s_blk_off[tid] = blk_off;
      s_vs_id[tid] =
          (blk_to_vshield != nullptr && blk_id >= 0 && blk_id < num_blocks)
              ? blk_to_vshield[blk_id]
              : -1;
    } else {
      s_blk_id[tid] = -1;
      s_blk_off[tid] = 0;
      s_vs_id[tid] = -1;
    }
  }
  __syncthreads();

  const int tok_in_cta = tid / kThreadsPerTok;
  const int t_lane = tid & (kThreadsPerTok - 1);
  const int tok = base_tok + tok_in_cta;
  if (tok >= total_k) return;

  const int blk_id = s_blk_id[tok_in_cta];
  const int blk_off = s_blk_off[tok_in_cta];
  const int vs_id = s_vs_id[tok_in_cta];
  const int d0 = t_lane * 8;
  const int g = d0 >> 5;

  const int64_t out_off =
      (static_cast<int64_t>(tok) * num_kv_heads + kv_h) * HEAD_DIM + d0;

  if (blk_id < 0 || blk_id >= num_blocks) {
    *reinterpret_cast<uint4*>(k_out + out_off) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(v_out + out_off) = make_uint4(0, 0, 0, 0);
    return;
  }
  const uint8_t* src = kv_cache +
                       static_cast<int64_t>(blk_id) * cache_stride_block +
                       static_cast<int64_t>(blk_off) * cache_stride_slot +
                       static_cast<int64_t>(kv_h) * cache_stride_head;

  // 1. Key INT8 -> BF16 (coalesced 8B uint2 load -> 16B uint4 store)
  const float k_sc = bf16_bits_to_float(
      reinterpret_cast<const short*>(src + Layout::kKeyScaleOffset)[g]);
  const uint2 kq8 =
      *reinterpret_cast<const uint2*>(src + Layout::kKeyOffset + d0);
  const int8_t* kb = reinterpret_cast<const int8_t*>(&kq8);
  const uint32_t kw0 = pack_f32x2_to_bf16x2_u32(
      static_cast<float>(kb[0]) * k_sc, static_cast<float>(kb[1]) * k_sc);
  const uint32_t kw1 = pack_f32x2_to_bf16x2_u32(
      static_cast<float>(kb[2]) * k_sc, static_cast<float>(kb[3]) * k_sc);
  const uint32_t kw2 = pack_f32x2_to_bf16x2_u32(
      static_cast<float>(kb[4]) * k_sc, static_cast<float>(kb[5]) * k_sc);
  const uint32_t kw3 = pack_f32x2_to_bf16x2_u32(
      static_cast<float>(kb[6]) * k_sc, static_cast<float>(kb[7]) * k_sc);
  *reinterpret_cast<uint4*>(k_out + out_off) = make_uint4(kw0, kw1, kw2, kw3);

  // 2. Value: V-Shield 16B BF16 copy or INT4 -> BF16 (4B uint32 load -> 16B
  // uint4 store)
  if (vs_id >= 0 && vs_id < shield_size) {
    const int64_t vs_off =
        ((static_cast<int64_t>(vs_id) * block_size + blk_off) * num_kv_heads +
         kv_h) *
            HEAD_DIM +
        d0;
    *reinterpret_cast<uint4*>(v_out + out_off) =
        *reinterpret_cast<const uint4*>(vshield_pool + vs_off);
    return;
  }

  const float v_sc = bf16_bits_to_float(
      reinterpret_cast<const short*>(src + Layout::kValScaleOffset)[g]);
  const uint32_t vq8 =
      *reinterpret_cast<const uint32_t*>(src + Layout::kValOffset + (d0 >> 1));
  const bf16x4 lo4 =
      unpack_int4x4_to_bf16x4(static_cast<uint16_t>(vq8 & 0xFFFFu), v_sc);
  const bf16x4 hi4 =
      unpack_int4x4_to_bf16x4(static_cast<uint16_t>(vq8 >> 16), v_sc);
  const uint32_t vw0 =
      static_cast<uint32_t>(static_cast<uint16_t>(lo4[0])) |
      (static_cast<uint32_t>(static_cast<uint16_t>(lo4[1])) << 16);
  const uint32_t vw1 =
      static_cast<uint32_t>(static_cast<uint16_t>(lo4[2])) |
      (static_cast<uint32_t>(static_cast<uint16_t>(lo4[3])) << 16);
  const uint32_t vw2 =
      static_cast<uint32_t>(static_cast<uint16_t>(hi4[0])) |
      (static_cast<uint32_t>(static_cast<uint16_t>(hi4[1])) << 16);
  const uint32_t vw3 =
      static_cast<uint32_t>(static_cast<uint16_t>(hi4[2])) |
      (static_cast<uint32_t>(static_cast<uint16_t>(hi4[3])) << 16);
  *reinterpret_cast<uint4*>(v_out + out_off) = make_uint4(vw0, vw1, vw2, vw3);
}

// ---------------------------------------------------------------------------
// Kernel 3a: Hybrid INT8-MMA (Q@K^T) + BF16-MMA (P@V) TensorCore FlashDecoding
//            for HEAD_DIM == 128 (4 independent Wave64s, 0 CTA barriers in
//            loop, SMEM reuse 9.75 KB, 100% coalesced 128B loads, templated
//            V-Shield).
// ---------------------------------------------------------------------------
template <bool DIRECT_OUT, bool USE_VSHIELD>
__global__ void __launch_bounds__(256) mx_gqa_k8v4_paged_decode_mma128_kernel(
    const short* __restrict__ q_in, const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens, const int32_t* __restrict__ q_req_ids,
    const int32_t* __restrict__ q_ctx_lens,
    const int32_t* __restrict__ blk_to_vshield,
    const short* __restrict__ vshield_pool, float* __restrict__ partial_o,
    float* __restrict__ partial_lse, short* __restrict__ direct_out,
    float softmax_scale, int num_q, int num_heads, int num_kv_heads,
    int num_g_tiles, int num_splits, int sliding_window, int num_blocks,
    int table_rows, int table_width, int shield_size, int block_table_stride,
    int block_size, int bs_shift, int64_t q_stride_q, int64_t q_stride_h,
    int64_t out_stride_q, int64_t out_stride_h, int64_t cache_stride_block,
    int64_t cache_stride_slot, int64_t cache_stride_head) {
  using Layout = MxGqaK8V4Layout<128>;
  using MmaI8 = MmaAtom_Wave64_16x16x16_I8;
  using MmaBf16 = MmaAtom_Wave64_16x16x16_BF16;

  constexpr int kGTile = 16;
  constexpr int kBN = 16;
  constexpr int kStr = 136;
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

  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;
  const int row = lane & 15;
  const int grp = lane >> 4;
  const int n0 = grp * 4;
  const int q_d_base = grp * 4;

  const bool valid_h = (row < g_count);
  const int h_global = h_base + row;

  const int req_idx = (q_req_ids != nullptr) ? q_req_ids[q_idx] : q_idx;
  const int len =
      (req_idx >= 0 && req_idx < table_rows)
          ? ((q_ctx_lens != nullptr) ? q_ctx_lens[q_idx] : seq_lens[req_idx])
          : 0;
  const int seq_len =
      len <= static_cast<int64_t>(table_width) * block_size ? len : 0;

  if (seq_len <= 0) {
    if (wid == 0 && valid_h) {
      if constexpr (DIRECT_OUT) {
        short* dst = direct_out + static_cast<int64_t>(q_idx) * out_stride_q +
                     static_cast<int64_t>(h_global) * out_stride_h;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
          *reinterpret_cast<uint2*>(dst + dt * 16 + grp * 4) =
              make_uint2(0u, 0u);
        }
      } else if (grp == 0) {
        partial_lse[(static_cast<int64_t>(q_idx) * num_heads + h_global) *
                        num_splits +
                    split_id] = -INFINITY;
      }
    }
    return;
  }

  const int win_start = (sliding_window > 0 && seq_len > sliding_window)
                            ? (seq_len - sliding_window)
                            : 0;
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
          *reinterpret_cast<uint2*>(dst + dt * 16 + grp * 4) =
              make_uint2(0u, 0u);
        }
      } else if (grp == 0) {
        partial_lse[(static_cast<int64_t>(q_idx) * num_heads + h_global) *
                        num_splits +
                    split_id] = -INFINITY;
      }
    }
    return;
  }

  int32_t q_i8[8];
  float q_scale_log2 = 0.0f;
  if (valid_h) {
    const short* q_h = q_in + static_cast<int64_t>(q_idx) * q_stride_q +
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
    q_scale_log2 = qmax * (1.0f / 127.0f) * sm_scale_log2;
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

  // Reused SMEM: buf holds K first, then unpacked V (9.75 KB -> high
  // occupancy!)
  union SharedBuf {
    struct {
      int8_t buf[4][kBN][kStr];
      float sc[4][4][kBN + 4];
    } kv;
    struct {
      float red_m[4][kGTile];
      float red_l[4][kGTile];
      float red_o[4][kGTile][32];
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

  // Coalesced 128B K-load (8 lanes x 16B = 128B contiguous) & 64B V-load
  const int r8 = lane >> 3;
  const int c8 = lane & 7;
  const int r4 = lane >> 2;
  const int c4 = lane & 3;
  const int bs_mask = block_size - 1;
  const int32_t* bt_row =
      block_table + static_cast<int64_t>(req_idx) * block_table_stride;
  const int64_t head_base_off = static_cast<int64_t>(kv_h) * cache_stride_head;

  auto tok_ptr = [&](int t) -> const uint8_t* {
    const int blk_idx = (bs_shift >= 0) ? (t >> bs_shift) : (t / block_size);
    const int blk_off =
        (bs_shift >= 0) ? (t & bs_mask) : (t - blk_idx * block_size);
    const int blk_id = bt_row[blk_idx];
    if (blk_id < 0 || blk_id >= num_blocks) return nullptr;
    return kv_cache + static_cast<int64_t>(blk_id) * cache_stride_block +
           static_cast<int64_t>(blk_off) * cache_stride_slot + head_base_off;
  };

  // Single-pass branchless fast-path burst load of K (128B) + V (64B) + scales
  auto prefetch_tile = [&](int t0, uint4& kr0, uint4& kr1, uint4& vr,
                           short& ksc0, short& ksc1, short& vsc, int32_t& vs_id,
                           int& blk_off0) {
    const int vtoks = (t_end - t0 < kBN) ? (t_end - t0) : kBN;
    const bool sblk = ((t0 & 15) == 0) && (block_size % 16 == 0);
    vs_id = -1;
    blk_off0 = 0;
    if (sblk && vtoks == kBN) {
      const int b_idx0 = (bs_shift >= 0) ? (t0 >> bs_shift) : (t0 / block_size);
      blk_off0 = (bs_shift >= 0) ? (t0 & bs_mask) : (t0 - b_idx0 * block_size);
      const int32_t bid0 = bt_row[b_idx0];
      if (bid0 < 0 || bid0 >= num_blocks) {
        kr0 = kr1 = vr = make_uint4(0, 0, 0, 0);
        ksc0 = ksc1 = vsc = 0;
        return;
      }
      const uint8_t* base0 =
          kv_cache + static_cast<int64_t>(bid0) * cache_stride_block +
          static_cast<int64_t>(blk_off0) * cache_stride_slot + head_base_off;
      if constexpr (USE_VSHIELD) {
        vs_id = blk_to_vshield[bid0];
        if (vs_id >= shield_size) vs_id = -1;
      }
      const uint8_t* p0 = base0 + r8 * cache_stride_slot;
      const uint8_t* p1 = base0 + (r8 + 8) * cache_stride_slot;
      const uint8_t* pv = base0 + r4 * cache_stride_slot;
      kr0 = *reinterpret_cast<const uint4*>(p0 + Layout::kKeyOffset + c8 * 16);
      kr1 = *reinterpret_cast<const uint4*>(p1 + Layout::kKeyOffset + c8 * 16);
      vr = *reinterpret_cast<const uint4*>(pv + Layout::kValOffset + c4 * 16);
      ksc0 =
          reinterpret_cast<const short*>(p0 + Layout::kKeyScaleOffset)[c8 & 3];
      ksc1 =
          reinterpret_cast<const short*>(p1 + Layout::kKeyScaleOffset)[c8 & 3];
      vsc = reinterpret_cast<const short*>(pv + Layout::kValScaleOffset)[c4];
      return;
    }
    const uint8_t* base0 = nullptr;
    if (sblk) {
      const int b_idx0 = (bs_shift >= 0) ? (t0 >> bs_shift) : (t0 / block_size);
      blk_off0 = (bs_shift >= 0) ? (t0 & bs_mask) : (t0 - b_idx0 * block_size);
      const int32_t bid0 = bt_row[b_idx0];
      if (bid0 < 0 || bid0 >= num_blocks) {
        kr0 = kr1 = vr = make_uint4(0, 0, 0, 0);
        ksc0 = ksc1 = vsc = 0;
        return;
      }
      base0 = kv_cache + static_cast<int64_t>(bid0) * cache_stride_block +
              static_cast<int64_t>(blk_off0) * cache_stride_slot +
              head_base_off;
      if constexpr (USE_VSHIELD) {
        vs_id = blk_to_vshield[bid0];
        if (vs_id >= shield_size) vs_id = -1;
      }
    }
    const uint8_t* p0 = (r8 < vtoks) ? (sblk ? (base0 + r8 * cache_stride_slot)
                                             : tok_ptr(t0 + r8))
                                     : nullptr;
    const uint8_t* p1 = (r8 + 8 < vtoks)
                            ? (sblk ? (base0 + (r8 + 8) * cache_stride_slot)
                                    : tok_ptr(t0 + r8 + 8))
                            : nullptr;
    const uint8_t* pv = (r4 < vtoks) ? (sblk ? (base0 + r4 * cache_stride_slot)
                                             : tok_ptr(t0 + r4))
                                     : nullptr;
    kr0 =
        (p0 != nullptr)
            ? *reinterpret_cast<const uint4*>(p0 + Layout::kKeyOffset + c8 * 16)
            : make_uint4(0u, 0u, 0u, 0u);
    kr1 =
        (p1 != nullptr)
            ? *reinterpret_cast<const uint4*>(p1 + Layout::kKeyOffset + c8 * 16)
            : make_uint4(0u, 0u, 0u, 0u);
    vr =
        (pv != nullptr)
            ? *reinterpret_cast<const uint4*>(pv + Layout::kValOffset + c4 * 16)
            : make_uint4(0u, 0u, 0u, 0u);
    ksc0 =
        (p0 != nullptr && c8 < 4)
            ? reinterpret_cast<const short*>(p0 + Layout::kKeyScaleOffset)[c8]
            : 0;
    ksc1 =
        (p1 != nullptr && c8 < 4)
            ? reinterpret_cast<const short*>(p1 + Layout::kKeyScaleOffset)[c8]
            : 0;
    vsc = (pv != nullptr)
              ? reinterpret_cast<const short*>(pv + Layout::kValScaleOffset)[c4]
              : 0;
  };

  const int wave_t0_init = t_start + wid * kBN;
  if (wave_t0_init < t_end) {
    uint4 cur_kr0, cur_kr1, cur_vr;
    short cur_ksc0, cur_ksc1, cur_vsc;
    int32_t cur_vs_id;
    int cur_blk_off0;
    prefetch_tile(wave_t0_init, cur_kr0, cur_kr1, cur_vr, cur_ksc0, cur_ksc1,
                  cur_vsc, cur_vs_id, cur_blk_off0);

    for (int t0 = wave_t0_init; t0 < t_end; t0 += 4 * kBN) {
      const int valid_toks = (t_end - t0 < kBN) ? (t_end - t0) : kBN;

      // 1. Stage K into reused SMEM
      *reinterpret_cast<uint4*>(&smem.kv.buf[wid][r8][c8 * 16]) = cur_kr0;
      *reinterpret_cast<uint4*>(&smem.kv.buf[wid][r8 + 8][c8 * 16]) = cur_kr1;
      if (c8 < 4) {
        smem.kv.sc[wid][c8][r8] = bf16_bits_to_float(cur_ksc0);
        smem.kv.sc[wid][c8][r8 + 8] = bf16_bits_to_float(cur_ksc1);
      }
      __syncwarp();

      // 2. Hybrid INT8-MMA Q @ K^T
      f32x4 s0 = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        i32x4 sg = i32x4{0, 0, 0, 0};
        const int32_t kb0 = *reinterpret_cast<const int32_t*>(
            &smem.kv.buf[wid][row][q_d_base + (g * 2 + 0) * 16]);
        sg = MmaI8::mma(kb0, q_i8[g * 2 + 0], sg);
        const int32_t kb1 = *reinterpret_cast<const int32_t*>(
            &smem.kv.buf[wid][row][q_d_base + (g * 2 + 1) * 16]);
        sg = MmaI8::mma(kb1, q_i8[g * 2 + 1], sg);
        const float4 scv =
            *reinterpret_cast<const float4*>(&smem.kv.sc[wid][g][n0]);
        s0[0] = fmaf(static_cast<float>(sg[0]), scv.x, s0[0]);
        s0[1] = fmaf(static_cast<float>(sg[1]), scv.y, s0[1]);
        s0[2] = fmaf(static_cast<float>(sg[2]), scv.z, s0[2]);
        s0[3] = fmaf(static_cast<float>(sg[3]), scv.w, s0[3]);
      }

      // 3. In-register Wave64 online softmax
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        s0[j] = (n0 + j < valid_toks) ? (s0[j] * q_scale_log2) : -1e30f;
      }
      float m_tile = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3]));
      m_tile = fmaxf(m_tile, __shfl_xor_sync(KK_FULL_WAVE_MASK, m_tile, 16));
      m_tile = fmaxf(m_tile, __shfl_xor_sync(KK_FULL_WAVE_MASK, m_tile, 32));

      const float m_new = fmaxf(m_max, m_tile);
      const float alpha =
          (m_max > -1e29f && m_new > -1e29f) ? exp2f(m_max - m_new) : 0.0f;
      float e0[4];
      e0[0] = (s0[0] > -1e29f) ? exp2f(s0[0] - m_new) : 0.0f;
      e0[1] = (s0[1] > -1e29f) ? exp2f(s0[1] - m_new) : 0.0f;
      e0[2] = (s0[2] > -1e29f) ? exp2f(s0[2] - m_new) : 0.0f;
      e0[3] = (s0[3] > -1e29f) ? exp2f(s0[3] - m_new) : 0.0f;

      float l_tile = (e0[0] + e0[1]) + (e0[2] + e0[3]);
      l_tile += __shfl_xor_sync(KK_FULL_WAVE_MASK, l_tile, 16);
      l_tile += __shfl_xor_sync(KK_FULL_WAVE_MASK, l_tile, 32);

      l_sum = fmaf(l_sum, alpha, l_tile);
      if (m_new > m_max) {
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
          o_acc[dt][0] *= alpha;
          o_acc[dt][1] *= alpha;
          o_acc[dt][2] *= alpha;
          o_acc[dt][3] *= alpha;
        }
      }
      m_max = m_new;

      // 4. Unpack prefetched V into reused SMEM, then overlap NEXT tile
      // prefetch with P@V!
      if (!USE_VSHIELD || cur_vs_id < 0) {
        __syncwarp();
        int8_t* dst_v = &smem.kv.buf[wid][r4][c4 * 32];
        const uint2 vu0 = unpack_int4x8_to_i8x8_u2(cur_vr.x);
        const uint2 vu1 = unpack_int4x8_to_i8x8_u2(cur_vr.y);
        const uint2 vu2 = unpack_int4x8_to_i8x8_u2(cur_vr.z);
        const uint2 vu3 = unpack_int4x8_to_i8x8_u2(cur_vr.w);
        *reinterpret_cast<uint4*>(dst_v + 0) =
            make_uint4(vu0.x, vu0.y, vu1.x, vu1.y);
        *reinterpret_cast<uint4*>(dst_v + 16) =
            make_uint4(vu2.x, vu2.y, vu3.x, vu3.y);
        smem.kv.sc[wid][c4][r4] = bf16_bits_to_float(cur_vsc);
        __syncwarp();

        // cur_* are dead now -> reuse the SAME registers for NEXT tile prefetch
        // (0 extra VGPRs!)
        if (t0 + 4 * kBN < t_end) {
          prefetch_tile(t0 + 4 * kBN, cur_kr0, cur_kr1, cur_vr, cur_ksc0,
                        cur_ksc1, cur_vsc, cur_vs_id, cur_blk_off0);
        }

#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const float4 scv =
              *reinterpret_cast<const float4*>(&smem.kv.sc[wid][g][n0]);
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
            const int d_col = dt * 16 + row;
            const uint32_t v01 =
                i8x2_to_bf16x2_exact(smem.kv.buf[wid][n0 + 0][d_col],
                                     smem.kv.buf[wid][n0 + 1][d_col]);
            const uint32_t v23 =
                i8x2_to_bf16x2_exact(smem.kv.buf[wid][n0 + 2][d_col],
                                     smem.kv.buf[wid][n0 + 3][d_col]);
            const bf16x4 vb = bf16x4{
                static_cast<short>(v01 & 0xFFFFu),
                static_cast<short>(v01 >> 16),
                static_cast<short>(v23 & 0xFFFFu),
                static_cast<short>(v23 >> 16),
            };
            o_acc[dt] = MmaBf16::mma(vb, pa, o_acc[dt]);
          }
        }
      } else if constexpr (USE_VSHIELD) {
        const uint32_t p01 = pack_f32x2_to_bf16x2_fast(e0[0], e0[1]);
        const uint32_t p23 = pack_f32x2_to_bf16x2_fast(e0[2], e0[3]);
        const bf16x4 pa = bf16x4{
            static_cast<short>(p01 & 0xFFFFu),
            static_cast<short>(p01 >> 16),
            static_cast<short>(p23 & 0xFFFFu),
            static_cast<short>(p23 >> 16),
        };
        const int64_t vs_tok_stride = static_cast<int64_t>(num_kv_heads) * 128;
        const short* vs_base =
            vshield_pool + ((static_cast<int64_t>(cur_vs_id) * block_size +
                             cur_blk_off0 + n0) *
                                num_kv_heads +
                            kv_h) *
                               128;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
          const int d_col = dt * 16 + row;
          const bf16x4 vb = bf16x4{
              vs_base[0 * vs_tok_stride + d_col],
              vs_base[1 * vs_tok_stride + d_col],
              vs_base[2 * vs_tok_stride + d_col],
              vs_base[3 * vs_tok_stride + d_col],
          };
          o_acc[dt] = MmaBf16::mma(vb, pa, o_acc[dt]);
        }
        if (t0 + 4 * kBN < t_end) {
          prefetch_tile(t0 + 4 * kBN, cur_kr0, cur_kr1, cur_vr, cur_ksc0,
                        cur_ksc1, cur_vsc, cur_vs_id, cur_blk_off0);
        }
      }
      __syncwarp();
    }
  }

  // Epilogue: merge 4 independent Wave64 accumulators (0 extra SMEM via union)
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
                       static_cast<int64_t>(h_global) * out_stride_h + dt * 16 +
                       grp * 4;
          const uint32_t p01 = pack_f32x2_to_bf16x2_u32(r0, r1);
          const uint32_t p23 = pack_f32x2_to_bf16x2_u32(r2, r3);
          *reinterpret_cast<uint2*>(dst) = make_uint2(p01, p23);
        } else {
          const int64_t split_base =
              (static_cast<int64_t>(q_idx) * num_heads + h_global) *
                  num_splits +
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

// ---------------------------------------------------------------------------
// Kernel 3b: Hybrid INT8-MMA (Q@K^T) + BF16-MMA (P@V) TensorCore FlashDecoding
//            for HEAD_DIM == 256 (4 independent Wave64s, 64 tok/step, ZERO CTA
//            barriers in loop, SMEM reuse 19.5 KB, 100% coalesced 128B loads).
// ---------------------------------------------------------------------------
template <bool DIRECT_OUT, bool USE_VSHIELD>
__global__ void __launch_bounds__(256) mx_gqa_k8v4_paged_decode_mma256_kernel(
    const short* __restrict__ q_in, const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens, const int32_t* __restrict__ q_req_ids,
    const int32_t* __restrict__ q_ctx_lens,
    const int32_t* __restrict__ blk_to_vshield,
    const short* __restrict__ vshield_pool, float* __restrict__ partial_o,
    float* __restrict__ partial_lse, short* __restrict__ direct_out,
    float softmax_scale, int num_q, int num_heads, int num_kv_heads,
    int num_g_tiles, int num_splits, int sliding_window, int num_blocks,
    int table_rows, int table_width, int shield_size, int block_table_stride,
    int block_size, int bs_shift, int64_t q_stride_q, int64_t q_stride_h,
    int64_t out_stride_q, int64_t out_stride_h, int64_t cache_stride_block,
    int64_t cache_stride_slot, int64_t cache_stride_head) {
  using Layout = MxGqaK8V4Layout<256>;
  using MmaI8 = MmaAtom_Wave64_16x16x16_I8;
  using MmaBf16 = MmaAtom_Wave64_16x16x16_BF16;

  constexpr int kGTile = 16;
  constexpr int kBN = 16;
  constexpr int kStr = 272;  // 256 + 16 bank-conflict padding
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

  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;
  const int row = lane & 15;
  const int grp = lane >> 4;
  const int n0 = grp * 4;
  const int q_d_base = grp * 4;

  const bool valid_h = (row < g_count);
  const int h_global = h_base + row;

  const int req_idx = (q_req_ids != nullptr) ? q_req_ids[q_idx] : q_idx;
  const int len =
      (req_idx >= 0 && req_idx < table_rows)
          ? ((q_ctx_lens != nullptr) ? q_ctx_lens[q_idx] : seq_lens[req_idx])
          : 0;
  const int seq_len =
      len <= static_cast<int64_t>(table_width) * block_size ? len : 0;

  if (seq_len <= 0) {
    if (wid == 0 && valid_h) {
      if constexpr (DIRECT_OUT) {
        short* dst = direct_out + static_cast<int64_t>(q_idx) * out_stride_q +
                     static_cast<int64_t>(h_global) * out_stride_h;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          *reinterpret_cast<uint2*>(dst + dt * 16 + grp * 4) =
              make_uint2(0u, 0u);
        }
      } else if (grp == 0) {
        partial_lse[(static_cast<int64_t>(q_idx) * num_heads + h_global) *
                        num_splits +
                    split_id] = -INFINITY;
      }
    }
    return;
  }

  const int win_start = (sliding_window > 0 && seq_len > sliding_window)
                            ? (seq_len - sliding_window)
                            : 0;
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
        for (int dt = 0; dt < 16; ++dt) {
          *reinterpret_cast<uint2*>(dst + dt * 16 + grp * 4) =
              make_uint2(0u, 0u);
        }
      } else if (grp == 0) {
        partial_lse[(static_cast<int64_t>(q_idx) * num_heads + h_global) *
                        num_splits +
                    split_id] = -INFINITY;
      }
    }
    return;
  }

  // Reused SMEM: q_i8 lives in SMEM (4 KB, 0 bank conflicts -> frees 16 VGPRs
  // to keep high occupancy across 4 independent waves); buf holds K then V.
  union SharedBuf256 {
    struct {
      int8_t buf[4][kBN][kStr];
      float sc[4][8][kBN + 4];
      int32_t q_i8[16][64];
    } kv;
    struct {
      float red_m[4][kGTile];
      float red_l[4][kGTile];
      float red_o[4][kGTile][32];
    } ep;
  };
  __shared__ SharedBuf256 smem;

  // Per-128-dim-half INT8 Q quantization stored once into shared memory (wid ==
  // 0)
  float q_scale_lo = 0.0f;
  float q_scale_hi = 0.0f;
  if (valid_h) {
    const short* q_h = q_in + static_cast<int64_t>(q_idx) * q_stride_q +
                       static_cast<int64_t>(h_global) * q_stride_h;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const short* q_sub = q_h + half * 128;
      float qmax = 0.0f;
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        const uint2 raw =
            *reinterpret_cast<const uint2*>(q_sub + q_d_base + kt * 16);
        qmax = fmaxf(
            qmax,
            fabsf(bf16_bits_to_float(static_cast<short>(raw.x & 0xFFFFu))));
        qmax = fmaxf(
            qmax, fabsf(bf16_bits_to_float(static_cast<short>(raw.x >> 16))));
        qmax = fmaxf(
            qmax,
            fabsf(bf16_bits_to_float(static_cast<short>(raw.y & 0xFFFFu))));
        qmax = fmaxf(
            qmax, fabsf(bf16_bits_to_float(static_cast<short>(raw.y >> 16))));
      }
      qmax = fmaxf(qmax, __shfl_xor_sync(KK_FULL_WAVE_MASK, qmax, 16));
      qmax = fmaxf(qmax, __shfl_xor_sync(KK_FULL_WAVE_MASK, qmax, 32));
      const float qs = qmax * (1.0f / 127.0f) * sm_scale_log2;
      if (half == 0)
        q_scale_lo = qs;
      else
        q_scale_hi = qs;
      if (wid == 0) {
        const float q_inv = (qmax > 0.0f) ? (127.0f / qmax) : 0.0f;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
          const uint2 raw =
              *reinterpret_cast<const uint2*>(q_sub + q_d_base + kt * 16);
          smem.kv.q_i8[half * 8 + kt][lane] = pack_i8x4(
              f32_to_i8_sat(
                  bf16_bits_to_float(static_cast<short>(raw.x & 0xFFFFu)) *
                  q_inv),
              f32_to_i8_sat(
                  bf16_bits_to_float(static_cast<short>(raw.x >> 16)) * q_inv),
              f32_to_i8_sat(
                  bf16_bits_to_float(static_cast<short>(raw.y & 0xFFFFu)) *
                  q_inv),
              f32_to_i8_sat(
                  bf16_bits_to_float(static_cast<short>(raw.y >> 16)) * q_inv));
        }
      }
    }
  } else if (wid == 0) {
#pragma unroll
    for (int kt = 0; kt < 16; ++kt) smem.kv.q_i8[kt][lane] = 0;
  }
  __syncthreads();  // One-time barrier before loop so all 4 waves read
                    // smem.kv.q_i8

  f32x4 o_acc[16];
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    o_acc[dt] = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
  }
  float m_max = -1e30f;
  float l_sum = 0.0f;

  // Coalesced 128B load mapping (8 lanes x 16B = 128B contiguous per token)
  const int r8 = lane >> 3;
  const int c8 = lane & 7;
  const int bs_mask = block_size - 1;
  const int32_t* bt_row =
      block_table + static_cast<int64_t>(req_idx) * block_table_stride;
  const int64_t head_base_off = static_cast<int64_t>(kv_h) * cache_stride_head;

  auto tok_ptr = [&](int t) -> const uint8_t* {
    const int blk_idx = (bs_shift >= 0) ? (t >> bs_shift) : (t / block_size);
    const int blk_off =
        (bs_shift >= 0) ? (t & bs_mask) : (t - blk_idx * block_size);
    const int blk_id = bt_row[blk_idx];
    if (blk_id < 0 || blk_id >= num_blocks) return nullptr;
    return kv_cache + static_cast<int64_t>(blk_id) * cache_stride_block +
           static_cast<int64_t>(blk_off) * cache_stride_slot + head_base_off;
  };

  // 4 independent Wave64s, 64 tokens/step, ZERO __syncthreads() in loop,
  // branchless back-to-back K+V burst + packed scales.
  auto prefetch_tile256 = [&](int t0, uint4& klo0, uint4& khi0, uint4& klo1,
                              uint4& khi1, uint4& vr0, uint4& vr1,
                              uint32_t& ksc_pk, uint32_t& vsc_pk,
                              int32_t& vs_id, int& blk_off0) {
    const int vtoks = (t_end - t0 < kBN) ? (t_end - t0) : kBN;
    const bool sblk = ((t0 & 15) == 0) && (block_size % 16 == 0);
    vs_id = -1;
    blk_off0 = 0;
    if (sblk && vtoks == kBN) {
      const int b_idx0 = (bs_shift >= 0) ? (t0 >> bs_shift) : (t0 / block_size);
      blk_off0 = (bs_shift >= 0) ? (t0 & bs_mask) : (t0 - b_idx0 * block_size);
      const int32_t bid0 = bt_row[b_idx0];
      if (bid0 < 0 || bid0 >= num_blocks) {
        klo0 = khi0 = klo1 = khi1 = vr0 = vr1 = make_uint4(0, 0, 0, 0);
        ksc_pk = vsc_pk = 0;
        return;
      }
      const uint8_t* base0 =
          kv_cache + static_cast<int64_t>(bid0) * cache_stride_block +
          static_cast<int64_t>(blk_off0) * cache_stride_slot + head_base_off;
      if constexpr (USE_VSHIELD) {
        vs_id = blk_to_vshield[bid0];
        if (vs_id >= shield_size) vs_id = -1;
      }
      const uint8_t* p0 = base0 + r8 * cache_stride_slot;
      const uint8_t* p1 = base0 + (r8 + 8) * cache_stride_slot;
      klo0 = *reinterpret_cast<const uint4*>(p0 + Layout::kKeyOffset + c8 * 16);
      khi0 = *reinterpret_cast<const uint4*>(p0 + Layout::kKeyOffset + 128 +
                                             c8 * 16);
      vr0 = *reinterpret_cast<const uint4*>(p0 + Layout::kValOffset + c8 * 16);
      klo1 = *reinterpret_cast<const uint4*>(p1 + Layout::kKeyOffset + c8 * 16);
      khi1 = *reinterpret_cast<const uint4*>(p1 + Layout::kKeyOffset + 128 +
                                             c8 * 16);
      vr1 = *reinterpret_cast<const uint4*>(p1 + Layout::kValOffset + c8 * 16);
      const uint32_t ks0 = static_cast<uint16_t>(
          reinterpret_cast<const short*>(p0 + Layout::kKeyScaleOffset)[c8]);
      const uint32_t ks1 = static_cast<uint16_t>(
          reinterpret_cast<const short*>(p1 + Layout::kKeyScaleOffset)[c8]);
      const uint32_t vs0 = static_cast<uint16_t>(
          reinterpret_cast<const short*>(p0 + Layout::kValScaleOffset)[c8]);
      const uint32_t vs1 = static_cast<uint16_t>(
          reinterpret_cast<const short*>(p1 + Layout::kValScaleOffset)[c8]);
      ksc_pk = ks0 | (ks1 << 16);
      vsc_pk = vs0 | (vs1 << 16);
      return;
    }
    const uint8_t* base0 = nullptr;
    if (sblk) {
      const int b_idx0 = (bs_shift >= 0) ? (t0 >> bs_shift) : (t0 / block_size);
      blk_off0 = (bs_shift >= 0) ? (t0 & bs_mask) : (t0 - b_idx0 * block_size);
      const int32_t bid0 = bt_row[b_idx0];
      if (bid0 < 0 || bid0 >= num_blocks) {
        klo0 = khi0 = klo1 = khi1 = vr0 = vr1 = make_uint4(0, 0, 0, 0);
        ksc_pk = vsc_pk = 0;
        return;
      }
      base0 = kv_cache + static_cast<int64_t>(bid0) * cache_stride_block +
              static_cast<int64_t>(blk_off0) * cache_stride_slot +
              head_base_off;
      if constexpr (USE_VSHIELD) {
        vs_id = blk_to_vshield[bid0];
        if (vs_id >= shield_size) vs_id = -1;
      }
    }
    const uint8_t* p0 = (r8 < vtoks) ? (sblk ? (base0 + r8 * cache_stride_slot)
                                             : tok_ptr(t0 + r8))
                                     : nullptr;
    const uint8_t* p1 = (r8 + 8 < vtoks)
                            ? (sblk ? (base0 + (r8 + 8) * cache_stride_slot)
                                    : tok_ptr(t0 + r8 + 8))
                            : nullptr;
    uint32_t ks0 = 0, ks1 = 0, vs0 = 0, vs1 = 0;
    if (p0 != nullptr) {
      klo0 = *reinterpret_cast<const uint4*>(p0 + Layout::kKeyOffset + c8 * 16);
      khi0 = *reinterpret_cast<const uint4*>(p0 + Layout::kKeyOffset + 128 +
                                             c8 * 16);
      vr0 = *reinterpret_cast<const uint4*>(p0 + Layout::kValOffset + c8 * 16);
      ks0 = static_cast<uint16_t>(
          reinterpret_cast<const short*>(p0 + Layout::kKeyScaleOffset)[c8]);
      vs0 = static_cast<uint16_t>(
          reinterpret_cast<const short*>(p0 + Layout::kValScaleOffset)[c8]);
    } else {
      klo0 = make_uint4(0u, 0u, 0u, 0u);
      khi0 = make_uint4(0u, 0u, 0u, 0u);
      vr0 = make_uint4(0u, 0u, 0u, 0u);
    }
    if (p1 != nullptr) {
      klo1 = *reinterpret_cast<const uint4*>(p1 + Layout::kKeyOffset + c8 * 16);
      khi1 = *reinterpret_cast<const uint4*>(p1 + Layout::kKeyOffset + 128 +
                                             c8 * 16);
      vr1 = *reinterpret_cast<const uint4*>(p1 + Layout::kValOffset + c8 * 16);
      ks1 = static_cast<uint16_t>(
          reinterpret_cast<const short*>(p1 + Layout::kKeyScaleOffset)[c8]);
      vs1 = static_cast<uint16_t>(
          reinterpret_cast<const short*>(p1 + Layout::kValScaleOffset)[c8]);
    } else {
      klo1 = make_uint4(0u, 0u, 0u, 0u);
      khi1 = make_uint4(0u, 0u, 0u, 0u);
      vr1 = make_uint4(0u, 0u, 0u, 0u);
    }
    ksc_pk = ks0 | (ks1 << 16);
    vsc_pk = vs0 | (vs1 << 16);
  };

  const int wave_t0_init = t_start + wid * kBN;
  if (wave_t0_init < t_end) {
    uint4 cur_klo0, cur_khi0, cur_klo1, cur_khi1, cur_vr0, cur_vr1;
    uint32_t cur_ksc_pk = 0, cur_vsc_pk = 0;
    int32_t cur_vs_id = -1;
    int cur_blk_off0 = 0;
    if constexpr (!USE_VSHIELD) {
      prefetch_tile256(wave_t0_init, cur_klo0, cur_khi0, cur_klo1, cur_khi1,
                       cur_vr0, cur_vr1, cur_ksc_pk, cur_vsc_pk, cur_vs_id,
                       cur_blk_off0);
    }

    for (int t0 = wave_t0_init; t0 < t_end; t0 += 4 * kBN) {
      const int valid_toks = (t_end - t0 < kBN) ? (t_end - t0) : kBN;
      if constexpr (USE_VSHIELD) {
        prefetch_tile256(t0, cur_klo0, cur_khi0, cur_klo1, cur_khi1, cur_vr0,
                         cur_vr1, cur_ksc_pk, cur_vsc_pk, cur_vs_id,
                         cur_blk_off0);
      }

      // 1. Stage K into reused SMEM
      *reinterpret_cast<uint4*>(&smem.kv.buf[wid][r8][c8 * 16]) = cur_klo0;
      *reinterpret_cast<uint4*>(&smem.kv.buf[wid][r8][128 + c8 * 16]) =
          cur_khi0;
      *reinterpret_cast<uint4*>(&smem.kv.buf[wid][r8 + 8][c8 * 16]) = cur_klo1;
      *reinterpret_cast<uint4*>(&smem.kv.buf[wid][r8 + 8][128 + c8 * 16]) =
          cur_khi1;
      smem.kv.sc[wid][c8][r8] =
          bf16_bits_to_float(static_cast<short>(cur_ksc_pk & 0xFFFFu));
      smem.kv.sc[wid][c8][r8 + 8] =
          bf16_bits_to_float(static_cast<short>(cur_ksc_pk >> 16));
      __syncwarp();

      // 2. Hybrid INT8-MMA Q @ K^T across all 8 groups (single s_acc saves 4
      // VGPRs!)
      float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        i32x4 sg = i32x4{0, 0, 0, 0};
        const int32_t kb0 = *reinterpret_cast<const int32_t*>(
            &smem.kv.buf[wid][row][q_d_base + (g * 2 + 0) * 16]);
        sg = MmaI8::mma(kb0, smem.kv.q_i8[g * 2 + 0][lane], sg);
        const int32_t kb1 = *reinterpret_cast<const int32_t*>(
            &smem.kv.buf[wid][row][q_d_base + (g * 2 + 1) * 16]);
        sg = MmaI8::mma(kb1, smem.kv.q_i8[g * 2 + 1][lane], sg);
        const float4 scv =
            *reinterpret_cast<const float4*>(&smem.kv.sc[wid][g][n0]);
        s0[0] = fmaf(static_cast<float>(sg[0]), scv.x, s0[0]);
        s0[1] = fmaf(static_cast<float>(sg[1]), scv.y, s0[1]);
        s0[2] = fmaf(static_cast<float>(sg[2]), scv.z, s0[2]);
        s0[3] = fmaf(static_cast<float>(sg[3]), scv.w, s0[3]);
      }
      s0[0] *= q_scale_lo;
      s0[1] *= q_scale_lo;
      s0[2] *= q_scale_lo;
      s0[3] *= q_scale_lo;
#pragma unroll
      for (int g = 4; g < 8; ++g) {
        i32x4 sg = i32x4{0, 0, 0, 0};
        const int32_t kb0 = *reinterpret_cast<const int32_t*>(
            &smem.kv.buf[wid][row][q_d_base + (g * 2 + 0) * 16]);
        sg = MmaI8::mma(kb0, smem.kv.q_i8[g * 2 + 0][lane], sg);
        const int32_t kb1 = *reinterpret_cast<const int32_t*>(
            &smem.kv.buf[wid][row][q_d_base + (g * 2 + 1) * 16]);
        sg = MmaI8::mma(kb1, smem.kv.q_i8[g * 2 + 1][lane], sg);
        const float4 scv =
            *reinterpret_cast<const float4*>(&smem.kv.sc[wid][g][n0]);
        s0[0] = fmaf(static_cast<float>(sg[0]) * scv.x, q_scale_hi, s0[0]);
        s0[1] = fmaf(static_cast<float>(sg[1]) * scv.y, q_scale_hi, s0[1]);
        s0[2] = fmaf(static_cast<float>(sg[2]) * scv.z, q_scale_hi, s0[2]);
        s0[3] = fmaf(static_cast<float>(sg[3]) * scv.w, q_scale_hi, s0[3]);
      }

      // 3. In-register Wave64 online softmax
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (n0 + j >= valid_toks) s0[j] = -1e30f;
      }
      float m_tile = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3]));
      m_tile = fmaxf(m_tile, __shfl_xor_sync(KK_FULL_WAVE_MASK, m_tile, 16));
      m_tile = fmaxf(m_tile, __shfl_xor_sync(KK_FULL_WAVE_MASK, m_tile, 32));

      const float m_new = fmaxf(m_max, m_tile);
      const float alpha =
          (m_max > -1e29f && m_new > -1e29f) ? exp2f(m_max - m_new) : 0.0f;
      float e0[4];
      e0[0] = (s0[0] > -1e29f) ? exp2f(s0[0] - m_new) : 0.0f;
      e0[1] = (s0[1] > -1e29f) ? exp2f(s0[1] - m_new) : 0.0f;
      e0[2] = (s0[2] > -1e29f) ? exp2f(s0[2] - m_new) : 0.0f;
      e0[3] = (s0[3] > -1e29f) ? exp2f(s0[3] - m_new) : 0.0f;

      float l_tile = (e0[0] + e0[1]) + (e0[2] + e0[3]);
      l_tile += __shfl_xor_sync(KK_FULL_WAVE_MASK, l_tile, 16);
      l_tile += __shfl_xor_sync(KK_FULL_WAVE_MASK, l_tile, 32);

      l_sum = fmaf(l_sum, alpha, l_tile);
      if (m_new > m_max) {
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          o_acc[dt][0] *= alpha;
          o_acc[dt][1] *= alpha;
          o_acc[dt][2] *= alpha;
          o_acc[dt][3] *= alpha;
        }
      }
      m_max = m_new;

      // 4. Stage V + BF16-MMA P @ V
      if (!USE_VSHIELD || cur_vs_id < 0) {
        __syncwarp();
        {
          int8_t* dst0 = &smem.kv.buf[wid][r8][c8 * 32];
          const uint2 vu0 = unpack_int4x8_to_i8x8_u2(cur_vr0.x);
          const uint2 vu1 = unpack_int4x8_to_i8x8_u2(cur_vr0.y);
          const uint2 vu2 = unpack_int4x8_to_i8x8_u2(cur_vr0.z);
          const uint2 vu3 = unpack_int4x8_to_i8x8_u2(cur_vr0.w);
          *reinterpret_cast<uint4*>(dst0 + 0) =
              make_uint4(vu0.x, vu0.y, vu1.x, vu1.y);
          *reinterpret_cast<uint4*>(dst0 + 16) =
              make_uint4(vu2.x, vu2.y, vu3.x, vu3.y);
          smem.kv.sc[wid][c8][r8] =
              bf16_bits_to_float(static_cast<short>(cur_vsc_pk & 0xFFFFu));
        }
        {
          int8_t* dst1 = &smem.kv.buf[wid][r8 + 8][c8 * 32];
          const uint2 vu0 = unpack_int4x8_to_i8x8_u2(cur_vr1.x);
          const uint2 vu1 = unpack_int4x8_to_i8x8_u2(cur_vr1.y);
          const uint2 vu2 = unpack_int4x8_to_i8x8_u2(cur_vr1.z);
          const uint2 vu3 = unpack_int4x8_to_i8x8_u2(cur_vr1.w);
          *reinterpret_cast<uint4*>(dst1 + 0) =
              make_uint4(vu0.x, vu0.y, vu1.x, vu1.y);
          *reinterpret_cast<uint4*>(dst1 + 16) =
              make_uint4(vu2.x, vu2.y, vu3.x, vu3.y);
          smem.kv.sc[wid][c8][r8 + 8] =
              bf16_bits_to_float(static_cast<short>(cur_vsc_pk >> 16));
        }
        __syncwarp();

        // Overlap NEXT tile HBM prefetch behind the 16 MmaBf16s when
        // !USE_VSHIELD
        if constexpr (!USE_VSHIELD) {
          if (t0 + 4 * kBN < t_end) {
            prefetch_tile256(t0 + 4 * kBN, cur_klo0, cur_khi0, cur_klo1,
                             cur_khi1, cur_vr0, cur_vr1, cur_ksc_pk, cur_vsc_pk,
                             cur_vs_id, cur_blk_off0);
          }
        }

#pragma unroll
        for (int g = 0; g < 8; ++g) {
          const float4 scv =
              *reinterpret_cast<const float4*>(&smem.kv.sc[wid][g][n0]);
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
            const int d_col = dt * 16 + row;
            const uint32_t v01 =
                i8x2_to_bf16x2_exact(smem.kv.buf[wid][n0 + 0][d_col],
                                     smem.kv.buf[wid][n0 + 1][d_col]);
            const uint32_t v23 =
                i8x2_to_bf16x2_exact(smem.kv.buf[wid][n0 + 2][d_col],
                                     smem.kv.buf[wid][n0 + 3][d_col]);
            const bf16x4 vb = bf16x4{
                static_cast<short>(v01 & 0xFFFFu),
                static_cast<short>(v01 >> 16),
                static_cast<short>(v23 & 0xFFFFu),
                static_cast<short>(v23 >> 16),
            };
            o_acc[dt] = MmaBf16::mma(vb, pa, o_acc[dt]);
          }
        }
      } else if constexpr (USE_VSHIELD) {
        const uint32_t p01 = pack_f32x2_to_bf16x2_fast(e0[0], e0[1]);
        const uint32_t p23 = pack_f32x2_to_bf16x2_fast(e0[2], e0[3]);
        const bf16x4 pa = bf16x4{
            static_cast<short>(p01 & 0xFFFFu),
            static_cast<short>(p01 >> 16),
            static_cast<short>(p23 & 0xFFFFu),
            static_cast<short>(p23 >> 16),
        };
        const int64_t vs_tok_stride = static_cast<int64_t>(num_kv_heads) * 256;
        const short* vs_tile =
            vshield_pool +
            ((static_cast<int64_t>(cur_vs_id) * block_size + cur_blk_off0) *
                 num_kv_heads +
             kv_h) *
                256;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          __syncwarp();
          const short* src0 =
              vs_tile + r8 * vs_tok_stride + half * 128 + c8 * 16;
          const short* src1 =
              vs_tile + (r8 + 8) * vs_tok_stride + half * 128 + c8 * 16;
          short* dst0 =
              reinterpret_cast<short*>(&smem.kv.buf[wid][r8][0]) + c8 * 16;
          short* dst1 =
              reinterpret_cast<short*>(&smem.kv.buf[wid][r8 + 8][0]) + c8 * 16;
          *reinterpret_cast<uint4*>(dst0 + 0) =
              *reinterpret_cast<const uint4*>(src0 + 0);
          *reinterpret_cast<uint4*>(dst0 + 8) =
              *reinterpret_cast<const uint4*>(src0 + 8);
          *reinterpret_cast<uint4*>(dst1 + 0) =
              *reinterpret_cast<const uint4*>(src1 + 0);
          *reinterpret_cast<uint4*>(dst1 + 8) =
              *reinterpret_cast<const uint4*>(src1 + 8);
          __syncwarp();
#pragma unroll
          for (int dt_sub = 0; dt_sub < 8; ++dt_sub) {
            const int d_col = dt_sub * 16 + row;
            const bf16x4 vb = bf16x4{
                reinterpret_cast<const short*>(
                    &smem.kv.buf[wid][n0 + 0][0])[d_col],
                reinterpret_cast<const short*>(
                    &smem.kv.buf[wid][n0 + 1][0])[d_col],
                reinterpret_cast<const short*>(
                    &smem.kv.buf[wid][n0 + 2][0])[d_col],
                reinterpret_cast<const short*>(
                    &smem.kv.buf[wid][n0 + 3][0])[d_col],
            };
            o_acc[half * 8 + dt_sub] =
                MmaBf16::mma(vb, pa, o_acc[half * 8 + dt_sub]);
          }
        }
      }
      __syncwarp();
    }
  }

  // Epilogue: merge 4 independent Wave64 accumulators (0 extra SMEM via union)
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

#pragma unroll
  for (int pass = 0; pass < 8; ++pass) {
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
                       static_cast<int64_t>(h_global) * out_stride_h + dt * 16 +
                       grp * 4;
          const uint32_t p01 = pack_f32x2_to_bf16x2_u32(r0, r1);
          const uint32_t p23 = pack_f32x2_to_bf16x2_u32(r2, r3);
          *reinterpret_cast<uint2*>(dst) = make_uint2(p01, p23);
        } else {
          const int64_t split_base =
              (static_cast<int64_t>(q_idx) * num_heads + h_global) *
                  num_splits +
              split_id;
          float* po = partial_o + split_base * 256 + dt * 16 + grp * 4;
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

// ---------------------------------------------------------------------------
// Kernel 3c: M=16 Empty-Row Multi-Q Packed Hybrid MMA Kernel (QPack)
//   Packs Q_PACK = 16 / G consecutive causal queries of the same request into
//   the M=16 rows of a single Wave64 16x16x16 MMA atom -> ZERO extra LDS
//   (9.5 KB @ D=128, 18.5 KB @ D=256 via unioned epilogue), ZERO extra KV HBM
//   traffic, 2x-8x speedup on MTP & small-continuation slices (Q_LEN >= 2).
// ---------------------------------------------------------------------------
template <int HEAD_DIM, int G, int Q_PACK, bool DIRECT_OUT>
__global__ void __launch_bounds__(256) mx_gqa_k8v4_paged_qpack_kernel(
    const short* __restrict__ q_in, const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ prefix_lens, float* __restrict__ partial_o,
    float* __restrict__ partial_lse, short* __restrict__ direct_out,
    float softmax_scale, int B, int Q_LEN, int num_kv_heads, int num_splits,
    int sliding_window, int num_blocks, int table_rows, int table_width,
    int shield_size, int block_table_stride, int block_size, int bs_shift,
    int64_t q_stride_q, int64_t q_stride_h, int64_t out_stride_q,
    int64_t out_stride_h, int64_t cache_stride_block, int64_t cache_stride_slot,
    int64_t cache_stride_head) {
  static_assert(G * Q_PACK <= 16, "G * Q_PACK must fit in M=16 MMA rows");
  using Layout = MxGqaK8V4Layout<HEAD_DIM>;
  using MmaI8 = MmaAtom_Wave64_16x16x16_I8;
  using MmaBf16 = MmaAtom_Wave64_16x16x16_BF16;

  constexpr int kNumWaves = 4;
  constexpr int kKTiles = HEAD_DIM / 16;  // 8 (D=128) or 16 (D=256)
  constexpr int kDTiles = HEAD_DIM / 16;  // 8 (D=128) or 16 (D=256)
  constexpr int kStrideI8 = HEAD_DIM + 8;
  constexpr float kLog2E = 1.4426950408889634074f;
  const float sm_scale_log2 = softmax_scale * kLog2E;

  const int req_id = blockIdx.x;
  const int q_grp = blockIdx.y;
  const int kv_h = blockIdx.z / num_splits;
  const int split_id = blockIdx.z - kv_h * num_splits;
  if (req_id >= B || kv_h >= num_kv_heads) return;

  const int q_base = q_grp * Q_PACK;
  if (q_base >= Q_LEN) return;
  const int active_q = ((q_base + Q_PACK) <= Q_LEN) ? Q_PACK : (Q_LEN - q_base);

  const int tid = threadIdx.x;
  const int wid = tid >> 6;
  const int lane = tid & 63;
  const int row = lane & 15;
  const int grp = lane >> 4;
  const int n0 = grp * 4;

  const int q_slot = row / G;
  const int g_local = row - q_slot * G;
  const bool valid_row = (q_slot < active_q);
  const int q_idx = q_base + q_slot;
  const int64_t q_flat = static_cast<int64_t>(req_id) * Q_LEN + q_idx;
  const int h_global = kv_h * G + g_local;
  const int num_heads = num_kv_heads * G;

  const int pref = prefix_lens[req_id];
  const int max_ctx = pref + q_base + active_q;
  const int row_ctx = valid_row ? (pref + q_idx + 1) : 0;
  const int row_win_start = (sliding_window > 0 && row_ctx > sliding_window)
                                ? (row_ctx - sliding_window)
                                : 0;
  const int min_ctx_in_cta = pref + q_base + 1;
  const int min_win_start =
      (sliding_window > 0 && min_ctx_in_cta > sliding_window)
          ? (min_ctx_in_cta - sliding_window)
          : 0;

  const int first_tile = min_win_start >> 4;
  const int last_tile = (max_ctx + 15) >> 4;
  const int total_tiles =
      (last_tile > first_tile) ? (last_tile - first_tile) : 0;
  const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
  const int tile_start = first_tile + split_id * tiles_per_split;
  const int tile_end = (tile_start + tiles_per_split < last_tile)
                           ? (tile_start + tiles_per_split)
                           : last_tile;

  if (pref < 0 || max_ctx <= 0 || tile_start >= tile_end) {
    if (wid == 0 && valid_row) {
      if constexpr (DIRECT_OUT) {
        short* dst = direct_out + q_flat * out_stride_q +
                     static_cast<int64_t>(h_global) * out_stride_h;
#pragma unroll
        for (int dt = 0; dt < kDTiles; ++dt) {
          *reinterpret_cast<uint2*>(dst + dt * 16 + grp * 4) =
              make_uint2(0u, 0u);
        }
      } else if (grp == 0) {
        partial_lse[(q_flat * num_heads + h_global) * num_splits + split_id] =
            -INFINITY;
      }
    }
    return;
  }

  union SharedMemQPack {
    struct {
      int8_t kv_i8[kNumWaves][16][kStrideI8];
      float sc[kNumWaves][Layout::kNumGroups][16];
    } loop;
    struct {
      float m[kNumWaves][16];
      float l[kNumWaves][16];
      float o[kNumWaves][16]
             [32];  // 2 D-tiles/pass -> <= 9.5 KB @ D128, 18.5 KB @ D256
    } epi;
  };
  __shared__ SharedMemQPack smem;
  auto& s_kv_i8 = smem.loop.kv_i8;
  auto& s_sc = smem.loop.sc;

  int32_t q_i8[kKTiles];
  float q_scale_log2 = 0.0f;
  if (valid_row) {
    const short* q_ptr = q_in + q_flat * q_stride_q +
                         static_cast<int64_t>(h_global) * q_stride_h;
    float qmax = 0.0f;
#pragma unroll
    for (int kt = 0; kt < kKTiles; ++kt) {
      const uint2 raw =
          *reinterpret_cast<const uint2*>(q_ptr + kt * 16 + grp * 4);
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
    q_scale_log2 = qmax * (1.0f / 127.0f) * sm_scale_log2;
    const float q_inv = (qmax > 0.0f) ? (127.0f / qmax) : 0.0f;
#pragma unroll
    for (int kt = 0; kt < kKTiles; ++kt) {
      const uint2 raw =
          *reinterpret_cast<const uint2*>(q_ptr + kt * 16 + grp * 4);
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
    for (int kt = 0; kt < kKTiles; ++kt) q_i8[kt] = 0;
  }

  f32x4 o_acc[kDTiles];
#pragma unroll
  for (int dt = 0; dt < kDTiles; ++dt)
    o_acc[dt] = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
  float m_max = -1e30f;
  float l_sum = 0.0f;

  const int32_t* bt_row =
      block_table + static_cast<int64_t>(req_id) * block_table_stride;
  const int64_t head_base_off = static_cast<int64_t>(kv_h) * cache_stride_head;
  const int bs_mask = block_size - 1;
  const int ld_tok = lane >> 2;  // 0..15
  const int ld_seg = lane & 3;   // 0..3

  for (int ti = tile_start + wid; ti < tile_end; ti += kNumWaves) {
    const int pos_base = ti << 4;
    const int pos = pos_base + ld_tok;
    int blk_id = 0, blk_off = 0;
    bool valid_k = (pos < max_ctx && req_id < table_rows);
    if (valid_k) {
      const int blk_idx =
          (bs_shift >= 0) ? (pos >> bs_shift) : (pos / block_size);
      blk_off =
          (bs_shift >= 0) ? (pos & bs_mask) : (pos - blk_idx * block_size);
      blk_id = blk_idx < table_width ? bt_row[blk_idx] : -1;
      if (blk_id < 0 || blk_id >= num_blocks) {
        blk_id = 0;
        valid_k = false;
      }
    }
    const uint8_t* src =
        kv_cache + static_cast<int64_t>(blk_id) * cache_stride_block +
        static_cast<int64_t>(blk_off) * cache_stride_slot + head_base_off;

    // 1. Load INT8 Keys + scales into wave-private LDS
    if constexpr (HEAD_DIM == 128) {
      uint4 k0 = make_uint4(0u, 0u, 0u, 0u), k1 = make_uint4(0u, 0u, 0u, 0u);
      float ksc = 0.0f;
      if (valid_k) {
        const uint4* kp =
            reinterpret_cast<const uint4*>(src + Layout::kKeyOffset);
        k0 = kp[ld_seg * 2 + 0];
        k1 = kp[ld_seg * 2 + 1];
        ksc = bf16_bits_to_float(reinterpret_cast<const short*>(
            src + Layout::kKeyScaleOffset)[ld_seg]);
      }
      *reinterpret_cast<uint4*>(&s_kv_i8[wid][ld_tok][ld_seg * 32 + 0]) = k0;
      *reinterpret_cast<uint4*>(&s_kv_i8[wid][ld_tok][ld_seg * 32 + 16]) = k1;
      s_sc[wid][ld_seg][ld_tok] = ksc;
    } else {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int g_idx = ld_seg + p * 4;
        uint4 k0 = make_uint4(0u, 0u, 0u, 0u), k1 = make_uint4(0u, 0u, 0u, 0u);
        float ksc = 0.0f;
        if (valid_k) {
          const uint4* kp = reinterpret_cast<const uint4*>(
              src + Layout::kKeyOffset + g_idx * 32);
          k0 = kp[0];
          k1 = kp[1];
          ksc = bf16_bits_to_float(reinterpret_cast<const short*>(
              src + Layout::kKeyScaleOffset)[g_idx]);
        }
        *reinterpret_cast<uint4*>(&s_kv_i8[wid][ld_tok][g_idx * 32 + 0]) = k0;
        *reinterpret_cast<uint4*>(&s_kv_i8[wid][ld_tok][g_idx * 32 + 16]) = k1;
        s_sc[wid][g_idx][ld_tok] = ksc;
      }
    }
    __syncwarp();

    // 2. Q @ K^T via INT8-MMA across G=32 groups
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int g32 = 0; g32 < Layout::kNumGroups; ++g32) {
      i32x4 acc_i = i32x4{0, 0, 0, 0};
      const int k_base = g32 * 2;
      const int32_t kb0 = *reinterpret_cast<const int32_t*>(
          &s_kv_i8[wid][row][k_base * 16 + grp * 4]);
      const int32_t kb1 = *reinterpret_cast<const int32_t*>(
          &s_kv_i8[wid][row][(k_base + 1) * 16 + grp * 4]);
      acc_i = MmaI8::mma(kb0, q_i8[k_base + 0], acc_i);
      acc_i = MmaI8::mma(kb1, q_i8[k_base + 1], acc_i);
      const float4 ks4 = *reinterpret_cast<const float4*>(&s_sc[wid][g32][n0]);
      sc[0] = fmaf(static_cast<float>(acc_i[0]), ks4.x, sc[0]);
      sc[1] = fmaf(static_cast<float>(acc_i[1]), ks4.y, sc[1]);
      sc[2] = fmaf(static_cast<float>(acc_i[2]), ks4.z, sc[2]);
      sc[3] = fmaf(static_cast<float>(acc_i[3]), ks4.w, sc[3]);
    }

    // Per-row exact causal + sliding-window mask
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kpos = pos_base + n0 + j;
      sc[j] = (kpos >= row_win_start && kpos < row_ctx) ? (sc[j] * q_scale_log2)
                                                        : -1e30f;
    }

    // 3. In-register Wave64 online softmax
    float tile_max = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
    tile_max =
        fmaxf(tile_max, __shfl_xor_sync(KK_FULL_WAVE_MASK, tile_max, 16));
    tile_max =
        fmaxf(tile_max, __shfl_xor_sync(KK_FULL_WAVE_MASK, tile_max, 32));
    const float new_m = fmaxf(m_max, tile_max);
    const float alpha =
        (m_max > -1e29f && new_m > -1e29f) ? exp2f(m_max - new_m) : 0.0f;

    float p_f[4];
    p_f[0] = (sc[0] > -1e29f) ? exp2f(sc[0] - new_m) : 0.0f;
    p_f[1] = (sc[1] > -1e29f) ? exp2f(sc[1] - new_m) : 0.0f;
    p_f[2] = (sc[2] > -1e29f) ? exp2f(sc[2] - new_m) : 0.0f;
    p_f[3] = (sc[3] > -1e29f) ? exp2f(sc[3] - new_m) : 0.0f;
    float tile_sum = (p_f[0] + p_f[1]) + (p_f[2] + p_f[3]);
    tile_sum += __shfl_xor_sync(KK_FULL_WAVE_MASK, tile_sum, 16);
    tile_sum += __shfl_xor_sync(KK_FULL_WAVE_MASK, tile_sum, 32);

    l_sum = fmaf(l_sum, alpha, tile_sum);
    if (new_m > m_max) {
#pragma unroll
      for (int dt = 0; dt < kDTiles; ++dt) {
        o_acc[dt][0] *= alpha;
        o_acc[dt][1] *= alpha;
        o_acc[dt][2] *= alpha;
        o_acc[dt][3] *= alpha;
      }
    }
    m_max = new_m;

    // 4. Load & unpack INT4 Values into reused wave-private LDS
    __syncwarp();
    if constexpr (HEAD_DIM == 128) {
      uint4 vraw = make_uint4(0u, 0u, 0u, 0u);
      float vsc = 0.0f;
      if (valid_k) {
        vraw = reinterpret_cast<const uint4*>(src + Layout::kValOffset)[ld_seg];
        vsc = bf16_bits_to_float(reinterpret_cast<const short*>(
            src + Layout::kValScaleOffset)[ld_seg]);
      }
      const uint2 u0 = unpack_int4x8_to_i8x8_u2(vraw.x);
      const uint2 u1 = unpack_int4x8_to_i8x8_u2(vraw.y);
      const uint2 u2 = unpack_int4x8_to_i8x8_u2(vraw.z);
      const uint2 u3 = unpack_int4x8_to_i8x8_u2(vraw.w);
      *reinterpret_cast<uint4*>(&s_kv_i8[wid][ld_tok][ld_seg * 32 + 0]) =
          make_uint4(u0.x, u0.y, u1.x, u1.y);
      *reinterpret_cast<uint4*>(&s_kv_i8[wid][ld_tok][ld_seg * 32 + 16]) =
          make_uint4(u2.x, u2.y, u3.x, u3.y);
      s_sc[wid][ld_seg][ld_tok] = vsc;
    } else {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int g_idx = ld_seg + p * 4;
        uint4 vraw = make_uint4(0u, 0u, 0u, 0u);
        float vsc = 0.0f;
        if (valid_k) {
          vraw =
              reinterpret_cast<const uint4*>(src + Layout::kValOffset)[g_idx];
          vsc = bf16_bits_to_float(reinterpret_cast<const short*>(
              src + Layout::kValScaleOffset)[g_idx]);
        }
        const uint2 u0 = unpack_int4x8_to_i8x8_u2(vraw.x);
        const uint2 u1 = unpack_int4x8_to_i8x8_u2(vraw.y);
        const uint2 u2 = unpack_int4x8_to_i8x8_u2(vraw.z);
        const uint2 u3 = unpack_int4x8_to_i8x8_u2(vraw.w);
        *reinterpret_cast<uint4*>(&s_kv_i8[wid][ld_tok][g_idx * 32 + 0]) =
            make_uint4(u0.x, u0.y, u1.x, u1.y);
        *reinterpret_cast<uint4*>(&s_kv_i8[wid][ld_tok][g_idx * 32 + 16]) =
            make_uint4(u2.x, u2.y, u3.x, u3.y);
        s_sc[wid][g_idx][ld_tok] = vsc;
      }
    }
    __syncwarp();

    // 5. P @ V via BF16-MMA (fast byte_perm INT8->BF16 unpack + folded v_sc)
#pragma unroll
    for (int g32 = 0; g32 < Layout::kNumGroups; ++g32) {
      const float4 vs4 = *reinterpret_cast<const float4*>(&s_sc[wid][g32][n0]);
      const uint32_t p01 =
          pack_f32x2_to_bf16x2_fast(p_f[0] * vs4.x, p_f[1] * vs4.y);
      const uint32_t p23 =
          pack_f32x2_to_bf16x2_fast(p_f[2] * vs4.z, p_f[3] * vs4.w);
      const bf16x4 p_bf = bf16x4{
          static_cast<short>(p01 & 0xFFFFu),
          static_cast<short>(p01 >> 16),
          static_cast<short>(p23 & 0xFFFFu),
          static_cast<short>(p23 >> 16),
      };
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int dt = g32 * 2 + sub;
        const int d_col = dt * 16 + row;
        const uint32_t v01 = i8x2_to_bf16x2_exact(s_kv_i8[wid][n0 + 0][d_col],
                                                  s_kv_i8[wid][n0 + 1][d_col]);
        const uint32_t v23 = i8x2_to_bf16x2_exact(s_kv_i8[wid][n0 + 2][d_col],
                                                  s_kv_i8[wid][n0 + 3][d_col]);
        const bf16x4 v_bf = bf16x4{
            static_cast<short>(v01 & 0xFFFFu),
            static_cast<short>(v01 >> 16),
            static_cast<short>(v23 & 0xFFFFu),
            static_cast<short>(v23 >> 16),
        };
        o_acc[dt] = MmaBf16::mma(v_bf, p_bf, o_acc[dt]);
      }
    }
    __syncwarp();
  }

  // Merge 4 independent waves via unioned epilogue LDS (2 D-tiles per pass)
  __syncthreads();
  if (grp == 0 && valid_row) {
    smem.epi.m[wid][row] = m_max;
    smem.epi.l[wid][row] = l_sum;
  }
  __syncthreads();

  float w_wave[4];
  float m_glob = -1e30f;
  float l_glob = 0.0f;
  if (valid_row) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      m_glob = fmaxf(m_glob, smem.epi.m[w][row]);
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float mw = smem.epi.m[w][row];
      w_wave[w] = (mw > -1e29f && m_glob > -1e29f) ? exp2f(mw - m_glob) : 0.0f;
      l_glob = fmaf(smem.epi.l[w][row], w_wave[w], l_glob);
    }
  }
  const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;

  constexpr int kEpiPasses = kDTiles / 2;  // 4 (D=128) or 8 (D=256)
#pragma unroll
  for (int pass = 0; pass < kEpiPasses; ++pass) {
    if (valid_row) {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int dt = pass * 2 + s;
        float* dst_r = &smem.epi.o[wid][row][s * 16 + grp * 4];
        *reinterpret_cast<float4*>(dst_r) =
            make_float4(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
      }
    }
    __syncthreads();
    if (wid == 0 && valid_row) {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int dt = pass * 2 + s;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const float4 ov = *reinterpret_cast<const float4*>(
              &smem.epi.o[w][row][s * 16 + grp * 4]);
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
          short* dst = direct_out + q_flat * out_stride_q +
                       static_cast<int64_t>(h_global) * out_stride_h + dt * 16 +
                       grp * 4;
          const uint32_t p01 = pack_f32x2_to_bf16x2_u32(r0, r1);
          const uint32_t p23 = pack_f32x2_to_bf16x2_u32(r2, r3);
          *reinterpret_cast<uint2*>(dst) = make_uint2(p01, p23);
        } else {
          const int64_t split_base =
              (q_flat * num_heads + h_global) * num_splits + split_id;
          float* po = partial_o + split_base * HEAD_DIM + dt * 16 + grp * 4;
          *reinterpret_cast<float4*>(po) = make_float4(r0, r1, r2, r3);
        }
      }
    }
    __syncthreads();
  }

  if constexpr (!DIRECT_OUT) {
    if (wid == 0 && grp == 0 && valid_row) {
      const int64_t split_base =
          (q_flat * num_heads + h_global) * num_splits + split_id;
      partial_lse[split_base] =
          (l_glob > 0.0f) ? (m_glob + log2f(l_glob)) : -INFINITY;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 4: Base-2 Log-Sum-Exp Split-K Reduction
// ---------------------------------------------------------------------------
template <int HEAD_DIM>
__global__ void mx_gqa_k8v4_reduce_splits_kernel(
    const float* __restrict__ partial_o, const float* __restrict__ partial_lse,
    short* __restrict__ out, int num_heads, int num_splits,
    int64_t out_stride_q, int64_t out_stride_h) {
  const int q_idx = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  if (d >= HEAD_DIM) return;

  const int64_t base =
      (static_cast<int64_t>(q_idx) * num_heads + h) * num_splits;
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

// A single writer maintains both eviction rings in request order. Work is
// bounded by requests * (sink + local), independent of the context length.
__global__ void pin_vshield(int* mapping, int* owners, int* cursors,
                            const int64_t* slots, const int* table,
                            const int* cu_q, const int* cu_k, int n, int width,
                            int stride, int tokens, int pages, int bs, int cap,
                            int sink_cap, int sinks, int local) {
  for (int z = 0; z < 2; ++z) {
    const int base = z ? sink_cap : 0;
    const int size = z ? cap - sink_cap : sink_cap;
    if (size <= 0) continue;
    int cursor = cursors[z];
    for (int r = 0; r < n; ++r) {
      const int k = cu_k[r + 1] - cu_k[r];
      const int count = (k + bs - 1) / bs;
      const int first =
          z ? ((count - local > sinks) ? count - local : sinks) : 0;
      for (int i = 0; i < (z ? local : sinks); ++i) {
        const int b = first + i;
        if (b >= count || b >= width) break;
        const int t = cu_q[r + 1] - k + b * bs;
        if (t < cu_q[r] || t < 0 || t >= tokens || t >= cu_q[r + 1]) continue;
        const int id = table[static_cast<int64_t>(r) * stride + b];
        if (id < 0 || id >= pages ||
            slots[t] != static_cast<int64_t>(id) * bs || mapping[id] >= 0)
          continue;
        const int slot = base + cursor;
        const int old = owners[slot];
        if (old >= 0 && old < pages) mapping[old] = -1;
        owners[slot] = id;
        mapping[id] = slot;
        cursor = (cursor + 1) % size;
      }
    }
    cursors[z] = cursor;
  }
}

int launch_mx_gqa_pin_vshield(int* mapping, int* owners, int* cursors,
                              const int64_t* slots, const int* table,
                              const int* cu_q, const int* cu_k, int n,
                              int width, int stride, int tokens, int pages,
                              int bs, int cap, int sink_cap, int sinks,
                              int local, void* stream_ptr) {
  auto stream = reinterpret_cast<kkStream_t>(stream_ptr);
#if defined(__MACACC__)
  if (const int err = kernvane_kernels::check_maca_prelaunch(stream))
    return err;
#else
  if (const int err = kk_last_error()) return err;
#endif
  pin_vshield<<<1, 1, 0, stream>>>(mapping, owners, cursors, slots, table, cu_q,
                                   cu_k, n, width, stride, tokens, pages, bs,
                                   cap, sink_cap, sinks, local);
  return kk_last_error();
}

int launch_mx_gqa_k8v4_write_v2(
    const void* key_ptr, const void* val_ptr, void* kv_cache_ptr,
    const void* slot_mapping_ptr, const void* blk_to_vshield_ptr,
    void* vshield_pool_ptr, int num_tokens, int num_kv_heads, int head_dim,
    int64_t k_stride_t, int64_t k_stride_h, int64_t v_stride_t,
    int64_t v_stride_h, int64_t total_slots, int shield_size,
    int64_t block_size, int64_t cache_stride_block, int64_t cache_stride_slot,
    int64_t cache_stride_head, void* stream_ptr) {
  if (num_tokens <= 0 || num_kv_heads <= 0) return 0;
  auto stream = reinterpret_cast<kkStream_t>(stream_ptr);
#if defined(__MACACC__)
  if (const int err = kernvane_kernels::check_maca_prelaunch(stream))
    return err;
#else
  if (const int err = kk_last_error()) return err;
#endif
  const bool aligned_16 =
      (((reinterpret_cast<uintptr_t>(key_ptr) |
         reinterpret_cast<uintptr_t>(val_ptr) |
         reinterpret_cast<uintptr_t>(kv_cache_ptr)) &
        15u) == 0u) &&
      (((k_stride_t | k_stride_h | v_stride_t | v_stride_h) & 7) == 0) &&
      (((cache_stride_block | cache_stride_slot | cache_stride_head) & 15) ==
       0) &&
      (vshield_pool_ptr == nullptr ||
       ((reinterpret_cast<uintptr_t>(vshield_pool_ptr) & 15u) == 0u));

  if (head_dim == 128) {
    if (aligned_16) {
      dim3 grid((num_tokens + 15) / 16, num_kv_heads, 1);
      kernvane_kernels::mx_gqa_k8v4_write_vec_kernel<128>
          <<<grid, 256, 0, stream>>>(
              reinterpret_cast<const short*>(key_ptr),
              reinterpret_cast<const short*>(val_ptr),
              reinterpret_cast<uint8_t*>(kv_cache_ptr),
              reinterpret_cast<const int64_t*>(slot_mapping_ptr),
              reinterpret_cast<const int32_t*>(blk_to_vshield_ptr),
              reinterpret_cast<short*>(vshield_pool_ptr), num_tokens,
              num_kv_heads, k_stride_t, k_stride_h, v_stride_t, v_stride_h,
              total_slots, shield_size, block_size, cache_stride_block,
              cache_stride_slot, cache_stride_head);
    } else {
      dim3 grid(num_tokens, num_kv_heads, 1);
      kernvane_kernels::mx_gqa_k8v4_write_kernel<128><<<grid, 128, 0, stream>>>(
          reinterpret_cast<const short*>(key_ptr),
          reinterpret_cast<const short*>(val_ptr),
          reinterpret_cast<uint8_t*>(kv_cache_ptr),
          reinterpret_cast<const int64_t*>(slot_mapping_ptr),
          reinterpret_cast<const int32_t*>(blk_to_vshield_ptr),
          reinterpret_cast<short*>(vshield_pool_ptr), num_tokens, num_kv_heads,
          k_stride_t, k_stride_h, v_stride_t, v_stride_h, total_slots,
          shield_size, block_size, cache_stride_block, cache_stride_slot,
          cache_stride_head);
    }
  } else if (head_dim == 256) {
    if (aligned_16) {
      dim3 grid((num_tokens + 7) / 8, num_kv_heads, 1);
      kernvane_kernels::mx_gqa_k8v4_write_vec_kernel<256>
          <<<grid, 256, 0, stream>>>(
              reinterpret_cast<const short*>(key_ptr),
              reinterpret_cast<const short*>(val_ptr),
              reinterpret_cast<uint8_t*>(kv_cache_ptr),
              reinterpret_cast<const int64_t*>(slot_mapping_ptr),
              reinterpret_cast<const int32_t*>(blk_to_vshield_ptr),
              reinterpret_cast<short*>(vshield_pool_ptr), num_tokens,
              num_kv_heads, k_stride_t, k_stride_h, v_stride_t, v_stride_h,
              total_slots, shield_size, block_size, cache_stride_block,
              cache_stride_slot, cache_stride_head);
    } else {
      dim3 grid(num_tokens, num_kv_heads, 1);
      kernvane_kernels::mx_gqa_k8v4_write_kernel<256><<<grid, 256, 0, stream>>>(
          reinterpret_cast<const short*>(key_ptr),
          reinterpret_cast<const short*>(val_ptr),
          reinterpret_cast<uint8_t*>(kv_cache_ptr),
          reinterpret_cast<const int64_t*>(slot_mapping_ptr),
          reinterpret_cast<const int32_t*>(blk_to_vshield_ptr),
          reinterpret_cast<short*>(vshield_pool_ptr), num_tokens, num_kv_heads,
          k_stride_t, k_stride_h, v_stride_t, v_stride_h, total_slots,
          shield_size, block_size, cache_stride_block, cache_stride_slot,
          cache_stride_head);
    }
  } else {
    return -1;
  }
  return kk_last_error();
}

int launch_mx_gqa_k8v4_dequant_kv_v2(
    const void* kv_cache_ptr, const void* block_table_ptr,
    const void* cu_seqlens_k_ptr, const void* req_win_start_ptr,
    const void* blk_to_vshield_ptr, const void* vshield_pool_ptr,
    void* k_out_ptr, void* v_out_ptr, int num_reqs, int total_k,
    int num_kv_heads, int head_dim, int num_blocks, int table_rows,
    int table_width, int shield_size, int block_table_stride, int block_size,
    int64_t cache_stride_block, int64_t cache_stride_slot,
    int64_t cache_stride_head, void* stream_ptr) {
  if (total_k <= 0 || num_reqs <= 0 || num_kv_heads <= 0) return 0;
  auto stream = reinterpret_cast<kkStream_t>(stream_ptr);
#if defined(__MACACC__)
  if (const int err = kernvane_kernels::check_maca_prelaunch(stream))
    return err;
#else
  if (const int err = kk_last_error()) return err;
#endif
  if (head_dim == 128) {
    constexpr int kToksPerCta = 16;
    dim3 grid((total_k + kToksPerCta - 1) / kToksPerCta, num_kv_heads, 1);
    kernvane_kernels::mx_gqa_k8v4_dequant_kv_kernel<128>
        <<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(kv_cache_ptr),
            reinterpret_cast<const int32_t*>(block_table_ptr),
            reinterpret_cast<const int32_t*>(cu_seqlens_k_ptr),
            reinterpret_cast<const int32_t*>(req_win_start_ptr),
            reinterpret_cast<const int32_t*>(blk_to_vshield_ptr),
            reinterpret_cast<const short*>(vshield_pool_ptr),
            reinterpret_cast<short*>(k_out_ptr),
            reinterpret_cast<short*>(v_out_ptr), num_reqs, total_k,
            num_kv_heads, num_blocks, table_rows, table_width, shield_size,
            block_table_stride, block_size, cache_stride_block,
            cache_stride_slot, cache_stride_head);
  } else if (head_dim == 256) {
    constexpr int kToksPerCta = 8;
    dim3 grid((total_k + kToksPerCta - 1) / kToksPerCta, num_kv_heads, 1);
    kernvane_kernels::mx_gqa_k8v4_dequant_kv_kernel<256>
        <<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(kv_cache_ptr),
            reinterpret_cast<const int32_t*>(block_table_ptr),
            reinterpret_cast<const int32_t*>(cu_seqlens_k_ptr),
            reinterpret_cast<const int32_t*>(req_win_start_ptr),
            reinterpret_cast<const int32_t*>(blk_to_vshield_ptr),
            reinterpret_cast<const short*>(vshield_pool_ptr),
            reinterpret_cast<short*>(k_out_ptr),
            reinterpret_cast<short*>(v_out_ptr), num_reqs, total_k,
            num_kv_heads, num_blocks, table_rows, table_width, shield_size,
            block_table_stride, block_size, cache_stride_block,
            cache_stride_slot, cache_stride_head);
  } else {
    return -1;
  }
  return kk_last_error();
}

int launch_mx_gqa_k8v4_paged_decode_v2(
    const void* q_ptr, const void* kv_cache_ptr, const void* block_table_ptr,
    const void* seq_lens_ptr, const void* q_req_ids_ptr,
    const void* q_ctx_lens_ptr, const void* blk_to_vshield_ptr,
    const void* vshield_pool_ptr, void* partial_o_ptr, void* partial_lse_ptr,
    void* out_ptr, float softmax_scale, int num_q, int num_heads,
    int num_kv_heads, int head_dim, int num_splits, int sliding_window,
    int num_blocks, int table_rows, int table_width, int shield_size,
    int block_table_stride, int block_size, int64_t q_stride_q,
    int64_t q_stride_h, int64_t out_stride_q, int64_t out_stride_h,
    int64_t cache_stride_block, int64_t cache_stride_slot,
    int64_t cache_stride_head, void* stream_ptr) {
  if (num_q <= 0 || num_heads <= 0 || num_kv_heads <= 0) return 0;
  auto stream = reinterpret_cast<kkStream_t>(stream_ptr);
#if defined(__MACACC__)
  if (const int err = kernvane_kernels::check_maca_prelaunch(stream))
    return err;
#else
  if (const int err = kk_last_error()) return err;
#endif
  const int G = num_heads / num_kv_heads;
  constexpr int kGTile = 16;
  const int num_g_tiles = (G + kGTile - 1) / kGTile;
  const int bs_shift = (block_size > 0 && (block_size & (block_size - 1)) == 0)
                           ? __builtin_ctz(block_size)
                           : -1;
  dim3 grid(num_q, num_kv_heads * num_g_tiles, num_splits);

  const bool use_vshield =
      (blk_to_vshield_ptr != nullptr && vshield_pool_ptr != nullptr);
  auto launch_128 = [&](auto direct_tag, auto shield_tag) {
    constexpr bool D_OUT = decltype(direct_tag)::value;
    constexpr bool V_SH = decltype(shield_tag)::value;
    kernvane_kernels::mx_gqa_k8v4_paged_decode_mma128_kernel<D_OUT, V_SH>
        <<<grid, 256, 0, stream>>>(
            reinterpret_cast<const short*>(q_ptr),
            reinterpret_cast<const uint8_t*>(kv_cache_ptr),
            reinterpret_cast<const int32_t*>(block_table_ptr),
            reinterpret_cast<const int32_t*>(seq_lens_ptr),
            reinterpret_cast<const int32_t*>(q_req_ids_ptr),
            reinterpret_cast<const int32_t*>(q_ctx_lens_ptr),
            reinterpret_cast<const int32_t*>(blk_to_vshield_ptr),
            reinterpret_cast<const short*>(vshield_pool_ptr),
            D_OUT ? nullptr : reinterpret_cast<float*>(partial_o_ptr),
            D_OUT ? nullptr : reinterpret_cast<float*>(partial_lse_ptr),
            D_OUT ? reinterpret_cast<short*>(out_ptr) : nullptr, softmax_scale,
            num_q, num_heads, num_kv_heads, num_g_tiles, num_splits,
            sliding_window, num_blocks, table_rows, table_width, shield_size,
            block_table_stride, block_size, bs_shift, q_stride_q, q_stride_h,
            out_stride_q, out_stride_h, cache_stride_block, cache_stride_slot,
            cache_stride_head);
  };
  auto launch_256 = [&](auto direct_tag, auto shield_tag) {
    constexpr bool D_OUT = decltype(direct_tag)::value;
    constexpr bool V_SH = decltype(shield_tag)::value;
    kernvane_kernels::mx_gqa_k8v4_paged_decode_mma256_kernel<D_OUT, V_SH>
        <<<grid, 256, 0, stream>>>(
            reinterpret_cast<const short*>(q_ptr),
            reinterpret_cast<const uint8_t*>(kv_cache_ptr),
            reinterpret_cast<const int32_t*>(block_table_ptr),
            reinterpret_cast<const int32_t*>(seq_lens_ptr),
            reinterpret_cast<const int32_t*>(q_req_ids_ptr),
            reinterpret_cast<const int32_t*>(q_ctx_lens_ptr),
            reinterpret_cast<const int32_t*>(blk_to_vshield_ptr),
            reinterpret_cast<const short*>(vshield_pool_ptr),
            D_OUT ? nullptr : reinterpret_cast<float*>(partial_o_ptr),
            D_OUT ? nullptr : reinterpret_cast<float*>(partial_lse_ptr),
            D_OUT ? reinterpret_cast<short*>(out_ptr) : nullptr, softmax_scale,
            num_q, num_heads, num_kv_heads, num_g_tiles, num_splits,
            sliding_window, num_blocks, table_rows, table_width, shield_size,
            block_table_stride, block_size, bs_shift, q_stride_q, q_stride_h,
            out_stride_q, out_stride_h, cache_stride_block, cache_stride_slot,
            cache_stride_head);
  };

  if (head_dim == 128) {
    if (num_splits == 1) {
      if (use_vshield)
        launch_128(std::true_type{}, std::true_type{});
      else
        launch_128(std::true_type{}, std::false_type{});
    } else {
      if (use_vshield)
        launch_128(std::false_type{}, std::true_type{});
      else
        launch_128(std::false_type{}, std::false_type{});
      dim3 rgrid(num_q, num_heads, 1);
      kernvane_kernels::mx_gqa_k8v4_reduce_splits_kernel<128>
          <<<rgrid, 128, 0, stream>>>(
              reinterpret_cast<const float*>(partial_o_ptr),
              reinterpret_cast<const float*>(partial_lse_ptr),
              reinterpret_cast<short*>(out_ptr), num_heads, num_splits,
              out_stride_q, out_stride_h);
    }
  } else if (head_dim == 256) {
    if (num_splits == 1) {
      if (use_vshield)
        launch_256(std::true_type{}, std::true_type{});
      else
        launch_256(std::true_type{}, std::false_type{});
    } else {
      if (use_vshield)
        launch_256(std::false_type{}, std::true_type{});
      else
        launch_256(std::false_type{}, std::false_type{});
      dim3 rgrid(num_q, num_heads, 1);
      kernvane_kernels::mx_gqa_k8v4_reduce_splits_kernel<256>
          <<<rgrid, 256, 0, stream>>>(
              reinterpret_cast<const float*>(partial_o_ptr),
              reinterpret_cast<const float*>(partial_lse_ptr),
              reinterpret_cast<short*>(out_ptr), num_heads, num_splits,
              out_stride_q, out_stride_h);
    }
  } else {
    return -1;
  }
  return kk_last_error();
}

int launch_mx_gqa_k8v4_paged_qpack_v2(
    const void* q_ptr, const void* kv_cache_ptr, const void* block_table_ptr,
    const void* prefix_lens_ptr, void* partial_o_ptr, void* partial_lse_ptr,
    void* out_ptr, float softmax_scale, int B, int Q_LEN, int num_heads,
    int num_kv_heads, int head_dim, int num_splits, int sliding_window,
    int num_blocks, int table_rows, int table_width, int shield_size,
    int block_table_stride, int block_size, int64_t q_stride_q,
    int64_t q_stride_h, int64_t out_stride_q, int64_t out_stride_h,
    int64_t cache_stride_block, int64_t cache_stride_slot,
    int64_t cache_stride_head, void* stream_ptr) {
  if (B <= 0 || Q_LEN <= 0 || num_heads <= 0 || num_kv_heads <= 0) return 0;
  if (num_heads % num_kv_heads != 0) return -1;
  const int G = num_heads / num_kv_heads;
  if (G != 1 && G != 2 && G != 4 && G != 8) return -1;
  auto stream = reinterpret_cast<kkStream_t>(stream_ptr);
#if defined(__MACACC__)
  if (const int err = kernvane_kernels::check_maca_prelaunch(stream))
    return err;
#else
  if (const int err = kk_last_error()) return err;
#endif
  const int bs_shift = (block_size > 0 && (block_size & (block_size - 1)) == 0)
                           ? __builtin_ctz(block_size)
                           : -1;

  auto dispatch_d_g = [&](auto d_tag, auto g_tag, auto qp_tag) {
    constexpr int D_VAL = decltype(d_tag)::value;
    constexpr int G_VAL = decltype(g_tag)::value;
    constexpr int QP_VAL = decltype(qp_tag)::value;
    const int n_qgrp = (Q_LEN + QP_VAL - 1) / QP_VAL;
    dim3 grid(B, n_qgrp, num_kv_heads * num_splits);
    if (num_splits == 1) {
      kernvane_kernels::mx_gqa_k8v4_paged_qpack_kernel<D_VAL, G_VAL, QP_VAL,
                                                       true>
          <<<grid, 256, 0, stream>>>(
              reinterpret_cast<const short*>(q_ptr),
              reinterpret_cast<const uint8_t*>(kv_cache_ptr),
              reinterpret_cast<const int32_t*>(block_table_ptr),
              reinterpret_cast<const int32_t*>(prefix_lens_ptr), nullptr,
              nullptr, reinterpret_cast<short*>(out_ptr), softmax_scale, B,
              Q_LEN, num_kv_heads, 1, sliding_window, num_blocks, table_rows,
              table_width, shield_size, block_table_stride, block_size,
              bs_shift, q_stride_q, q_stride_h, out_stride_q, out_stride_h,
              cache_stride_block, cache_stride_slot, cache_stride_head);
    } else {
      kernvane_kernels::mx_gqa_k8v4_paged_qpack_kernel<D_VAL, G_VAL, QP_VAL,
                                                       false>
          <<<grid, 256, 0, stream>>>(
              reinterpret_cast<const short*>(q_ptr),
              reinterpret_cast<const uint8_t*>(kv_cache_ptr),
              reinterpret_cast<const int32_t*>(block_table_ptr),
              reinterpret_cast<const int32_t*>(prefix_lens_ptr),
              reinterpret_cast<float*>(partial_o_ptr),
              reinterpret_cast<float*>(partial_lse_ptr), nullptr, softmax_scale,
              B, Q_LEN, num_kv_heads, num_splits, sliding_window, num_blocks,
              table_rows, table_width, shield_size, block_table_stride,
              block_size, bs_shift, q_stride_q, q_stride_h, out_stride_q,
              out_stride_h, cache_stride_block, cache_stride_slot,
              cache_stride_head);
      dim3 rgrid(B * Q_LEN, num_heads, 1);
      kernvane_kernels::mx_gqa_k8v4_reduce_splits_kernel<D_VAL>
          <<<rgrid, D_VAL, 0, stream>>>(
              reinterpret_cast<const float*>(partial_o_ptr),
              reinterpret_cast<const float*>(partial_lse_ptr),
              reinterpret_cast<short*>(out_ptr), num_heads, num_splits,
              out_stride_q, out_stride_h);
    }
  };

  if (head_dim == 128) {
    if (G == 1)
      dispatch_d_g(std::integral_constant<int, 128>{},
                   std::integral_constant<int, 1>{},
                   std::integral_constant<int, 16>{});
    else if (G == 2)
      dispatch_d_g(std::integral_constant<int, 128>{},
                   std::integral_constant<int, 2>{},
                   std::integral_constant<int, 8>{});
    else if (G == 4)
      dispatch_d_g(std::integral_constant<int, 128>{},
                   std::integral_constant<int, 4>{},
                   std::integral_constant<int, 4>{});
    else
      dispatch_d_g(std::integral_constant<int, 128>{},
                   std::integral_constant<int, 8>{},
                   std::integral_constant<int, 2>{});
  } else if (head_dim == 256) {
    if (G == 1)
      dispatch_d_g(std::integral_constant<int, 256>{},
                   std::integral_constant<int, 1>{},
                   std::integral_constant<int, 16>{});
    else if (G == 2)
      dispatch_d_g(std::integral_constant<int, 256>{},
                   std::integral_constant<int, 2>{},
                   std::integral_constant<int, 8>{});
    else if (G == 4)
      dispatch_d_g(std::integral_constant<int, 256>{},
                   std::integral_constant<int, 4>{},
                   std::integral_constant<int, 4>{});
    else
      dispatch_d_g(std::integral_constant<int, 256>{},
                   std::integral_constant<int, 8>{},
                   std::integral_constant<int, 2>{});
  } else {
    return -1;
  }
  return kk_last_error();
}

}  // extern "C"
