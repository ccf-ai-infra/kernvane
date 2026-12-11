// SPDX-License-Identifier: Apache-2.0
// 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights
// Reserved.

#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__

#include <maca_bfloat16.h>
#include <mcflashinfer/attention/prefill.cuh>
#include <mcflashinfer/attention/default_prefill_params.cuh>
#include <mcflashinfer/attention/variants.cuh>

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#include <math.h>

using namespace flashinfer;

struct SparseCTK64Params
    : BatchPrefillRaggedParams<__maca_bfloat16, __maca_bfloat16,
                               __maca_bfloat16, int32_t> {
  uint32_t mask_num_words;
  const int32_t* active_tiles;
  const int32_t* active_counts;
  uint32_t max_k_tiles;
  using Base = BatchPrefillRaggedParams<__maca_bfloat16, __maca_bfloat16,
                                        __maca_bfloat16, int32_t>;
  __host__ SparseCTK64Params()
      : Base(),
        mask_num_words(0),
        active_tiles(nullptr),
        active_counts(nullptr),
        max_k_tiles(0) {}
};

template <bool CAUSAL>
struct SparseCTK64Variant : AttentionVariantBase {
  static constexpr bool use_softmax = true;
  const uint32_t* mask_ptr;
  uint32_t qo_len, kv_len, num_words;
  uint32_t window_left;
  float sm_scale_log2;

  template <typename Params>
  __device__ __host__ SparseCTK64Variant(const Params& params,
                                         uint32_t batch_idx,
                                         uint8_t* smem_ptr) {
    qo_len = params.get_qo_len(batch_idx);
    kv_len = params.get_kv_len(batch_idx);
    num_words = params.mask_num_words;
    window_left = kv_len;
    mask_ptr = reinterpret_cast<const uint32_t*>(params.maybe_custom_mask) +
               (int64_t)params.q_indptr[batch_idx] * num_words;
    sm_scale_log2 = params.sm_scale * math::log2e;
  }
};

template <typename KTraits, bool CAUSAL>
__device__ __forceinline__ void load_mask_words(
    const SparseCTK64Variant<CAUSAL>& variant,
    const uint32_t qo_packed_idx_base, const uint32_t kv_idx_base,
    const uint32_t qo_len, uint32_t& w0, uint32_t& w1) {
  const uint32_t lane_idx = threadIdx.x;
  const uint32_t q_idx = qo_packed_idx_base + (lane_idx & 15);
  const uint32_t w_base = kv_idx_base >> 5;
  w0 = 0u;
  w1 = 0u;
  if (q_idx < qo_len) {
    const uint32_t* row_m =
        variant.mask_ptr + (int64_t)q_idx * variant.num_words + w_base;
    w0 = row_m[0];
    if (w_base + 1 < variant.num_words) w1 = row_m[1];
  }
}

template <typename KTraits, bool CAUSAL>
__device__ __forceinline__ void logits_mask_ctk64_fast(
    const uint32_t qo_packed_idx_base, const uint32_t kv_idx_base,
    const uint32_t qo_len, const uint32_t kv_len, const uint32_t w0,
    const uint32_t w1, const bool full_kv, const bool below_diag,
    float (*s_frag)[KTraits::NUM_MMA_KV][4]) {
  const uint32_t lane_idx = threadIdx.x;
  const uint32_t q_idx = qo_packed_idx_base + (lane_idx & 15);
  const uint32_t grp4 = (lane_idx >> 4) * 4;

  // Tiles strictly below the causal diagonal need no per-element causal check;
  // full-KV tiles need no bounds check either. Both flags are warp-uniform.
  if (full_kv && (below_diag || !CAUSAL)) {
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < 4; ++mma_kv) {
      const uint32_t w = (mma_kv < 2) ? w0 : w1;
      const uint32_t bit_base = ((mma_kv & 1) * 16) + grp4;
#pragma unroll
      for (uint32_t reg_id = 0; reg_id < 4; ++reg_id) {
        const bool ok = (((w >> (bit_base + reg_id)) & 1u) != 0u);
        s_frag[0][mma_kv][reg_id] = ok ? s_frag[0][mma_kv][reg_id] : -5e4f;
      }
    }
  } else {
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < 4; ++mma_kv) {
      const uint32_t w = (mma_kv < 2) ? w0 : w1;
      const uint32_t bit_base = ((mma_kv & 1) * 16) + grp4;
      const uint32_t kv_star = kv_idx_base + mma_kv * 16 + grp4;
#pragma unroll
      for (uint32_t reg_id = 0; reg_id < 4; ++reg_id) {
        const uint32_t kv_idx = kv_star + reg_id;
        bool ok =
            (kv_idx < kv_len) && (((w >> (bit_base + reg_id)) & 1u) != 0u);
        if constexpr (CAUSAL) ok = ok && (kv_idx <= q_idx);
        s_frag[0][mma_kv][reg_id] = ok ? s_frag[0][mma_kv][reg_id] : -5e4f;
      }
    }
  }
}

template <typename KTraits, typename Variant>
__device__ __forceinline__ void update_mdo_states_safe(
    const Variant& variant, float (*s_frag)[KTraits::NUM_MMA_KV][4],
    float (*o_frag)[KTraits::NUM_MMA_D_VO][4], float* m, float* d) {
  const float sm_scale = variant.sm_scale_log2;
#pragma unroll
  for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
    float m_prev = m[mma_q];
#pragma unroll
    for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV; ++mma_kv) {
      float m_local =
          max(max(s_frag[mma_q][mma_kv][0], s_frag[mma_q][mma_kv][1]),
              max(s_frag[mma_q][mma_kv][2], s_frag[mma_q][mma_kv][3]));
      m[mma_q] = max(m[mma_q], m_local);
    }
    m[mma_q] = max(m[mma_q], math::shfl_xor_sync(m[mma_q], 32));
    m[mma_q] = max(m[mma_q], math::shfl_xor_sync(m[mma_q], 16));

    const bool has_valid = (m[mma_q] > -4.0e4f);
    const float o_scale =
        (has_valid && m_prev > -4.0e4f)
            ? math::ptx_exp2(m_prev * sm_scale - m[mma_q] * sm_scale)
            : 0.0f;
    d[mma_q] *= o_scale;
    const float m_scale = has_valid ? (m[mma_q] * sm_scale * -1.0f) : 0.0f;

#pragma unroll
    for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D_VO; ++mma_d) {
      fma_f32x2(&o_frag[mma_q][mma_d][0], &o_frag[mma_q][mma_d][0], o_scale);
      fma_f32x2(&o_frag[mma_q][mma_d][2], &o_frag[mma_q][mma_d][2], o_scale);
    }

    if (has_valid) {
#pragma unroll
      for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV; ++mma_kv) {
        fma_f32x2(&s_frag[mma_q][mma_kv][0], &s_frag[mma_q][mma_kv][0],
                  sm_scale, m_scale);
        fma_f32x2(&s_frag[mma_q][mma_kv][2], &s_frag[mma_q][mma_kv][2],
                  sm_scale, m_scale);
        s_frag[mma_q][mma_kv][0] = math::ptx_exp2(s_frag[mma_q][mma_kv][0]);
        s_frag[mma_q][mma_kv][1] = math::ptx_exp2(s_frag[mma_q][mma_kv][1]);
        s_frag[mma_q][mma_kv][2] = math::ptx_exp2(s_frag[mma_q][mma_kv][2]);
        s_frag[mma_q][mma_kv][3] = math::ptx_exp2(s_frag[mma_q][mma_kv][3]);
      }
    } else {
#pragma unroll
      for (uint32_t mma_kv = 0; mma_kv < KTraits::NUM_MMA_KV; ++mma_kv) {
        s_frag[mma_q][mma_kv][0] = 0.0f;
        s_frag[mma_q][mma_kv][1] = 0.0f;
        s_frag[mma_q][mma_kv][2] = 0.0f;
        s_frag[mma_q][mma_kv][3] = 0.0f;
      }
    }
  }
}

// Upgraded CTA_TILE_Q=128 (8 warps = 512 threads) + CTA_TILE_KV=64 + SWAP_GRID
// for causal!
template <typename KTraits, bool CAUSAL, bool SWAP_GRID>
__global__ __launch_bounds__(
    KTraits::
        NUM_THREADS) void sparse_prefill_ragged_xc1000_ctk64_kernel(const SparseCTK64Params
                                                                        params) {
  using DTypeQ = __maca_bfloat16;
  using DTypeKV = __maca_bfloat16;
  using DTypeO = __maca_bfloat16;
  using DTypeQKAccum = float;
  using AttentionVariant = SparseCTK64Variant<CAUSAL>;

  constexpr uint32_t NUM_MMA_Q = KTraits::NUM_MMA_Q;
  constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
  constexpr uint32_t NUM_MMA_D_QK = KTraits::NUM_MMA_D_QK;
  constexpr uint32_t NUM_MMA_D_VO = KTraits::NUM_MMA_D_VO;
  constexpr uint32_t HEAD_DIM_VO = KTraits::HEAD_DIM_VO;
  constexpr uint32_t UPCAST_STRIDE_Q_64B = KTraits::UPCAST_STRIDE_Q_64B;
  constexpr uint32_t UPCAST_STRIDE_K_64B = KTraits::UPCAST_STRIDE_K_64B;
  constexpr uint32_t UPCAST_STRIDE_V_64B = KTraits::UPCAST_STRIDE_V_64B;
  constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
  constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
  constexpr uint32_t NUM_WARPS_Q = KTraits::NUM_WARPS_Q;
  constexpr SwizzleMode SWIZZLE_MODE_Q = KTraits::SWIZZLE_MODE_Q;
  constexpr SwizzleMode SWIZZLE_MODE_KV = KTraits::SWIZZLE_MODE_KV;
  constexpr uint32_t V_THR_LAYOUT_ROW = KTraits::V_THR_LAYOUT_ROW;
  constexpr uint32_t V_THR_LAYOUT_COL = KTraits::V_THR_LAYOUT_COL;

  using Selector = DeviceFunctionSelector<CTA_TILE_KV, false, KTraits>;
  constexpr auto write_o_reg_gmem_ = Selector::Write_O_Func;
  constexpr auto produce_v_w_ = Selector::Write_V_Func;
  constexpr auto produce_v_r_ = Selector::Read_V_Func;
  constexpr auto compute_sfm_v_ = Selector::Sfm_V_Func;

  const uint32_t lane_idx = threadIdx.x;
  const uint32_t warp_idx = get_warp_idx<KTraits>();
  uint32_t bx, num_kv_heads, kv_head_idx;
  if constexpr (SWAP_GRID) {
    bx = gridDim.z - blockIdx.z - 1;
    num_kv_heads = gridDim.x;
    kv_head_idx = blockIdx.x;
  } else {
    bx = blockIdx.x;
    num_kv_heads = gridDim.z;
    kv_head_idx = blockIdx.z;
  }
  const uint32_t num_qo_heads = num_kv_heads;
  const uint_fastdiv& group_size = params.group_size;

  const uint32_t request_idx = params.request_indices[bx];
  const uint32_t qo_tile_idx = params.qo_tile_indices[bx];

  extern __shared__ uint8_t smem[];
  auto& smem_storage = reinterpret_cast<typename KTraits::SharedStorage&>(smem);
  AttentionVariant variant(params, request_idx, smem);
  const uint32_t qo_len = variant.qo_len;
  const uint32_t kv_len = variant.kv_len;
  const uint32_t qo_upper_bound = min(qo_len, (qo_tile_idx + 1) * CTA_TILE_Q);

  uint32_t q_frag[NUM_MMA_Q][NUM_MMA_D_QK][2];
  float s_frag[NUM_MMA_Q][NUM_MMA_KV][4];
  alignas(16) float o_frag[NUM_MMA_Q][NUM_MMA_D_VO][4];
  float m[NUM_MMA_Q];
  float d[NUM_MMA_Q];
  uint32_t k_frag[NUM_MMA_KV * 4 / NUM_WARPS_Q][NUM_MMA_D_QK / 4][2];

#pragma unroll
  for (uint32_t i = 0; i < NUM_MMA_Q; ++i) {
    m[i] = -5e4f;
    d[i] = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < NUM_MMA_D_VO; ++j) {
      o_frag[i][j][0] = 0.0f;
      o_frag[i][j][1] = 0.0f;
      o_frag[i][j][2] = 0.0f;
      o_frag[i][j][3] = 0.0f;
    }
  }

  const uint32_t qo_packed_idx_base =
      (qo_tile_idx * NUM_WARPS_Q + get_warp_idx_q<KTraits>()) * NUM_MMA_Q * 16;
  smem_t<SWIZZLE_MODE_Q> qo_smem(smem_storage.q_smem);
  const uint32_t o_stride_n = num_qo_heads * HEAD_DIM_VO,
                 o_stride_h = HEAD_DIM_VO;

  DTypeQ* q_ptr_base =
      params.q + (int64_t)params.q_indptr[request_idx] * params.q_stride_n +
      kv_head_idx * params.q_stride_h;
  DTypeO* o_ptr_base = params.o +
                       (int64_t)params.o_indptr[request_idx] * o_stride_n +
                       kv_head_idx * o_stride_h;

  uint32_t q_smem_offset_r[4];
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    q_smem_offset_r[i] =
        qo_smem.template get_permuted_offset_64b<UPCAST_STRIDE_Q_64B>(
            get_warp_idx_q<KTraits>() * NUM_MMA_Q * 16 + lane_idx % 16,
            4 * i + lane_idx / 16);
  }

  const uint32_t n_active = (uint32_t)params.active_counts[bx];
  const int32_t* my_tiles =
      params.active_tiles + (int64_t)bx * params.max_k_tiles;

  if (n_active > 0) {
    load_q_global_smem_64b<KTraits>(qo_packed_idx_base, qo_upper_bound,
                                    q_ptr_base, params.q_stride_n,
                                    params.q_stride_h, group_size, &qo_smem);

    smem_t<SWIZZLE_MODE_KV> k_smem(smem_storage.k_smem),
        v_smem(smem_storage.v_smem);

    DTypeKV* k_ptr_base = params.k +
                          ((int64_t)params.kv_indptr[request_idx] +
                           warp_idx * 4 + lane_idx / 16) *
                              params.k_stride_n +
                          kv_head_idx * params.k_stride_h +
                          (lane_idx % 16) * upcast_size_64b<DTypeKV>();

    uint64_t* k_smem_w[NUM_MMA_KV * 4 / NUM_WARPS_Q][NUM_MMA_D_QK / 4];
#pragma unroll
    for (uint32_t i = 0; i < NUM_MMA_KV * 4 / NUM_WARPS_Q; ++i) {
#pragma unroll
      for (uint32_t j = 0; j < NUM_MMA_D_QK / 4; ++j) {
        k_smem_w[i][j] =
            (uint64_t*)k_smem.base +
            k_smem.template get_permuted_offset_64b<UPCAST_STRIDE_K_64B>(
                warp_idx * 4 + lane_idx / 16, lane_idx % 16) +
            i * NUM_WARPS_Q * 4 * UPCAST_STRIDE_K_64B + j * 16;
      }
    }

    uint32_t warpgroup_idx = warp_idx / 4;
    uint32_t warp_idx_in_wg = warp_idx % 4;
    DTypeKV* v_ptr_base;
    if constexpr (NUM_MMA_KV % NUM_WARPS_Q == 0) {
      v_ptr_base =
          params.v +
          ((int64_t)params.kv_indptr[request_idx] +
           warp_idx * V_THR_LAYOUT_ROW * 4 + lane_idx / V_THR_LAYOUT_COL * 4) *
              params.v_stride_n +
          kv_head_idx * params.v_stride_h +
          (lane_idx % V_THR_LAYOUT_COL) * upcast_size_64b<DTypeKV>();
    } else {
      v_ptr_base =
          params.v +
          ((int64_t)params.kv_indptr[request_idx] +
           warp_idx_in_wg * V_THR_LAYOUT_ROW * 4 +
           lane_idx / V_THR_LAYOUT_COL * 4) *
              params.v_stride_n +
          kv_head_idx * params.v_stride_h +
          (lane_idx % V_THR_LAYOUT_COL + warpgroup_idx * V_THR_LAYOUT_COL) *
              upcast_size_64b<DTypeKV>();
    }

    constexpr uint32_t V_SMEM_N = (NUM_MMA_KV % NUM_WARPS_Q == 0)
                                      ? (NUM_MMA_D_VO / 4)
                                      : (NUM_MMA_D_VO / 8);
    uint64_t* v_smem_w[V_SMEM_N][4] = {};
    if constexpr (NUM_MMA_KV % NUM_WARPS_Q == 0) {
#pragma unroll
      for (uint32_t i = 0; i < NUM_MMA_D_VO / 4; ++i)
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j)
          v_smem_w[i][j] =
              (uint64_t*)v_smem.base +
              v_smem.template get_64bx4_offset<UPCAST_STRIDE_V_64B>(
                  warp_idx * V_THR_LAYOUT_ROW + lane_idx / V_THR_LAYOUT_COL,
                  lane_idx % V_THR_LAYOUT_COL) +
              i * 64 + j * 16;
    } else {
#pragma unroll
      for (uint32_t i = 0; i < NUM_MMA_D_VO / 8; ++i)
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j)
          v_smem_w[i][j] =
              (uint64_t*)v_smem.base +
              v_smem.template get_64bx4_offset<UPCAST_STRIDE_V_64B>(
                  warp_idx_in_wg * V_THR_LAYOUT_ROW +
                      lane_idx / V_THR_LAYOUT_COL,
                  lane_idx % V_THR_LAYOUT_COL) +
              warpgroup_idx * 64 + i * 128 + j * 16;
    }

    constexpr uint32_t V_FRAG_N =
        (NUM_MMA_KV % NUM_WARPS_Q == 0)
            ? (NUM_MMA_KV / NUM_WARPS_Q * NUM_MMA_D_VO / (8 / sizeof(DTypeKV)) *
               4 * 2)
            : NUM_MMA_D_VO;
    uint32_t v_frag[V_FRAG_N] = {};

    uint64_t* k_smem_ptr_r[NUM_MMA_D_QK / 4][4][NUM_MMA_KV];
    uint64_t* v_smem_ptr_r[NUM_MMA_KV][NUM_MMA_D_VO / 4][4];
    calculate_smem_ptr_r<KTraits>(&k_smem, k_smem_ptr_r, &v_smem, v_smem_ptr_r);

    uint32_t cur_tile = (uint32_t)my_tiles[0];
    uint32_t cur_kv_base = cur_tile * CTA_TILE_KV;
    uint32_t cur_w0 = 0u, cur_w1 = 0u;
    load_mask_words<KTraits, CAUSAL>(variant, qo_packed_idx_base, cur_kv_base,
                                     qo_len, cur_w0, cur_w1);
    DTypeKV* k_ptr_cur = k_ptr_base + (int64_t)cur_kv_base * params.k_stride_n;
    produce_k_r_64b<KTraits>(&k_ptr_cur, params.k_stride_n, cur_kv_base, kv_len,
                             k_frag);

    sync_threads();
    load_q_smem_reg_64b<KTraits>(&qo_smem, q_smem_offset_r, q_frag);
    sync_threads();

#pragma unroll 1
    for (uint32_t iter = 0; iter < n_active; ++iter) {
      clear<DTypeQKAccum, NUM_MMA_Q * NUM_MMA_KV * 4>(s_frag[0][0]);

      produce_k_w_64b<KTraits>(k_smem_w, k_frag);

      DTypeKV* v_ptr_cur =
          v_ptr_base + (int64_t)cur_kv_base * params.v_stride_n;
      produce_v_r_(&v_ptr_cur, params.v_stride_n, cur_kv_base, kv_len, v_frag);

      sync_threads();

      enable_igroup_config<0>();
      compute_qk<KTraits>(q_frag, k_smem_ptr_r, s_frag);

      produce_v_w_(v_smem_w, v_frag);

      uint32_t next_tile =
          (iter + 1 < n_active) ? (uint32_t)my_tiles[iter + 1] : cur_tile;
      uint32_t next_kv_base = next_tile * CTA_TILE_KV;
      uint32_t next_w0 = 0u, next_w1 = 0u;
      if (iter + 1 < n_active) {
        DTypeKV* k_ptr_next =
            k_ptr_base + (int64_t)next_kv_base * params.k_stride_n;
        produce_k_r_64b<KTraits>(&k_ptr_next, params.k_stride_n, next_kv_base,
                                 kv_len, k_frag);
        load_mask_words<KTraits, CAUSAL>(variant, qo_packed_idx_base,
                                         next_kv_base, qo_len, next_w0,
                                         next_w1);
      }

      sync_threads();

      logits_mask_ctk64_fast<KTraits, CAUSAL>(
          qo_packed_idx_base, cur_kv_base, qo_len, kv_len, cur_w0, cur_w1,
          (cur_kv_base + CTA_TILE_KV <= kv_len),
          (cur_kv_base + CTA_TILE_KV <= qo_packed_idx_base), s_frag);
      update_mdo_states_safe<KTraits>(variant, s_frag, o_frag, m, d);

      enable_igroup_config<0>();
      compute_sfm_v_(v_smem_ptr_r, s_frag, o_frag, d);

      cur_tile = next_tile;
      cur_kv_base = next_kv_base;
      cur_w0 = next_w0;
      cur_w1 = next_w1;
    }
  }

  sync_threads();

#pragma unroll
  for (uint32_t mma_q = 0; mma_q < NUM_MMA_Q; ++mma_q) {
    float inv_d = (d[mma_q] > 0.0f) ? (1.0f / d[mma_q]) : 0.0f;
#pragma unroll
    for (uint32_t mma_d = 0; mma_d < NUM_MMA_D_VO; ++mma_d) {
      o_frag[mma_q][mma_d][0] *= inv_d;
      o_frag[mma_q][mma_d][1] *= inv_d;
      o_frag[mma_q][mma_d][2] *= inv_d;
      o_frag[mma_q][mma_d][3] *= inv_d;
    }
  }

  write_o_reg_gmem_(o_frag, &qo_smem, o_ptr_base, qo_packed_idx_base, qo_len,
                    o_stride_n, o_stride_h, group_size);

  if (params.lse != nullptr) {
    const uint32_t qo_idx = qo_packed_idx_base + (lane_idx & 15);
    if (qo_idx < qo_len && (lane_idx >> 4) == 0) {
      const float lse_val =
          (d[0] > 0.0f) ? (logf(d[0]) + m[0] * params.sm_scale) : -INFINITY;
      const int64_t total_T = params.max_total_num_rows;
      params.lse[(int64_t)kv_head_idx * total_T +
                 (params.o_indptr[request_idx] + qo_idx)] = lse_val;
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
    build_mask_and_bmap64_varlen_kernel(
        const int32_t* __restrict__ topk, const int32_t* __restrict__ row_req,
        const int32_t* __restrict__ row_qtile,
        const int32_t* __restrict__ kv_indptr, uint32_t* __restrict__ mask_out,
        uint32_t* __restrict__ bmap_out, int32_t total_q, int32_t TOPK,
        int32_t num_words, int32_t max_k_tiles) {
  extern __shared__ uint32_t mask_smem[];
  const int wid = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;
  const int row = blockIdx.x * 4 + wid;
  if (row >= total_q) return;

  const int req = row_req[row];
  const int qtile = row_qtile[row];
  const int S_b = kv_indptr[req + 1] - kv_indptr[req];
  const int words_b = ((S_b + 63) >> 6) * 2;

  uint32_t* row_s = mask_smem + wid * num_words;
  for (int w = lane; w < num_words; w += 64) row_s[w] = 0u;
  __syncwarp();

  const int32_t* row_topk = topk + (int64_t)row * TOPK;
  for (int i = lane; i < TOPK; i += 64) {
    int32_t idx = row_topk[i];
    if ((uint32_t)idx < (uint32_t)S_b) {
      atomicOr(&row_s[idx >> 5], 1u << (idx & 31));
    }
  }
  __syncwarp();

  uint32_t* dst = mask_out + (int64_t)row * num_words;
  uint32_t* bmap_row = bmap_out + (int64_t)qtile * max_k_tiles;
  for (int w = lane; w < num_words; w += 64) {
    uint32_t v = (w < words_b) ? row_s[w] : 0u;
    dst[w] = v;
    if (v != 0u) bmap_row[w >> 1] = 1u;
  }
}

extern "C" __global__ void __launch_bounds__(64)
    compact_active_tiles_varlen_kernel(
        const uint32_t* __restrict__ bmap,
        const int32_t* __restrict__ req_indices,
        const int32_t* __restrict__ qo_tile_indices,
        const int32_t* __restrict__ kv_indptr,
        int32_t* __restrict__ active_tiles, int32_t* __restrict__ active_counts,
        int32_t n_q_tiles, int32_t max_k_tiles, bool causal) {
  const int bx = blockIdx.x;
  if (bx >= n_q_tiles) return;
  const int lane = threadIdx.x;
  const int req = req_indices[bx];
  const int qo_tile = qo_tile_indices[bx];
  const int S_b = kv_indptr[req + 1] - kv_indptr[req];
  const int k_tiles_b = (S_b + 63) >> 6;
  // CTA_TILE_Q = 128 spans 2 K-tiles of size 64!
  const int limit = causal ? min(k_tiles_b, (qo_tile + 1) * 2) : k_tiles_b;

  const uint32_t* row = bmap + (int64_t)bx * max_k_tiles;
  int32_t* out = active_tiles + (int64_t)bx * max_k_tiles;

  int count = 0;
  for (int base = 0; base < limit; base += 64) {
    int kb = base + lane;
    bool active = (kb < limit) && (row[kb] != 0u);
    uint64_t ballot = __ballot_sync(0xffffffffffffffffULL, active);
    if (active) {
      uint64_t lower_mask = (1ULL << lane) - 1ULL;
      int pos = count + __popcll(ballot & lower_mask);
      out[pos] = kb;
    }
    count += __popcll(ballot);
  }
  if (lane == 0) active_counts[bx] = count;
}

void build_sparse_mask_tiles_varlen(
    torch::Tensor topk, torch::Tensor row_req, torch::Tensor row_qtile,
    torch::Tensor req_indices, torch::Tensor qo_tile_indices,
    torch::Tensor kv_indptr, torch::Tensor mask_out, torch::Tensor bmap_tmp,
    torch::Tensor active_tiles, torch::Tensor active_counts, bool causal) {
  int32_t total_q = topk.size(0);
  int32_t TOPK = topk.size(1);
  int32_t num_words = mask_out.size(1);
  int32_t max_k_tiles = active_tiles.size(1);
  int32_t n_q_tiles = active_counts.size(0);
  if (total_q == 0 || n_q_tiles == 0) return;

  bmap_tmp.zero_();
  auto stream = c10::cuda::getCurrentCUDAStream();
  size_t smem = (size_t)4 * num_words * sizeof(uint32_t);
  TORCH_CHECK(smem <= 65536, "Sparse CTK64 mask smem exceeds 64KB: ", smem);

  build_mask_and_bmap64_varlen_kernel<<<(total_q + 3) / 4, 256, smem, stream>>>(
      topk.data_ptr<int32_t>(), row_req.data_ptr<int32_t>(),
      row_qtile.data_ptr<int32_t>(), kv_indptr.data_ptr<int32_t>(),
      reinterpret_cast<uint32_t*>(mask_out.data_ptr<int32_t>()),
      reinterpret_cast<uint32_t*>(bmap_tmp.data_ptr<int32_t>()), total_q, TOPK,
      num_words, max_k_tiles);
  compact_active_tiles_varlen_kernel<<<n_q_tiles, 64, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(bmap_tmp.data_ptr<int32_t>()),
      req_indices.data_ptr<int32_t>(), qo_tile_indices.data_ptr<int32_t>(),
      kv_indptr.data_ptr<int32_t>(), active_tiles.data_ptr<int32_t>(),
      active_counts.data_ptr<int32_t>(), n_q_tiles, max_k_tiles, causal);
}

void sparse_ctk64_fwd(torch::Tensor Q, torch::Tensor K, torch::Tensor V,
                      torch::Tensor Out, c10::optional<torch::Tensor> Lse,
                      torch::Tensor Mask, torch::Tensor active_tiles,
                      torch::Tensor active_counts, torch::Tensor q_indptr,
                      torch::Tensor kv_indptr, torch::Tensor req_indices,
                      torch::Tensor qo_tile_indices, double sm_scale,
                      bool causal) {
  int32_t T = Q.size(0), H = Q.size(1);
  int32_t n_q_tiles = req_indices.size(0);
  if (T == 0 || n_q_tiles == 0) return;

  SparseCTK64Params params;
  params.q = reinterpret_cast<__maca_bfloat16*>(Q.data_ptr());
  params.k = reinterpret_cast<__maca_bfloat16*>(K.data_ptr());
  params.v = reinterpret_cast<__maca_bfloat16*>(V.data_ptr());
  params.maybe_custom_mask = reinterpret_cast<uint8_t*>(Mask.data_ptr());
  params.q_indptr = q_indptr.data_ptr<int32_t>();
  params.kv_indptr = kv_indptr.data_ptr<int32_t>();
  params.o_indptr = q_indptr.data_ptr<int32_t>();
  params.o = reinterpret_cast<__maca_bfloat16*>(Out.data_ptr());
  params.lse = Lse.has_value() ? Lse.value().data_ptr<float>() : nullptr;
  params.group_size = uint_fastdiv(1);
  params.num_qo_heads = H;
  params.num_kv_heads = H;
  params.q_stride_n = (uint32_t)Q.stride(0);
  params.q_stride_h = (uint32_t)Q.stride(1);
  params.k_stride_n = (uint32_t)K.stride(0);
  params.k_stride_h = (uint32_t)K.stride(1);
  params.v_stride_n = (uint32_t)V.stride(0);
  params.v_stride_h = (uint32_t)V.stride(1);
  params.sm_scale = (float)sm_scale;
  params.request_indices = req_indices.data_ptr<int32_t>();
  params.qo_tile_indices = qo_tile_indices.data_ptr<int32_t>();
  params.padded_batch_size = (uint32_t)n_q_tiles;
  params.max_total_num_rows = (uint32_t)T;
  params.mask_num_words = (uint32_t)Mask.size(1);
  params.active_tiles = active_tiles.data_ptr<int32_t>();
  params.active_counts = active_counts.data_ptr<int32_t>();
  params.max_k_tiles = (uint32_t)active_tiles.size(1);

  auto stream = c10::cuda::getCurrentCUDAStream();
  dim3 nthrs(64, 8, 1);

  if (causal) {
    using KTraits =
        KernelTraits<MaskMode::kCustom, 128, 1, 4, 16, 16, 8, 1,
                     PosEncodingMode::kNone, __maca_bfloat16, __maca_bfloat16,
                     __maca_bfloat16, float, int32_t, SparseCTK64Variant<true>>;
    size_t smem_size = sizeof(typename KTraits::SharedStorage);
    dim3 nblks(H, 1, params.padded_batch_size);
    auto kernel =
        sparse_prefill_ragged_xc1000_ctk64_kernel<KTraits, true, true>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         smem_size);
    kernel<<<nblks, nthrs, smem_size, stream>>>(params);
  } else {
    using KTraits = KernelTraits<MaskMode::kCustom, 128, 1, 4, 16, 16, 8, 1,
                                 PosEncodingMode::kNone, __maca_bfloat16,
                                 __maca_bfloat16, __maca_bfloat16, float,
                                 int32_t, SparseCTK64Variant<false>>;
    size_t smem_size = sizeof(typename KTraits::SharedStorage);
    dim3 nblks(params.padded_batch_size, 1, H);
    auto kernel =
        sparse_prefill_ragged_xc1000_ctk64_kernel<KTraits, false, false>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         smem_size);
    kernel<<<nblks, nthrs, smem_size, stream>>>(params);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("build_sparse_mask_tiles_varlen", &build_sparse_mask_tiles_varlen,
        "Varlen mask + compact active tile builder (CTA_Q=128)");
  m.def("sparse_ctk64_fwd", &sparse_ctk64_fwd,
        "Sparse block-skipping xcore1000 CTK64+CTA_Q128 Masked MHA D=256");
}
