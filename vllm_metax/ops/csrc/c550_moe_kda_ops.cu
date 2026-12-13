// SPDX-License-Identifier: Apache-2.0
// 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
//
// Native MetaX C550 (xcore1000 / wave64) kernel library for small-batch W8A8 MoE
// GEMM, HalfWave32 FusedRMSNormGated, and Wave64 KDA recurrent decode.
//
// Kernels:
//   1. fast_rmsnorm_gated_d128_bf16  - HalfWave32 BF16 D=128 gated RMSNorm
//   2. fast_kda_recurrent_k128_v3    - Wave64 fused L2-norm + safe-gate KDA decode
//   3. fast_w8a8_moe_w2_k256_v3      - Zero-padding active-block sdot4 MoE w2 (K=256)
//   4. fast_w8a8_moe_w13_k4096_v2    - Zero-padding active-block sdot4 MoE w13 (K%2048==0)

#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api.h>
#include <maca_bfloat16.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

__device__ __forceinline__ float halfwave_sum(float v) {
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 16);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
    return v;
}

__device__ __forceinline__ int qwave16_sum_i32(int v) {
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
    return v;
}

__device__ __forceinline__ int wave64_sum_i32(int v) {
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 32);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 16);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 8);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 4);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 2);
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, 1);
    return v;
}

__device__ __forceinline__ int sdot4_i32(uint32_t a, uint32_t b, int c) {
    char4 ca = *reinterpret_cast<const char4*>(&a);
    char4 cb = *reinterpret_cast<const char4*>(&b);
    return MC_KERN_FUNC(sdot4)(ca, cb, c, false);
}

__device__ __forceinline__ int sdot16_u4(uint4 a, uint4 b, int c) {
    c = sdot4_i32(a.x, b.x, c);
    c = sdot4_i32(a.y, b.y, c);
    c = sdot4_i32(a.z, b.z, c);
    c = sdot4_i32(a.w, b.w, c);
    return c;
}

__device__ __forceinline__ float4 load_bf16_as_f4(const __maca_bfloat16* p) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    const __maca_bfloat16* b = reinterpret_cast<const __maca_bfloat16*>(&raw);
    return make_float4(
        __bfloat162float(b[0]),
        __bfloat162float(b[1]),
        __bfloat162float(b[2]),
        __bfloat162float(b[3])
    );
}

__device__ __forceinline__ void store_f4_as_bf16(__maca_bfloat16* p, float4 v) {
    uint2 raw;
    __maca_bfloat16* b = reinterpret_cast<__maca_bfloat16*>(&raw);
    b[0] = __float2bfloat16(v.x);
    b[1] = __float2bfloat16(v.y);
    b[2] = __float2bfloat16(v.z);
    b[3] = __float2bfloat16(v.w);
    *reinterpret_cast<uint2*>(p) = raw;
}

// ===========================================================================
// 1. HalfWave32 FusedRMSNormGated (D=128, BF16, sigmoid or silu/swish)
// ===========================================================================
template <bool HAS_WEIGHT, int ACT_MODE>
__global__ void fast_rmsnorm_gated_d128_bf16_kernel(
    const __maca_bfloat16* __restrict__ x,
    const __maca_bfloat16* __restrict__ g,
    const __maca_bfloat16* __restrict__ w,
    __maca_bfloat16* __restrict__ out,
    int64_t num_rows,
    float eps
) {
    const int hw = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + hw;
    if (row >= num_rows) return;

    const int64_t off = row * 128 + lane * 4;
    float4 xv = load_bf16_as_f4(x + off);
    float4 gv = load_bf16_as_f4(g + off);
    float sq = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    float inv_rms = rsqrtf(halfwave_sum(sq) * (1.0f / 128.0f) + eps);

    float4 wv = make_float4(1.f, 1.f, 1.f, 1.f);
    if constexpr (HAS_WEIGHT) {
        wv = load_bf16_as_f4(w + lane * 4);
    }

    auto apply_gate = [](float xn, float gv_el) -> float {
        float sig = 1.0f / (1.0f + __expf(-gv_el));
        if constexpr (ACT_MODE == 1) return xn * gv_el * sig;
        else return xn * sig;
    };

    float4 ov;
    ov.x = apply_gate(xv.x * inv_rms * wv.x, gv.x);
    ov.y = apply_gate(xv.y * inv_rms * wv.y, gv.y);
    ov.z = apply_gate(xv.z * inv_rms * wv.z, gv.z);
    ov.w = apply_gate(xv.w * inv_rms * wv.w, gv.w);
    store_f4_as_bf16(out + off, ov);
}

// ===========================================================================
// 2. KDA Recurrent Decode v3 (K=128, V=128, fused L2-norm + safe gate + sigmoid beta)
// ===========================================================================
template <int HW_PER_CTA, int R, bool NT_STORE, bool GBIAS_IS_BF16>
__global__ void fast_kda_recurrent_k128_v3_kernel(
    const __maca_bfloat16* __restrict__ q,
    const __maca_bfloat16* __restrict__ k,
    const __maca_bfloat16* __restrict__ v,
    const __maca_bfloat16* __restrict__ g_ptr,
    const __maca_bfloat16* __restrict__ beta_ptr,
    __maca_bfloat16* __restrict__ o,
    float* __restrict__ h0,
    float* __restrict__ ht,
    const int64_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ cu_seqlens_i32,
    const int64_t* __restrict__ ssm_state_indices,
    const int32_t* __restrict__ ssm_state_idx_i32,
    const int64_t* __restrict__ num_accepted,
    const int32_t* __restrict__ num_accepted_i32,
    const float* __restrict__ a_log,
    const void* __restrict__ g_bias_ptr,
    float scale,
    float lower_bound,
    int N, int T_fixed, int H, int HV, int V,
    int64_t stride_init_state_token,
    int64_t stride_final_state_token,
    int64_t stride_indices_seq,
    int64_t stride_indices_tok,
    int64_t stride_q_t, int64_t stride_k_t, int64_t stride_v_t, int64_t stride_beta_t,
    int use_initial_state, int inplace_final_state
) {
    constexpr int BV = HW_PER_CTA * R;
    const int i_nh = blockIdx.x;
    const int i_vb = blockIdx.y;
    const int i_n = i_nh / HV;
    const int i_hv = i_nh - i_n * HV;
    const int i_h = i_hv / (HV / H);

    const int hw_id = threadIdx.x >> 5;
    const int lane32 = threadIdx.x & 31;
    const int v_base = i_vb * BV + hw_id * R;
    if (v_base >= V) return;
    const int k_off = lane32 * 4;

    int64_t bos = 0;
    int64_t seq_len = T_fixed;
    if (cu_seqlens != nullptr) {
        bos = cu_seqlens[i_n];
        seq_len = cu_seqlens[i_n + 1] - bos;
    } else if (cu_seqlens_i32 != nullptr) {
        bos = static_cast<int64_t>(cu_seqlens_i32[i_n]);
        seq_len = static_cast<int64_t>(cu_seqlens_i32[i_n + 1]) - bos;
    } else {
        bos = static_cast<int64_t>(i_n) * T_fixed;
    }
    if (seq_len <= 0) return;

    float4 h_reg[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) h_reg[r] = make_float4(0.f, 0.f, 0.f, 0.f);

    const int64_t hv_k_base = (static_cast<int64_t>(i_hv) * V + v_base) * 128 + k_off;
    const bool has_indices = (ssm_state_indices != nullptr || ssm_state_idx_i32 != nullptr);

    if (use_initial_state) {
        int64_t state_base = 0;
        if (has_indices) {
            int64_t i_t0 = 0;
            if (num_accepted != nullptr) i_t0 = num_accepted[i_n] - 1;
            else if (num_accepted_i32 != nullptr) i_t0 = static_cast<int64_t>(num_accepted_i32[i_n]) - 1;
            int64_t idx_pos = static_cast<int64_t>(i_n) * stride_indices_seq + i_t0 * stride_indices_tok;
            int64_t state_idx = (ssm_state_indices != nullptr)
                ? ssm_state_indices[idx_pos]
                : static_cast<int64_t>(ssm_state_idx_i32[idx_pos]);
            if (state_idx <= 0) return;
            state_base = state_idx * stride_init_state_token;
        } else {
            state_base = bos * static_cast<int64_t>(HV) * V * 128;
        }
        const float* h0_p = h0 + state_base + hv_k_base;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (v_base + r < V) h_reg[r] = *reinterpret_cast<const float4*>(h0_p + r * 128);
        }
    }

    float b_a_log = __expf(a_log[i_h]);
    float4 g_bias_v;
    if constexpr (GBIAS_IS_BF16) {
        g_bias_v = load_bf16_as_f4(reinterpret_cast<const __maca_bfloat16*>(g_bias_ptr) + i_h * 128 + k_off);
    } else {
        g_bias_v = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(g_bias_ptr) + i_h * 128 + k_off);
    }

    const __maca_bfloat16* p_q = q + bos * stride_q_t + i_h * 128 + k_off;
    const __maca_bfloat16* p_k = k + bos * stride_k_t + i_h * 128 + k_off;
    const __maca_bfloat16* p_v = v + bos * stride_v_t + i_hv * V + v_base;
    __maca_bfloat16* p_o = o + (bos * HV + i_hv) * V + v_base;

    for (int64_t i_t = 0; i_t < seq_len; ++i_t) {
        float4 qv = load_bf16_as_f4(p_q);
        float4 kv = load_bf16_as_f4(p_k);
        float q_sq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        float k_sq = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
        float inv_q = rsqrtf(halfwave_sum(q_sq) + 1e-6f) * scale;
        float inv_k = rsqrtf(halfwave_sum(k_sq) + 1e-6f);
        qv.x *= inv_q; qv.y *= inv_q; qv.z *= inv_q; qv.w *= inv_q;
        kv.x *= inv_k; kv.y *= inv_k; kv.z *= inv_k; kv.w *= inv_k;

        int64_t gk_pos = ((bos + i_t) * HV + i_hv) * 128 + k_off;
        float4 gkv = load_bf16_as_f4(g_ptr + gk_pos);
        gkv.x = lower_bound / (1.0f + __expf(-(b_a_log * (gkv.x + g_bias_v.x))));
        gkv.y = lower_bound / (1.0f + __expf(-(b_a_log * (gkv.y + g_bias_v.y))));
        gkv.z = lower_bound / (1.0f + __expf(-(b_a_log * (gkv.z + g_bias_v.z))));
        gkv.w = lower_bound / (1.0f + __expf(-(b_a_log * (gkv.w + g_bias_v.w))));
        float4 dg = make_float4(__expf(gkv.x), __expf(gkv.y), __expf(gkv.z), __expf(gkv.w));

        int64_t b_pos = (bos + i_t) * stride_beta_t + i_hv;
        float beta_val = 1.0f / (1.0f + __expf(-__bfloat162float(beta_ptr[b_pos])));

        int64_t final_idx = -1;
        if (inplace_final_state && has_indices) {
            int64_t idx_pos = static_cast<int64_t>(i_n) * stride_indices_seq + i_t * stride_indices_tok;
            final_idx = (ssm_state_indices != nullptr)
                ? ssm_state_indices[idx_pos]
                : static_cast<int64_t>(ssm_state_idx_i32[idx_pos]);
        }
        float* ht_p = inplace_final_state
            ? (has_indices
                ? ((final_idx > 0) ? (ht + final_idx * stride_final_state_token + hv_k_base) : nullptr)
                : (ht + (bos + i_t) * stride_final_state_token + hv_k_base))
            : (ht + (bos + i_t) * stride_final_state_token + hv_k_base);

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (v_base + r >= V) break;
            h_reg[r].x *= dg.x;
            h_reg[r].y *= dg.y;
            h_reg[r].z *= dg.z;
            h_reg[r].w *= dg.w;

            float hk = h_reg[r].x * kv.x + h_reg[r].y * kv.y + h_reg[r].z * kv.z + h_reg[r].w * kv.w;
            float v_val = __bfloat162float(p_v[r]);
            float dv = (v_val - halfwave_sum(hk)) * beta_val;

            h_reg[r].x = fmaf(dv, kv.x, h_reg[r].x);
            h_reg[r].y = fmaf(dv, kv.y, h_reg[r].y);
            h_reg[r].z = fmaf(dv, kv.z, h_reg[r].z);
            h_reg[r].w = fmaf(dv, kv.w, h_reg[r].w);

            float hq = h_reg[r].x * qv.x + h_reg[r].y * qv.y + h_reg[r].z * qv.z + h_reg[r].w * qv.w;
            float out_val = halfwave_sum(hq);
            if (lane32 == 0) p_o[r] = __float2bfloat16(out_val);
            if (ht_p != nullptr) {
                if constexpr (NT_STORE) {
                    float* dst = ht_p + r * 128;
                    __builtin_nontemporal_store(h_reg[r].x, dst + 0);
                    __builtin_nontemporal_store(h_reg[r].y, dst + 1);
                    __builtin_nontemporal_store(h_reg[r].z, dst + 2);
                    __builtin_nontemporal_store(h_reg[r].w, dst + 3);
                } else {
                    *reinterpret_cast<float4*>(ht_p + r * 128) = h_reg[r];
                }
            }
        }
        p_q += stride_q_t;
        p_k += stride_k_t;
        p_v += stride_v_t;
        p_o += static_cast<int64_t>(HV) * V;
    }
}

// ===========================================================================
// 3. W8A8 MoE w2 v3 (K=256, BM=16, Zero-Padding Active-Block sdot4)
// ===========================================================================
template <int BM, int BN, bool MUL_ROUTED_WEIGHT>
__global__ void fast_w8a8_moe_w2_k256_256t_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    __maca_bfloat16* __restrict__ C,
    const float* __restrict__ a_scales,
    const float* __restrict__ b_scales,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    int num_valid_tokens,
    int N
) {
    constexpr int ITERS = BN / 16;
    const int e_blk = blockIdx.y;
    const int ntp = *num_tokens_post_padded;
    if (e_blk * BM >= ntp) return;
    const int expert = expert_ids[e_blk];
    if (expert < 0) return;

    const int tid = threadIdx.x;
    const int qw = tid >> 4;
    const int lane16 = tid & 15;
    const int n_tile_base = blockIdx.x * BN;

    __shared__ int32_t s_tok[BM];
    __shared__ float s_scale[BM];
    __shared__ int32_t s_cnt;
    __shared__ uint4 sA[BM][16];

    if (tid < 64) {
        int tok = (tid < BM) ? sorted_token_ids[e_blk * BM + tid] : num_valid_tokens;
        bool valid = (tid < BM) && (tok >= 0) && (tok < num_valid_tokens);
        uint64_t mask = __ballot_sync(0xffffffffffffffffULL, valid);
        if (tid == 0) s_cnt = __popcll(mask);
        if (valid) {
            int pos = __popcll(mask & ((1ULL << tid) - 1ULL));
            s_tok[pos] = tok;
            float sc = a_scales[tok];
            if constexpr (MUL_ROUTED_WEIGHT) sc *= topk_w[tok];
            s_scale[pos] = sc;
        }
    }
    __syncthreads();

    const int cnt = s_cnt;
    if (cnt == 0) return;
    if (qw < cnt) {
        sA[qw][lane16] = reinterpret_cast<const uint4*>(A + static_cast<int64_t>(s_tok[qw]) * 256)[lane16];
    }
    __syncthreads();

    const int8_t* B_exp = B + static_cast<int64_t>(expert) * N * 256;
    const float* Bs_exp = b_scales + static_cast<int64_t>(expert) * N;

    if (cnt == 1) {
        const uint4 a0 = sA[0][lane16];
        __maca_bfloat16* c0 = C + static_cast<int64_t>(s_tok[0]) * N + n_tile_base;
        const float sc0 = s_scale[0];
        #pragma unroll 4
        for (int r = 0; r < ITERS; r += 2) {
            int n0 = n_tile_base + r * 16 + qw;
            int n1 = n_tile_base + (r + 1) * 16 + qw;
            uint4 w0 = (n0 < N) ? reinterpret_cast<const uint4*>(B_exp + static_cast<int64_t>(n0) * 256)[lane16] : make_uint4(0, 0, 0, 0);
            uint4 w1 = (n1 < N) ? reinterpret_cast<const uint4*>(B_exp + static_cast<int64_t>(n1) * 256)[lane16] : make_uint4(0, 0, 0, 0);
            float ws0 = (lane16 == 0 && n0 < N) ? Bs_exp[n0] : 0.0f;
            float ws1 = (lane16 == 0 && n1 < N) ? Bs_exp[n1] : 0.0f;
            int d0 = qwave16_sum_i32(sdot16_u4(a0, w0, 0));
            int d1 = qwave16_sum_i32(sdot16_u4(a0, w1, 0));
            if (lane16 == 0) {
                if (n0 < N) c0[r * 16 + qw] = __float2bfloat16(static_cast<float>(d0) * sc0 * ws0);
                if (n1 < N) c0[(r + 1) * 16 + qw] = __float2bfloat16(static_cast<float>(d1) * sc0 * ws1);
            }
        }
        return;
    }
    if (cnt == 2) {
        const uint4 a0 = sA[0][lane16];
        const uint4 a1 = sA[1][lane16];
        __maca_bfloat16* c0 = C + static_cast<int64_t>(s_tok[0]) * N + n_tile_base;
        __maca_bfloat16* c1 = C + static_cast<int64_t>(s_tok[1]) * N + n_tile_base;
        const float sc0 = s_scale[0], sc1 = s_scale[1];
        #pragma unroll 4
        for (int r = 0; r < ITERS; r += 2) {
            int n0 = n_tile_base + r * 16 + qw;
            int n1 = n_tile_base + (r + 1) * 16 + qw;
            uint4 w0 = (n0 < N) ? reinterpret_cast<const uint4*>(B_exp + static_cast<int64_t>(n0) * 256)[lane16] : make_uint4(0, 0, 0, 0);
            uint4 w1 = (n1 < N) ? reinterpret_cast<const uint4*>(B_exp + static_cast<int64_t>(n1) * 256)[lane16] : make_uint4(0, 0, 0, 0);
            float ws0 = (lane16 == 0 && n0 < N) ? Bs_exp[n0] : 0.0f;
            float ws1 = (lane16 == 0 && n1 < N) ? Bs_exp[n1] : 0.0f;
            int d00 = qwave16_sum_i32(sdot16_u4(a0, w0, 0));
            int d10 = qwave16_sum_i32(sdot16_u4(a1, w0, 0));
            int d01 = qwave16_sum_i32(sdot16_u4(a0, w1, 0));
            int d11 = qwave16_sum_i32(sdot16_u4(a1, w1, 0));
            if (lane16 == 0) {
                if (n0 < N) {
                    c0[r * 16 + qw] = __float2bfloat16(static_cast<float>(d00) * sc0 * ws0);
                    c1[r * 16 + qw] = __float2bfloat16(static_cast<float>(d10) * sc1 * ws0);
                }
                if (n1 < N) {
                    c0[(r + 1) * 16 + qw] = __float2bfloat16(static_cast<float>(d01) * sc0 * ws1);
                    c1[(r + 1) * 16 + qw] = __float2bfloat16(static_cast<float>(d11) * sc1 * ws1);
                }
            }
        }
        return;
    }
    for (int r = 0; r < ITERS; r += 2) {
        int n0 = n_tile_base + r * 16 + qw;
        int n1 = n_tile_base + (r + 1) * 16 + qw;
        uint4 w0 = (n0 < N) ? reinterpret_cast<const uint4*>(B_exp + static_cast<int64_t>(n0) * 256)[lane16] : make_uint4(0, 0, 0, 0);
        uint4 w1 = (n1 < N) ? reinterpret_cast<const uint4*>(B_exp + static_cast<int64_t>(n1) * 256)[lane16] : make_uint4(0, 0, 0, 0);
        float ws0 = (lane16 == 0 && n0 < N) ? Bs_exp[n0] : 0.0f;
        float ws1 = (lane16 == 0 && n1 < N) ? Bs_exp[n1] : 0.0f;
        for (int c = 0; c < cnt; ++c) {
            uint4 ac = sA[c][lane16];
            int d0 = qwave16_sum_i32(sdot16_u4(ac, w0, 0));
            int d1 = qwave16_sum_i32(sdot16_u4(ac, w1, 0));
            if (lane16 == 0) {
                __maca_bfloat16* cc = C + static_cast<int64_t>(s_tok[c]) * N + n_tile_base;
                float scc = s_scale[c];
                if (n0 < N) cc[r * 16 + qw] = __float2bfloat16(static_cast<float>(d0) * scc * ws0);
                if (n1 < N) cc[(r + 1) * 16 + qw] = __float2bfloat16(static_cast<float>(d1) * scc * ws1);
            }
        }
    }
}

template <int BM, int BN, bool MUL_ROUTED_WEIGHT>
__global__ void fast_w8a8_moe_w2_k256_128t_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    __maca_bfloat16* __restrict__ C,
    const float* __restrict__ a_scales,
    const float* __restrict__ b_scales,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    int num_valid_tokens,
    int N
) {
    constexpr int ITERS = BN / 8;
    const int e_blk = blockIdx.y;
    const int ntp = *num_tokens_post_padded;
    if (e_blk * BM >= ntp) return;
    const int expert = expert_ids[e_blk];
    if (expert < 0) return;

    const int tid = threadIdx.x;
    const int qw = tid >> 4;
    const int lane16 = tid & 15;
    const int n_tile_base = blockIdx.x * BN;

    __shared__ int32_t s_tok[BM];
    __shared__ float s_scale[BM];
    __shared__ int32_t s_cnt;
    __shared__ uint4 sA[BM][16];

    if (tid < 64) {
        int tok = (tid < BM) ? sorted_token_ids[e_blk * BM + tid] : num_valid_tokens;
        bool valid = (tid < BM) && (tok >= 0) && (tok < num_valid_tokens);
        uint64_t mask = __ballot_sync(0xffffffffffffffffULL, valid);
        if (tid == 0) s_cnt = __popcll(mask);
        if (valid) {
            int pos = __popcll(mask & ((1ULL << tid) - 1ULL));
            s_tok[pos] = tok;
            float sc = a_scales[tok];
            if constexpr (MUL_ROUTED_WEIGHT) sc *= topk_w[tok];
            s_scale[pos] = sc;
        }
    }
    __syncthreads();

    const int cnt = s_cnt;
    if (cnt == 0) return;
    for (int c = qw; c < cnt; c += 8) {
        sA[c][lane16] = reinterpret_cast<const uint4*>(A + static_cast<int64_t>(s_tok[c]) * 256)[lane16];
    }
    __syncthreads();

    const int8_t* B_exp = B + static_cast<int64_t>(expert) * N * 256;
    const float* Bs_exp = b_scales + static_cast<int64_t>(expert) * N;

    if (cnt == 1) {
        const uint4 a0 = sA[0][lane16];
        __maca_bfloat16* c0 = C + static_cast<int64_t>(s_tok[0]) * N + n_tile_base;
        const float sc0 = s_scale[0];
        #pragma unroll 4
        for (int r = 0; r < ITERS; r += 2) {
            int n0 = n_tile_base + r * 8 + qw;
            int n1 = n_tile_base + (r + 1) * 8 + qw;
            uint4 w0 = (n0 < N) ? reinterpret_cast<const uint4*>(B_exp + static_cast<int64_t>(n0) * 256)[lane16] : make_uint4(0, 0, 0, 0);
            uint4 w1 = (n1 < N) ? reinterpret_cast<const uint4*>(B_exp + static_cast<int64_t>(n1) * 256)[lane16] : make_uint4(0, 0, 0, 0);
            float ws0 = (lane16 == 0 && n0 < N) ? Bs_exp[n0] : 0.0f;
            float ws1 = (lane16 == 0 && n1 < N) ? Bs_exp[n1] : 0.0f;
            int d0 = qwave16_sum_i32(sdot16_u4(a0, w0, 0));
            int d1 = qwave16_sum_i32(sdot16_u4(a0, w1, 0));
            if (lane16 == 0) {
                if (n0 < N) c0[r * 8 + qw] = __float2bfloat16(static_cast<float>(d0) * sc0 * ws0);
                if (n1 < N) c0[(r + 1) * 8 + qw] = __float2bfloat16(static_cast<float>(d1) * sc0 * ws1);
            }
        }
        return;
    }
    for (int r = 0; r < ITERS; r += 2) {
        int n0 = n_tile_base + r * 8 + qw;
        int n1 = n_tile_base + (r + 1) * 8 + qw;
        uint4 w0 = (n0 < N) ? reinterpret_cast<const uint4*>(B_exp + static_cast<int64_t>(n0) * 256)[lane16] : make_uint4(0, 0, 0, 0);
        uint4 w1 = (n1 < N) ? reinterpret_cast<const uint4*>(B_exp + static_cast<int64_t>(n1) * 256)[lane16] : make_uint4(0, 0, 0, 0);
        float ws0 = (lane16 == 0 && n0 < N) ? Bs_exp[n0] : 0.0f;
        float ws1 = (lane16 == 0 && n1 < N) ? Bs_exp[n1] : 0.0f;
        for (int c = 0; c < cnt; ++c) {
            uint4 ac = sA[c][lane16];
            int d0 = qwave16_sum_i32(sdot16_u4(ac, w0, 0));
            int d1 = qwave16_sum_i32(sdot16_u4(ac, w1, 0));
            if (lane16 == 0) {
                __maca_bfloat16* cc = C + static_cast<int64_t>(s_tok[c]) * N + n_tile_base;
                float scc = s_scale[c];
                if (n0 < N) cc[r * 8 + qw] = __float2bfloat16(static_cast<float>(d0) * scc * ws0);
                if (n1 < N) cc[(r + 1) * 8 + qw] = __float2bfloat16(static_cast<float>(d1) * scc * ws1);
            }
        }
    }
}

// ===========================================================================
// 4. W8A8 MoE w13 v2 (K % 2048 == 0, BM=16, Zero-Padding Active-Block sdot4)
// ===========================================================================
template <int BM, int NR>
__global__ void fast_w8a8_moe_w13_k4096_v2_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    __maca_bfloat16* __restrict__ C,
    const float* __restrict__ a_scales,
    const float* __restrict__ b_scales,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    int num_valid_tokens, int topk, int N, int K
) {
    constexpr int BN = 4 * NR;
    const int e_blk = blockIdx.y;
    const int ntp = *num_tokens_post_padded;
    if (e_blk * BM >= ntp) return;
    const int expert = expert_ids[e_blk];
    if (expert < 0) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int n_base = blockIdx.x * BN + wid * NR;

    __shared__ int32_t s_tok[BM];
    __shared__ int32_t s_orig_tok[BM];
    __shared__ float s_scale[BM];
    __shared__ int32_t s_cnt;

    if (tid < 64) {
        int tok = (tid < BM) ? sorted_token_ids[e_blk * BM + tid] : num_valid_tokens;
        bool valid = (tid < BM) && (tok >= 0) && (tok < num_valid_tokens);
        uint64_t mask = __ballot_sync(0xffffffffffffffffULL, valid);
        if (tid == 0) s_cnt = __popcll(mask);
        if (valid) {
            int pos = __popcll(mask & ((1ULL << tid) - 1ULL));
            int ot = tok / topk;
            s_tok[pos] = tok;
            s_orig_tok[pos] = ot;
            s_scale[pos] = a_scales[ot];
        }
    }
    __syncthreads();

    const int cnt = s_cnt;
    if (cnt == 0 || n_base >= N) return;

    const int K16 = K >> 4;
    const int8_t* B_exp = B + static_cast<int64_t>(expert) * N * K;
    const float* Bs_exp = b_scales + static_cast<int64_t>(expert) * N;

    const uint4* B_rows[NR];
    float ws[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        int nr = (n_base + r < N) ? (n_base + r) : (N - 1);
        B_rows[r] = reinterpret_cast<const uint4*>(B_exp + static_cast<int64_t>(nr) * K);
        if (lane == 0) ws[r] = Bs_exp[nr];
    }

    if (cnt == 1) {
        const uint4* A0 = reinterpret_cast<const uint4*>(A + static_cast<int64_t>(s_orig_tok[0]) * K);
        int acc[NR];
        #pragma unroll
        for (int r = 0; r < NR; ++r) acc[r] = 0;
        for (int k16 = lane; k16 < K16; k16 += 128) {
            uint4 av0 = A0[k16], av1 = A0[k16 + 64];
            uint4 bv0[NR], bv1[NR];
            #pragma unroll
            for (int r = 0; r < NR; ++r) { bv0[r] = B_rows[r][k16]; bv1[r] = B_rows[r][k16 + 64]; }
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                acc[r] = sdot16_u4(av0, bv0[r], acc[r]);
                acc[r] = sdot16_u4(av1, bv1[r], acc[r]);
            }
        }
        const int tok0 = s_tok[0];
        const float sc0 = s_scale[0];
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            int n = n_base + r;
            if (n < N) {
                int dot = wave64_sum_i32(acc[r]);
                if (lane == 0) {
                    C[static_cast<int64_t>(tok0) * N + n] =
                        __float2bfloat16(static_cast<float>(dot) * sc0 * ws[r]);
                }
            }
        }
        return;
    }

    if (cnt == 2) {
        const uint4* A0 = reinterpret_cast<const uint4*>(A + static_cast<int64_t>(s_orig_tok[0]) * K);
        const uint4* A1 = reinterpret_cast<const uint4*>(A + static_cast<int64_t>(s_orig_tok[1]) * K);
        int acc0[NR], acc1[NR];
        #pragma unroll
        for (int r = 0; r < NR; ++r) { acc0[r] = 0; acc1[r] = 0; }
        for (int k16 = lane; k16 < K16; k16 += 128) {
            uint4 a00 = A0[k16], a01 = A0[k16 + 64];
            uint4 a10 = A1[k16], a11 = A1[k16 + 64];
            uint4 bv0[NR], bv1[NR];
            #pragma unroll
            for (int r = 0; r < NR; ++r) { bv0[r] = B_rows[r][k16]; bv1[r] = B_rows[r][k16 + 64]; }
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                acc0[r] = sdot16_u4(a00, bv0[r], acc0[r]);
                acc0[r] = sdot16_u4(a01, bv1[r], acc0[r]);
                acc1[r] = sdot16_u4(a10, bv0[r], acc1[r]);
                acc1[r] = sdot16_u4(a11, bv1[r], acc1[r]);
            }
        }
        const int tok0 = s_tok[0], tok1 = s_tok[1];
        const float sc0 = s_scale[0], sc1 = s_scale[1];
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            int n = n_base + r;
            if (n < N) {
                int d0 = wave64_sum_i32(acc0[r]);
                int d1 = wave64_sum_i32(acc1[r]);
                if (lane == 0) {
                    C[static_cast<int64_t>(tok0) * N + n] =
                        __float2bfloat16(static_cast<float>(d0) * sc0 * ws[r]);
                    C[static_cast<int64_t>(tok1) * N + n] =
                        __float2bfloat16(static_cast<float>(d1) * sc1 * ws[r]);
                }
            }
        }
        return;
    }

    for (int c0 = 0; c0 < cnt; c0 += 4) {
        int nc = min(4, cnt - c0);
        int acc[4][NR];
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            #pragma unroll
            for (int r = 0; r < NR; ++r) acc[c][r] = 0;
        const uint4* A_rows[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int ot = (c < nc) ? s_orig_tok[c0 + c] : s_orig_tok[c0];
            A_rows[c] = reinterpret_cast<const uint4*>(A + static_cast<int64_t>(ot) * K);
        }
        for (int k16 = lane; k16 < K16; k16 += 64) {
            uint4 av[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) av[c] = A_rows[c][k16];
            uint4 bv[NR];
            #pragma unroll
            for (int r = 0; r < NR; ++r) bv[r] = B_rows[r][k16];
            #pragma unroll
            for (int r = 0; r < NR; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[c][r] = sdot16_u4(av[c], bv[r], acc[c][r]);
        }
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            int n = n_base + r;
            if (n >= N) break;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < nc) {
                    int dot = wave64_sum_i32(acc[c][r]);
                    if (lane == 0) {
                        C[static_cast<int64_t>(s_tok[c0 + c]) * N + n] =
                            __float2bfloat16(static_cast<float>(dot) * s_scale[c0 + c] * ws[r]);
                    }
                }
            }
        }
    }
}

}  // namespace

extern "C" {

int launch_fast_rmsnorm_gated_d128_bf16(
    const void* x, const void* g, const void* w, void* out,
    int64_t num_rows, float eps, int act_mode, void* stream_ptr
) {
    if (num_rows <= 0) return 0;
    mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>((num_rows + 7) / 8), 1, 1);
    bool has_w = (w != nullptr);
    if (has_w && act_mode == 0) {
        fast_rmsnorm_gated_d128_bf16_kernel<true, 0><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __maca_bfloat16*>(x), reinterpret_cast<const __maca_bfloat16*>(g),
            reinterpret_cast<const __maca_bfloat16*>(w), reinterpret_cast<__maca_bfloat16*>(out),
            num_rows, eps);
    } else if (has_w && act_mode == 1) {
        fast_rmsnorm_gated_d128_bf16_kernel<true, 1><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __maca_bfloat16*>(x), reinterpret_cast<const __maca_bfloat16*>(g),
            reinterpret_cast<const __maca_bfloat16*>(w), reinterpret_cast<__maca_bfloat16*>(out),
            num_rows, eps);
    } else if (!has_w && act_mode == 0) {
        fast_rmsnorm_gated_d128_bf16_kernel<false, 0><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __maca_bfloat16*>(x), reinterpret_cast<const __maca_bfloat16*>(g),
            nullptr, reinterpret_cast<__maca_bfloat16*>(out), num_rows, eps);
    } else {
        fast_rmsnorm_gated_d128_bf16_kernel<false, 1><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __maca_bfloat16*>(x), reinterpret_cast<const __maca_bfloat16*>(g),
            nullptr, reinterpret_cast<__maca_bfloat16*>(out), num_rows, eps);
    }
    return static_cast<int>(mcGetLastError());
}

int launch_fast_kda_recurrent_k128_v3(
    const void* q, const void* k, const void* v,
    const void* g, const void* beta, void* o,
    void* h0, void* ht,
    const void* cu_seqlens, int cu_is_i32,
    const void* ssm_state_indices, int idx_is_i32,
    const void* num_accepted, int acc_is_i32,
    const void* a_log, const void* g_bias,
    float scale, float lower_bound,
    int N, int T_fixed, int H, int HV, int V,
    int64_t stride_init_state_token, int64_t stride_final_state_token,
    int64_t stride_indices_seq, int64_t stride_indices_tok,
    int64_t stride_q_t, int64_t stride_k_t, int64_t stride_v_t, int64_t stride_beta_t,
    int use_initial_state, int inplace_final_state,
    int gbias_is_bf16, int cfg_id, int nt_store, void* stream_ptr
) {
    if (N <= 0 || H <= 0 || HV <= 0 || V <= 0 || (HV % H) != 0) return -11;
    mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
    const int64_t* cu64 = cu_is_i32 ? nullptr : reinterpret_cast<const int64_t*>(cu_seqlens);
    const int32_t* cu32 = cu_is_i32 ? reinterpret_cast<const int32_t*>(cu_seqlens) : nullptr;
    const int64_t* idx64 = idx_is_i32 ? nullptr : reinterpret_cast<const int64_t*>(ssm_state_indices);
    const int32_t* idx32 = idx_is_i32 ? reinterpret_cast<const int32_t*>(ssm_state_indices) : nullptr;
    const int64_t* acc64 = acc_is_i32 ? nullptr : reinterpret_cast<const int64_t*>(num_accepted);
    const int32_t* acc32 = acc_is_i32 ? reinterpret_cast<const int32_t*>(num_accepted) : nullptr;

    auto launch_cfg = [&](auto hw_tag, auto r_tag, auto nt_tag) {
        constexpr int HW = decltype(hw_tag)::value;
        constexpr int R = decltype(r_tag)::value;
        constexpr bool NT = decltype(nt_tag)::value;
        constexpr int BV = HW * R;
        dim3 grid(static_cast<unsigned int>(N * HV), static_cast<unsigned int>((V + BV - 1) / BV), 1);
        dim3 block(HW * 32, 1, 1);
        if (!gbias_is_bf16) {
            fast_kda_recurrent_k128_v3_kernel<HW, R, NT, false><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __maca_bfloat16*>(q), reinterpret_cast<const __maca_bfloat16*>(k),
                reinterpret_cast<const __maca_bfloat16*>(v), reinterpret_cast<const __maca_bfloat16*>(g),
                reinterpret_cast<const __maca_bfloat16*>(beta), reinterpret_cast<__maca_bfloat16*>(o),
                reinterpret_cast<float*>(h0), reinterpret_cast<float*>(ht),
                cu64, cu32, idx64, idx32, acc64, acc32, reinterpret_cast<const float*>(a_log), g_bias,
                scale, lower_bound, N, T_fixed, H, HV, V,
                stride_init_state_token, stride_final_state_token, stride_indices_seq, stride_indices_tok,
                stride_q_t, stride_k_t, stride_v_t, stride_beta_t, use_initial_state, inplace_final_state);
        } else {
            fast_kda_recurrent_k128_v3_kernel<HW, R, NT, true><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __maca_bfloat16*>(q), reinterpret_cast<const __maca_bfloat16*>(k),
                reinterpret_cast<const __maca_bfloat16*>(v), reinterpret_cast<const __maca_bfloat16*>(g),
                reinterpret_cast<const __maca_bfloat16*>(beta), reinterpret_cast<__maca_bfloat16*>(o),
                reinterpret_cast<float*>(h0), reinterpret_cast<float*>(ht),
                cu64, cu32, idx64, idx32, acc64, acc32, reinterpret_cast<const float*>(a_log), g_bias,
                scale, lower_bound, N, T_fixed, H, HV, V,
                stride_init_state_token, stride_final_state_token, stride_indices_seq, stride_indices_tok,
                stride_q_t, stride_k_t, stride_v_t, stride_beta_t, use_initial_state, inplace_final_state);
        }
        return static_cast<int>(mcGetLastError());
    };
    auto dispatch_nt = [&](auto hw_tag, auto r_tag) {
        return nt_store
            ? launch_cfg(hw_tag, r_tag, std::true_type{})
            : launch_cfg(hw_tag, r_tag, std::false_type{});
    };
    switch (cfg_id) {
        case 0: return dispatch_nt(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
        case 1: return dispatch_nt(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
        case 2: return dispatch_nt(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
        case 3: return dispatch_nt(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
        default: return -11;
    }
}

int launch_fast_w8a8_moe_w2_v3(
    const void* A, const void* B, void* C,
    const void* a_scales, const void* b_scales, const void* topk_w,
    const void* sorted_token_ids, const void* expert_ids, const void* ntp,
    int num_valid_tokens, int max_blks, int N, int cfg, int mul_routed_weight, void* stream_ptr
) {
    if (num_valid_tokens <= 0 || max_blks <= 0 || N <= 0) return 0;
    mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
    auto run256 = [&](auto bn_t, auto mw_t) {
        constexpr int BN = decltype(bn_t)::value;
        constexpr bool MW = decltype(mw_t)::value;
        dim3 grid(static_cast<unsigned int>((N + BN - 1) / BN), static_cast<unsigned int>(max_blks), 1);
        fast_w8a8_moe_w2_k256_256t_kernel<16, BN, MW><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const int8_t*>(A), reinterpret_cast<const int8_t*>(B),
            reinterpret_cast<__maca_bfloat16*>(C), reinterpret_cast<const float*>(a_scales),
            reinterpret_cast<const float*>(b_scales), reinterpret_cast<const float*>(topk_w),
            reinterpret_cast<const int32_t*>(sorted_token_ids),
            reinterpret_cast<const int32_t*>(expert_ids),
            reinterpret_cast<const int32_t*>(ntp), num_valid_tokens, N);
        return static_cast<int>(mcGetLastError());
    };
    auto run128 = [&](auto bn_t, auto mw_t) {
        constexpr int BN = decltype(bn_t)::value;
        constexpr bool MW = decltype(mw_t)::value;
        dim3 grid(static_cast<unsigned int>((N + BN - 1) / BN), static_cast<unsigned int>(max_blks), 1);
        fast_w8a8_moe_w2_k256_128t_kernel<16, BN, MW><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const int8_t*>(A), reinterpret_cast<const int8_t*>(B),
            reinterpret_cast<__maca_bfloat16*>(C), reinterpret_cast<const float*>(a_scales),
            reinterpret_cast<const float*>(b_scales), reinterpret_cast<const float*>(topk_w),
            reinterpret_cast<const int32_t*>(sorted_token_ids),
            reinterpret_cast<const int32_t*>(expert_ids),
            reinterpret_cast<const int32_t*>(ntp), num_valid_tokens, N);
        return static_cast<int>(mcGetLastError());
    };
    if (mul_routed_weight) {
        if (cfg == 0) return run128(std::integral_constant<int, 64>{}, std::true_type{});
        if (cfg == 1) return run256(std::integral_constant<int, 128>{}, std::true_type{});
        if (cfg == 2) return run256(std::integral_constant<int, 256>{}, std::true_type{});
    } else {
        if (cfg == 0) return run128(std::integral_constant<int, 64>{}, std::false_type{});
        if (cfg == 1) return run256(std::integral_constant<int, 128>{}, std::false_type{});
        if (cfg == 2) return run256(std::integral_constant<int, 256>{}, std::false_type{});
    }
    return -11;
}

int launch_fast_w8a8_moe_w13_v2(
    const void* A, const void* B, void* C,
    const void* a_scales, const void* b_scales,
    const void* sorted_token_ids, const void* expert_ids, const void* ntp,
    int num_valid_tokens, int max_blks, int topk, int N, int K, int nr, void* stream_ptr
) {
    if (num_valid_tokens <= 0 || max_blks <= 0 || N <= 0) return 0;
    if (K <= 0 || (K % 2048) != 0 || topk <= 0) return -11;
    mcStream_t stream = reinterpret_cast<mcStream_t>(stream_ptr);
    auto run = [&](auto nr_t) {
        constexpr int NR = decltype(nr_t)::value;
        constexpr int BN = 4 * NR;
        dim3 grid(static_cast<unsigned int>((N + BN - 1) / BN), static_cast<unsigned int>(max_blks), 1);
        fast_w8a8_moe_w13_k4096_v2_kernel<16, NR><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const int8_t*>(A), reinterpret_cast<const int8_t*>(B),
            reinterpret_cast<__maca_bfloat16*>(C), reinterpret_cast<const float*>(a_scales),
            reinterpret_cast<const float*>(b_scales),
            reinterpret_cast<const int32_t*>(sorted_token_ids),
            reinterpret_cast<const int32_t*>(expert_ids),
            reinterpret_cast<const int32_t*>(ntp),
            num_valid_tokens, topk, N, K);
        return static_cast<int>(mcGetLastError());
    };
    if (nr == 2) return run(std::integral_constant<int, 2>{});
    if (nr == 4) return run(std::integral_constant<int, 4>{});
    if (nr == 8) return run(std::integral_constant<int, 8>{});
    return -11;
}

}  // extern "C"
