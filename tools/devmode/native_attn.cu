// SPDX-License-Identifier: Apache-2.0
// Bounded single-query GQA, read-only packed paged KV. vLLM writes the KV.
#include <mcr/mc_runtime.h>
#include <maca_bfloat16.h>

namespace {
using BF = __maca_bfloat16;
constexpr int kUnroll = 4;
constexpr int kShift = 0;
constexpr int kMax = 256;

__global__ void attend(const BF* q, const BF* kv, const int* table,
                       const int* lens, BF* out, int* hits, int* rev,
                       int* fault, int blocks, int qs, int ks, int kh, int kt,
                       int ts, int os, float scale) {
  const int row = blockIdx.y;
  const int h = (blockIdx.x + kShift) % gridDim.x;
  const int t = threadIdx.x;
  const int n = lens[row];
  __shared__ int offsets[kMax];
  __shared__ float scores[kMax], scratch[kMax];
  int off = -1;
  if (n > 0 && n <= kMax && t < n) {
    const int p = table[row * ts + t / 16];
    if (p > 0 && p < blocks) off = p * ks + (h / 4) * kh + (t % 16) * kt;
  }
  if (h == 0 && ((t == 0 && (n < 1 || n > kMax)) || (t < n && off < 0)))
    atomicExch(fault + row, 1);
  offsets[t] = off;
  float acc = 0.f;
  if (off >= 0) {
#pragma unroll kUnroll
    for (int j = 0; j < 128; ++j)
      acc += __bfloat162float(q[row * qs + h * 128 + j]) *
             __bfloat162float(kv[off + j]);
  }
  scores[t] = scratch[t] = off >= 0 ? acc * scale : -1.e30f;
  __syncthreads();
  for (int d = 128; d; d >>= 1) {
    if (t < d) scratch[t] = fmaxf(scratch[t], scratch[t + d]);
    __syncthreads();
  }
  const float high = scratch[0];
  __syncthreads();
  scores[t] = scratch[t] = off >= 0 ? expf(scores[t] - high) : 0.f;
  __syncthreads();
  for (int d = 128; d; d >>= 1) {
    if (t < d) scratch[t] += scratch[t + d];
    __syncthreads();
  }
  if (t < 128) {
    float y = 0.f;
    for (int j = 0; j < kMax && j < n; ++j)
      if (offsets[j] >= 0)
        y += scores[j] * __bfloat162float(kv[offsets[j] + 128 + t]);
    out[row * os + h * 128 + t] =
        __float2bfloat16(y / fmaxf(1.e-30f, scratch[0]));
  }
  if (row == 0 && h == 0 && t == 0) {
    *hits += 1;
    *rev = KV_REV;
  }
}
}  // namespace

extern "C" int kv_revision_v1() { return KV_REV; }

extern "C" int kv_attn_v1(const BF* q, const BF* kv, const int* table,
                          const int* lens, BF* out, int* hits, int* rev,
                          int* fault, int m, int heads, int blocks, int qs,
                          int ks, int kh, int kt, int ts, int os, float scale,
                          void* stream) {
  if (!q || !kv || !table || !lens || !out || !hits || !rev || !fault ||
      (m != 1 && m != 2 && m != 4 && m != 8) || (heads != 4 && heads != 8) ||
      blocks < 2 || ks < 4096 || blocks > 2147483647 / ks || ts < 16)
    return -1;
  attend<<<dim3(heads, m), kMax, 0, reinterpret_cast<mcStream_t>(stream)>>>(
      q, kv, table, lens, out, hits, rev, fault, blocks, qs, ks, kh, kt, ts, os,
      scale);
  return static_cast<int>(mcGetLastError());
}
