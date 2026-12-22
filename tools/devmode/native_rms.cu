// SPDX-License-Identifier: Apache-2.0
// Trusted offline L3 probe: a standalone C ABI, no PyTorch extension or
// registry.
#include <mcr/mc_runtime.h>
#include <maca_bfloat16.h>

namespace {
constexpr int kThreads = 256;
constexpr int kShift = 1;
constexpr int kWidth = 4096;
constexpr int kWaves = kThreads / 64;
static_assert(kThreads % 64 == 0 && kWidth % kThreads == 0);
using BF = __maca_bfloat16;

__global__ void norm(const BF* x, const BF* weight, BF* out, int* hits,
                     int* revision, float eps) {
  const int row = (blockIdx.x + kShift) % gridDim.x;
  const int t = threadIdx.x;
  const int base = row * kWidth;
  float sum = 0.f;
#pragma unroll
  for (int i = t; i < kWidth; i += kThreads) {
    const float v = __bfloat162float(x[base + i]);
    sum += v * v;
  }
#pragma unroll
  for (int d = 32; d; d >>= 1) {
    sum += __shfl_down_sync(~0ULL, sum, d);
  }
  __shared__ float partial[kWaves];
  if ((t & 63) == 0) partial[t >> 6] = sum;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) total += partial[w];
  const float inv = rsqrtf(total / kWidth + eps);
#pragma unroll
  for (int i = t; i < kWidth; i += kThreads) {
    const float y =
        __bfloat162float(x[base + i]) * inv * __bfloat162float(weight[i]);
    out[base + i] = __float2bfloat16(y);
  }
  // Only one writer per launch; probe replays are serialized on one stream.
  if (t == 0 && row == 0) {
    *hits += 1;
    *revision = KV_REV;
  }
}
}  // namespace

extern "C" int kv_revision_v1() { return KV_REV; }

extern "C" int kv_rms_v1(const BF* x, const BF* w, BF* out, int* hits,
                         int* revision, int rows, float eps, void* stream) {
  if (!x || !w || !out || !hits || !revision || !(eps > 0) ||
      (rows != 1 && rows != 2 && rows != 4 && rows != 8))
    return -1;
  norm<<<rows, kThreads, 0, reinterpret_cast<mcStream_t>(stream)>>>(
      x, w, out, hits, revision, eps);
  return static_cast<int>(mcGetLastError());
}
