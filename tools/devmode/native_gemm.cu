// SPDX-License-Identifier: Apache-2.0
// Local shard only: leave the row-parallel reduction to vLLM.
#include <mcr/mc_runtime.h>
#include <maca_bfloat16.h>

namespace {
using BF = __maca_bfloat16;
constexpr int kWaves = 4;
constexpr int kShift = 0;
static_assert(kWaves == 1 || kWaves == 2 || kWaves == 4 || kWaves == 8);

__global__ void project(const BF* x, const BF* w, BF* y, int* hits, int* rev,
                        int k) {
  const int row = blockIdx.y;
  const int lane = threadIdx.x % 64;
  const int col =
      ((blockIdx.x + kShift) % gridDim.x) * kWaves + threadIdx.x / 64;
  float acc = 0.0f;
  for (int i = lane; i < k; i += 64)
    acc += __bfloat162float(x[row * k + i]) * __bfloat162float(w[col * k + i]);
#pragma unroll
  for (int d = 32; d; d >>= 1) acc += __shfl_down_sync(~0ULL, acc, d);
  if (lane == 0) {
    y[row * 4096 + col] = __float2bfloat16(acc);
    if (row == 0 && col == 0) {
      *hits += 1;
      *rev = KV_REV;
    }
  }
}
}  // namespace

extern "C" int kv_revision_v1() { return KV_REV; }

extern "C" int kv_gemm_v1(const BF* x, const BF* w, BF* y, int* hits, int* rev,
                          int m, int k, void* stream) {
  if (!x || !w || !y || !hits || !rev || (k != 512 && k != 1024) ||
      (m != 1 && m != 2 && m != 4 && m != 8))
    return -1;
  project<<<dim3(4096 / kWaves, m), kWaves * 64, 0,
            reinterpret_cast<mcStream_t>(stream)>>>(x, w, y, hits, rev, k);
  return static_cast<int>(mcGetLastError());
}
