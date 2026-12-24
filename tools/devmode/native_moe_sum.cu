// SPDX-License-Identifier: Apache-2.0
// The backend has already applied router weights in GEMM2. No cross-rank sum.
#include <mcr/mc_runtime.h>
#include <maca_bfloat16.h>

namespace {
using BF = __maca_bfloat16;
constexpr int kWaves = 4;
constexpr int kShift = 0;
static_assert(kWaves == 1 || kWaves == 2 || kWaves == 4 || kWaves == 8);

__global__ void sum8(const BF* x, BF* y, int* hits, int* rev) {
  const int row = blockIdx.y;
  const int col =
      ((blockIdx.x + kShift) % gridDim.x) * blockDim.x + threadIdx.x;
  float acc = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; ++e)
    acc += __bfloat162float(x[(row * 8 + e) * 2048 + col]);
  y[row * 2048 + col] = __float2bfloat16(acc);
  if (row == 0 && col == 0) {
    *hits += 1;
    *rev = KV_REV;
  }
}
}  // namespace

extern "C" int kv_revision_v1() { return KV_REV; }

extern "C" int kv_moe_sum_v1(const BF* x, BF* y, int* hits, int* rev, int m,
                             void* stream) {
  if (!x || !y || !hits || !rev || (m != 1 && m != 2 && m != 4 && m != 8))
    return -1;
  sum8<<<dim3(2048 / (kWaves * 64), m), kWaves * 64, 0,
         reinterpret_cast<mcStream_t>(stream)>>>(x, y, hits, rev);
  return static_cast<int>(mcGetLastError());
}
