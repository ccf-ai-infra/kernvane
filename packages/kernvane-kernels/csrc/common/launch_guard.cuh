// SPDX-License-Identifier: Apache-2.0
// 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights
// Reserved.
#pragma once

#include <mcr/mc_runtime_api.h>

namespace kernvane_kernels {
// MACA may leave a default-stream query error on the capturing host thread.
// Ignore only this case, only on a live capture, and never a second error.
inline int check_maca_prelaunch(mcStream_t stream) {
  auto prior = mcGetLastError();
  if (prior == mcSuccess) return 0;
  if (prior == mcErrorStreamCaptureImplicit && stream != nullptr) {
    mcStreamCaptureStatus status{};
    if (mcStreamIsCapturing(stream, &status) == mcSuccess &&
        status == mcStreamCaptureStatusActive && mcGetLastError() == mcSuccess)
      return 0;
  }
  return static_cast<int>(prior);
}
}  // namespace kernvane_kernels
