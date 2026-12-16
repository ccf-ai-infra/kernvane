# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Cached MetaX GPU architecture detection (zero D2H syncs on hot path)."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ArchInfo:
    device_index: int
    device_name: str
    family: str  # "xcore1000" (C500/C550), "xcore1500" (C600), or "unknown"
    num_sms: int
    wave_size: int = 64
    lds_bytes: int = 65536

    @property
    def is_xcore1000(self) -> bool:
        return self.family == "xcore1000"

    @property
    def is_xcore1500(self) -> bool:
        return self.family == "xcore1500"


_ARCH_CACHE: dict[int, ArchInfo] = {}


def get_arch_info(device: torch.device | int | None = None) -> ArchInfo:
    """Return cached architecture metadata for a CUDA/MACA device."""
    if isinstance(device, int):
        idx = device
    elif isinstance(device, torch.device) and device.index is not None:
        idx = device.index
    else:
        idx = torch.cuda.current_device()

    cached = _ARCH_CACHE.get(idx)
    if cached is not None:
        return cached

    name = torch.cuda.get_device_name(idx)
    props = torch.cuda.get_device_properties(idx)
    upper = name.upper()
    if any(tok in upper for tok in ("C500", "C550", "XCORE1000")):
        family = "xcore1000"
    elif any(tok in upper for tok in ("C600", "XCORE1500")):
        family = "xcore1500"
    else:
        family = "unknown"

    info = ArchInfo(
        device_index=idx,
        device_name=name,
        family=family,
        num_sms=int(props.multi_processor_count),
    )
    _ARCH_CACHE[idx] = info
    return info
