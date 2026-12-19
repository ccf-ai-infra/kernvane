# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Registration of existing host memory for pinned DMA transfers.

Host allocations that the offloading workers share across processes (the
`SharedOffloadRegion` mmap) cannot be allocated through the accelerator's
pinned allocator, so they must be registered after the fact. Pinning is a
pure bandwidth optimization: when registration is unavailable the transfers
still run correctly, just as pageable (slower) copies.
"""

import ctypes
import functools
import os
from pathlib import Path

import torch

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)


@functools.cache
def _get_cudart() -> CudaRTLibrary:
    return CudaRTLibrary()


def _load_cudart(*, quiet: bool = False) -> CudaRTLibrary | None:
    try:
        return _get_cudart()
    except (AssertionError, AttributeError, OSError):
        if not quiet:
            logger.warning(
                "Could not load the CUDA runtime for host registration; "
                "the offload region stays pageable",
                exc_info=True,
            )
        return None


@functools.cache
def _load_mcruntime() -> ctypes.CDLL | None:
    """Load MetaX MACA runtime (`libmcruntime.so`) for mcHostRegister."""
    candidates: list[str] = []
    override = os.environ.get("VLLM_MCRUNTIME_SO_PATH")
    if override:
        candidates.append(override)
    maca_path = os.environ.get("MACA_PATH") or "/opt/maca"
    candidates.extend(
        [
            "libmcruntime.so",
            str(Path(maca_path) / "lib" / "libmcruntime.so"),
        ]
    )
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            if not (
                hasattr(lib, "mcHostRegister") and hasattr(lib, "mcHostUnregister")
            ):
                continue
            lib.mcHostRegister.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_uint,
            ]
            lib.mcHostRegister.restype = ctypes.c_int
            lib.mcHostUnregister.argtypes = [ctypes.c_void_p]
            lib.mcHostUnregister.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    return None


def host_register(ptr: int, num_bytes: int) -> bool:
    """Register a host range as device-accessible pinned memory.

    Args:
        ptr: Base address of the host range.
        num_bytes: Size of the host range in bytes.

    Returns:
        True if the range was registered and later needs `host_unregister`.

    """
    if not ptr or num_bytes <= 0:
        return False

    if current_platform.is_cuda_alike():
        cudart = _load_cudart(quiet=True)
        if cudart is not None:
            result = cudart.cudaHostRegister(ptr, num_bytes)
            if result != 0:
                cudart.cudaGetLastError()
                logger.warning(
                    "cudaHostRegister failed (code=%d) — transfers will still work "
                    "but may be slower (unpinned DMA)",
                    result,
                )
                return False
            return True

        mcrt = _load_mcruntime()
        if mcrt is not None:
            result = mcrt.mcHostRegister(
                ctypes.c_void_p(ptr),
                ctypes.c_size_t(num_bytes),
                ctypes.c_uint(0),
            )
            if result != 0:
                logger.warning(
                    "mcHostRegister failed (code=%d) — transfers will still work "
                    "but may be slower (unpinned DMA)",
                    result,
                )
                return False
            return True

        logger.warning(
            "Could not load CUDA or MACA runtime for host registration; "
            "the offload region stays pageable"
        )
        return False

    if current_platform.is_xpu():
        if not torch.ops._C.xpu_host_register(ptr, num_bytes):
            logger.warning(
                "xpu_host_register failed — transfers will still work "
                "but may be slower (unpinned DMA)"
            )
            return False
        return True

    logger.info_once(
        "Host registration is not implemented on %s; KV offload transfers will "
        "use unpinned host memory.",
        current_platform.device_name,
    )
    return False


def host_unregister(ptr: int) -> None:
    """Release a host range previously registered by `host_register`."""
    if not ptr:
        return

    if current_platform.is_cuda_alike():
        cudart = _load_cudart(quiet=True)
        if cudart is not None:
            result = cudart.cudaHostUnregister(ptr)
            if result != 0:
                cudart.cudaGetLastError()
                logger.warning("cudaHostUnregister failed (code=%d)", result)
            return

        mcrt = _load_mcruntime()
        if mcrt is not None:
            result = mcrt.mcHostUnregister(ctypes.c_void_p(ptr))
            if result != 0:
                logger.warning("mcHostUnregister failed (code=%d)", result)
        return

    if current_platform.is_xpu():
        if not torch.ops._C.xpu_host_unregister(ptr):
            logger.warning("xpu_host_unregister failed")
        return
