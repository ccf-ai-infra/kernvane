# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights
# Reserved.
"""Native MetaX C550 (xcore1000 / wave64) INT8 Paged MQA Logits kernel.

Accelerates DSA sparse-indexer decode (including speculative decoding MTP /
DFlash / Eagle and 32-state compressed pages) by reading each 32- or 64-token
INT8 KV page once per request group (up to 5 speculative query rows) using
C550's native ``__builtin_mxc_mma_16x16x16i8`` INT8 Matrix Core instruction and
``__builtin_mxc_pk_fma_f32`` packed epilogue.

Works in two modes via a single unified CUDAGraph-safe kernel:
- **Varlen indices-grouped mode** (``q [M, 1, H, 128]`` + ``indices [M]``):
  Coalesces consecutive valid rows sharing the same request ID on-device with
  zero host sync, directly accelerating vLLM's ``supports_varlen=True`` path
  under ``FULL_DECODE_ONLY`` CUDAGraph and dynamic MTP ``k``.
- **Direct 4D mode** (``q [B, next_n, H, 128]``, ``indices=None``):
  Drop-in DeepGEMM-compatible API for standalone library reuse across
  Sage-S2.1, GLM-5.1/5.2/5.3, and DeepSeek-V3.2/V4/V4.1.

Environment controls (default enabled unless ``KERNVANE_C550_FAST_DECODE_OPS=0``):
- ``KERNVANE_C550_FAST_PAGED_MQA_NEXTN``: set to ``0`` to disable and fall back
  to DeepGEMM's ``int8_paged_mqa_logits``.
- ``KERNVANE_C550_INT8_PAGED_MQA_SO``: optional path to a prebuilt ``.so``.
- ``KERNVANE_C550_INT8_PAGED_MQA_AUTO_BUILD``: set to ``0`` to disable on-demand
  ``mxcc`` compilation.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import importlib.util
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import torch

try:
    from vllm.logger import init_logger

    # Use a ``vllm.``-prefixed logger name so vLLM's dictConfig attaches the
    # standard worker INFO handler (``vllm_metax.*`` otherwise defaults to WARNING).
    logger = init_logger(f"vllm.{__name__}")
except Exception:
    logger = logging.getLogger(__name__)

CSRC_PATH = Path(__file__).resolve().parent / "csrc" / "c550_int8_paged_mqa.cu"
DEFAULT_SO_PATH = Path(__file__).resolve().parent / "_c550_int8_paged_mqa.so"

MAX_PAGED_MQA_ROWS = 256

_LIB: Any = None
_LIB_TRIED: bool = False
_DEVICE_SM_COUNT: dict[int, int] = {}
_DEVICE_IS_XCORE1000: dict[int, bool] = {}
_FIRST_DISPATCH_LOGGED: bool = False
_DEBUG_SEEN_REASONS: set[str] = set()


def _env_flag_enabled(name: str, default: str = "1") -> bool:
    val = os.environ.get(name, default).strip().lower()
    return val not in ("0", "false", "no", "off")


def is_c550_fast_paged_mqa_enabled() -> bool:
    return _env_flag_enabled(
        "KERNVANE_C550_FAST_DECODE_OPS", "1"
    ) and _env_flag_enabled("KERNVANE_C550_FAST_PAGED_MQA_NEXTN", "1")


def _find_mxcc() -> str | None:
    maca_path = os.environ.get("MACA_PATH", "/opt/maca")
    candidates = [
        shutil.which("mxcc"),
        os.path.join(maca_path, "mxgpu_llvm", "bin", "mxcc"),
        os.path.join(maca_path, "bin", "mxcc"),
    ]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.launch_fast_int8_paged_mqa_logits_v4.argtypes = [
        ctypes.c_void_p,  # q_ptr
        ctypes.c_void_p,  # kv_cache_ptr
        ctypes.c_void_p,  # weights_ptr
        ctypes.c_void_p,  # context_lens
        ctypes.c_void_p,  # block_table
        ctypes.c_void_p,  # req_indices
        ctypes.c_void_p,  # logits_ptr
        ctypes.c_int,  # B
        ctypes.c_int,  # next_n
        ctypes.c_int,  # num_heads
        ctypes.c_int,  # num_kv_blocks
        ctypes.c_int,  # bt_stride_0
        ctypes.c_int,  # weights_stride_0
        ctypes.c_int64,  # kv_stride_0_bytes
        ctypes.c_int,  # max_context_len
        ctypes.c_int,  # ctx_2d
        ctypes.c_int,  # clean_logits
        ctypes.c_int,  # num_sms
        ctypes.c_void_p,  # stream
    ]
    lib.launch_fast_int8_paged_mqa_logits_v4.restype = ctypes.c_int

    if hasattr(lib, "launch_fast_int8_paged_mqa_logits_v4_bs"):
        lib.launch_fast_int8_paged_mqa_logits_v4_bs.argtypes = [
            ctypes.c_void_p,  # q_ptr
            ctypes.c_void_p,  # kv_cache_ptr
            ctypes.c_void_p,  # weights_ptr
            ctypes.c_void_p,  # context_lens
            ctypes.c_void_p,  # block_table
            ctypes.c_void_p,  # req_indices
            ctypes.c_void_p,  # logits_ptr
            ctypes.c_int,  # B
            ctypes.c_int,  # next_n
            ctypes.c_int,  # num_heads
            ctypes.c_int,  # num_kv_blocks
            ctypes.c_int,  # block_kv (32 or 64)
            ctypes.c_int,  # bt_cols
            ctypes.c_int,  # bt_stride_0
            ctypes.c_int,  # weights_stride_0
            ctypes.c_int64,  # kv_stride_0_bytes
            ctypes.c_int,  # max_context_len
            ctypes.c_int,  # ctx_2d
            ctypes.c_int,  # clean_logits
            ctypes.c_int,  # num_sms
            ctypes.c_void_p,  # stream
        ]
        lib.launch_fast_int8_paged_mqa_logits_v4_bs.restype = ctypes.c_int
    return lib


def _get_build_helper() -> Any | None:
    try:
        from vllm_metax.ops import _build

        return _build
    except Exception:
        build_py = Path(__file__).resolve().parent / "_build.py"
        if not build_py.is_file():
            return None
        spec = importlib.util.spec_from_file_location("_c550_ops_build", build_py)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def build_int8_paged_mqa_so(dest_path: Path | None = None) -> Path:
    """Compile ``c550_int8_paged_mqa.cu`` with ``mxcc`` into a shared library."""
    mxcc = _find_mxcc()
    if mxcc is None:
        raise RuntimeError("mxcc compiler not found (set MACA_PATH or PATH)")
    if not CSRC_PATH.is_file():
        raise FileNotFoundError(f"Kernel source not found: {CSRC_PATH}")

    build_helper = _get_build_helper()
    if build_helper is not None:
        full_hash = build_helper.compute_sources_sha256([CSRC_PATH])
        src_hash = full_hash[:12]
    else:
        full_hash = hashlib.sha256(CSRC_PATH.read_bytes()).hexdigest()[:16]
        src_hash = full_hash[:12]

    if dest_path is None:
        cache_root = (
            Path(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")))
            / "kernvane"
            / "c550_int8_paged_mqa"
        )
        cache_root.mkdir(parents=True, exist_ok=True)
        dest_path = cache_root / f"libkernvane_c550_int8_paged_mqa_{src_hash}.so"
    else:
        dest_path = Path(dest_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)

    lock_path = dest_path.with_suffix(".lock")
    with open(lock_path, "w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            if dest_path.is_file() and dest_path.stat().st_size > 0:
                if build_helper is not None:
                    fresh, _ = build_helper.check_prebuilt_so_freshness(
                        dest_path, [CSRC_PATH]
                    )
                    if fresh:
                        return dest_path
                else:
                    return dest_path
            tmp_so = dest_path.with_name(f"{dest_path.name}.{os.getpid()}.tmp")
            maca_path = os.environ.get("MACA_PATH", "/opt/maca")
            cmd = [
                mxcc,
                "-x",
                "maca",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                f"-I{os.path.join(maca_path, 'include')}",
                str(CSRC_PATH),
                "-o",
                str(tmp_so),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                tmp_so.unlink(missing_ok=True)
                raise RuntimeError(
                    f"mxcc build failed (rc={proc.returncode}): {proc.stderr[-1000:]}"
                )
            os.replace(tmp_so, dest_path)
            if build_helper is not None:
                build_helper.write_sidecar_hash(dest_path, full_hash)
            return dest_path
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def get_int8_paged_mqa_lib() -> ctypes.CDLL | None:
    """Return the loaded C550 INT8 paged MQA library, or ``None`` if unavailable."""
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True

    build_helper = _get_build_helper()
    auto_build = (
        _env_flag_enabled("KERNVANE_C550_INT8_PAGED_MQA_AUTO_BUILD", "1")
        and _find_mxcc() is not None
        and CSRC_PATH.is_file()
    )

    candidates: list[Path] = []
    override = os.environ.get("KERNVANE_C550_INT8_PAGED_MQA_SO")
    if override:
        candidates.append(Path(override))
    if DEFAULT_SO_PATH.is_file():
        candidates.append(DEFAULT_SO_PATH)

    for so_path in candidates:
        if not so_path.is_file():
            continue
        if (
            not override
            and build_helper is not None
            and CSRC_PATH.is_file()
            and auto_build
        ):
            fresh, reason = build_helper.check_prebuilt_so_freshness(
                so_path, [CSRC_PATH]
            )
            if not fresh:
                logger.warning(
                    "Skipping stale prebuilt %s (%s); rebuilding from %s",
                    so_path,
                    reason,
                    CSRC_PATH,
                )
                continue
        try:
            _LIB = _configure_lib(ctypes.CDLL(str(so_path)))
            logger.info("Loaded C550 native INT8 paged MQA library from %s", so_path)
            return _LIB
        except OSError as exc:
            logger.warning("Failed to load %s: %s", so_path, exc)

    if auto_build:
        try:
            built = build_int8_paged_mqa_so(None)
            _LIB = _configure_lib(ctypes.CDLL(str(built)))
            logger.info(
                "Built and loaded C550 native INT8 paged MQA library: %s", built
            )
            return _LIB
        except Exception as exc:
            logger.warning(
                "Failed to build C550 native INT8 paged MQA library: %s", exc
            )

    return None


def _get_num_sms(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sms = _DEVICE_SM_COUNT.get(idx)
    if sms is None:
        sms = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _DEVICE_SM_COUNT[idx] = sms
    return sms


def _is_xcore1000_device(device: torch.device) -> bool:
    """Return True if ``device`` is a MetaX xcore1000 (C500/C550) GPU."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _DEVICE_IS_XCORE1000.get(idx)
    if cached is not None:
        return cached
    is_x1000 = False
    try:
        from deep_gemm._common import is_xcore1000_family

        is_x1000 = bool(is_xcore1000_family())
    except Exception:
        try:
            name = torch.cuda.get_device_name(idx).upper()
            is_x1000 = any(tok in name for tok in ("C500", "C550", "XCORE1000"))
        except Exception:
            is_x1000 = False
    _DEVICE_IS_XCORE1000[idx] = is_x1000
    return is_x1000


def _debug_reject(reason: str) -> bool:
    if (
        _env_flag_enabled("KERNVANE_C550_PAGED_MQA_DEBUG", "0")
        and reason not in _DEBUG_SEEN_REASONS
    ):
        _DEBUG_SEEN_REASONS.add(reason)
        logger.info("C550 native INT8 paged MQA skipped: %s", reason)
    return False


def can_use_fast_int8_paged_mqa_logits(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    *,
    clean_logits: bool = False,
    indices: torch.Tensor | None = None,
) -> bool:
    if not is_c550_fast_paged_mqa_enabled():
        return _debug_reject("disabled_by_env")
    if not q.is_cuda or not _is_xcore1000_device(q.device):
        return _debug_reject("not_xcore1000_cuda")
    if (
        max_model_len <= 0
        or not kv_cache.is_cuda
        or not weights.is_cuda
        or not context_lens.is_cuda
        or not block_tables.is_cuda
        or q.ndim != 4
        or q.dtype != torch.int8
        or not q.is_contiguous()
        or kv_cache.ndim != 4
        or kv_cache.dtype not in (torch.uint8, torch.int8)
        or kv_cache.shape[1] not in (32, 64)
        or kv_cache.shape[2] != 1
        or kv_cache.shape[3] != 132
        or kv_cache.stride(-1) != 1
        or kv_cache.stride(1) != 132
        or (kv_cache.stride(0) & 15) != 0
        or weights.ndim != 2
        or weights.stride(-1) != 1
        or weights.dtype not in (torch.float32, torch.bfloat16)
        or context_lens.dtype != torch.int32
        or not context_lens.is_contiguous()
        or block_tables.ndim != 2
        or block_tables.dtype != torch.int32
        or block_tables.stride(-1) != 1
    ):
        return _debug_reject(
            f"layout_mismatch q={tuple(q.shape)}/{q.dtype}/contig={q.is_contiguous()} "
            f"kv={tuple(kv_cache.shape)}/{kv_cache.dtype}/stride={kv_cache.stride()} "
            f"w={tuple(weights.shape)}/{weights.dtype}/stride={weights.stride()} "
            f"ctx={tuple(context_lens.shape)}/{context_lens.dtype}/contig={context_lens.is_contiguous()} "
            f"bt={tuple(block_tables.shape)}/{block_tables.dtype}/stride={block_tables.stride()}"
        )

    batch_size, next_n, num_heads, head_dim = q.shape
    rows = batch_size * next_n
    if (
        num_heads not in (32, 64)
        or head_dim != 128
        or rows <= 0
        or rows > MAX_PAGED_MQA_ROWS
        or weights.shape[0] < rows
        or weights.shape[1] != num_heads
        or block_tables.shape[0] < batch_size
    ):
        return _debug_reject(
            f"shape_bounds B={batch_size} next_n={next_n} H={num_heads} D={head_dim} "
            f"w={tuple(weights.shape)} bt={tuple(block_tables.shape)}"
        )

    if indices is not None:
        if (
            not indices.is_cuda
            or indices.ndim != 1
            or indices.dtype != torch.int32
            or not indices.is_contiguous()
            or indices.numel() < rows
            or next_n != 1
            or context_lens.numel() < rows
        ):
            return _debug_reject(
                f"varlen_mismatch indices={tuple(indices.shape)}/{indices.dtype} "
                f"next_n={next_n} rows={rows} ctx_numel={context_lens.numel()}"
            )
        return True

    # Direct 4D path: for 64-state pages only take over multi-step speculative
    # decode (next_n >= 2) to keep DeepGEMM's tuned flat_walk_kv256 at next_n == 1.
    # For 32-state pages (e.g. DeepSeek-V4.1 compress_ratio=2 layers), DeepGEMM's
    # maca_c kernel does not support 32-state pages, so take over next_n >= 1.
    if kv_cache.shape[1] == 64 and next_n < 2:
        return _debug_reject("direct_next_n_lt_2")
    if context_lens.ndim == 2:
        ok = context_lens.shape[0] >= batch_size and context_lens.shape[1] == next_n
        return True if ok else _debug_reject("direct_ctx2d_mismatch")
    if context_lens.ndim == 1:
        ok = context_lens.numel() >= batch_size
        return True if ok else _debug_reject("direct_ctx1d_mismatch")
    return _debug_reject("direct_ctx_ndim")


def try_fast_int8_paged_mqa_logits(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    *,
    clean_logits: bool = False,
    indices: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Compute INT8 paged MQA logits with the native C550 MMA kernel if eligible."""
    if not can_use_fast_int8_paged_mqa_logits(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        max_model_len,
        clean_logits=clean_logits,
        indices=indices,
    ):
        return None

    lib = get_int8_paged_mqa_lib()
    if lib is None:
        return None

    batch_size, next_n, num_heads, _head_dim = q.shape
    rows = batch_size * next_n
    logits = torch.empty((rows, max_model_len), device=q.device, dtype=torch.float32)
    if clean_logits:
        logits.fill_(float("-inf"))

    weights_f32 = weights if weights.dtype == torch.float32 else weights.float()
    kv_i8 = kv_cache.view(torch.int8)
    ctx_2d = 1 if context_lens.ndim == 2 else 0
    idx_ptr = indices.data_ptr() if indices is not None else 0
    num_sms = _get_num_sms(q.device)

    block_kv = int(kv_i8.shape[1])
    if hasattr(lib, "launch_fast_int8_paged_mqa_logits_v4_bs"):
        rc = lib.launch_fast_int8_paged_mqa_logits_v4_bs(
            q.data_ptr(),
            kv_i8.data_ptr(),
            weights_f32.data_ptr(),
            context_lens.data_ptr(),
            block_tables.data_ptr(),
            idx_ptr,
            logits.data_ptr(),
            batch_size,
            next_n,
            num_heads,
            kv_i8.shape[0],
            block_kv,
            block_tables.shape[1],
            block_tables.stride(0),
            weights_f32.stride(0),
            kv_i8.stride(0),
            max_model_len,
            ctx_2d,
            1 if clean_logits else 0,
            num_sms,
            torch.cuda.current_stream(q.device).cuda_stream,
        )
    elif block_kv == 64:
        rc = lib.launch_fast_int8_paged_mqa_logits_v4(
            q.data_ptr(),
            kv_i8.data_ptr(),
            weights_f32.data_ptr(),
            context_lens.data_ptr(),
            block_tables.data_ptr(),
            idx_ptr,
            logits.data_ptr(),
            batch_size,
            next_n,
            num_heads,
            kv_i8.shape[0],
            block_tables.stride(0),
            weights_f32.stride(0),
            kv_i8.stride(0),
            max_model_len,
            ctx_2d,
            1 if clean_logits else 0,
            num_sms,
            torch.cuda.current_stream(q.device).cuda_stream,
        )
    else:
        return None
    if rc == 0:
        global _FIRST_DISPATCH_LOGGED
        if not _FIRST_DISPATCH_LOGGED:
            _FIRST_DISPATCH_LOGGED = True
            logger.info(
                "C550 native INT8 paged MQA fast path active "
                "(B=%d, next_n=%d, H=%d, block_kv=%d, varlen=%s, max_len=%d)",
                batch_size,
                next_n,
                num_heads,
                block_kv,
                indices is not None,
                max_model_len,
            )
        return logits
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the native MetaX C550 INT8 paged MQA shared library."
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help=f"Install the built library to {DEFAULT_SO_PATH}",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    dest = DEFAULT_SO_PATH if args.install else args.out
    so_path = build_int8_paged_mqa_so(dest)
    print(f"Built {so_path}")


if __name__ == "__main__":
    main()
