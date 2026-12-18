# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Feature flags and native C550 kernel loader for verified-safe Prefill ops.

All Prefill fast paths listed here are enabled by default and validated across
2K-485K contexts on MetaX C550:

- ``KERNVANE_SAGE21_FAST_KDA_KKT``: balanced 10-pair Tensor-Core KDA KKT
- ``KERNVANE_SAGE21_FAST_SOLVE_TRIL``: parallel 4-block 16x16 triangular inverse
- ``KERNVANE_SAGE21_FAST_MHC``: fused mHC post + prenorm GEMM
- ``KERNVANE_C550_MHC_PREFILL_MMA``: native wave64 Split-K MMA fused mHC prefill
  (eliminates 128 MB residual_cur HBM re-read per 4K chunk; falls back to Triton
  + matmul if extension is unavailable)
- ``KERNVANE_SAGE21_FAST_MOE_SUM``: vectorized top-8 MoE reduction (H=4096)
- ``KERNVANE_PREFILL_MASKED_INT8_BITMAP``: INT8 656B KV Masked MHA prefill
  (supports 32K-512K via native C550 bitmap-compact + segmented online-softmax
  LSE merge, configurable via ``KERNVANE_PREFILL_MASKED_INT8_MAX_CTX``,
  ``KERNVANE_PREFILL_MASKED_INT8_SEG_K``, and
  ``KERNVANE_PREFILL_MASKED_INT8_MAX_UNIQ``)

Set ``KERNVANE_C550_FAST_PREFILL_OPS=0`` to disable all globally, or set any
individual environment variable to ``0`` to disable a single optimization.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import logging
import os
import shutil
import subprocess
import weakref
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

CSRC_PATH = Path(__file__).resolve().parent / "csrc" / "c550_prefill_ops.cu"
DEFAULT_SO_PATH = Path(__file__).resolve().parent / "_c550_prefill_ops.so"

DEFAULT_PREFILL_MASKED_INT8_MAX_CTX = 32768
DEFAULT_PREFILL_MASKED_INT8_LEGACY_MAX_CTX = 32768
DEFAULT_PREFILL_MASKED_INT8_SEG_K = 49152
DEFAULT_PREFILL_MASKED_INT8_MAX_UNIQ = 196608
DEFAULT_PREFILL_SP_MIN_TOKENS = 1024
DEFAULT_INDEXER_TP_SHARD_MIN_WORK_PAIRS = 4_000_000
DEFAULT_INDEXER_TP_SHARD_MIN_ROWS_WORK_GATED = 64

_LIB: ctypes.CDLL | None = None
_LIB_TRIED: bool = False
_DEVICE_IS_C550: dict[int, bool] = {}
_FN_PACKED_CACHE: dict[int, tuple[weakref.ref, int, torch.Tensor]] = {}
_FN_PACKED_CACHE_LIMIT = 256
_FN_PRENORM_PACKED_CACHE: dict[int, tuple[weakref.ref, int, torch.Tensor]] = {}
_BITMAP_SCRATCH: dict[int, dict[str, torch.Tensor]] = {}
_SP_PACKED_SCRATCH: dict[int, torch.Tensor] = {}


def _env_flag_enabled(name: str, default: str = "1") -> bool:
    raw = os.environ.get(name)
    val = (default if raw is None or raw.strip() == "" else raw).strip().lower()
    return val not in ("0", "false", "no", "off")


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    return max(minimum, val)


def is_c550_fast_prefill_ops_enabled() -> bool:
    """Return True unless disabled via ``KERNVANE_C550_FAST_PREFILL_OPS=0``."""
    return _env_flag_enabled("KERNVANE_C550_FAST_PREFILL_OPS", "1")


def is_fast_kda_kkt_enabled() -> bool:
    """Return True when the fast KDA intra-chunk KKT kernel is enabled."""
    return is_c550_fast_prefill_ops_enabled() and _env_flag_enabled(
        "KERNVANE_SAGE21_FAST_KDA_KKT", "1"
    )


def is_fast_solve_tril_enabled() -> bool:
    """Return True when the fast parallel 4-block solve_tril kernel is enabled."""
    return is_c550_fast_prefill_ops_enabled() and _env_flag_enabled(
        "KERNVANE_SAGE21_FAST_SOLVE_TRIL", "1"
    )


def is_fast_mhc_prefill_enabled() -> bool:
    """Return True when the fused mHC prefill fast path is enabled."""
    return is_c550_fast_prefill_ops_enabled() and _env_flag_enabled(
        "KERNVANE_SAGE21_FAST_MHC", "1"
    )


def is_c550_mhc_prefill_mma_enabled() -> bool:
    """Return True when the native wave64 Split-K MMA mHC prefill kernel is enabled."""
    return is_fast_mhc_prefill_enabled() and _env_flag_enabled(
        "KERNVANE_C550_MHC_PREFILL_MMA", "1"
    )


def is_c550_mla_prefill_nope_fast_enabled() -> bool:
    """Return True when dedicated num_splits=1 NoPE INT8 Sparse MLA prefill is enabled."""
    return is_c550_fast_prefill_ops_enabled() and _env_flag_enabled(
        "KERNVANE_C550_MLA_PREFILL_NOPE_FAST", "1"
    )


def is_c550_prefill_sp_enabled() -> bool:
    """Return True when Prefill-only Sequence Parallelism is enabled."""
    return is_c550_fast_prefill_ops_enabled() and _env_flag_enabled(
        "KERNVANE_C550_PREFILL_SP", "1"
    )


def is_c550_prefill_sp_int8_ag_enabled() -> bool:
    """Return True when Prefill-only SP uses INT8+scale packed AllGather."""
    return is_c550_prefill_sp_enabled() and _env_flag_enabled(
        "KERNVANE_C550_PREFILL_SP_INT8_AG", "1"
    )


def get_c550_prefill_sp_min_tokens() -> int:
    """Minimum prefill token count to activate Prefill-only SP."""
    return _env_int(
        "KERNVANE_C550_PREFILL_SP_MIN_TOKENS",
        DEFAULT_PREFILL_SP_MIN_TOKENS,
        minimum=8,
    )


def is_fast_moe_sum_enabled() -> bool:
    """Return True when the vectorized top-8 MoE sum kernel is enabled."""
    return is_c550_fast_prefill_ops_enabled() and _env_flag_enabled(
        "KERNVANE_SAGE21_FAST_MOE_SUM", "1"
    )


def is_prefill_masked_int8_bitmap_enabled() -> bool:
    """Return True when INT8 656B KV Masked MHA prefill fast path is enabled."""
    return is_c550_fast_prefill_ops_enabled() and _env_flag_enabled(
        "KERNVANE_PREFILL_MASKED_INT8_BITMAP", "1"
    )


def get_prefill_masked_int8_max_ctx() -> int:
    """Return max context length for INT8 Masked MHA prefill (default 32768)."""
    return _env_int(
        "KERNVANE_PREFILL_MASKED_INT8_MAX_CTX",
        DEFAULT_PREFILL_MASKED_INT8_MAX_CTX,
        minimum=0,
    )


def get_prefill_masked_int8_seg_k() -> int:
    """Return KV segment length for segmented Masked MHA (default 49152)."""
    return _env_int(
        "KERNVANE_PREFILL_MASKED_INT8_SEG_K",
        DEFAULT_PREFILL_MASKED_INT8_SEG_K,
        minimum=1024,
    )


def get_prefill_masked_int8_max_uniq() -> int:
    """Return max compacted unique KV count before falling back to absorbed MQA."""
    return _env_int(
        "KERNVANE_PREFILL_MASKED_INT8_MAX_UNIQ",
        DEFAULT_PREFILL_MASKED_INT8_MAX_UNIQ,
        minimum=1024,
    )


def is_auto_indexer_tp_shard_enabled() -> bool:
    """Return True when work-gated automatic TP row-sharding is enabled."""
    return is_c550_fast_prefill_ops_enabled() and _env_flag_enabled(
        "KERNVANE_C550_AUTO_INDEXER_TP_SHARD", "1"
    )


def get_indexer_tp_shard_min_work_pairs() -> int:
    """Return minimum MQA (query * compressed_key) pairs to trigger TP sharding."""
    return _env_int(
        "KERNVANE_C550_INDEXER_TP_SHARD_MIN_WORK_PAIRS",
        DEFAULT_INDEXER_TP_SHARD_MIN_WORK_PAIRS,
        minimum=1,
    )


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


def _is_c550_device(device: torch.device) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _DEVICE_IS_C550.get(idx)
    if cached is not None:
        return cached
    try:
        is_c550 = "C550" in torch.cuda.get_device_name(idx).upper()
    except Exception:
        is_c550 = False
    _DEVICE_IS_C550[idx] = is_c550
    return is_c550


def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.launch_c550_mhc_prefill_fused.argtypes = [
        ctypes.c_void_p,  # comb
        ctypes.c_void_p,  # res_in
        ctypes.c_void_p,  # post
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # fn_packed
        ctypes.c_void_p,  # res_out
        ctypes.c_void_p,  # mixes
        ctypes.c_void_p,  # sqr
        ctypes.c_int,  # M
        ctypes.c_int,  # sk
        ctypes.c_void_p,  # stream
    ]
    lib.launch_c550_mhc_prefill_fused.restype = ctypes.c_int

    if hasattr(lib, "launch_c550_mhc_prefill_fused_h"):
        lib.launch_c550_mhc_prefill_fused_h.argtypes = [
            ctypes.c_void_p,  # comb
            ctypes.c_void_p,  # res_in
            ctypes.c_void_p,  # post
            ctypes.c_void_p,  # x
            ctypes.c_void_p,  # fn_packed
            ctypes.c_void_p,  # res_out
            ctypes.c_void_p,  # mixes
            ctypes.c_void_p,  # sqr
            ctypes.c_int,  # M
            ctypes.c_int,  # H
            ctypes.c_int,  # sk
            ctypes.c_void_p,  # stream
        ]
        lib.launch_c550_mhc_prefill_fused_h.restype = ctypes.c_int

    lib.launch_c550_bitmap_plan.argtypes = [
        ctypes.c_void_p,  # refs
        ctypes.c_void_p,  # bitmap
        ctypes.c_void_p,  # block_sums
        ctypes.c_void_p,  # block_offsets
        ctypes.c_void_p,  # total_count
        ctypes.c_int64,  # n_refs
        ctypes.c_int32,  # n_slots
        ctypes.c_void_p,  # stream
    ]
    lib.launch_c550_bitmap_plan.restype = ctypes.c_int

    lib.launch_c550_bitmap_pack_and_remap.argtypes = [
        ctypes.c_void_p,  # refs
        ctypes.c_void_p,  # bitmap
        ctypes.c_void_p,  # block_offsets
        ctypes.c_void_p,  # word_offsets
        ctypes.c_void_p,  # selected
        ctypes.c_void_p,  # local_out
        ctypes.c_int64,  # n_refs
        ctypes.c_int32,  # n_slots
        ctypes.c_int32,  # seg_start
        ctypes.c_int32,  # seg_end
        ctypes.c_int32,  # do_pack
        ctypes.c_void_p,  # stream
    ]
    lib.launch_c550_bitmap_pack_and_remap.restype = ctypes.c_int

    lib.launch_c550_gather_int8_656_bf16.argtypes = [
        ctypes.c_void_p,  # kv_pages
        ctypes.c_void_p,  # block_table (nullable)
        ctypes.c_void_p,  # selected
        ctypes.c_void_p,  # out_bf16
        ctypes.c_int32,  # N
        ctypes.c_int32,  # logical_block_size
        ctypes.c_int32,  # row_stride_blk
        ctypes.c_int32,  # cache_page_rows
        ctypes.c_int64,  # block_stride_bytes
        ctypes.c_int64,  # row_stride_bytes
        ctypes.c_int64,  # total_cache_rows
        ctypes.c_void_p,  # stream
    ]
    lib.launch_c550_gather_int8_656_bf16.restype = ctypes.c_int

    lib.launch_c550_merge_mha_segments.argtypes = [
        ctypes.c_void_p,  # out0
        ctypes.c_void_p,  # lse0
        ctypes.c_void_p,  # out1
        ctypes.c_void_p,  # lse1
        ctypes.c_void_p,  # out_dst
        ctypes.c_void_p,  # lse_dst
        ctypes.c_int32,  # T
        ctypes.c_int32,  # H
        ctypes.c_void_p,  # stream
    ]
    lib.launch_c550_merge_mha_segments.restype = ctypes.c_int

    lib.launch_c550_sparse_mla_prefill_int8_nope.argtypes = [
        ctypes.c_void_p,  # Q
        ctypes.c_void_p,  # KV
        ctypes.c_void_p,  # Indices
        ctypes.c_void_p,  # Out
        ctypes.c_int32,  # T
        ctypes.c_int32,  # H
        ctypes.c_int64,  # total_slots
        ctypes.c_int32,  # topk
        ctypes.c_float,  # sm_scale
        ctypes.c_void_p,  # stream
    ]
    lib.launch_c550_sparse_mla_prefill_int8_nope.restype = ctypes.c_int

    lib.launch_c550_quant_pack_int8_scale.argtypes = [
        ctypes.c_void_p,  # x_in
        ctypes.c_void_p,  # packed_out
        ctypes.c_int32,  # rows
        ctypes.c_int32,  # H
        ctypes.c_void_p,  # stream
    ]
    lib.launch_c550_quant_pack_int8_scale.restype = ctypes.c_int

    lib.launch_c550_unpack_int8_scale.argtypes = [
        ctypes.c_void_p,  # packed_in
        ctypes.c_void_p,  # q_out
        ctypes.c_void_p,  # scale_out
        ctypes.c_int32,  # rows
        ctypes.c_int32,  # H
        ctypes.c_void_p,  # stream
    ]
    lib.launch_c550_unpack_int8_scale.restype = ctypes.c_int

    lib.launch_c550_quant_pack_int8_moe.argtypes = [
        ctypes.c_void_p,  # x_in
        ctypes.c_void_p,  # topk_weights_in
        ctypes.c_void_p,  # topk_ids_in
        ctypes.c_void_p,  # packed_out
        ctypes.c_int32,  # rows
        ctypes.c_int32,  # H
        ctypes.c_int32,  # topk
        ctypes.c_void_p,  # stream
    ]
    lib.launch_c550_quant_pack_int8_moe.restype = ctypes.c_int

    lib.launch_c550_unpack_int8_moe.argtypes = [
        ctypes.c_void_p,  # packed_in
        ctypes.c_void_p,  # q_out
        ctypes.c_void_p,  # scale_out
        ctypes.c_void_p,  # topk_weights_out
        ctypes.c_void_p,  # topk_ids_out
        ctypes.c_int32,  # rows
        ctypes.c_int32,  # H
        ctypes.c_int32,  # topk
        ctypes.c_void_p,  # stream
    ]
    lib.launch_c550_unpack_int8_moe.restype = ctypes.c_int

    if hasattr(lib, "launch_c550_gather_int8_576_bf16"):
        lib.launch_c550_gather_int8_576_bf16.argtypes = [
            ctypes.c_void_p,  # out
            ctypes.c_void_p,  # k_cache
            ctypes.c_void_p,  # seq_lens
            ctypes.c_void_p,  # gather_lens (nullable)
            ctypes.c_void_p,  # block_table
            ctypes.c_int64,  # out_stride0
            ctypes.c_int64,  # out_stride1
            ctypes.c_int64,  # block_stride_bytes
            ctypes.c_int64,  # bt_stride0
            ctypes.c_int32,  # bt_cols
            ctypes.c_int32,  # cache_block_size
            ctypes.c_int32,  # offset
            ctypes.c_int32,  # num_reqs
            ctypes.c_void_p,  # stream
        ]
        lib.launch_c550_gather_int8_576_bf16.restype = ctypes.c_int

    if hasattr(lib, "launch_c550_composite_hadamard_bf16"):
        lib.launch_c550_composite_hadamard_bf16.argtypes = [
            ctypes.c_void_p,  # x
            ctypes.c_void_p,  # sign
            ctypes.c_void_p,  # hk
            ctypes.c_void_p,  # out
            ctypes.c_int64,  # num_rows
            ctypes.c_int32,  # K
            ctypes.c_int32,  # P
            ctypes.c_int32,  # inverse
            ctypes.c_void_p,  # stream
        ]
        lib.launch_c550_composite_hadamard_bf16.restype = ctypes.c_int

    if hasattr(lib, "launch_c550_kv_rope_quant_insert_int8"):
        lib.launch_c550_kv_rope_quant_insert_int8.argtypes = [
            ctypes.c_void_p,  # kv
            ctypes.c_int64,  # kv_stride0
            ctypes.c_void_p,  # positions
            ctypes.c_void_p,  # cos_sin_cache
            ctypes.c_int64,  # cs_stride0
            ctypes.c_void_p,  # k_cache
            ctypes.c_void_p,  # slot_mapping
            ctypes.c_int64,  # kv_block_stride
            ctypes.c_int32,  # block_size
            ctypes.c_int32,  # compress_ratio
            ctypes.c_int32,  # num_tokens
            ctypes.c_int32,  # cs_is_bf16
            ctypes.c_int32,  # pos_is_i32
            ctypes.c_int32,  # slot_is_i32
            ctypes.c_void_p,  # stream
        ]
        lib.launch_c550_kv_rope_quant_insert_int8.restype = ctypes.c_int

    if hasattr(lib, "launch_c550_hc_prenorm_gemm_bf16"):
        lib.launch_c550_hc_prenorm_gemm_bf16.argtypes = [
            ctypes.c_void_p,  # x_in
            ctypes.c_void_p,  # fn_packed
            ctypes.c_void_p,  # mixes_out
            ctypes.c_void_p,  # sqrsum_out
            ctypes.c_int32,  # M
            ctypes.c_int32,  # N
            ctypes.c_int32,  # K
            ctypes.c_int32,  # n_splits
            ctypes.c_void_p,  # stream
        ]
        lib.launch_c550_hc_prenorm_gemm_bf16.restype = ctypes.c_int
    return lib


def _source_sha256() -> str:
    try:
        from vllm_metax.ops import _build

        return _build.compute_sources_sha256([CSRC_PATH])
    except Exception:
        return hashlib.sha256(CSRC_PATH.read_bytes()).hexdigest()[:16]


def build_prefill_ops_so(dest: Path | None = None) -> Path:
    """Compile ``c550_prefill_ops.cu`` via ``mxcc`` with SHA-256 sidecar."""
    if not CSRC_PATH.is_file():
        raise FileNotFoundError(f"Kernel source not found: {CSRC_PATH}")
    mxcc = _find_mxcc()
    if mxcc is None:
        raise RuntimeError("mxcc compiler not found in PATH or $MACA_PATH")

    src_hash = _source_sha256()
    if dest is None:
        cache_root = (
            Path(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")))
            / "kernvane"
            / "c550_prefill"
            / src_hash
        )
        cache_root.mkdir(parents=True, exist_ok=True)
        out_path = cache_root / "_c550_prefill_ops.so"
    else:
        out_path = Path(dest)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    lock_path = out_path.with_name(f"{out_path.name}.lock")
    with open(lock_path, "w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            sidecar = out_path.with_name(f"{out_path.name}.sha256")
            if (
                out_path.is_file()
                and sidecar.is_file()
                and sidecar.read_text(encoding="utf-8").strip() == src_hash
            ):
                return out_path
            tmp_out = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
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
                str(tmp_out),
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            os.replace(tmp_out, out_path)
            tmp_meta = sidecar.with_name(f"{sidecar.name}.{os.getpid()}.tmp")
            tmp_meta.write_text(f"{src_hash}\n", encoding="utf-8")
            os.replace(tmp_meta, sidecar)
            return out_path
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def get_prefill_ops_lib() -> ctypes.CDLL | None:
    """Return the compiled C550 native prefill library if available."""
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True

    explicit = os.environ.get("KERNVANE_C550_PREFILL_OPS_SO", "").strip()
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.append(DEFAULT_SO_PATH)

    src_hash = _source_sha256() if CSRC_PATH.is_file() else ""
    for cand in candidates:
        if not cand.is_file():
            continue
        sidecar = cand.with_name(f"{cand.name}.sha256")
        if (
            src_hash
            and sidecar.is_file()
            and sidecar.read_text(encoding="utf-8").strip() != src_hash
        ):
            logger.warning(
                "Skipping stale prebuilt prefill ops %s (expected %s)",
                cand,
                src_hash,
            )
            continue
        try:
            _LIB = _configure_lib(ctypes.CDLL(str(cand)))
            return _LIB
        except Exception as exc:
            logger.warning("Failed to load %s: %s", cand, exc)

    if _env_flag_enabled("KERNVANE_C550_PREFILL_OPS_AUTO_BUILD", "1"):
        try:
            so_path = build_prefill_ops_so()
            _LIB = _configure_lib(ctypes.CDLL(str(so_path)))
            return _LIB
        except Exception as exc:
            logger.debug("C550 prefill ops auto-build skipped: %s", exc)
    return None


def pack_mhc_fn_bf16_mma(fn: torch.Tensor) -> torch.Tensor:
    """Pre-pack FP32 ``fn [24, 4*H]`` (``H in {4096, 5120}``) into MMA-B BF16 layout.

    Result shape: ``[total_iters, 2_kh, 2_nh, 2_sloc, 8_kt, 4_grp, 16_row, 4_v]``
    (1.0 MiB for H=4096 / 1.25 MiB for H=5120, cached per layer by weakref).
    """
    hit = _FN_PACKED_CACHE.get(id(fn))
    if hit is not None:
        ref, version, cached = hit
        owner = ref()
        if owner is fn and version == owner._version:
            return cached
    if len(_FN_PACKED_CACHE) >= _FN_PACKED_CACHE_LIMIT:
        for key in [k for k, (ref, _, _) in _FN_PACKED_CACHE.items() if ref() is None]:
            del _FN_PACKED_CACHE[key]
        while len(_FN_PACKED_CACHE) >= _FN_PACKED_CACHE_LIMIT:
            del _FN_PACKED_CACHE[next(iter(_FN_PACKED_CACHE))]
    hidden_size = fn.shape[1] // 4
    total_iters = hidden_size // 128
    fn_pad = torch.zeros((32, 4 * hidden_size), device=fn.device, dtype=torch.bfloat16)
    fn_pad[:24].copy_(fn.to(torch.bfloat16))
    packed = (
        fn_pad.view(2, 16, 2, 2, total_iters, 8, 4, 4)
        .permute(4, 2, 0, 3, 5, 6, 1, 7)
        .contiguous()
    )
    _FN_PACKED_CACHE[id(fn)] = (weakref.ref(fn), fn._version, packed)
    return packed


def select_mhc_prefill_sk(num_tokens: int, hidden_size: int = 4096) -> int:
    """Select empirically optimal Split-K factor for C550 (104 APs)."""
    if hidden_size == 5120:
        if num_tokens <= 1024:
            return 20
        if num_tokens <= 2048:
            return 8
        if num_tokens <= 4096:
            return 4
        return 1
    if num_tokens <= 1024:
        return 16
    if num_tokens <= 2048:
        return 8
    if num_tokens <= 4096:
        return 4
    return 1


def try_mhc_post_and_prenorm_c550(
    comb_res_mix: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    x: torch.Tensor,
    fn: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run native C550 fused mHC post + sqrsum + BF16 MMA prenorm if eligible."""
    if not is_c550_mhc_prefill_mma_enabled():
        return None
    if (
        residual.ndim != 3
        or residual.shape[1] != 4
        or residual.shape[2] not in (4096, 5120)
        or fn.shape != (24, 4 * residual.shape[2])
        or residual.dtype != torch.bfloat16
        or x.dtype != torch.bfloat16
        or comb_res_mix.dtype != torch.float32
        or post_layer_mix.dtype != torch.float32
        or fn.dtype != torch.float32
        or not residual.is_cuda
        or not _is_c550_device(residual.device)
    ):
        return None
    num_tokens = residual.shape[0]
    hidden_size = residual.shape[2]
    if num_tokens <= 0:
        return None
    lib = get_prefill_ops_lib()
    if lib is None:
        return None

    comb_c = comb_res_mix.contiguous()
    res_c = residual.contiguous()
    post_c = post_layer_mix.view(num_tokens, 4).contiguous()
    x_c = x.contiguous()
    fn_packed = pack_mhc_fn_bf16_mma(fn)

    residual_cur = torch.empty_like(res_c)
    sqrsum = torch.empty((1, num_tokens), dtype=torch.float32, device=res_c.device)
    mixes = torch.empty((1, num_tokens, 24), dtype=torch.float32, device=res_c.device)

    sk = select_mhc_prefill_sk(num_tokens, hidden_size)
    stream = torch.cuda.current_stream(res_c.device).cuda_stream
    if hasattr(lib, "launch_c550_mhc_prefill_fused_h"):
        rc = lib.launch_c550_mhc_prefill_fused_h(
            comb_c.data_ptr(),
            res_c.data_ptr(),
            post_c.data_ptr(),
            x_c.data_ptr(),
            fn_packed.data_ptr(),
            residual_cur.data_ptr(),
            mixes.data_ptr(),
            sqrsum.data_ptr(),
            num_tokens,
            hidden_size,
            sk,
            stream,
        )
    elif hidden_size == 4096:
        rc = lib.launch_c550_mhc_prefill_fused(
            comb_c.data_ptr(),
            res_c.data_ptr(),
            post_c.data_ptr(),
            x_c.data_ptr(),
            fn_packed.data_ptr(),
            residual_cur.data_ptr(),
            mixes.data_ptr(),
            sqrsum.data_ptr(),
            num_tokens,
            sk,
            stream,
        )
    else:
        return None
    if rc != 0:
        return None
    return residual_cur, mixes, sqrsum


def _get_bitmap_scratch(
    device: torch.device, num_words: int
) -> dict[str, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    bufs = _BITMAP_SCRATCH.get(idx)
    if bufs is None or bufs["bitmap"].numel() < num_words:
        cap = max(num_words, 16384)
        bufs = {
            "bitmap": torch.empty((cap,), dtype=torch.int32, device=device),
            "word_offsets": torch.empty((cap,), dtype=torch.int32, device=device),
            "block_sums": torch.empty((64,), dtype=torch.int32, device=device),
            "block_offsets": torch.empty((64,), dtype=torch.int32, device=device),
            "total_count": torch.empty((1,), dtype=torch.int32, device=device),
        }
        _BITMAP_SCRATCH[idx] = bufs
    return bufs


def c550_bitmap_plan(
    refs: torch.Tensor, n_slots: int
) -> tuple[dict[str, torch.Tensor], int] | None:
    """Count exact unique slots in ``refs`` using L2-resident wave64 bitmap."""
    if (
        not refs.is_cuda
        or refs.dtype != torch.int32
        or n_slots <= 0
        or refs.numel() == 0
    ):
        return None
    lib = get_prefill_ops_lib()
    if lib is None:
        return None
    refs_c = refs.contiguous()
    num_words = (n_slots + 31) >> 5
    bufs = _get_bitmap_scratch(refs_c.device, num_words)
    stream = torch.cuda.current_stream(refs_c.device).cuda_stream
    rc = lib.launch_c550_bitmap_plan(
        refs_c.data_ptr(),
        bufs["bitmap"].data_ptr(),
        bufs["block_sums"].data_ptr(),
        bufs["block_offsets"].data_ptr(),
        bufs["total_count"].data_ptr(),
        refs_c.numel(),
        n_slots,
        stream,
    )
    if rc != 0:
        return None
    return bufs, int(bufs["total_count"].item())


def c550_bitmap_pack_and_remap(
    refs: torch.Tensor,
    bufs: dict[str, torch.Tensor],
    selected: torch.Tensor,
    local_out: torch.Tensor,
    n_slots: int,
    *,
    seg_start: int = 0,
    seg_end: int = 0,
    do_pack: bool = True,
) -> None:
    """Pack unique slot IDs and remap ``refs`` into compact local indices."""
    lib = get_prefill_ops_lib()
    assert lib is not None
    refs_c = refs.contiguous()
    stream = torch.cuda.current_stream(refs_c.device).cuda_stream
    rc = lib.launch_c550_bitmap_pack_and_remap(
        refs_c.data_ptr(),
        bufs["bitmap"].data_ptr(),
        bufs["block_offsets"].data_ptr(),
        bufs["word_offsets"].data_ptr(),
        selected.data_ptr(),
        local_out.data_ptr(),
        refs_c.numel(),
        n_slots,
        seg_start,
        seg_end,
        1 if do_pack else 0,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_c550_bitmap_pack_and_remap failed: {rc}")


def c550_gather_int8_656_bf16(
    kv_pages: torch.Tensor,
    selected: torch.Tensor,
    *,
    block_table: torch.Tensor | None = None,
    page_size: int = 64,
    row_stride_blk: int = 64,
) -> torch.Tensor | None:
    """Wave64 coalesced gather + INT8-656B dequant to BF16 ``[N, 512]``."""
    lib = get_prefill_ops_lib()
    if lib is None:
        return None
    n = selected.numel()
    out = torch.empty((n, 512), dtype=torch.bfloat16, device=kv_pages.device)
    if n == 0:
        return out
    sel_c = selected.contiguous()
    bt_ptr = 0
    if block_table is not None:
        bt_c = (
            block_table.to(torch.int32).contiguous()
            if block_table.dtype != torch.int32 or not block_table.is_contiguous()
            else block_table
        )
        bt_ptr = bt_c.data_ptr()
    cache_page_rows = int(kv_pages.shape[1])
    stream = torch.cuda.current_stream(kv_pages.device).cuda_stream
    rc = lib.launch_c550_gather_int8_656_bf16(
        kv_pages.data_ptr(),
        bt_ptr,
        sel_c.data_ptr(),
        out.data_ptr(),
        n,
        page_size,
        row_stride_blk,
        cache_page_rows,
        kv_pages.stride(0) * kv_pages.element_size(),
        kv_pages.stride(1) * kv_pages.element_size(),
        kv_pages.shape[0] * cache_page_rows,
        stream,
    )
    if rc != 0:
        return None
    return out


def c550_merge_mha_segments(
    out0: torch.Tensor,
    lse0: torch.Tensor,
    out1: torch.Tensor,
    lse1: torch.Tensor,
) -> None:
    """In-place online-softmax LSE merge of ``(out1, lse1)`` into ``(out0, lse0)``."""
    lib = get_prefill_ops_lib()
    assert lib is not None
    total_q, num_heads = out0.shape[0], out0.shape[1]
    stream = torch.cuda.current_stream(out0.device).cuda_stream
    rc = lib.launch_c550_merge_mha_segments(
        out0.data_ptr(),
        lse0.data_ptr(),
        out1.data_ptr(),
        lse1.data_ptr(),
        out0.data_ptr(),
        lse0.data_ptr(),
        total_q,
        num_heads,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_c550_merge_mha_segments failed: {rc}")


def try_sparse_mla_int8_prefill_nope(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run dedicated num_splits=1 NoPE INT8 Sparse MLA prefill kernel if eligible."""
    if not is_c550_mla_prefill_nope_fast_enabled():
        return None
    if (
        not q.is_cuda
        or not kv_cache.is_cuda
        or not topk_indices.is_cuda
        or q.ndim != 4
        or topk_indices.ndim != 3
        or q.dtype != torch.bfloat16
        or topk_indices.dtype != torch.int32
        or q.size(2) not in (8, 16)
        or q.size(3) != 512
        or kv_cache.size(-1) != 656
        or not _is_c550_device(q.device)
    ):
        return None
    total_tokens = q.size(0) * q.size(1)
    if total_tokens < 64 or total_tokens > 65535:
        return None
    lib = get_prefill_ops_lib()
    if lib is None:
        return None

    q_c = q if q.is_contiguous() else q.contiguous()
    kv_c = kv_cache if kv_cache.is_contiguous() else kv_cache.contiguous()
    idx_c = topk_indices if topk_indices.is_contiguous() else topk_indices.contiguous()

    out = torch.empty(
        (q_c.size(0), q_c.size(1), q_c.size(2), 512),
        dtype=torch.bfloat16,
        device=q_c.device,
    )
    total_slots = kv_c.numel() // 656
    topk = idx_c.size(2)
    stream = torch.cuda.current_stream(q_c.device).cuda_stream
    rc = lib.launch_c550_sparse_mla_prefill_int8_nope(
        q_c.data_ptr(),
        kv_c.data_ptr(),
        idx_c.data_ptr(),
        out.data_ptr(),
        total_tokens,
        q_c.size(2),
        total_slots,
        topk,
        float(softmax_scale),
        stream,
    )
    if rc != 0:
        return None
    lse = torch.empty((0,), dtype=torch.float32, device=q_c.device)
    return out, lse


def c550_quant_pack_int8_scale(x: torch.Tensor) -> torch.Tensor | None:
    """Quantize BF16 ``[rows, H]`` to symmetric INT8 + FP32 scale packed in ``[rows, H+16]``."""
    if (
        not x.is_cuda
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or (x.shape[1] & 15) != 0
        or x.shape[0] <= 0
        or not _is_c550_device(x.device)
    ):
        return None
    lib = get_prefill_ops_lib()
    if lib is None:
        return None
    x_c = x if x.is_contiguous() else x.contiguous()
    rows, hidden = x_c.shape
    packed = torch.empty((rows, hidden + 16), dtype=torch.int8, device=x_c.device)
    stream = torch.cuda.current_stream(x_c.device).cuda_stream
    rc = lib.launch_c550_quant_pack_int8_scale(
        x_c.data_ptr(), packed.data_ptr(), rows, hidden, stream
    )
    if rc != 0:
        return None
    return packed


def c550_unpack_int8_scale(
    packed: torch.Tensor, hidden_size: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Unpack ``[rows, H+16]`` int8 into contiguous ``(q_int8 [rows, H], scale [rows, 1])``."""
    if (
        not packed.is_cuda
        or packed.ndim != 2
        or packed.dtype != torch.int8
        or packed.shape[1] != hidden_size + 16
        or (hidden_size & 15) != 0
        or packed.shape[0] <= 0
    ):
        return None
    lib = get_prefill_ops_lib()
    if lib is None:
        return None
    packed_c = packed if packed.is_contiguous() else packed.contiguous()
    rows = packed_c.shape[0]
    q_out = torch.empty((rows, hidden_size), dtype=torch.int8, device=packed_c.device)
    scale_out = torch.empty((rows, 1), dtype=torch.float32, device=packed_c.device)
    stream = torch.cuda.current_stream(packed_c.device).cuda_stream
    rc = lib.launch_c550_unpack_int8_scale(
        packed_c.data_ptr(),
        q_out.data_ptr(),
        scale_out.data_ptr(),
        rows,
        hidden_size,
        stream,
    )
    if rc != 0:
        return None
    return q_out, scale_out


def sp_all_gather_int8_packed(
    x_shard: torch.Tensor, tp_group: Any
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Quantize shard ``[S, H]`` -> pack INT8+scale -> single AllGather -> unpack ``(q, scale)``."""
    packed_shard = c550_quant_pack_int8_scale(x_shard)
    if packed_shard is None:
        return None
    shard_rows, packed_cols = packed_shard.shape
    hidden_size = packed_cols - 16
    world_size = tp_group.world_size
    full_rows = shard_rows * world_size
    dev_idx = (
        x_shard.device.index
        if x_shard.device.index is not None
        else torch.cuda.current_device()
    )
    scratch = _SP_PACKED_SCRATCH.get(dev_idx)
    needed = full_rows * packed_cols
    if scratch is None or scratch.numel() < needed:
        scratch = torch.empty((needed,), dtype=torch.int8, device=x_shard.device)
        _SP_PACKED_SCRATCH[dev_idx] = scratch
    packed_full = scratch[:needed].view(full_rows, packed_cols)
    torch.distributed.all_gather_into_tensor(
        packed_full, packed_shard, group=tp_group.device_group
    )
    return c550_unpack_int8_scale(packed_full, hidden_size)


def sp_all_gather_int8_moe_packed(
    x_shard: torch.Tensor,
    topk_weights_shard: torch.Tensor,
    topk_ids_shard: torch.Tensor,
    tp_group: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Pack ``(INT8 x, scale, topk_weights, topk_ids)`` -> 1 AllGather -> unpack."""
    if (
        not x_shard.is_cuda
        or x_shard.ndim != 2
        or x_shard.dtype != torch.bfloat16
        or x_shard.shape[1] != 4096
        or topk_weights_shard.ndim != 2
        or topk_ids_shard.ndim != 2
        or topk_weights_shard.shape != topk_ids_shard.shape
        or topk_weights_shard.shape[0] != x_shard.shape[0]
        or not _is_c550_device(x_shard.device)
    ):
        return None
    topk = topk_ids_shard.shape[1]
    if topk <= 0 or (topk & 1) != 0 or topk > 64:
        return None
    lib = get_prefill_ops_lib()
    if lib is None:
        return None

    orig_w_dtype = topk_weights_shard.dtype
    orig_id_dtype = topk_ids_shard.dtype
    x_c = x_shard if x_shard.is_contiguous() else x_shard.contiguous()
    w_c = (
        topk_weights_shard.contiguous()
        if orig_w_dtype == torch.float32
        else topk_weights_shard.to(torch.float32).contiguous()
    )
    id_c = (
        topk_ids_shard.contiguous()
        if orig_id_dtype == torch.int32
        else topk_ids_shard.to(torch.int32).contiguous()
    )

    shard_rows, hidden_size = x_c.shape
    packed_cols = hidden_size + 16 + topk * 8
    packed_shard = torch.empty(
        (shard_rows, packed_cols), dtype=torch.int8, device=x_c.device
    )
    stream = torch.cuda.current_stream(x_c.device).cuda_stream
    rc = lib.launch_c550_quant_pack_int8_moe(
        x_c.data_ptr(),
        w_c.data_ptr(),
        id_c.data_ptr(),
        packed_shard.data_ptr(),
        shard_rows,
        hidden_size,
        topk,
        stream,
    )
    if rc != 0:
        return None

    full_rows = shard_rows * tp_group.world_size
    dev_idx = (
        x_c.device.index
        if x_c.device.index is not None
        else torch.cuda.current_device()
    )
    scratch = _SP_PACKED_SCRATCH.get(dev_idx)
    needed = full_rows * packed_cols
    if scratch is None or scratch.numel() < needed:
        scratch = torch.empty((needed,), dtype=torch.int8, device=x_c.device)
        _SP_PACKED_SCRATCH[dev_idx] = scratch
    packed_full = scratch[:needed].view(full_rows, packed_cols)
    torch.distributed.all_gather_into_tensor(
        packed_full, packed_shard, group=tp_group.device_group
    )

    q_out = torch.empty((full_rows, hidden_size), dtype=torch.int8, device=x_c.device)
    s_out = torch.empty((full_rows, 1), dtype=torch.float32, device=x_c.device)
    w_out = torch.empty((full_rows, topk), dtype=torch.float32, device=x_c.device)
    id_out = torch.empty((full_rows, topk), dtype=torch.int32, device=x_c.device)
    rc = lib.launch_c550_unpack_int8_moe(
        packed_full.data_ptr(),
        q_out.data_ptr(),
        s_out.data_ptr(),
        w_out.data_ptr(),
        id_out.data_ptr(),
        full_rows,
        hidden_size,
        topk,
        stream,
    )
    if rc != 0:
        return None
    if orig_w_dtype != torch.float32:
        w_out = w_out.to(orig_w_dtype)
    if orig_id_dtype != torch.int32:
        id_out = id_out.to(orig_id_dtype)
    return q_out, s_out, w_out, id_out


def sp_all_gather_bf16(x_shard: torch.Tensor, tp_group: Any) -> torch.Tensor:
    """Fast direct ``all_gather_into_tensor`` along dim 0 on ``tp_group.device_group``."""
    x_c = x_shard if x_shard.is_contiguous() else x_shard.contiguous()
    out = torch.empty(
        (x_c.shape[0] * tp_group.world_size, x_c.shape[1]),
        dtype=x_c.dtype,
        device=x_c.device,
    )
    torch.distributed.all_gather_into_tensor(out, x_c, group=tp_group.device_group)
    return out


def sp_reduce_scatter_bf16(x_full: torch.Tensor, tp_group: Any) -> torch.Tensor:
    """Fast direct ``reduce_scatter_tensor`` along dim 0 on ``tp_group.device_group``."""
    x_c = x_full if x_full.is_contiguous() else x_full.contiguous()
    shard_rows = x_c.shape[0] // tp_group.world_size
    out = torch.empty((shard_rows, x_c.shape[1]), dtype=x_c.dtype, device=x_c.device)
    torch.distributed.reduce_scatter_tensor(out, x_c, group=tp_group.device_group)
    return out


def try_gather_int8_576_bf16_c550(
    out: torch.Tensor,
    k_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor | None,
    block_table: torch.Tensor,
    block_size: int,
    offset: int,
) -> bool:
    """Run native Wave64 576B INT8 KV gather+dequant for DeepSeek-V4(.1) prefill."""
    if not is_c550_fast_prefill_ops_enabled():
        return False
    if (
        not out.is_cuda
        or out.dtype != torch.bfloat16
        or out.dim() != 3
        or out.shape[2] != 512
        or out.stride(2) != 1
        or (out.stride(1) & 7) != 0
        or (out.stride(0) & 7) != 0
        or not k_cache.is_cuda
        or k_cache.element_size() != 1
        or (k_cache.stride(0) & 7) != 0
        or not seq_lens.is_cuda
        or seq_lens.dtype != torch.int32
        or not seq_lens.is_contiguous()
        or not block_table.is_cuda
        or block_table.dtype != torch.int32
        or block_table.dim() != 2
        or block_table.stride(1) != 1
        or block_size <= 0
    ):
        return False
    if gather_lens is not None and (
        not gather_lens.is_cuda
        or gather_lens.dtype != torch.int32
        or not gather_lens.is_contiguous()
    ):
        return False
    num_reqs = int(seq_lens.shape[0])
    if num_reqs == 0:
        return True
    lib = get_prefill_ops_lib()
    if lib is None or not hasattr(lib, "launch_c550_gather_int8_576_bf16"):
        return False
    stream_ptr = int(torch.cuda.current_stream(out.device).cuda_stream)
    rc = lib.launch_c550_gather_int8_576_bf16(
        out.data_ptr(),
        k_cache.data_ptr(),
        seq_lens.data_ptr(),
        gather_lens.data_ptr() if gather_lens is not None else 0,
        block_table.data_ptr(),
        int(out.stride(0)),
        int(out.stride(1)),
        int(k_cache.stride(0)),
        int(block_table.stride(0)),
        int(block_table.shape[1]),
        int(block_size),
        int(offset),
        num_reqs,
        stream_ptr,
    )
    return rc == 0


def try_composite_hadamard_bf16_c550(
    x: torch.Tensor,
    sign: torch.Tensor,
    hk: torch.Tensor,
    *,
    inverse: bool,
    k: int,
    p: int,
) -> torch.Tensor | None:
    """Run native Wave64 Composite Hadamard D*(H_K kron H_P)/sqrt(N) on C550."""
    if not (
        is_c550_fast_prefill_ops_enabled()
        and _env_flag_enabled("KERNVANE_C550_FAST_HADAMARD", "1")
    ):
        return None
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim < 1
        or p not in (64, 128, 256, 512)
        or k <= 0
        or k > 64
        or x.shape[-1] != k * p
        or not sign.is_cuda
        or sign.dtype != torch.int8
        or sign.shape != (k * p,)
        or not hk.is_cuda
        or hk.dtype != torch.float32
        or hk.shape != (k, k)
    ):
        return None
    k_pad = ((k + 15) // 16) * 16
    k_stride = k_pad + 4
    if k > 1 and (p + k_pad) * k_stride * 2 > 48 * 1024:
        return None
    lib = get_prefill_ops_lib()
    if lib is None or not hasattr(lib, "launch_c550_composite_hadamard_bf16"):
        return None
    x_2d = x.reshape(-1, k * p)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    sign_c = sign if sign.is_contiguous() else sign.contiguous()
    hk_c = hk if hk.is_contiguous() else hk.contiguous()
    out_2d = torch.empty_like(x_2d)
    num_rows = int(x_2d.shape[0])
    if num_rows == 0:
        return out_2d.reshape(x.shape)
    stream_ptr = int(torch.cuda.current_stream(x.device).cuda_stream)
    rc = lib.launch_c550_composite_hadamard_bf16(
        x_2d.data_ptr(),
        sign_c.data_ptr(),
        hk_c.data_ptr(),
        out_2d.data_ptr(),
        num_rows,
        int(k),
        int(p),
        1 if inverse else 0,
        stream_ptr,
    )
    if rc != 0:
        return None
    return out_2d.reshape(x.shape)


def try_kv_rope_quant_insert_int8_c550(
    kv: torch.Tensor,
    k_cache_3d: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    block_size: int,
    compress_ratio: int,
) -> bool:
    """Run native Wave64 GPT-J RoPE + per-32 INT8 quant + 576B paged insert."""
    if not is_c550_fast_prefill_ops_enabled():
        return False
    if (
        not kv.is_cuda
        or kv.dtype != torch.bfloat16
        or kv.ndim != 2
        or kv.shape[1] != 512
        or kv.stride(1) != 1
        or (kv.stride(0) & 7) != 0
        or not k_cache_3d.is_cuda
        or k_cache_3d.dtype != torch.int8
        or k_cache_3d.ndim != 3
        or k_cache_3d.shape[2] != 576
        or k_cache_3d.stride(2) != 1
        or k_cache_3d.stride(1) != 576
        or (k_cache_3d.stride(0) & 7) != 0
        or not slot_mapping.is_cuda
        or slot_mapping.dtype not in (torch.int64, torch.int32)
        or not slot_mapping.is_contiguous()
        or not positions.is_cuda
        or positions.dtype not in (torch.int64, torch.int32)
        or not positions.is_contiguous()
        or not cos_sin_cache.is_cuda
        or cos_sin_cache.dtype not in (torch.float32, torch.bfloat16)
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] < 64
        or cos_sin_cache.stride(1) != 1
        or block_size <= 0
        or compress_ratio <= 0
    ):
        return False
    num_tokens = int(slot_mapping.shape[0])
    if num_tokens == 0:
        return True
    lib = get_prefill_ops_lib()
    if lib is None or not hasattr(lib, "launch_c550_kv_rope_quant_insert_int8"):
        return False
    stream_ptr = int(torch.cuda.current_stream(kv.device).cuda_stream)
    rc = lib.launch_c550_kv_rope_quant_insert_int8(
        kv.data_ptr(),
        int(kv.stride(0)),
        positions.data_ptr(),
        cos_sin_cache.data_ptr(),
        int(cos_sin_cache.stride(0)),
        k_cache_3d.data_ptr(),
        slot_mapping.data_ptr(),
        int(k_cache_3d.stride(0)),
        int(block_size),
        int(compress_ratio),
        num_tokens,
        1 if cos_sin_cache.dtype == torch.bfloat16 else 0,
        1 if positions.dtype == torch.int32 else 0,
        1 if slot_mapping.dtype == torch.int32 else 0,
        stream_ptr,
    )
    return rc == 0


def pack_hc_prenorm_fn_bf16_mma(fn: torch.Tensor) -> torch.Tensor:
    """Pre-pack FP32 ``fn [N, K]`` (``1 <= N <= 32, K % 128 == 0``) for MMA."""
    hit = _FN_PRENORM_PACKED_CACHE.get(id(fn))
    if hit is not None:
        ref, version, cached = hit
        owner = ref()
        if owner is fn and version == owner._version:
            return cached
    if len(_FN_PRENORM_PACKED_CACHE) >= _FN_PACKED_CACHE_LIMIT:
        for key in [
            k for k, (ref, _, _) in _FN_PRENORM_PACKED_CACHE.items() if ref() is None
        ]:
            del _FN_PRENORM_PACKED_CACHE[key]
        while len(_FN_PRENORM_PACKED_CACHE) >= _FN_PACKED_CACHE_LIMIT:
            del _FN_PRENORM_PACKED_CACHE[next(iter(_FN_PRENORM_PACKED_CACHE))]
    n_out, k_dim = int(fn.shape[0]), int(fn.shape[1])
    total_k128 = k_dim // 128
    fn_pad = torch.zeros((32, k_dim), device=fn.device, dtype=torch.bfloat16)
    fn_pad[:n_out].copy_(fn.to(torch.bfloat16))
    packed = (
        fn_pad.view(2, 16, total_k128, 2, 4, 4, 4)
        .permute(2, 3, 0, 4, 5, 1, 6)
        .contiguous()
    )
    _FN_PRENORM_PACKED_CACHE[id(fn)] = (weakref.ref(fn), fn._version, packed)
    return packed


def try_hc_prenorm_gemm_bf16_c550(
    x: torch.Tensor,
    fn: torch.Tensor,
    mixes: torch.Tensor,
    sqrsum: torch.Tensor,
    n_splits: int,
) -> bool:
    """Run native Wave64 Split-K BF16 MMA HC prenorm GEMM + sqrsum on C550."""
    if not is_c550_mhc_prefill_mma_enabled():
        return False
    if (
        not x.is_cuda
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or fn.ndim != 2
        or fn.dtype != torch.float32
        or not fn.is_cuda
        or not mixes.is_cuda
        or mixes.dtype != torch.float32
        or not mixes.is_contiguous()
        or not sqrsum.is_cuda
        or sqrsum.dtype != torch.float32
        or not sqrsum.is_contiguous()
        or n_splits <= 0
    ):
        return False
    m_dim, k_dim = int(x.shape[0]), int(x.shape[1])
    n_dim = int(fn.shape[0])
    if (
        m_dim <= 0
        or n_dim <= 0
        or n_dim > 32
        or k_dim <= 0
        or (k_dim & 127) != 0
        or int(fn.shape[1]) != k_dim
        or mixes.shape != (n_splits, m_dim, n_dim)
        or sqrsum.shape != (n_splits, m_dim)
        or not _is_c550_device(x.device)
    ):
        return False
    lib = get_prefill_ops_lib()
    if lib is None or not hasattr(lib, "launch_c550_hc_prenorm_gemm_bf16"):
        return False
    fn_packed = pack_hc_prenorm_fn_bf16_mma(fn)
    stream_ptr = int(torch.cuda.current_stream(x.device).cuda_stream)
    rc = lib.launch_c550_hc_prenorm_gemm_bf16(
        x.data_ptr(),
        fn_packed.data_ptr(),
        mixes.data_ptr(),
        sqrsum.data_ptr(),
        m_dim,
        n_dim,
        k_dim,
        int(n_splits),
        stream_ptr,
    )
    return rc == 0
