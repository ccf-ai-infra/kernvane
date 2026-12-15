# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Native MetaX C550 (xcore1000 / wave64) kernels for W8A8 MoE small-batch
GEMM, HalfWave32 FusedRMSNormGated, and Wave64 KDA recurrent decode.

All kernels are enabled by default on MetaX C550 when ``mxcc`` or a prebuilt
shared library is available, and fall back transparently when disabled or when
inputs fall outside the verified fast-path regime.

Environment controls (all default to ``1`` unless ``KERNVANE_C550_FAST_DECODE_OPS=0``):
- ``KERNVANE_C550_FAST_MOE_W8A8_W2``: zero-padding active-block sdot4 MoE w2 (K=256, num_valid <= 64)
- ``KERNVANE_C550_FAST_MOE_W8A8_W13``: sdot4 MoE w13 (M <= 4; M == 1 for K=2048, N=1024)
- ``KERNVANE_C550_FAST_RMSNORM_GATED``: HalfWave32 BF16 D=128 FusedRMSNormGated (and Triton prefill fallback)
- ``KERNVANE_C550_FAST_KDA_RECURRENT``: Wave64 KDA recurrent decode (N <= 4 or N >= 12)
- ``KERNVANE_C550_FAST_KDA_BMM``: KDA ``f_b_proj + g_b_proj`` batched ``torch.bmm`` fusion (M <= 64)
- ``KERNVANE_C550_MOE_KDA_SO``: optional path to a prebuilt ``.so``
- ``KERNVANE_C550_MOE_KDA_AUTO_BUILD``: set to ``0`` to disable on-demand ``mxcc`` compilation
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

logger = logging.getLogger(__name__)

CSRC_PATH = Path(__file__).resolve().parent / "csrc" / "c550_moe_kda_ops.cu"
DEFAULT_SO_PATH = Path(__file__).resolve().parent / "_c550_moe_kda_ops.so"

MAX_RMSNORM_GATED_NATIVE_ROWS = 2048
MAX_MOE_W2_VALID_TOKENS = 64
MAX_MOE_W13_M = 4
# (K, N) -> row cap. At 2048x1024 only M=1 consistently beats mctlassEx.
# Use shape metadata only; reading active expert counts would synchronize.
_W13_MAX_M_BY_KN = {(2048, 1024): 1}
MAX_KDA_BMM_TOKENS = 64

_LIB: Any = None
_LIB_TRIED: bool = False


def _env_flag_enabled(name: str, default: str = "1") -> bool:
    val = os.environ.get(name, default).strip().lower()
    return val not in ("0", "false", "no", "off")


def _is_global_decode_ops_enabled() -> bool:
    return _env_flag_enabled("KERNVANE_C550_FAST_DECODE_OPS", "1")


def is_c550_fast_moe_w8a8_w2_enabled() -> bool:
    return _is_global_decode_ops_enabled() and _env_flag_enabled(
        "KERNVANE_C550_FAST_MOE_W8A8_W2", "1"
    )


def is_c550_fast_moe_w8a8_w13_enabled() -> bool:
    return _is_global_decode_ops_enabled() and _env_flag_enabled(
        "KERNVANE_C550_FAST_MOE_W8A8_W13", "1"
    )


def is_c550_fast_rmsnorm_gated_enabled() -> bool:
    if not _is_global_decode_ops_enabled():
        return False
    legacy = os.environ.get("KERNVANE_SAGE21_FAST_RMSNORM_GATED")
    if legacy is not None and legacy.strip().lower() in ("0", "false", "no", "off"):
        return False
    return _env_flag_enabled("KERNVANE_C550_FAST_RMSNORM_GATED", "1")


def is_c550_fast_kda_recurrent_enabled() -> bool:
    return _is_global_decode_ops_enabled() and _env_flag_enabled(
        "KERNVANE_C550_FAST_KDA_RECURRENT", "1"
    )


def is_c550_fast_kda_bmm_enabled() -> bool:
    return _is_global_decode_ops_enabled() and _env_flag_enabled(
        "KERNVANE_C550_FAST_KDA_BMM", "1"
    )


def _find_mxcc() -> str | None:
    maca_path = os.environ.get("MACA_PATH", "/opt/maca")
    candidate = os.path.join(maca_path, "mxgpu_llvm", "bin", "mxcc")
    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
        return candidate
    return shutil.which("mxcc")


def _configure_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.launch_fast_rmsnorm_gated_d128_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.launch_fast_rmsnorm_gated_d128_bf16.restype = ctypes.c_int

    lib.launch_fast_kda_recurrent_k128_v3.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.launch_fast_kda_recurrent_k128_v3.restype = ctypes.c_int

    lib.launch_fast_w8a8_moe_w2_v3.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.launch_fast_w8a8_moe_w2_v3.restype = ctypes.c_int

    lib.launch_fast_w8a8_moe_w13_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.launch_fast_w8a8_moe_w13_v2.restype = ctypes.c_int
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


def build_moe_kda_so(dest_path: Path | None = None) -> Path:
    """Compile ``c550_moe_kda_ops.cu`` with ``mxcc`` into a shared library."""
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
            / "c550_moe_kda"
        )
        cache_root.mkdir(parents=True, exist_ok=True)
        dest_path = cache_root / f"libkernvane_c550_moe_kda_{src_hash}.so"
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


def get_moe_kda_lib() -> ctypes.CDLL | None:
    """Return the loaded C550 MoE/KDA native library, or ``None`` if unavailable."""
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True

    build_helper = _get_build_helper()
    auto_build = (
        _env_flag_enabled("KERNVANE_C550_MOE_KDA_AUTO_BUILD", "1")
        and _find_mxcc() is not None
        and CSRC_PATH.is_file()
    )

    env_so = os.environ.get("KERNVANE_C550_MOE_KDA_SO", "").strip()
    if env_so:
        candidate = Path(env_so)
        if candidate.is_file():
            if build_helper is not None and CSRC_PATH.is_file():
                fresh, reason = build_helper.check_prebuilt_so_freshness(
                    candidate, [CSRC_PATH]
                )
                if not fresh:
                    logger.warning(
                        "Explicit KERNVANE_C550_MOE_KDA_SO=%s appears stale (%s).",
                        candidate,
                        reason,
                    )
            try:
                _LIB = _configure_lib_signatures(ctypes.CDLL(str(candidate)))
                return _LIB
            except OSError as exc:
                logger.warning("Failed to load %s: %s", candidate, exc)

    stale_default: Path | None = None
    if DEFAULT_SO_PATH.is_file():
        is_fresh = True
        if build_helper is not None and CSRC_PATH.is_file():
            is_fresh, reason = build_helper.check_prebuilt_so_freshness(
                DEFAULT_SO_PATH, [CSRC_PATH]
            )
            if not is_fresh:
                logger.warning(
                    "Prebuilt %s is stale (%s); %s",
                    DEFAULT_SO_PATH,
                    reason,
                    "rebuilding fresh library into cache."
                    if auto_build
                    else "auto-build unavailable, falling back to prebuilt library.",
                )
                stale_default = DEFAULT_SO_PATH
        if is_fresh:
            try:
                _LIB = _configure_lib_signatures(ctypes.CDLL(str(DEFAULT_SO_PATH)))
                return _LIB
            except OSError as exc:
                logger.warning("Failed to load %s: %s", DEFAULT_SO_PATH, exc)

    if auto_build:
        try:
            built_so = build_moe_kda_so()
            _LIB = _configure_lib_signatures(ctypes.CDLL(str(built_so)))
            return _LIB
        except Exception as exc:
            logger.warning("On-demand build of c550_moe_kda_ops failed: %s", exc)

    if stale_default is not None:
        try:
            _LIB = _configure_lib_signatures(ctypes.CDLL(str(stale_default)))
            return _LIB
        except OSError as exc:
            logger.warning("Failed to load %s: %s", stale_default, exc)
    return None


# ---------------------------------------------------------------------------
# 1. HalfWave32 FusedRMSNormGated (D=128, BF16)
# ---------------------------------------------------------------------------
def can_use_fast_rmsnorm_gated_d128_bf16(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor | None,
    activation: str,
    residual: torch.Tensor | None = None,
    prenorm: bool = False,
) -> bool:
    if (
        not is_c550_fast_rmsnorm_gated_enabled()
        or residual is not None
        or prenorm
        or activation not in ("sigmoid", "swish", "silu")
        or not x.is_cuda
        or not g.is_cuda
        or x.dtype != torch.bfloat16
        or g.dtype != torch.bfloat16
        or x.shape[-1] != 128
        or not x.is_contiguous()
        or not g.is_contiguous()
        or x.numel() != g.numel()
    ):
        return False
    if weight is not None and (
        not weight.is_cuda
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.numel() != 128
    ):
        return False
    num_rows = x.numel() // 128
    return 0 < num_rows <= MAX_RMSNORM_GATED_NATIVE_ROWS


def try_fast_rmsnorm_gated_d128_bf16(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    activation: str,
    residual: torch.Tensor | None = None,
    prenorm: bool = False,
) -> torch.Tensor | None:
    if not can_use_fast_rmsnorm_gated_d128_bf16(
        x, g, weight, activation, residual=residual, prenorm=prenorm
    ):
        return None
    lib = get_moe_kda_lib()
    if lib is None:
        return None
    num_rows = x.numel() // 128
    out = torch.empty_like(x)
    act_mode = 1 if activation in ("swish", "silu") else 0
    w_ptr = weight.data_ptr() if weight is not None else 0
    rc = lib.launch_fast_rmsnorm_gated_d128_bf16(
        x.data_ptr(),
        g.data_ptr(),
        w_ptr,
        out.data_ptr(),
        num_rows,
        float(eps),
        act_mode,
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    return out if rc == 0 else None


# ---------------------------------------------------------------------------
# 2. Zero-Padding Active-Block sdot4 W8A8 MoE GEMM (w2 & w13)
# ---------------------------------------------------------------------------
def _common_w8a8_moe_checks(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    bias: torch.Tensor | None,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
) -> tuple[bool, int, int, int, int]:
    if (
        bias is not None
        or not a.is_cuda
        or not b.is_cuda
        or not c.is_cuda
        or a.dtype != torch.int8
        or b.dtype != torch.int8
        or c.dtype != torch.bfloat16
        or a.ndim != 2
        or b.ndim != 3
        or not a.is_contiguous()
        or not b.is_contiguous()
        or not c.is_contiguous()
        or a_scales.dtype != torch.float32
        or b_scales.dtype != torch.float32
        or token_ids.dtype != torch.int32
        or expert_ids.dtype != torch.int32
        or num_tokens_post_padded.dtype != torch.int32
        or not token_ids.is_contiguous()
        or not expert_ids.is_contiguous()
        or expert_ids.numel() <= 0
    ):
        return False, 0, 0, 0, 0
    n_experts = expert_ids.numel()
    if token_ids.numel() % n_experts != 0:
        return False, 0, 0, 0, 0
    bm = token_ids.numel() // n_experts
    E, N, K = b.size(0), b.size(1), b.size(2)
    if a.size(1) != K or b_scales.numel() != E * N:
        return False, 0, 0, 0, 0
    return True, bm, E, N, K


def can_use_fast_w8a8_moe_w2(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    bias: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk: int,
    mul_routed_weight: bool,
) -> bool:
    if not is_c550_fast_moe_w8a8_w2_enabled() or topk != 1:
        return False
    ok, bm, _E, N, K = _common_w8a8_moe_checks(
        a, b, c, a_scales, b_scales, bias, token_ids, expert_ids, num_tokens_post_padded
    )
    if not ok or bm != 16 or K != 256:
        return False
    num_valid = a.size(0)
    if (
        num_valid <= 0
        or num_valid > MAX_MOE_W2_VALID_TOKENS
        or a_scales.numel() != num_valid
        or c.numel() != num_valid * N
    ):
        return False
    return not (
        mul_routed_weight
        and (
            topk_weights is None
            or topk_weights.dtype != torch.float32
            or not topk_weights.is_contiguous()
            or topk_weights.numel() != num_valid
        )
    )


def can_use_fast_w8a8_moe_w13(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    bias: torch.Tensor | None,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk: int,
    mul_routed_weight: bool,
) -> bool:
    if not is_c550_fast_moe_w8a8_w13_enabled() or topk <= 1 or mul_routed_weight:
        return False
    ok, bm, _E, N, K = _common_w8a8_moe_checks(
        a, b, c, a_scales, b_scales, bias, token_ids, expert_ids, num_tokens_post_padded
    )
    if not ok or bm != 16 or K <= 0 or (K % 2048) != 0:
        return False
    m = a.size(0)
    max_m = _W13_MAX_M_BY_KN.get((K, N), MAX_MOE_W13_M)
    num_valid = m * topk
    return 0 < m <= max_m and a_scales.numel() == m and c.numel() == num_valid * N


def try_fast_w8a8_moe_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    bias: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk: int,
    mul_routed_weight: bool,
) -> bool:
    """Attempt native C550 sdot4 W8A8 MoE GEMM into ``c``; return True on hit."""
    use_w2 = can_use_fast_w8a8_moe_w2(
        a,
        b,
        c,
        a_scales,
        b_scales,
        bias,
        topk_weights,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk,
        mul_routed_weight,
    )
    use_w13 = (not use_w2) and can_use_fast_w8a8_moe_w13(
        a,
        b,
        c,
        a_scales,
        b_scales,
        bias,
        token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk,
        mul_routed_weight,
    )
    if not (use_w2 or use_w13):
        return False

    lib = get_moe_kda_lib()
    if lib is None:
        return False

    N = b.size(1)
    K = b.size(2)
    num_valid = a.size(0) * topk
    max_blks = min(expert_ids.numel(), num_valid)
    if max_blks <= 0:
        return False

    a_s_c = a_scales.contiguous()
    b_s_c = b_scales.contiguous()
    stream = torch.cuda.current_stream(a.device).cuda_stream

    if use_w2:
        cfg = 0 if num_valid <= 16 else 1
        tw_ptr = (
            topk_weights.data_ptr()
            if (mul_routed_weight and topk_weights is not None)
            else 0
        )
        rc = lib.launch_fast_w8a8_moe_w2_v3(
            a.data_ptr(),
            b.data_ptr(),
            c.data_ptr(),
            a_s_c.data_ptr(),
            b_s_c.data_ptr(),
            tw_ptr,
            token_ids.data_ptr(),
            expert_ids.data_ptr(),
            num_tokens_post_padded.data_ptr(),
            num_valid,
            max_blks,
            N,
            cfg,
            1 if mul_routed_weight else 0,
            stream,
        )
        return rc == 0

    rc = lib.launch_fast_w8a8_moe_w13_v2(
        a.data_ptr(),
        b.data_ptr(),
        c.data_ptr(),
        a_s_c.data_ptr(),
        b_s_c.data_ptr(),
        token_ids.data_ptr(),
        expert_ids.data_ptr(),
        num_tokens_post_padded.data_ptr(),
        num_valid,
        max_blks,
        topk,
        N,
        K,
        2,
        stream,
    )
    return rc == 0


# ---------------------------------------------------------------------------
# 3. Wave64 KDA Recurrent Decode v3 (K=128, V=128)
# ---------------------------------------------------------------------------
def can_use_fast_kda_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    use_qk_l2norm_in_kernel: bool,
    sigmoid_beta: bool,
    a_log: torch.Tensor | None,
    g_bias: torch.Tensor | None,
    compute_gate: bool,
    lower_bound: float | None,
) -> bool:
    if not is_c550_fast_kda_recurrent_enabled():
        return False
    if (
        not q.is_cuda
        or q.ndim != 4
        or k.ndim != 4
        or v.ndim != 4
        or k.shape[-1] != 128
        or v.shape[-1] != 128
        or not use_qk_l2norm_in_kernel
        or not compute_gate
        or not sigmoid_beta
        or lower_bound is None
        or a_log is None
        or g_bias is None
        or initial_state is None
        or initial_state.dtype != torch.float32
        or a_log.dtype != torch.float32
        or g_bias.dtype not in (torch.float32, torch.bfloat16)
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
        or g.dtype != torch.bfloat16
        or beta.dtype != torch.bfloat16
        or q.stride(-1) != 1
        or k.stride(-1) != 1
        or v.stride(-1) != 1
        or not g.is_contiguous()
        or beta.stride(-1) != 1
        or beta.ndim != 3
        or beta.shape[-1] != v.shape[2]
        or initial_state.stride(-1) != 1
        or initial_state.stride(-2) != 128
    ):
        return False
    B, T, H, _K = k.shape
    HV = v.shape[2]
    if H <= 0 or HV <= 0 or (HV % H) != 0:
        return False
    if (
        cu_seqlens is None
        and B > 1
        and (
            q.stride(0) != T * q.stride(1)
            or k.stride(0) != T * k.stride(1)
            or v.stride(0) != T * v.stride(1)
            or beta.stride(0) != T * beta.stride(1)
        )
    ):
        return False
    N = B if cu_seqlens is None else (len(cu_seqlens) - 1)
    # Benchmarked sweet spots on C550: N <= 4 (HW4xR1 / HW2xR2) and N >= 12 (HW2xR4_nt1).
    # 5 <= N <= 11 stays on Triton to avoid mid-concurrency wave-occupancy variance.
    return N > 0 and (N <= 4 or N >= 12)


def try_fast_kda_recurrent_k128(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    out: torch.Tensor | None = None,
    sigmoid_beta: bool = False,
    a_log: torch.Tensor | None = None,
    g_bias: torch.Tensor | None = None,
    compute_gate: bool = False,
    lower_bound: float | None = -5.0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not can_use_fast_kda_recurrent(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        cu_seqlens,
        use_qk_l2norm_in_kernel,
        sigmoid_beta,
        a_log,
        g_bias,
        compute_gate,
        lower_bound,
    ):
        return None
    if out is not None and (
        out.shape != k.shape or out.dtype != k.dtype or not out.is_contiguous()
    ):
        return None
    lib = get_moe_kda_lib()
    if lib is None:
        return None

    assert initial_state is not None and a_log is not None and g_bias is not None
    assert lower_bound is not None

    B, T, H, _K = k.shape
    HV = v.shape[2]
    V = v.shape[-1]
    N = B if cu_seqlens is None else (len(cu_seqlens) - 1)

    o = torch.empty(k.shape, dtype=k.dtype, device=k.device) if out is None else out
    final_state = (
        initial_state
        if inplace_final_state
        else q.new_empty(T, HV, V, 128, dtype=initial_state.dtype)
    )

    a_log_c = a_log.reshape(-1).contiguous()
    g_bias_c = g_bias.reshape(-1).contiguous()
    gb_bf16 = 1 if g_bias_c.dtype == torch.bfloat16 else 0

    if ssm_state_indices is None:
        s_seq, s_tok, idx_ptr, idx_i32 = 1, 1, 0, 1
    elif ssm_state_indices.ndim == 1:
        s_seq, s_tok = ssm_state_indices.stride(0), 0
        idx_ptr = ssm_state_indices.data_ptr()
        idx_i32 = 1 if ssm_state_indices.dtype == torch.int32 else 0
    else:
        s_seq, s_tok = ssm_state_indices.stride()
        idx_ptr = ssm_state_indices.data_ptr()
        idx_i32 = 1 if ssm_state_indices.dtype == torch.int32 else 0

    cu_ptr = cu_seqlens.data_ptr() if cu_seqlens is not None else 0
    cu_i32 = 1 if (cu_seqlens is None or cu_seqlens.dtype == torch.int32) else 0
    acc_ptr = num_accepted_tokens.data_ptr() if num_accepted_tokens is not None else 0
    acc_i32 = (
        1
        if (num_accepted_tokens is None or num_accepted_tokens.dtype == torch.int32)
        else 0
    )

    if N <= 2:
        cfg_id, nt = 0, 0  # HW4xR1_nt0
    elif N <= 4:
        cfg_id, nt = 1, 0  # HW2xR2_nt0
    else:
        cfg_id, nt = 3, 1  # HW2xR4_nt1

    rc = lib.launch_fast_kda_recurrent_k128_v3(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        g.data_ptr(),
        beta.data_ptr(),
        o.data_ptr(),
        initial_state.data_ptr(),
        final_state.data_ptr(),
        cu_ptr,
        cu_i32,
        idx_ptr,
        idx_i32,
        acc_ptr,
        acc_i32,
        a_log_c.data_ptr(),
        g_bias_c.data_ptr(),
        float(scale),
        float(lower_bound),
        N,
        T,
        H,
        HV,
        V,
        initial_state.stride(0),
        final_state.stride(0),
        s_seq,
        s_tok,
        q.stride(1),
        k.stride(1),
        v.stride(1),
        beta.stride(1),
        1,
        1 if inplace_final_state else 0,
        gb_bf16,
        cfg_id,
        nt,
        torch.cuda.current_stream(q.device).cuda_stream,
    )
    return (o, final_state) if rc == 0 else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the native MetaX C550 MoE/KDA shared library."
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help=f"Install the built library to {DEFAULT_SO_PATH}",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    dest = DEFAULT_SO_PATH if args.install else args.out
    so_path = build_moe_kda_so(dest)
    print(f"Built {so_path}")


if __name__ == "__main__":
    main()
