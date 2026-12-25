# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unified build and source-hash freshness verification for MetaX C550 native ops.

Shared hash/freshness helpers and migrated P1a decode/MoE-KDA/paged-MQA targets
now live in ``kernvane_kernels.runtime.c550_build``; this module re-exports them
and retains the remaining prefill/masked-MHA build targets until P1b completes.

Usage::

    python -m vllm_metax.ops._build --all --install
    python -m vllm_metax.ops._build --decode --install
    python -m vllm_metax.ops._build --moe-kda --install
"""

from __future__ import annotations

import argparse
import fcntl
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vllm_metax.ops._kernvane_kernels import load_kernvane_submodule

_c550_build = load_kernvane_submodule("kernvane_kernels.runtime.c550_build")

logger = logging.getLogger(__name__)

OPS_DIR = Path(__file__).resolve().parent
CSRC_DIR = OPS_DIR / "csrc"

# Migrated P1a kernel sources (canonical home: packages/kernvane-kernels/csrc/)
DECODE_OPS_CSRC: Path = _c550_build.DECODE_OPS_CSRC
DECODE_OPS_DEFAULT_SO: Path = _c550_build.DECODE_OPS_DEFAULT_SO
MOE_KDA_CSRC: Path = _c550_build.MOE_KDA_CSRC
MOE_KDA_DEFAULT_SO: Path = _c550_build.MOE_KDA_DEFAULT_SO
PAGED_MQA_CSRC: Path = _c550_build.PAGED_MQA_CSRC
PAGED_MQA_DEFAULT_SO: Path = _c550_build.PAGED_MQA_DEFAULT_SO

# Remaining P1b kernel sources (still under vllm_metax/ops/csrc/ until P1b)
PREFILL_OPS_CSRC = CSRC_DIR / "c550_prefill_ops.cu"
PREFILL_OPS_DEFAULT_SO = OPS_DIR / "_c550_prefill_ops.so"
MASKED_MHA_CSRC = CSRC_DIR / "attention" / "mla" / "masked_mha_ctk64.cu"


def collect_local_includes(src_path: Path) -> list[Path]:
    """Return ``src_path`` and all recursively included local ``"..."`` headers."""
    return _c550_build.collect_local_includes(src_path, extra_include_dirs=(CSRC_DIR,))


def expand_sources(sources: Sequence[Path]) -> list[Path]:
    """Expand ``sources`` with all local header dependencies in stable order."""
    return _c550_build.expand_sources(sources, extra_include_dirs=(CSRC_DIR,))


def compute_sources_sha256(sources: Sequence[Path], *, length: int = 16) -> str:
    """Compute a deterministic SHA-256 digest across ``sources`` and local headers."""
    return _c550_build.compute_sources_sha256(
        sources, length=length, extra_include_dirs=(CSRC_DIR,)
    )


def sidecar_hash_path(so_path: Path) -> Path:
    """Return the sidecar ``.sha256`` path for a compiled ``.so``."""
    return _c550_build.sidecar_hash_path(so_path)


def write_sidecar_hash(so_path: Path, src_hash: str) -> Path:
    """Atomically write ``src_hash`` next to ``so_path``."""
    return _c550_build.write_sidecar_hash(so_path, src_hash)


def check_prebuilt_so_freshness(
    so_path: Path,
    sources: Sequence[Path],
) -> tuple[bool, str]:
    """Check whether ``so_path`` matches ``sources`` (and included headers)."""
    return _c550_build.check_prebuilt_so_freshness(
        so_path, sources, extra_include_dirs=(CSRC_DIR,)
    )


def get_kernvane_cache_dir(subdir: str) -> Path:
    """Return a writable per-user cache directory for compiled C550 artifacts."""
    return _c550_build.get_kernvane_cache_dir(subdir)


def build_decode_ops_ext(
    *,
    build_dir: Path | None = None,
    install: bool = False,
    install_dest: Path | None = None,
    ext_name: str = "_c550_decode_ops",
) -> Any:
    """Build ``c550_decode_ops.cu`` via PyTorch C++ extension and write sidecar hash."""
    return _c550_build.build_decode_ops_ext(
        build_dir=build_dir,
        install=install,
        install_dest=install_dest,
        ext_name=ext_name,
    )


_MASKED_MHA_EXT: Any = None


def load_masked_mha_ctk64_ext() -> Any:
    """Load or hash-keyed JIT-build the C550 INT8 Masked MHA CTK64 extension."""
    global _MASKED_MHA_EXT
    if _MASKED_MHA_EXT is not None:
        return _MASKED_MHA_EXT

    import importlib

    for mod_name in (
        "vllm_metax.ops._c550_masked_mha_ctk64",
        "vllm_metax.models.glm5next.metax._sage21_masked_mha_ctk64",
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        mod_file = getattr(mod, "__file__", None)
        if mod_file and MASKED_MHA_CSRC.is_file():
            fresh, reason = check_prebuilt_so_freshness(
                Path(mod_file), [MASKED_MHA_CSRC]
            )
            if not fresh:
                logger.warning(
                    "Skipping stale prebuilt extension %s (%s); rebuilding from %s",
                    mod_file,
                    reason,
                    MASKED_MHA_CSRC,
                )
                continue
        _MASKED_MHA_EXT = mod
        return _MASKED_MHA_EXT

    from torch.utils.cpp_extension import load

    if not MASKED_MHA_CSRC.is_file():
        raise FileNotFoundError(f"Kernel source not found: {MASKED_MHA_CSRC}")

    src_hash = compute_sources_sha256([MASKED_MHA_CSRC])
    build_dir = get_kernvane_cache_dir("masked_mha_ctk64") / src_hash
    build_dir.mkdir(parents=True, exist_ok=True)

    maca_path = os.environ.get("MACA_PATH", "/opt/maca")
    include_paths = [
        path
        for path in (
            str(CSRC_DIR),
            str(_c550_build.CSRC_DIR),
            os.path.join(maca_path, "include"),
            os.path.join(maca_path, "tools", "cu-bridge", "include"),
        )
        if os.path.isdir(path)
    ]

    lock_path = build_dir / "_c550_masked_mha_ctk64.lock"
    with open(lock_path, "w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            _MASKED_MHA_EXT = load(
                name="_c550_masked_mha_ctk64",
                sources=[str(MASKED_MHA_CSRC)],
                build_directory=str(build_dir),
                extra_include_paths=include_paths,
                extra_cuda_cflags=[
                    "-O3",
                    "-std=c++17",
                    "-U__CUDA_NO_HALF_OPERATORS__",
                    "-U__CUDA_NO_HALF_CONVERSIONS__",
                    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                    "-U__CUDA_NO_HALF2_OPERATORS__",
                ],
                verbose=False,
            )
            if getattr(_MASKED_MHA_EXT, "__file__", None):
                write_sidecar_hash(Path(_MASKED_MHA_EXT.__file__), src_hash)
            return _MASKED_MHA_EXT
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build native MetaX C550 operator libraries with SHA-256 sidecars."
    )
    parser.add_argument("--decode", action="store_true", help="Build _c550_decode_ops")
    parser.add_argument(
        "--moe-kda", action="store_true", help="Build _c550_moe_kda_ops"
    )
    parser.add_argument(
        "--paged-mqa", action="store_true", help="Build _c550_int8_paged_mqa"
    )
    parser.add_argument(
        "--prefill", action="store_true", help="Build _c550_prefill_ops"
    )
    parser.add_argument(
        "--kernels",
        action="store_true",
        help="Build installed kernvane-kernels libraries (kda_decode, wave64_radix_topk, int8_paged_mqa)",
    )
    parser.add_argument(
        "--all", action="store_true", help="Build all native C550 libraries"
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Install built .so and .sha256 sidecar into package ops directories",
    )
    args = parser.parse_args()

    any_specific = (
        args.decode or args.moe_kda or args.paged_mqa or args.prefill or args.kernels
    )
    build_decode = args.all or args.decode or (not any_specific)
    build_moe_kda = args.all or args.moe_kda
    build_paged_mqa = args.all or args.paged_mqa
    build_prefill = args.all or args.prefill
    build_kernels = args.all or args.kernels

    if build_decode:
        ext = build_decode_ops_ext(install=args.install)
        print(
            f"Built decode ops: {DECODE_OPS_DEFAULT_SO if args.install else ext.__file__}"
        )
    if build_moe_kda:
        from vllm_metax.ops.c550_moe_kda_ops import (
            DEFAULT_SO_PATH,
            build_moe_kda_so,
        )

        dest = DEFAULT_SO_PATH if args.install else None
        so_path = build_moe_kda_so(dest)
        print(f"Built MoE/KDA ops: {so_path}")
    if build_paged_mqa:
        from vllm_metax.ops.c550_int8_paged_mqa import (
            DEFAULT_SO_PATH as PAGED_MQA_SO_PATH,
            build_int8_paged_mqa_so,
        )

        dest = PAGED_MQA_SO_PATH if args.install else None
        so_path = build_int8_paged_mqa_so(dest)
        print(f"Built INT8 paged MQA ops: {so_path}")
    if build_prefill:
        from vllm_metax.ops.c550_prefill_ops import (
            DEFAULT_SO_PATH as PREFILL_SO_PATH,
            build_prefill_ops_so,
        )

        dest = PREFILL_SO_PATH if args.install else None
        so_path = build_prefill_ops_so(dest)
        print(f"Built C550 prefill ops: {so_path}")
    if build_kernels:
        try:
            from kernvane_kernels.cli import _ALL_OPS as KERNVANE_KERNEL_OPS
        except ImportError:
            if args.kernels:
                raise
            print(
                "Skipped kernvane-kernels (package not installed); "
                "install kernvane_kernels-*.whl to enable fused KDA/TopK ops."
            )
        else:
            for mod in KERNVANE_KERNEL_OPS:
                dest = mod.LIBRARY.prebuilt_path if args.install else None
                so_path = mod.LIBRARY.build(dest)
                print(f"Built kernvane-kernels {mod.OP_NAME}: {so_path}")


if __name__ == "__main__":
    main()
