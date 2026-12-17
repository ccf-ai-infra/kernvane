# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unified build and source-hash freshness verification for MetaX C550 native ops.

Prevents stale prebuilt ``.so`` files from silently shadowing updated ``.cu`` or
included ``.cuh`` sources by tracking a deterministic SHA-256 digest across each
translation unit and all of its local ``#include "..."`` headers.

Usage::

    python -m vllm_metax.ops._build --all --install
    python -m vllm_metax.ops._build --decode --install
    python -m vllm_metax.ops._build --moe-kda --install
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import logging
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

OPS_DIR = Path(__file__).resolve().parent
CSRC_DIR = OPS_DIR / "csrc"
DECODE_OPS_CSRC = CSRC_DIR / "c550_decode_ops.cu"
DECODE_OPS_DEFAULT_SO = OPS_DIR / "_c550_decode_ops.so"
MOE_KDA_CSRC = CSRC_DIR / "c550_moe_kda_ops.cu"
MOE_KDA_DEFAULT_SO = OPS_DIR / "_c550_moe_kda_ops.so"
PAGED_MQA_CSRC = CSRC_DIR / "c550_int8_paged_mqa.cu"
PAGED_MQA_DEFAULT_SO = OPS_DIR / "_c550_int8_paged_mqa.so"
PREFILL_OPS_CSRC = CSRC_DIR / "c550_prefill_ops.cu"
PREFILL_OPS_DEFAULT_SO = OPS_DIR / "_c550_prefill_ops.so"
MASKED_MHA_CSRC = CSRC_DIR / "attention" / "mla" / "masked_mha_ctk64.cu"


def collect_local_includes(src_path: Path) -> list[Path]:
    """Return ``src_path`` and all recursively included local ``"..."`` headers."""
    visited: set[Path] = set()
    ordered: list[Path] = []

    def _visit(path: Path) -> None:
        resolved = path.resolve()
        if resolved in visited or not resolved.is_file():
            return
        visited.add(resolved)
        ordered.append(resolved)
        text = resolved.read_text(encoding="utf-8", errors="ignore")
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line.startswith("#include"):
                continue
            rest = line[len("#include") :].strip()
            if len(rest) >= 2 and rest[0] == '"':
                end_quote = rest.find('"', 1)
                if end_quote > 1:
                    rel_inc = rest[1:end_quote]
                    for base in (resolved.parent, CSRC_DIR):
                        candidate = (base / rel_inc).resolve()
                        if candidate.is_file():
                            _visit(candidate)
                            break

    _visit(src_path)
    return ordered


def expand_sources(sources: Sequence[Path]) -> list[Path]:
    """Expand ``sources`` with all local header dependencies in stable order."""
    seen: set[Path] = set()
    expanded: list[Path] = []
    for src in sources:
        for path in collect_local_includes(Path(src)):
            if path not in seen:
                seen.add(path)
                expanded.append(path)
    return expanded


def compute_sources_sha256(sources: Sequence[Path], *, length: int = 16) -> str:
    """Compute a deterministic SHA-256 digest across ``sources`` and local headers."""
    hasher = hashlib.sha256()
    expanded = expand_sources(sources)
    for path in expanded:
        try:
            rel = path.relative_to(CSRC_DIR).as_posix()
        except ValueError:
            rel = path.name
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()[:length]


def sidecar_hash_path(so_path: Path) -> Path:
    """Return the sidecar ``.sha256`` path for a compiled ``.so``."""
    return so_path.with_name(f"{so_path.name}.sha256")


def write_sidecar_hash(so_path: Path, src_hash: str) -> Path:
    """Atomically write ``src_hash`` next to ``so_path``."""
    meta_path = sidecar_hash_path(so_path)
    tmp_path = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(f"{src_hash}\n", encoding="utf-8")
    os.replace(tmp_path, meta_path)
    return meta_path


def check_prebuilt_so_freshness(
    so_path: Path,
    sources: Sequence[Path],
) -> tuple[bool, str]:
    """Check whether ``so_path`` matches ``sources`` (and included headers).

    Returns ``(is_fresh, reason)``.
    - If a ``.sha256`` sidecar exists next to ``so_path``, compare digests strictly.
    - If no sidecar exists (legacy prebuilt wheel/deployment), fall back to mtime
      comparison against all expanded source/header files.
    """
    if not so_path.is_file():
        return False, "missing"

    expanded = expand_sources(sources)
    if not expanded:
        return True, "no_sources"

    expected = compute_sources_sha256(expanded)
    meta_path = sidecar_hash_path(so_path)
    if meta_path.is_file():
        recorded = meta_path.read_text(encoding="utf-8").strip()
        if recorded == expected:
            return True, "sidecar_match"
        return False, f"sidecar_mismatch(so={recorded}, src={expected})"

    so_mtime = so_path.stat().st_mtime
    newest_src_mtime = max(p.stat().st_mtime for p in expanded)
    if so_mtime >= newest_src_mtime:
        return True, "mtime_fresh"
    return False, f"mtime_stale(expected_src_hash={expected})"


def get_kernvane_cache_dir(subdir: str) -> Path:
    """Return a writable per-user cache directory for compiled C550 artifacts."""
    root = (
        Path(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")))
        / "kernvane"
        / subdir
    )
    root.mkdir(parents=True, exist_ok=True)
    return root


def build_decode_ops_ext(
    *,
    build_dir: Path | None = None,
    install: bool = False,
    install_dest: Path | None = None,
    ext_name: str = "_c550_decode_ops",
) -> Any:
    """Build ``c550_decode_ops.cu`` via PyTorch C++ extension and write sidecar hash."""
    from torch.utils.cpp_extension import load

    if not DECODE_OPS_CSRC.is_file():
        raise FileNotFoundError(f"Kernel source not found: {DECODE_OPS_CSRC}")

    src_hash = compute_sources_sha256([DECODE_OPS_CSRC])
    if build_dir is None:
        build_dir = get_kernvane_cache_dir("c550_decode") / src_hash
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    lock_path = build_dir / f"{ext_name}.lock"
    with open(lock_path, "w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            ext = load(
                name=ext_name,
                sources=[str(DECODE_OPS_CSRC)],
                extra_include_paths=[str(CSRC_DIR)],
                build_directory=str(build_dir),
                extra_cuda_cflags=["-O3"],
                verbose=False,
            )
            if getattr(ext, "__file__", None):
                write_sidecar_hash(Path(ext.__file__), src_hash)
            if install:
                dest = (
                    Path(install_dest)
                    if install_dest is not None
                    else DECODE_OPS_DEFAULT_SO
                )
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp_dest = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
                shutil.copy2(ext.__file__, tmp_dest)
                os.replace(tmp_dest, dest)
                write_sidecar_hash(dest, src_hash)
            return ext
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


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
