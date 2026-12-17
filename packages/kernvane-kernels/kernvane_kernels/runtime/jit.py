# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Recursive SHA-256 source-hash verification and multi-rank-safe mxcc JIT loader."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import logging
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)


def _extract_local_includes(text: str) -> list[str]:
    """Extract quoted ``#include "..."`` paths without relying on stdlib ``re``."""
    includes: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.lstrip()
        if not line.startswith("#"):
            continue
        rest = line[1:].lstrip()
        if not rest.startswith("include"):
            continue
        after = rest[len("include") :].lstrip()
        if not after.startswith('"'):
            continue
        end = after.find('"', 1)
        if end > 1:
            includes.append(after[1:end])
    return includes


def find_mxcc() -> str | None:
    maca_path = os.environ.get("MACA_PATH", "/opt/maca")
    for cand in (
        shutil.which("mxcc"),
        os.path.join(maca_path, "mxgpu_llvm", "bin", "mxcc"),
        os.path.join(maca_path, "bin", "mxcc"),
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def collect_local_sources(
    entry: Path, include_dirs: tuple[Path, ...] = ()
) -> list[Path]:
    """Recursively collect ``entry`` and all local quoted ``#include`` headers."""
    visited: set[Path] = set()
    ordered: list[Path] = []

    def _visit(path: Path) -> None:
        resolved = path.resolve()
        if resolved in visited or not resolved.is_file():
            return
        visited.add(resolved)
        ordered.append(resolved)
        text = resolved.read_text(encoding="utf-8", errors="replace")
        for rel in _extract_local_includes(text):
            for base in (resolved.parent, *include_dirs):
                cand = (base / rel).resolve()
                if cand.is_file():
                    _visit(cand)
                    break

    _visit(entry)
    return ordered


def compute_source_hash(entry: Path, include_dirs: tuple[Path, ...] = ()) -> str:
    h = hashlib.sha256()
    for src in collect_local_sources(entry, include_dirs):
        h.update(src.name.encode("utf-8"))
        h.update(b"\0")
        h.update(src.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def resolve_csrc_root() -> Path:
    """Locate ``csrc/`` inside an installed wheel or a source checkout."""
    pkg_dir = Path(__file__).resolve().parents[1]
    for candidate in (pkg_dir / "csrc", pkg_dir.parent / "csrc"):
        if candidate.is_dir():
            return candidate
    return pkg_dir / "csrc"


def cache_dir() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")))
    root = base / "kernvane-kernels"
    root.mkdir(parents=True, exist_ok=True)
    return root


class KernelLibrary:
    """Manages prebuilt sidecar verification and flock-safe mxcc JIT for one kernel."""

    def __init__(
        self,
        name: str,
        source_path: Path,
        *,
        include_dirs: tuple[Path, ...] = (),
        prebuilt_path: Path | None = None,
        configure_fn: Callable[[ctypes.CDLL], ctypes.CDLL] | None = None,
    ) -> None:
        self.name = name
        self.source_path = source_path
        self.include_dirs = include_dirs
        self.prebuilt_path = prebuilt_path
        self.configure_fn = configure_fn
        self._lib: ctypes.CDLL | None = None
        self._tried: bool = False

    def build(self, dest: Path | None = None) -> Path:
        mxcc = find_mxcc()
        if mxcc is None:
            raise RuntimeError(
                "mxcc not found; set MACA_PATH or install prebuilt wheel"
            )
        src_hash = compute_source_hash(self.source_path, self.include_dirs)
        if dest is None:
            dest = cache_dir() / f"libkk_{self.name}_{src_hash}.so"
        dest.parent.mkdir(parents=True, exist_ok=True)
        sidecar = dest.with_suffix(dest.suffix + ".sha256")
        lock_path = dest.with_suffix(".lock")

        with open(lock_path, "w", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                if (
                    dest.is_file()
                    and sidecar.is_file()
                    and sidecar.read_text(encoding="utf-8").strip() == src_hash
                ):
                    return dest
                tmp_so = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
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
                    *(f"-I{d}" for d in self.include_dirs),
                    str(self.source_path),
                    "-o",
                    str(tmp_so),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    tmp_so.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"mxcc failed for {self.name} (rc={proc.returncode}): "
                        f"{proc.stderr[-1000:]}"
                    )
                os.replace(tmp_so, dest)
                sidecar.write_text(src_hash + "\n", encoding="utf-8")
                return dest
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    def load(self) -> ctypes.CDLL | None:
        if self._tried:
            return self._lib
        self._tried = True
        src_hash = (
            compute_source_hash(self.source_path, self.include_dirs)
            if self.source_path.is_file()
            else None
        )
        if self.prebuilt_path and self.prebuilt_path.is_file():
            sidecar = self.prebuilt_path.with_suffix(
                self.prebuilt_path.suffix + ".sha256"
            )
            if src_hash is None or (
                sidecar.is_file()
                and sidecar.read_text(encoding="utf-8").strip() == src_hash
            ):
                lib = ctypes.CDLL(str(self.prebuilt_path))
                self._lib = self.configure_fn(lib) if self.configure_fn else lib
                return self._lib
        if find_mxcc() is not None and self.source_path.is_file():
            try:
                so = self.build(None)
                lib = ctypes.CDLL(str(so))
                self._lib = self.configure_fn(lib) if self.configure_fn else lib
                return self._lib
            except Exception as exc:
                logger.warning("Failed to JIT-build %s: %s", self.name, exc)
        return None
