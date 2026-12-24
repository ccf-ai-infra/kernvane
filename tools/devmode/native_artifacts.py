# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""L3: trusted single-host, C550-only native builds in a fresh session directory."""

import ctypes as ct
import hashlib
import os
from pathlib import Path
import regex as re
import subprocess
import time
from types import ModuleType

from collections import OrderedDict

SOURCE = Path(__file__).resolve().with_name("native_rms.cu")
HEADERS = "#include <mcr/mc_runtime.h>\n#include <maca_bfloat16.h>\n"
TARGET = ["maca", 80, 64]


EXTRA_SITES = ("gemm", "attn", "moe_sum")


def validate_sites(sites, native, retain_stock):
    if tuple(sites) == ("rms",):
        return
    if (
        not native
        or not retain_stock
        or not sites
        or len(set(sites)) != len(sites)
        or not set(sites).issubset(EXTRA_SITES)
        or ("moe_sum" in sites and len(sites) != 1)
    ):
        raise ValueError(
            "use --native --retain-stock with dense sites or moe_sum alone"
        )


def source_for(site):
    if site == "rms":
        return SOURCE
    if site not in EXTRA_SITES:
        raise ValueError("unsupported local compute site")
    return SOURCE.with_name("native_" + site + ".cu")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def revision(digest):
    # Positive device-side witness. Full hashes (not this tag) identify artifacts.
    return int(digest[:7], 16) + 1


def read_pinned(src, digest):
    if src.is_symlink() or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid native source")
    data = src.read_bytes()
    if sha(data) != digest:
        raise ValueError("native source changed")
    return data


def variant(template, i):
    if not 1 <= i <= 20:
        raise ValueError("bad variant")
    for tile in ("kWaves", "kUnroll"):
        if tile + " = 4;" in template:
            return template.replace(
                tile + " = 4;", f"{tile} = {1 << ((i - 1) % 4)};"
            ).replace("kShift = 0;", f"kShift = {(i - 1) // 4};")
    return template.replace(
        "kThreads = 256;", f"kThreads = {64 << ((i - 1) % 4)};"
    ).replace("kShift = 1;", f"kShift = {1 + (i - 1) // 4};")


class Recent:
    def __init__(self, capacity):
        if not 1 <= capacity <= 64:
            raise ValueError("expected 1..64 cached variants")
        self.capacity = capacity
        self.items = OrderedDict()

    def get(self, key):
        if key not in self.items:
            return None
        self.items.move_to_end(key)
        return self.items[key]

    def put(self, key, obj):
        self.items[key] = obj
        self.items.move_to_end(key)
        if len(self.items) > self.capacity:
            self.items.popitem(last=False)


class NativeCompiler:
    """One coordinator, fresh CPU process per edit. Only fixed SDK headers are precompiled."""

    def __init__(self, spec, limit=64):
        if spec["target"] != TARGET:
            raise ValueError("unsupported MACA target")
        self.spec = spec
        self.limit = limit
        self.cache = {}
        self.root = SOURCE.parent / "native-build"
        self.root.mkdir(mode=0o700)
        maca = Path(os.getenv("MACA_PATH", "/opt/maca"))
        self.cmd = [
            str(maca / "mxgpu_llvm/bin/mxcc"),
            "-offload-arch=xcore1000",
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-I" + str(maca / "include"),
        ]

    def invoke(self, *args):
        p = subprocess.run(
            [*self.cmd, *args],
            cwd=self.root,
            env=dict(os.environ, MACA_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES=""),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=40,
        )
        if p.returncode or "warning:" in p.stdout:
            raise ValueError("mxcc: " + p.stdout[-1500:])

    def warm(self):
        start = time.monotonic()
        (self.root / "prefix.cu").write_text(HEADERS)
        self.invoke(
            "-x", "maca-header", "-maca-host-only", "-c", "prefix.cu", "-o", "host.pch"
        )
        self.invoke(
            "-x",
            "maca",
            "-maca-device-only",
            "-Xclang",
            "-emit-pch",
            "-c",
            "prefix.cu",
            "-o",
            "device.pch",
        )
        for side in ["host", "device"]:
            with (self.root / (side + ".pch")).open("rb") as f:
                if f.read(4) != b"CPCH":
                    raise ValueError("mxcc did not emit a PCH")
        return dict(backend="mxcc", startup_wait_s=time.monotonic() - start)

    def prepare(self, digest, site="rms"):
        start = time.monotonic()
        source = read_pinned(source_for(site), digest)
        reuse = digest in self.cache
        if not reuse:
            if len(self.cache) >= self.limit:
                raise ValueError("native version budget exhausted: restart the session")
            if any(revision(k) == revision(digest) for k in self.cache):
                raise ValueError("ambiguous native revision")
            (self.root / "input.cu").write_bytes(source)
            # MACA appends .pch itself. Never overwrite or dlclose a live library.
            self.invoke(
                "-x",
                "maca",
                "-shared",
                "-include-host-pch",
                "host",
                "-include-device-pch",
                "device",
                f"-DKV_REV={revision(digest)}",
                "input.cu",
                "-o",
                "pending.so",
            )
            so = self.root / "pending.so"
            binary = sha(so.read_bytes())
            so.rename(self.root / (digest + ".so"))
            self.cache[digest] = dict(
                digest=digest, key=digest, binary=binary, spec=self.spec, site=site
            )
        if self.cache[digest]["site"] != site:
            raise ValueError("cache site mismatch")
        return dict(
            ticket=self.cache[digest], reuse=reuse, elapsed=time.monotonic() - start
        )


class NativeObjects:
    """Keep all mapped DSOs alive until worker exit, not just the hot entries."""

    def __init__(self, device, capacity, limit, eps):
        import torch
        from triton.runtime import driver

        self.device = device
        self.owner = (os.getpid(), device.index)
        self.target = driver.active.get_current_target()
        self.spec = dict(
            target=[self.target.backend, self.target.arch, self.target.warp_size],
            eps=eps,
        )
        if self.spec["target"] != TARGET or "C550" not in torch.cuda.get_device_name(
            device
        ):
            raise ValueError("native probes require C550")
        self.limit = limit
        self.handles = {}
        self.recent = Recent(capacity)
        self.witness = torch.zeros(1, device=device, dtype=torch.int32)

    @property
    def loads(self):
        return len(self.handles)

    def seal(self, module, events):
        if self.witness.item() != revision(events[0]["key"]):
            raise ValueError("wrong native version at preflight")
        self.witness.zero_()

    def module(self, digest, ticket, events):
        import torch

        if self.owner != (os.getpid(), torch.cuda.current_device()):
            raise ValueError("changed native owner")
        if (
            ticket["spec"] != self.spec
            or ticket["digest"] != digest
            or ticket["key"] != digest
        ):
            raise ValueError("native ticket mismatch")
        site = ticket.get("site", "rms")
        read_pinned(source_for(site), digest)
        binary = ticket["binary"]
        path = SOURCE.parent / "native-build" / (digest + ".so")
        if path.is_symlink() or sha(path.read_bytes()) != binary:
            raise ValueError("native binary changed")
        if digest not in self.handles:
            if self.loads >= self.limit:
                raise ValueError("native load limit reached")
            self.handles[digest] = (
                binary,
                ct.CDLL(str(path), mode=os.RTLD_LOCAL | os.RTLD_NOW),
            )
        recorded, lib = self.handles[digest]
        if binary != recorded or lib.kv_revision_v1() != revision(digest):
            raise ValueError("stale native library")
        fn = self.recent.get(digest)
        events.append(
            dict(key=digest, binary=binary, object_hit=fn is not None, loads=self.loads)
        )
        mod = ModuleType("_kv_dev_" + digest)
        mod.__file__ = str(path)
        if site != "rms":
            from native_sites import bind_launch

            mod.run = bind_launch(self, site, lib, digest)
            return mod
        if fn is None:
            fn = lib.kv_rms_v1
            fn.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_float, ct.c_void_p]
            fn.restype = ct.c_int
            self.recent.put(digest, fn)

        def run(x, w, eps, out, hits):
            if not (
                x.shape == out.shape
                and x.ndim == 2
                and x.shape[1] == 4096
                and x.shape[0] in (1, 2, 4, 8)
                and w.shape == (4096,)
                and x.dtype == w.dtype == out.dtype == torch.bfloat16
                and eps == self.spec["eps"]
                and hits.numel() == 1
                and hits.dtype == torch.int32
                and all(
                    t.is_contiguous() and t.device == self.device
                    for t in (x, w, out, hits)
                )
            ):
                raise ValueError("bad native RMS layout")
            stream = torch.cuda.current_stream(self.device).cuda_stream
            err = fn(
                x.data_ptr(),
                w.data_ptr(),
                out.data_ptr(),
                hits.data_ptr(),
                self.witness.data_ptr(),
                x.shape[0],
                eps,
                stream,
            )
            if err:
                raise RuntimeError(f"native RMS launch failed: {err}")

        mod.run = run
        return mod
