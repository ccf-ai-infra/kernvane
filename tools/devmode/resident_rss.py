# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Linux-only snapshots. Values in bytes, never record raw addresses or command lines."""

from pathlib import Path
import ctypes
import sys
import gc
import os
import linecache


class MI(ctypes.Structure):
    _fields_ = [
        (k, ctypes.c_size_t)
        for k in "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()
    ]


libc = ctypes.CDLL(None)
if hasattr(libc, "mallinfo2"):
    libc.mallinfo2.restype = MI


def snap():
    d = {
        "blocks": sys.getallocatedblocks(),
        "modules": len(sys.modules),
        "lines": len(linecache.cache),
        "line_candidates": sum("_kv_dev_" in k for k in linecache.cache),
        "modules_candidates": sum(k.startswith("_kv_dev_") for k in sys.modules),
    }
    for f, ks in (
        ("smaps_rollup", "Rss Pss Private_Clean Private_Dirty Anonymous Swap"),
        ("status", "VmRSS RssAnon RssFile RssShmem VmData"),
    ):
        for line in Path("/proc/self", f).read_text().splitlines():
            k, _, v = line.partition(":")
            if k in ks.split():
                d[k] = int(v.split()[0]) * 1024
    if hasattr(libc, "mallinfo2"):
        st = libc.mallinfo2()
        d.update(
            {k: getattr(st, k) for k in ["uordblks", "fordblks", "hblkhd", "arena"]}
        )
    return d


def drain():
    x = snap()
    n = gc.collect()
    y = snap()
    z = libc.malloc_trim(0) if hasattr(libc, "malloc_trim") else -1
    return dict(
        before=x,
        unreachable=n,
        post_gc=y,
        trim_return=z,
        post_trim=snap(),
        pid=os.getpid(),
    )
