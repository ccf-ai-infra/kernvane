# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Extra invariants for the isolated TP worker; never load into a serving engine."""

import gc
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from live_graph import STOCK, check_mode, non_null_cache, require


MIB = 1 << 20


def memory():
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {
        "allocated": torch.cuda.memory_allocated(),
        "reserved": torch.cuda.memory_reserved(),
        "peak": torch.cuda.max_memory_allocated(),
        "free": free,
        "used": total - free,
        "rss": int(Path("/proc/self/status").read_text().split("VmRSS:")[1].split()[0])
        * 1024,
    }


def byte_view(param, full):
    require(param.is_contiguous(), "noncontiguous weight is not supported")
    flat = param.detach().view(torch.uint8).flatten()
    if full:
        return flat
    return flat[:: max(1, flat.numel() // 256)]


@contextmanager
def capture_gc(keep_static, envs):
    """Only for the isolated, drained, single-rank V2 process.

    The normal V2 context unfreezes *all* objects, including the static
    generation frozen by GPUWorker after warmup. For this one call, own the
    GC guard ourselves. Never allow automatic collection while capturing.
    No candidate objects are added to the frozen generation in static mode.
    """
    if not keep_static:
        gc.freeze()
        try:
            yield
        finally:
            if gc.get_freeze_count():
                gc.unfreeze()
        return
    flag = "VLLM_ENABLE_CUDAGRAPH_GC"
    require(not getattr(envs, flag), "unexpected V2 GC state")
    enabled = gc.isenabled()
    local = flag in vars(envs)
    gc.disable()
    try:
        # Suppress V2's inner global unfreeze, not the protection against GC.
        # vLLM reads this attribute lazily; do not change the environment.
        setattr(envs, flag, True)
        yield
        require(not gc.isenabled(), "lost GC guard")
    finally:
        if local:
            setattr(envs, flag, False)
        else:
            vars(envs).pop(flag, None)
        try:
            gc.collect()
        finally:
            if enabled:
                gc.enable()


class ResidentGuard:
    """Shared lifetime and audit protocol for one adapter per session."""

    @torch.inference_mode()
    def resident_arm(self, full):
        from vllm import envs

        check_mode(self)
        s = self._dev_graph
        require(s.version == STOCK and not hasattr(s, "mirror"), "already armed")
        require(not envs.VLLM_ENABLE_CUDAGRAPH_GC, "requires default capture GC guard")
        s.keep_static = os.getenv("KERNVANE_DEV_KEEP_STATIC_GC", "0") == "1"
        s.fixed_workspace = os.getenv("KERNVANE_DEV_FIXED_WORKSPACE", "0") == "1"
        frozen = gc.get_freeze_count()
        require(not s.keep_static or frozen > 0, "missing worker GC freeze")
        s.min_free = 4096 * MIB
        before = memory()
        s.full = full
        model = self.get_model()
        size = sum(byte_view(p, full).numel() for p in model.parameters())
        require(before["free"] > size + 4096 * MIB, "insufficient audit headroom")
        s.mirror = {n: byte_view(p, full).clone() for n, p in model.named_parameters()}
        s.anchor = None
        return dict(
            rank=self.rank,
            bytes=size,
            full=full,
            before=before,
            after=memory(),
            keep_static=s.keep_static,
            frozen=frozen,
            fixed_workspace=s.fixed_workspace,
        )

    @torch.inference_mode()
    def resident_switch(self, stage, digest=None):
        from vllm import envs

        s = self._dev_graph
        require(stage in ("check", STOCK) and hasattr(s, "mirror"), "not armed")
        started = time.monotonic()
        with capture_gc(s.keep_static, envs):
            result = self._switch_adapter(stage, digest)
        # Counting the permanent generation may walk the static object
        # list. Check it at startup and after every 20 complete round trips.
        if s.keep_static and stage == STOCK and result["generation"] % 40 == 0:
            sample = time.monotonic()
            result["frozen"] = gc.get_freeze_count()
            result["count_s"] = time.monotonic() - sample
            require(result["frozen"] > 0, "lost static generation")
        result["fixed_workspace"] = s.fixed_workspace
        require(not envs.VLLM_ENABLE_CUDAGRAPH_GC, "GC setting not restored")
        result["elapsed"] = time.monotonic() - started
        return result

    @torch.inference_mode()
    def resident_clean(self):
        s = self._dev_graph
        check_mode(self)
        require(
            s.version == STOCK
            and not s.pending
            and not s.hits.item()
            and self._adapter_clean(s),
            "not at clean stock",
        )
        t0 = time.monotonic()
        # Compare bytes (also detects signed zero and NaN payload changes).
        params = dict(self.get_model().named_parameters())
        require(params.keys() == s.mirror.keys(), "weight names changed")
        for name, ref in s.mirror.items():
            require(
                torch.equal(byte_view(params[name], s.full), ref),
                f"weight changed: {name}",
            )
        t1 = time.monotonic()
        views = non_null_cache(s.runner)
        for view in views:
            view.zero_()
        require(
            torch.stack([(v == 0).all() for v in views]).all().item(), "uncleared KV"
        )
        s.counts.clear()
        t2 = time.monotonic()
        before = memory()
        torch.cuda.empty_cache()
        after = memory()
        if s.anchor is None:
            s.anchor = after
        delta = {
            k: after[k] - s.anchor[k] for k in ("allocated", "reserved", "used", "rss")
        }
        require(
            after["free"] >= 4096 * MIB and max(delta.values()) <= 512 * MIB,
            f"session high-water guard: {delta}",
        )
        return dict(
            rank=self.rank,
            verified=len(params),
            clear_bytes=sum(v.numel() * v.element_size() for v in views),
            weight_s=t1 - t0,
            kv_s=t2 - t1,
            trim_s=time.monotonic() - t2,
            pre_trim=before,
            memory=after,
            delta=delta,
        )
