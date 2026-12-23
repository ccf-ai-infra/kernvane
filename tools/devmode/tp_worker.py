# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Isolated TP worker with a single active compute binding per trial."""

import os
import time
import torch
from contextlib import contextmanager
from live_graph import State, STOCK, SIZES, check_mode, require
from edit_sites import Binding
from native_sites import LocalCompute
from resident_worker import ResidentGuard


@contextmanager
def compiler_events(kernel):
    """Observe real per-specialization cache decisions, not elapsed-time guesses."""
    from triton import knobs

    events = []
    previous = knobs.compilation.listener

    def listener(**kw):
        if previous is not None:
            previous(**kw)
        if kw["src"].name == kernel:
            events.append(
                dict(
                    key=kw["metadata"]["hash"],
                    hit=kw["cache_hit"],
                    us=kw["times"].total,
                    stages=kw["times"].lowering_stages,
                )
            )

    knobs.compilation.listener = listener
    try:
        yield events
    finally:
        knobs.compilation.listener = previous


class TrialState(State):
    def __init__(self, w):
        super().__init__(w)
        self.impl = self.binding = None
        self.fault = torch.zeros(8, device=self.device, dtype=torch.int32)
        self.capture_evidence = []
        self.ids = {}

    def install(self, active):
        self.binding.install(active)

    def discard(self):
        require(self.binding is None or self.binding.clean(), "not restored")
        self.binding = self.impl = self.pending = None


class TPWorker(ResidentGuard):
    @torch.inference_mode()
    def dev_boot(
        self, tp, capacity=8, limit=64, native=True, retain_stock=True, sites=("rms",)
    ):
        require(
            tp in (4, 8)
            and self.vllm_config.parallel_config.tensor_parallel_size == tp,
            "rank group mismatch",
        )
        from native_artifacts import validate_sites

        require(native and retain_stock, "native retained-graph probes only")
        validate_sites(sites, native, retain_stock)
        self._dev_moe = tuple(sites) == ("moe_sum",)
        if self._dev_moe:
            hf = self.vllm_config.model_config.hf_config
            require(
                hf.model_type == "qwen3_moe"
                and hf.hidden_size == 2048
                and hf.num_experts == 128
                and hf.num_experts_per_tok == 8
                and not self.vllm_config.parallel_config.enable_expert_parallel,
                "requires TP-only Qwen3 MoE 128x8",
            )
        self._dev_graph = s = TrialState(self)
        s.sites = tuple(sites)
        require(
            (s.capture_stream is not None)
            == (os.environ["KERNVANE_DEV_REUSE_CAPTURE_STREAM"] == "1"),
            "wrong flag",
        )
        layer = self.get_model().model.layers[0].input_layernorm
        from native_artifacts import NativeObjects
        from stock_graph import StockGraph
        from vllm.compilation.counter import compilation_counter
        from vllm.platforms import current_platform
        from vllm.v1.worker.workspace import current_workspace_manager

        s.objects = NativeObjects(s.device, capacity, limit, layer.variance_epsilon)
        require(s.capture_stream is not None, "requires native decode probe")
        s.stock_graph = StockGraph(
            s.runner, current_workspace_manager(), current_platform, compilation_counter
        )
        target = s.objects.target
        return dict(
            s.snapshot(self),
            spec=dict(
                target=[target.backend, target.arch, target.warp_size],
                eps=layer.variance_epsilon,
            ),
        )

    @torch.inference_mode()
    def dev_snapshot(self, reset=False):
        s = self._dev_graph
        require(not s.fault.any().item(), "invalid physical block during replay")
        if reset:
            s.hits.zero_()
            s.counts.clear()
        return dict(s.snapshot(self), page_faults=0, revision=s.objects.witness.item())

    def _adapter_clean(self, s):
        return (
            s.impl is None
            and s.binding is None
            and s.manager.capture_stream_override is None
        )

    def edit_prepare(self, digest, site="rms", ticket=None):
        require(
            site in self._dev_graph.sites
            and ticket is not None
            and site == ticket.get("site", "rms"),
            "unexpected compute ticket",
        )
        s = self._dev_graph
        check_mode(self)
        require(
            s.version == STOCK and not s.pending and self._adapter_clean(s),
            "not at stock",
        )
        require(
            s.full and torch.cuda.mem_get_info()[0] >= s.min_free,
            "missing audit or headroom",
        )
        start = time.monotonic()
        objects = []
        with compiler_events("kv_" + site + "_v1") as events:
            try:
                s.impl = s.objects.module(digest, ticket, objects)
                loaded = time.monotonic()
                binding = Binding if site == "rms" else LocalCompute
                s.binding = binding(self, s, site)
                checks = s.binding.validate()
                s.objects.seal(s.impl, objects)
            except ValueError as exc:
                torch.cuda.synchronize()
                s.discard()
                return dict(
                    rank=self.rank,
                    ok=False,
                    digest=digest,
                    kind=type(exc).__name__,
                    reason=str(exc)[:512],
                    events=events,
                )
        torch.cuda.synchronize()
        require(not events and len(objects) == 1, "unexpected in-worker compilation")
        return dict(
            rank=self.rank,
            ok=True,
            digest=digest,
            events=events,
            objects=objects,
            load_s=loaded - start,
            check_jit_s=time.monotonic() - loaded,
            checks=checks,
            count=1,
            site=site,
            scope="model",
        )

    def _switch_adapter(self, stage, digest):
        s = self._dev_graph
        require(s.binding is not None, "no compute binding")

        check_mode(self)
        require(s.impl.__name__ == "_kv_dev_" + digest, "wrong module")
        active = stage == "check"
        version = digest + ":check"
        require(s.version == (STOCK if active else version), "wrong adapter transition")
        key = version if active else STOCK
        s.pending = key, active
        # New specializations during capture do not show up in preflight.
        # Keep the two phases separate in the raw performance evidence.
        with compiler_events("kv_" + s.binding.site + "_v1") as capture_jit:
            result = s.replace(self, key)
        # Dummy captures have null pages. Only real decode replays count.
        s.fault.zero_()
        if active:
            require(s.binding.seen == set(SIZES), "missing full graph")
        else:
            s.discard()
        return dict(result, installed=int(active), capture_jit=capture_jit)

    @torch.inference_mode()
    def dev_prepare(self, key, veto, ticket):
        if self.rank == veto:
            return dict(rank=self.rank, ok=False, reason="negative control")
        prep = self.edit_prepare(key, ticket.get("site", "rms"), ticket)
        if prep["ok"]:
            s = self._dev_graph
            # Attach only to the transient binding or per-trial module. The cached function
            # must never retain a recording closure, Worker, or model.
            target, attr = s.impl, "run"
            orig = getattr(target, attr)

            def record(x, *a):
                stream = torch.cuda.current_stream(s.device)
                s.capture_evidence.append(
                    dict(
                        m=x.shape[0],
                        stream=s.ids.setdefault(stream.cuda_stream, len(s.ids) + 1),
                        matches=(stream == s.capture_stream),
                    )
                )
                result = orig(x, *a)
                if s.binding.site != "rms":
                    s.capture_evidence[-1]["prior_error"] = result
                return result

            setattr(target, attr, record)
        return prep

    def dev_abort(self):
        s = self._dev_graph
        require(s.version == STOCK and not s.pending, "already installed")
        s.discard()
        return s.snapshot(self)

    @torch.inference_mode()
    def dev_swap(self, stage, key):
        s = self._dev_graph
        s.capture_evidence.clear()
        row = self.resident_switch(stage, key)
        require(s.manager.capture_stream_override is None, "leaked override")
        if stage == "check":
            require(
                {a["m"] for a in s.capture_evidence} == {1, 2, 4, 8},
                "missing capture evidence",
            )
            require(
                all(
                    a["matches"] == (s.capture_stream is not None)
                    for a in s.capture_evidence
                ),
                "incorrect capture stream",
            )
        else:
            require(not s.capture_evidence, "candidate called during stock capture")
        s.objects.witness.zero_()
        return dict(row, streams=list(s.capture_evidence))

    def dev_barrier(self):
        torch.cuda.synchronize()
        if self.vllm_config.parallel_config.tensor_parallel_size > 1:
            from vllm.distributed.parallel_state import get_tp_group

            get_tp_group().barrier()
        return dict(rank=self.rank)

    def dev_rss(self, final=False):
        from resident_rss import snap, drain

        s = self._dev_graph
        require(
            s.version == STOCK and self._adapter_clean(s) and not s.pending,
            "dirty memory sample",
        )
        torch.cuda.synchronize()
        return dict(
            rank=self.rank,
            stats=drain() if final else snap(),
            loads=s.objects.loads,
            size=len(s.objects.recent.items),
        )
