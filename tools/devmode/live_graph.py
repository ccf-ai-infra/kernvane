# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Opt-in, one offline Qwen3 engine. No server endpoints, no in-flight reload."""

import gc
import hashlib
import os
import time
from collections import Counter

import torch


SIZES = (1, 2, 4, 8)
SITE = "model.layers.0.mlp"
STOCK = "stock"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def graph_signature(m):
    require(m._graphs_captured and m.pool is not None, "no live graph pool")
    require(
        len(m.graphs) == len(SIZES)
        and sorted(d.num_tokens for d in m.graphs) == list(SIZES)
        and all(d.cg_mode.name == "FULL" for d in m.graphs),
        f"unsupported FULL graph set: {list(m.graphs)}",
    )
    return hashlib.sha256(repr(sorted(map(repr, m.graphs))).encode()).hexdigest()


def check_mode(w):
    c = w.vllm_config
    p = c.parallel_config
    r = w.model_runner
    require(
        getattr(w, "use_v2_model_runner", True)
        and int(c.compilation_config.mode) == 0
        and c.compilation_config.cudagraph_mode.name == "FULL_DECODE_ONLY"
        and not c.cache_config.enable_prefix_caching
        and c.speculative_config is None
        and not c.lora_config
        and not c.kv_transfer_config
        and not p.enable_dbo
        and p.world_size == p.tensor_parallel_size
        and p.data_parallel_size == 1
        and c.model_config.hf_config.model_type
        == ("qwen3_moe" if getattr(w, "_dev_moe", False) else "qwen3")
        and not r.model_state.supports_mm_inputs,
        "requires isolated V2 Qwen3 TP FULL_DECODE_ONLY",
    )
    require(
        r.execute_model_state is None
        and not r.block_tables.redirect_writes_to_null_block,
        "runner has an outstanding step or redirected writes",
    )


def non_null_cache(r):
    blocks = r.kv_cache_config.num_blocks
    require(blocks > 2 and len(r.kv_caches) > 0, "missing KV")
    views = []
    for cache in r.kv_caches:
        axes = [i for i, n in enumerate(cache.shape) if n == blocks]
        require(
            len(axes) == 1 and cache.dtype == torch.bfloat16,
            f"ambiguous KV: {blocks}, {cache.shape}, {cache.dtype}",
        )
        views.append(cache.narrow(axes[0], 1, blocks - 1))
    return views


class State:
    def __init__(self, w):
        check_mode(w)
        self.runner = r = w.model_runner
        self.manager = m = r.cudagraph_manager
        self.signature = graph_signature(m)
        self.layer = w.get_model().get_submodule(SITE)
        if getattr(w, "_dev_moe", False):
            require(
                type(self.layer).__name__ == "Qwen3MoeSparseMoeBlock", "expected MoE"
            )
            self.base = self.layer.experts
        else:
            self.base = self.layer.act_fn
            require(
                type(self.base).__name__ in ("SiluAndMul", "MacaSiluAndMul")
                and not list(self.base.parameters())
                and not list(self.base.buffers()),
                f"stateful or unexpected activation: {type(self.base)}",
            )
        self.device = next(w.get_model().parameters()).device
        self.hits = torch.zeros(1, device=self.device, dtype=torch.int32)
        self.version = STOCK
        self.generation = 0
        self.stock_graph = None
        self.fixed_workspace = False
        # Offline only: all requests drained, one serialized capture per rank.
        self.capture_stream = None
        if os.getenv("KERNVANE_DEV_REUSE_CAPTURE_STREAM", "0") == "1":
            require(
                hasattr(m, "capture_stream_override")
                and m.capture_stream_override is None
                and m.ubatch_runner is None,
                "unsupported stream override",
            )
            self.capture_stream = torch.cuda.Stream(device=self.device)
        self.pending = None
        self.counts = Counter()
        original = m.run_fullgraph

        def replay(desc):
            result = original(desc)
            self.counts[desc.num_tokens] += 1
            return result

        m.run_fullgraph = replay
        non_null_cache(r)

    def snapshot(self, w):
        from vllm.v1.worker.workspace import current_workspace_manager

        torch.cuda.synchronize()
        check_mode(w)
        params = [
            (k, p.data_ptr(), tuple(p.shape), tuple(p.stride()), str(p.dtype))
            for k, p in w.get_model().named_parameters()
        ]
        kv = [
            (t.data_ptr(), tuple(t.shape), tuple(t.stride()))
            for t in self.runner.kv_caches
        ]
        return dict(
            rank=w.rank,
            pid=os.getpid(),
            storage=hashlib.sha256(repr((params, kv)).encode()).hexdigest(),
            n_params=len(params),
            site=type(self.base).__name__,
            kv_shape=kv[0][1],
            kv_blocks=self.runner.kv_cache_config.num_blocks,
            locked=current_workspace_manager().is_locked(),
            version=self.version,
            generation=self.generation,
            signature=graph_signature(self.manager),
            replay=dict(self.counts),
            device_hits=self.hits.item(),
            alloc=torch.cuda.memory_allocated(),
            reserved=torch.cuda.memory_reserved(),
            peak=torch.cuda.max_memory_allocated(),
        )

    def replace(self, w, key):
        from vllm.config import set_current_vllm_config
        from vllm.platforms import current_platform
        from vllm.v1.worker.gpu.eplb_utils import preserve_serving_state
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            lock_workspace,
            unlock_workspace,
        )

        r, m = self.runner, self.manager
        require(
            self.pending
            and self.pending[0] == key
            and self.signature == graph_signature(m),
            "missing prepare or graph set changed",
        )
        _, activation = self.pending
        self.pending = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        # Only the dedicated driver, with drained requests and no APC, may do this.
        guard = non_null_cache(r)
        for view in guard:
            view.fill_(-51)
        torch.cuda.synchronize()
        bank = self.stock_graph
        restore = bank is not None and key == STOCK
        workspace = current_workspace_manager()
        if bank is not None:
            require(
                self.fixed_workspace and workspace.is_locked(), "workspace not fixed"
            )
            bank.before(r, workspace, restore)
        m.release_graphs()
        require(
            not m.graphs and not m._graphs_captured and m.needs_capture(),
            "stale graph map",
        )
        if restore:
            from vllm.distributed.device_communicators.pynccl_allocator import (
                set_graph_pool_id,
            )

            bank.restore(set_graph_pool_id)
        else:
            m.pool = current_platform.graph_pool_handle()
            type(current_platform)._global_graph_pool = m.pool
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        t1 = time.monotonic()
        if self.fixed_workspace:
            require(workspace.is_locked(), "expected locked workspace")
        else:
            unlock_workspace()
        try:
            self.install(activation)
            with (
                set_current_vllm_config(w.vllm_config),
                r.eplb.suppress(),
                preserve_serving_state(r),
            ):
                # A decode-only projection with a fixed workspace cannot
                # affect max-token eager prefill. Keep the runner's per-shape
                # warmups (fresh attention metadata) on every capture.
                if not self.fixed_workspace:
                    r._dummy_run(
                        r.max_num_tokens,
                        is_profile=True,
                        skip_eplb=True,
                        randomize_inputs=w.randomize_dummy_inputs,
                    )
                    torch.cuda.synchronize()
                t2 = time.monotonic()
                if self.capture_stream is not None:
                    require(m.capture_stream_override is None, "stream already set")
                    m.capture_stream_override = self.capture_stream
                try:
                    if not restore:
                        with w._get_cudagraph_capture_context():
                            r.capture_model()
                finally:
                    if self.capture_stream is not None:
                        m.capture_stream_override = None
        finally:
            if not self.fixed_workspace:
                lock_workspace()
        require(
            current_workspace_manager() is workspace and workspace.is_locked(),
            "workspace changed or unlocked",
        )
        torch.cuda.synchronize()
        t3 = time.monotonic()
        require(graph_signature(m) == self.signature, "incomplete recapture")
        require(
            torch.stack([(t == -51).all() for t in guard]).all().item(),
            "non-null KV modified during recapture",
        )
        self.version = key
        self.generation += 1
        self.hits.zero_()
        self.counts.clear()
        return dict(
            self.snapshot(w),
            canary_bytes=sum(t.numel() * t.element_size() for t in guard),
            release_guard_s=t1 - t0,
            warm_s=t2 - t1,
            capture_s=0.0 if restore else t3 - t2,
            bank=bank.after(r, workspace, restore) if bank is not None else None,
            peak_alloc=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )
