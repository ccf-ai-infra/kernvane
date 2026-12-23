# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Retain a single stock FULL decode bundle, never a cache of candidate graphs."""

from hashlib import sha256


def check(ok, msg):
    if not ok:
        raise RuntimeError("stock graph: " + msg)


def storage(t):
    if t is None:
        return None
    return t.data_ptr(), tuple(t.shape), tuple(t.stride()), str(t.dtype)


def pinned_inputs(r, workspace):
    """Shared buffers must stay at the captured addresses on this V2 runner."""
    x, b = r.input_buffers, r.block_tables
    return (
        id(r.model),
        id(x),
        id(b),
        id(workspace),
        tuple(
            storage(t)
            for t in (
                x.input_ids,
                x.positions,
                x.query_start_loc,
                x.seq_lens,
                x.is_padding,
                x.dcp_local_seq_lens,
                b.slot_mappings,
                b.input_block_table_ptrs,
                *b.input_block_tables,
                *r.kv_caches,
                *workspace._current_workspaces,
            )
        ),
    )


def identity(m):
    check(m._graphs_captured and m.hidden_states is not None, "incomplete graph set")
    keys = sorted((d.num_tokens, id(g)) for d, g in m.graphs.items())
    check([n for n, _ in keys] == [1, 2, 4, 8], "invalid batch sizes")
    check(all(g.pool() == m.pool for g in m.graphs.values()), "unexpected graph pool")
    return sha256(repr((keys, m.pool, storage(m.hidden_states))).encode()).hexdigest()


class StockGraph:
    """Single-owner rank, serialized switches. Any failed check aborts the session."""

    def __init__(self, r, workspace, platform, counter):
        m = r.cudagraph_manager
        self._supported(r, m)
        self.m = m
        self.inputs = pinned_inputs(r, workspace)
        self.platform = platform
        self.counter = counter
        self.graphs = m.graphs
        self.pool = m.pool
        self.output = m.hidden_states
        self.key = identity(m)
        self.parked = False
        self.count = counter.num_cudagraph_captured
        self.live = self.key
        check(platform.get_global_graph_pool() == self.pool, "nonstandard global pool")

    @staticmethod
    def _supported(r, m):
        check(
            m.is_first_pp_rank
            and m.is_last_pp_rank
            and not m.use_breakable_cg
            and m.ubatch_runner is None
            and not m.use_aux_hidden_state_outputs
            and not m.aux_hidden_states
            and m.intermediate_tensors is None
            and not m.vllm_config.use_cumem_cudagraph_pool
            and r.pcp_manager is None
            and r.speculator is None
            and r.adaptive_verification is None,
            "unsupported runner or capture mode",
        )

    def verify(self, r, workspace):
        m = self.m
        self._supported(r, m)
        check(
            r.cudagraph_manager is m
            and workspace.is_locked()
            and self.inputs == pinned_inputs(r, workspace),
            "shared storage changed",
        )
        check(self.platform.get_global_graph_pool() == m.pool, "global pool changed")

    def before(self, r, workspace, restore):
        self.verify(r, workspace)
        m = self.m
        check(self.counter.num_cudagraph_captured == self.count, "unexpected recapture")
        check(self.parked == restore and identity(m) == self.live, "stale transition")
        if restore:
            check((self.output == -51).all().item(), "candidate wrote stock output")
            return
        check(
            m.graphs is self.graphs and m.hidden_states is self.output,
            "stock bundle detached",
        )
        # No outstanding requests: poison output before parking and check it
        # only after the entire candidate probe, not during decode.
        self.output.fill_(-51)
        m.graphs = {}
        m.hidden_states = None
        self.parked = True

    def restore(self, set_collective_pool):
        m = self.m
        check(
            self.parked and not m.graphs and not m._graphs_captured,
            "candidate graphs not released",
        )
        m.pool = self.pool
        type(self.platform)._global_graph_pool = self.pool
        set_collective_pool(self.pool)
        m.hidden_states = self.output
        m.graphs = self.graphs
        m._graphs_captured = True
        self.parked = False

    def after(self, r, workspace, restore):
        self.verify(r, workspace)
        m = self.m
        live = identity(m)
        count = self.counter.num_cudagraph_captured
        delta = count - self.count
        check(
            self.parked != restore and delta == (0 if restore else 4),
            "unexpected capture count",
        )
        if restore:
            check(
                live == self.key
                and m.graphs is self.graphs
                and m.hidden_states is self.output,
                "stock bundle changed",
            )
        else:
            check(
                m.pool != self.pool
                and live != self.key
                and m.hidden_states.untyped_storage().data_ptr()
                != self.output.untyped_storage().data_ptr(),
                "candidate aliases stock",
            )
        self.count = count
        self.live = live
        return dict(
            stock_id=self.key,
            active_id=live,
            captures=delta,
            total_captures=count,
            restored=restore,
        )
