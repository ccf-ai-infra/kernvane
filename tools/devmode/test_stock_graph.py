# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CPU-only checks: backup identity, isolation and fail-closed transitions."""

from types import SimpleNamespace as NS
import unittest

from stock_graph import StockGraph


class Platform:
    _global_graph_pool = (0, 1)

    def get_global_graph_pool(self):
        return type(self)._global_graph_pool


class Tensor:
    shape = (8, 4096)
    dtype = "bf16"

    def __init__(self, addr):
        self.addr = addr
        self.value = 0

    def stride(self):
        return (4096, 1)

    def data_ptr(self):
        return self.addr

    def untyped_storage(self):
        return self

    def fill_(self, v):
        self.value = v

    def __eq__(self, v):
        return NS(all=lambda: NS(item=lambda: self.value == v))


class Desc:
    def __init__(self, n):
        self.num_tokens = n


def graphs(pool):
    return {Desc(n): NS(pool=lambda: pool) for n in (1, 2, 4, 8)}


class SwitchTests(unittest.TestCase):
    def setUp(self):
        pool = Platform._global_graph_pool = (0, 1)
        self.m = NS(
            pool=pool,
            graphs=graphs(pool),
            hidden_states=Tensor(5),
            _graphs_captured=True,
            is_first_pp_rank=True,
            is_last_pp_rank=True,
            use_breakable_cg=False,
            ubatch_runner=None,
            use_aux_hidden_state_outputs=False,
            aux_hidden_states=[],
            intermediate_tensors=None,
            vllm_config=NS(use_cumem_cudagraph_pool=False),
        )
        self.r = NS(
            cudagraph_manager=self.m,
            model=object(),
            input_buffers=NS(
                input_ids=Tensor(1),
                positions=None,
                query_start_loc=None,
                seq_lens=None,
                is_padding=None,
                dcp_local_seq_lens=None,
            ),
            block_tables=NS(
                slot_mappings=Tensor(2),
                input_block_table_ptrs=Tensor(3),
                input_block_tables=[],
            ),
            kv_caches=[Tensor(4)],
            pcp_manager=None,
            speculator=None,
            adaptive_verification=None,
        )
        self.w = NS(is_locked=lambda: True, _current_workspaces=[Tensor(6)])
        self.counter = NS(num_cudagraph_captured=4)
        self.bank = StockGraph(self.r, self.w, Platform(), self.counter)

    def activate(self, addr=7):
        self.bank.before(self.r, self.w, False)
        self.assertFalse(self.m.graphs)
        self.assertIsNone(self.m.hidden_states)
        self.m.pool = Platform._global_graph_pool = (0, 2)
        self.m.graphs = graphs(self.m.pool)
        self.m.hidden_states = Tensor(addr)
        self.counter.num_cudagraph_captured += 4
        self.bank.after(self.r, self.w, False)

    def test_restore_identical_graph_objects_and_pool(self):
        stock = self.m.graphs
        out = self.m.hidden_states
        for _ in range(3):
            self.activate()
            self.bank.before(self.r, self.w, True)
            self.m.graphs.clear()
            self.m._graphs_captured = False
            called = []
            self.bank.restore(called.append)
            row = self.bank.after(self.r, self.w, True)
            self.assertEqual(called, [(0, 1)])
            self.assertIs(stock, self.m.graphs)
            self.assertIs(out, self.m.hidden_states)
            self.assertEqual(row["captures"], 0)

    def test_output_alias(self):
        with self.assertRaisesRegex(RuntimeError, "aliases"):
            self.activate(5)

    def test_corrupt_output(self):
        self.activate()
        self.bank.output.fill_(1)
        with self.assertRaisesRegex(RuntimeError, "wrote stock"):
            self.bank.before(self.r, self.w, True)

    def test_replaced_kv(self):
        self.r.kv_caches[0] = Tensor(42)
        with self.assertRaisesRegex(RuntimeError, "storage"):
            self.bank.before(self.r, self.w, False)

    def test_replaced_input(self):
        self.r.block_tables.slot_mappings = Tensor(123)
        with self.assertRaisesRegex(RuntimeError, "storage"):
            self.bank.before(self.r, self.w, False)

    def test_invalid_restore(self):
        with self.assertRaisesRegex(RuntimeError, "stale"):
            self.bank.before(self.r, self.w, True)

    def test_new_capture(self):
        self.activate()
        self.counter.num_cudagraph_captured += 1
        with self.assertRaisesRegex(RuntimeError, "unexpected recapture"):
            self.bank.before(self.r, self.w, True)

    def test_unsupported(self):
        self.r.speculator = object()
        with self.assertRaisesRegex(RuntimeError, "unsupported"):
            self.bank.before(self.r, self.w, False)
