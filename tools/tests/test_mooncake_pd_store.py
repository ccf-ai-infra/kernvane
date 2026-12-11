# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import unittest

from tools.mooncake_pd_store import local_dram_store, prefill_connector


class MooncakePDStoreTest(unittest.TestCase):
    def test_producer_preserves_transport_and_inherits_parent_id(self):
        direct = {
            "kv_connector": "MooncakeConnector",
            "kv_role": "kv_producer",
            "engine_id": "original-peer",
            "kv_connector_extra_config": {"mooncake_protocol": "maca"},
        }
        joined = prefill_connector(direct)
        self.assertEqual(joined["engine_id"], direct["engine_id"])
        self.assertEqual(joined["kv_connector"], "MultiConnector")
        self.assertEqual(joined["kv_role"], "kv_producer")
        p2p, store = joined["kv_connector_extra_config"]["connectors"]
        self.assertNotIn("engine_id", p2p)
        self.assertIn("engine_id", direct)
        self.assertEqual(p2p["kv_connector"], "MooncakeConnector")
        self.assertEqual(
            p2p["kv_connector_extra_config"], direct["kv_connector_extra_config"]
        )
        self.assertEqual(
            store, {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"}
        )

    def test_default_engine_id_is_not_overwritten(self):
        config = prefill_connector(
            {"kv_connector": "MooncakeConnector", "kv_role": "kv_producer"}
        )
        self.assertNotIn("engine_id", config)

    def test_consumer_not_wrapped(self):
        with self.assertRaises(ValueError):
            prefill_connector(
                {"kv_connector": "MooncakeConnector", "kv_role": "kv_consumer"}
            )

    def test_local_dram_only(self):
        store = local_dram_store(19551, 16)
        self.assertEqual(store["master_server_address"], "127.0.0.1:19551")
        self.assertEqual(store["global_segment_size"], "16GB")
        self.assertEqual(store["local_buffer_size"], "8GB")
        self.assertEqual(store["protocol"], "tcp")
        self.assertFalse(store["enable_offload"])
        rdma_store = local_dram_store(
            19551, 64, local_buffer_size="4GB", protocol="rdma"
        )
        self.assertEqual(rdma_store["local_buffer_size"], "4GB")
        self.assertEqual(rdma_store["protocol"], "rdma")
        with self.assertRaises(ValueError):
            local_dram_store(80, 16)
        with self.assertRaises(ValueError):
            local_dram_store(19551, 0)
        with self.assertRaises(ValueError):
            local_dram_store(19551, 16, protocol="invalid")


if __name__ == "__main__":
    unittest.main()
