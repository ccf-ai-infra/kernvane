# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from tools import mooncake_pd_store as mcs
from tools.mooncake_pd_store import (
    check_mooncake_runtime,
    estimate_dram_budget_gb,
    local_dram_store,
    master_command,
    parse_size_gb,
    prefill_connector,
    standalone_store_connector,
)


class MooncakePDStoreTest(unittest.TestCase):
    def test_standalone_store_connector(self):
        self.assertEqual(
            standalone_store_connector(),
            {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"},
        )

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
        with self.assertRaises(ValueError):
            local_dram_store(19551, 16, local_buffer_size="bad")

    def test_size_parsing_and_dram_budget(self):
        self.assertAlmostEqual(parse_size_gb("8GB"), 8.0)
        self.assertAlmostEqual(parse_size_gb("512MB"), 0.5)
        self.assertAlmostEqual(parse_size_gb("1TB"), 1024.0)
        self.assertAlmostEqual(
            estimate_dram_budget_gb(32, 8, local_buffer_size="8GB"), 320.0
        )
        with self.assertRaises(ValueError):
            parse_size_gb("0GB")

    def test_master_command_and_runtime_checks(self):
        cmd = master_command(50151, 19003, master_bin="/opt/conda/bin/mooncake_master")
        self.assertEqual(
            cmd,
            [
                "/opt/conda/bin/mooncake_master",
                "-rpc_port=50151",
                "-metrics_port=19003",
                "-eviction_high_watermark_ratio=0.90",
                "-default_kv_lease_ttl=60000",
            ],
        )
        custom_cmd = master_command(
            50151,
            19003,
            default_kv_lease_ttl_ms=120000,
            master_bin="/opt/conda/bin/mooncake_master",
        )
        self.assertIn("-default_kv_lease_ttl=120000", custom_cmd)
        with self.assertRaises(ValueError):
            master_command(80, 19003, master_bin="/bin/true")
        with self.assertRaises(ValueError):
            master_command(
                50151, 19003, default_kv_lease_ttl_ms=500, master_bin="/bin/true"
            )

        with patch.object(mcs.importlib.util, "find_spec", return_value=None):
            with self.assertRaisesRegex(ValueError, "Python package 'mooncake'"):
                check_mooncake_runtime(32, 8)

        with (
            patch.object(mcs.importlib.util, "find_spec", return_value=object()),
            patch.object(
                mcs, "find_mooncake_master", return_value="/bin/mooncake_master"
            ),
            patch.object(mcs, "_host_available_ram_gb", return_value=128.0),
        ):
            with self.assertRaisesRegex(ValueError, "exceeds 90%"):
                check_mooncake_runtime(32, 8)

        with (
            patch.object(mcs.importlib.util, "find_spec", return_value=object()),
            patch.object(
                mcs, "find_mooncake_master", return_value="/bin/mooncake_master"
            ),
            patch.object(mcs, "_host_available_ram_gb", return_value=800.0),
        ):
            info = check_mooncake_runtime(32, 8)
            self.assertEqual(info["master_bin"], "/bin/mooncake_master")
            self.assertAlmostEqual(info["needed_gb"], 320.0)

    def test_cli_generates_standalone_store_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "store.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                mcs.main(
                    [
                        "--mode",
                        "standalone",
                        "--master-port",
                        "50151",
                        "--per-worker-gb",
                        "32",
                        "--out",
                        str(out_path),
                        "--print-kv-transfer-config",
                    ]
                )
            cfg = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg["global_segment_size"], "32GB")
            self.assertEqual(cfg["master_server_address"], "127.0.0.1:50151")
            self.assertEqual(
                json.loads(buf.getvalue().strip()),
                {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"},
            )


if __name__ == "__main__":
    unittest.main()
