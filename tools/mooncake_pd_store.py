# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Build an opt-in, host-local Store configuration for a Mooncake PD prefiller."""

from copy import deepcopy
from typing import Any


def prefill_connector(point_to_point: dict[str, Any]) -> dict[str, Any]:
    """Add Store lookups and writes without changing the P-to-D transport."""
    if (
        point_to_point.get("kv_connector") != "MooncakeConnector"
        or point_to_point.get("kv_role") != "kv_producer"
    ):
        raise ValueError("Expected a MooncakeConnector producer")
    prepared = deepcopy(point_to_point)
    engine_id = prepared.pop("engine_id", None)
    configuration: dict[str, Any] = {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "connectors": [
                prepared,
                {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"},
            ]
        },
    }
    # The multi-connector passes its engine ID to the children.
    # Passing it a second time in the child dictionary is not supported.
    if engine_id is not None:
        configuration["engine_id"] = engine_id
    return configuration


def local_dram_store(
    master_port: int,
    per_worker_gb: int,
    *,
    local_buffer_size: str = "8GB",
    protocol: str = "tcp",
) -> dict[str, Any]:
    """Return the embedded CPU-memory Store settings; SSD is not enabled.

    ``local_buffer_size`` defaults to ``8GB`` so 512K-context sub-batch reads
    do not hit Mooncake ``-707`` staging buffer overflows.
    """
    if not 1024 <= master_port <= 65535:
        raise ValueError("Choose an unprivileged Store master port")
    if per_worker_gb < 1:
        raise ValueError("Store memory per worker must be positive")
    if not local_buffer_size:
        raise ValueError("local_buffer_size must be non-empty")
    if protocol not in ("tcp", "rdma"):
        raise ValueError("protocol must be 'tcp' or 'rdma'")
    return {
        "mode": "embedded",
        "metadata_server": "P2PHANDSHAKE",
        "master_server_address": f"127.0.0.1:{master_port}",
        "global_segment_size": f"{per_worker_gb}GB",
        "local_buffer_size": local_buffer_size,
        "protocol": protocol,
        "device_name": "",
        "enable_offload": False,
    }
