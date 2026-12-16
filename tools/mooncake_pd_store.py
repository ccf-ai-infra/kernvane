# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Build opt-in, host-local Mooncake DRAM Store configurations for both
disaggregated PD prefillers and standalone single-node TP deployments.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from typing import Any

_SIZE_UNIT_GB = (
    ("PB", 1024.0 * 1024.0),
    ("TB", 1024.0),
    ("GB", 1.0),
    ("MB", 1.0 / 1024.0),
    ("KB", 1.0 / (1024.0 * 1024.0)),
)


def standalone_store_connector() -> dict[str, str]:
    """Return the vLLM ``--kv-transfer-config`` dict for a standalone TP node."""
    return {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"}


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
                standalone_store_connector(),
            ]
        },
    }
    # The multi-connector passes its engine ID to the children.
    # Passing it a second time in the child dictionary is not supported.
    if engine_id is not None:
        configuration["engine_id"] = engine_id
    return configuration


def parse_size_gb(size_str: str) -> float:
    """Parse a human size string such as ``8GB`` or ``512MB`` into gigabytes."""
    cleaned = size_str.strip().upper()
    for suffix, factor in _SIZE_UNIT_GB:
        if cleaned.endswith(suffix):
            num_part = cleaned[: -len(suffix)].strip()
            try:
                value = float(num_part)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid size string: {size_str!r} (expected e.g. '8GB')"
                ) from exc
            if value <= 0:
                raise ValueError(f"Size must be positive: {size_str!r}")
            return value * factor
    raise ValueError(f"Invalid size string: {size_str!r} (expected e.g. '8GB')")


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
    parse_size_gb(local_buffer_size)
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


def estimate_dram_budget_gb(
    per_worker_gb: int,
    tp_size: int,
    *,
    local_buffer_size: str = "8GB",
) -> float:
    """Estimate total host DRAM needed by all TP workers (segments + buffers)."""
    if per_worker_gb < 1:
        raise ValueError("Store memory per worker must be positive")
    if tp_size < 1:
        raise ValueError("tp_size must be positive")
    return (float(per_worker_gb) + parse_size_gb(local_buffer_size)) * tp_size


def find_mooncake_master() -> str | None:
    """Locate the ``mooncake_master`` binary next to Python or on ``PATH``."""
    sibling = Path(sys.executable).resolve().parent / "mooncake_master"
    if sibling.is_file():
        return str(sibling)
    conda_bin = Path(sys.base_prefix) / "bin" / "mooncake_master"
    if conda_bin.is_file():
        return str(conda_bin)
    return shutil.which("mooncake_master")


DEFAULT_KV_LEASE_TTL_MS = 60000


def master_command(
    master_port: int,
    metrics_port: int = 19003,
    *,
    eviction_high_watermark_ratio: float = 0.90,
    default_kv_lease_ttl_ms: int = DEFAULT_KV_LEASE_TTL_MS,
    master_bin: str | None = None,
) -> list[str]:
    """Build the command line for a host-local ``mooncake_master`` process.

    ``default_kv_lease_ttl_ms`` defaults to ``60000`` (60s) rather than
    Mooncake's 10s built-in default so concurrent 250K-512K KV loads do not
    hit ``-707 LEASE_EXPIRED`` while queued behind peer transfers.
    """
    if not 1024 <= master_port <= 65535:
        raise ValueError("Choose an unprivileged Store master port")
    if not 1024 <= metrics_port <= 65535:
        raise ValueError("Choose an unprivileged Store metrics port")
    if not 0.1 <= eviction_high_watermark_ratio <= 0.99:
        raise ValueError("eviction_high_watermark_ratio must be in [0.1, 0.99]")
    if default_kv_lease_ttl_ms < 1000:
        raise ValueError("default_kv_lease_ttl_ms must be at least 1000 ms")
    binary = master_bin or find_mooncake_master()
    if not binary:
        raise ValueError(
            "mooncake_master binary not found; install mooncake-transfer-engine"
        )
    return [
        binary,
        f"-rpc_port={master_port}",
        f"-metrics_port={metrics_port}",
        f"-eviction_high_watermark_ratio={eviction_high_watermark_ratio:.2f}",
        f"-default_kv_lease_ttl={default_kv_lease_ttl_ms}",
    ]


def _host_available_ram_gb() -> float | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return int(parts[1]) / (1024.0 * 1024.0)
    return None


def check_mooncake_runtime(
    per_worker_gb: int,
    tp_size: int = 1,
    *,
    local_buffer_size: str = "8GB",
    require_master: bool = True,
) -> dict[str, Any]:
    """Validate Mooncake Python package, master binary, and host DRAM budget."""
    if importlib.util.find_spec("mooncake") is None:
        raise ValueError(
            "Python package 'mooncake' is not installed in this environment "
            "(install the matching mooncake-transfer-engine wheel first)."
        )
    master_bin = find_mooncake_master()
    if require_master and not master_bin:
        raise ValueError("mooncake_master binary not found on PATH or next to Python.")
    needed_gb = estimate_dram_budget_gb(
        per_worker_gb, tp_size, local_buffer_size=local_buffer_size
    )
    avail_gb = _host_available_ram_gb()
    if avail_gb is not None and needed_gb > avail_gb * 0.90:
        raise ValueError(
            f"Mooncake DRAM budget ({needed_gb:.1f} GB for TP={tp_size}, "
            f"{per_worker_gb}GB segment + {local_buffer_size} buffer per worker) "
            f"exceeds 90% of available host RAM ({avail_gb:.1f} GB)."
        )
    return {
        "master_bin": master_bin,
        "needed_gb": needed_gb,
        "available_gb": avail_gb,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate Mooncake host-local DRAM Store JSON and vLLM flags."
    )
    parser.add_argument(
        "--mode",
        choices=("standalone", "prefill"),
        default="standalone",
        help="Deployment mode: standalone single-node TP or disaggregated prefiller.",
    )
    parser.add_argument("--master-port", type=int, default=50151)
    parser.add_argument("--per-worker-gb", type=int, default=32)
    parser.add_argument("--local-buffer-size", default="8GB")
    parser.add_argument("--protocol", choices=("tcp", "rdma"), default="tcp")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for the Mooncake store JSON file.",
    )
    parser.add_argument(
        "--print-kv-transfer-config",
        action="store_true",
        help="Print the standalone --kv-transfer-config JSON to stdout.",
    )
    args = parser.parse_args(argv)
    store = local_dram_store(
        args.master_port,
        args.per_worker_gb,
        local_buffer_size=args.local_buffer_size,
        protocol=args.protocol,
    )
    rendered = json.dumps(store, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    if args.print_kv_transfer_config:
        if args.mode != "standalone":
            raise ValueError(
                "--print-kv-transfer-config only applies to --mode standalone"
            )
        print(json.dumps(standalone_store_connector()))


if __name__ == "__main__":
    main()
