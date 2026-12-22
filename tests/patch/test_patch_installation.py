# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import subprocess
import sys
from pathlib import Path

import pytest

import vllm_metax.patch.bugfix  # noqa: F401
import vllm_metax.patch.enhancement  # noqa: F401
from vllm_metax import envs as mx_envs


PATCH_ROOT = Path(__file__).parents[2] / "vllm_metax" / "patch"
PATCH_MODULES = sorted(
    "vllm_metax." + ".".join(path.relative_to(PATCH_ROOT.parent).with_suffix("").parts)
    for path in PATCH_ROOT.rglob("*.py")
    if path.name != "__init__.py" and "template" not in path.parts
)
PERF = "vllm_metax.patch.enhancement.performance"
# Capture registration before another test can select a connector.
STARTUP_MODULES = frozenset(sys.modules)


@pytest.mark.parametrize("module_name", PATCH_MODULES)
def test_plugin_patch_activation_at_startup(module_name):
    expected = True
    if module_name == f"{PERF}.packed_moe_adapter":
        expected = mx_envs.VLLM_METAX_SOURCE_PACKED_MOE
    elif module_name == f"{PERF}.mooncake_early_ready_loader":
        expected = mx_envs.VLLM_METAX_MOONCAKE_EARLY_READY
    elif module_name == f"{PERF}.mooncake_early_ready":
        # Only the loader may run before a Mooncake connector is selected.
        expected = False
    assert (module_name in STARTUP_MODULES) == expected


def test_mooncake_lazy_loader_registration():
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    for lookup in (
        KVConnectorFactory.get_connector_class,
        KVConnectorFactory.get_connector_class_by_name,
    ):
        installed = lookup.__module__ == f"{PERF}.mooncake_early_ready_loader"
        assert installed == mx_envs.VLLM_METAX_MOONCAKE_EARLY_READY


def test_device_allocator_submodule_is_redirected_to_plugin():
    import vllm.device_allocator.cumem as upstream_module
    import vllm_metax.device_allocator.cumem as plugin_module

    assert upstream_module is plugin_module


@pytest.mark.parametrize("first", ["vllm", "vllm_metax"])
def test_mccl_wrapper_import_order(first):
    # A spawned worker can import MCCL before the engine. The parent process
    # has already registered plugins in conftest, masking circular imports.
    code = """
import importlib
import sys

importlib.import_module(sys.argv[1] + ".distributed.device_communicators.pynccl_wrapper")
from vllm.distributed.device_communicators import pynccl_wrapper as engine
from vllm_metax.distributed.device_communicators import pynccl_wrapper as metax

assert engine.NCCLLibrary is metax.MCCLLibrary
assert engine.ncclUniqueId is metax.ncclUniqueId
"""
    subprocess.run([sys.executable, "-c", code, first], check=True, timeout=90)


def test_nccl_library_discovery_uses_mccl_resolver(monkeypatch):
    from vllm.utils.nccl import find_nccl_library

    monkeypatch.setenv("VLLM_MCCL_SO_PATH", "/test/libmccl.so")
    monkeypatch.setenv("VLLM_NCCL_SO_PATH", "/test/libnccl.so")
    assert find_nccl_library() == "/test/libmccl.so"


def test_inlined_core_infra_engine_hooks():
    from typing import get_args

    from vllm.config.attention import IndexerKVDType

    assert "int8" in get_args(IndexerKVDType)


def test_scheduler_schedule_is_plugin_replacement():
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm_metax.patch.enhancement.performance import pp_batch_balance

    assert Scheduler.schedule is pp_batch_balance._schedule_with_pp_balance


def test_speculative_config_override_supports_dict_inheritance_in_tree():
    from vllm.config.speculative import SpeculativeConfig

    composed = SpeculativeConfig.compose_draft_hf_overrides({"num_hidden_layers": 2})
    assert callable(composed)


def test_group_coordinator_disables_all_gather_on_maca():
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.platforms import current_platform

    if current_platform.device_name == "maca":
        assert (
            GroupCoordinator._should_use_all_gather(
                None,
                "x",
                16,
                object(),
                None,  # type: ignore[arg-type]
            )
            is False
        )


def test_lora_kernel_bounds_wrapper_is_installed():
    from vllm.lora.ops.triton_ops import fused_moe_lora_op as upstream
    from vllm_metax.patch.bugfix import fused_moe_lora_expert_bounds as plugin

    assert (
        upstream._run_fused_moe_lora_small_batch
        is plugin._run_fused_moe_lora_small_batch
    )
    assert (
        upstream._fused_moe_lora_small_batch_kernel
        is plugin._fused_moe_lora_small_batch_kernel
    )
