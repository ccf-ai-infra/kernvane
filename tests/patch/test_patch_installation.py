# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import importlib
import sys
from pathlib import Path

import pytest

import vllm_metax.patch.bugfix  # noqa: F401
import vllm_metax.patch.enhancement  # noqa: F401


PATCH_ROOT = Path(__file__).parents[2] / "vllm_metax" / "patch"
PATCH_MODULES = sorted(
    "vllm_metax." + ".".join(path.relative_to(PATCH_ROOT.parent).with_suffix("").parts)
    for path in PATCH_ROOT.rglob("*.py")
    if path.name != "__init__.py" and "template" not in path.parts
)


@pytest.mark.parametrize("module_name", PATCH_MODULES)
def test_every_plugin_patch_module_is_activated(module_name):
    assert module_name in sys.modules


def test_device_allocator_submodule_is_redirected_to_plugin():
    import vllm.device_allocator.cumem as upstream_module
    import vllm_metax.device_allocator.cumem as plugin_module

    assert upstream_module is plugin_module


def test_distributed_pynccl_wrapper_is_replaced_by_plugin():
    module = importlib.import_module(
        "vllm.distributed.device_communicators.pynccl_wrapper"
    )
    assert module.NCCLLibrary.__module__.startswith("vllm_metax.")


def test_nccl_library_discovery_uses_mccl_resolver():
    import inspect

    import vllm.utils.nccl as target

    src = inspect.getsource(target.find_nccl_library)
    assert "find_mccl_library" in src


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
