# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
import os
import sys

import pytest
import torch

import vllm_metax
import vllm_metax.platform as metax_platform
from vllm_metax.platform import MacaPlatform, MacaPlatformBase, MxsmlMacaPlatform


@pytest.mark.requires_maca
def test_current_platform_is_plugin_platform(platform):
    from vllm.platforms import current_platform

    assert isinstance(current_platform, MacaPlatformBase)
    assert type(current_platform) is MxsmlMacaPlatform
    assert isinstance(current_platform, MacaPlatform)


def test_maca_platform_identity_and_dispatch_contract(platform):
    assert MacaPlatformBase._enum.name == "OOT"
    assert MacaPlatform.device_name == "maca"
    assert MacaPlatform.device_type == "cuda"
    assert MacaPlatform.dispatch_key == "CUDA"
    assert MacaPlatform.ray_device_key == "GPU"
    assert MacaPlatform.dist_backend == "nccl"
    assert MacaPlatform.device_control_env_var == "CUDA_VISIBLE_DEVICES"
    assert platform().is_cuda_alike() is True
    assert platform().is_maca() is True


@pytest.mark.requires_maca
def test_live_device_contract(platform):
    capability = platform.get_device_capability()
    assert capability is not None
    assert capability.major >= 0 and capability.minor >= 0
    assert platform.device_count() == torch.cuda.device_count()
    assert platform.get_device_name(0)
    assert platform.get_device_total_memory(0) > 0


@pytest.mark.requires_maca
def test_source_kernel_import_is_plugin_owned(platform):
    if os.environ.get("USE_PRECOMPILED_KERNEL", "0") != "0":
        pytest.skip("source-kernel provider not selected")

    platform.import_kernels()
    import vllm_metax._C_stable_libtorch as core_extension
    import vllm_metax._moe_C_stable_libtorch as moe_extension

    assert "vllm_metax" in core_extension.__file__
    assert "vllm_metax" in moe_extension.__file__
    assert "mcoplib" not in core_extension.__file__
    assert "mcoplib" not in moe_extension.__file__
    assert not [name for name in sys.modules if name == "mcoplib" or name.startswith("mcoplib.")]


def test_attention_backend_priority_contract():
    assert [backend.name for backend in metax_platform._get_backend_priorities(True, None)] == [
        "FLASHMLA",
        "TRITON_MLA",
        "FLASHMLA_SPARSE",
    ]
    assert [backend.name for backend in metax_platform._get_backend_priorities(False, None)] == [
        "FLASH_ATTN",
        "TRITON_ATTN",
        "FLASHINFER",
        "FLEX_ATTENTION",
        "TURBOQUANT",
    ]


def test_vision_attention_backend_policy(platform):
    assert [backend.name for backend in platform.get_supported_vit_attn_backends()] == [
        "FLASH_ATTN",
        "TORCH_SDPA",
    ]
    assert platform.get_vit_attn_backend(64, torch.float16).name == "FLASH_ATTN"
    assert platform.get_vit_attn_backend(72, torch.float16).name == "TORCH_SDPA"


def test_platform_native_feature_contract(platform):
    instance = platform()
    assert instance.is_sleep_mode_available()
    assert instance.is_cumem_allocator_available()
    assert instance.opaque_attention_op()
    assert instance.support_hybrid_kv_cache()
    assert instance.support_static_graph_mode()
    assert instance.use_custom_op_collectives()
    assert instance.use_custom_allreduce() is False
    assert instance.get_punica_wrapper().endswith("PunicaWrapperGPU")
    assert instance.get_device_communicator_cls().startswith("vllm_metax.")


def test_quantization_capability_gating(platform):
    supports_fp8 = platform.supports_fp8()
    if not supports_fp8:
        with pytest.raises(ValueError, match="FP8 support"):
            platform.verify_quantization("fp8")
    else:
        platform.verify_quantization("fp8")


def test_environment_validation_accepts_plugin_variables(monkeypatch):
    monkeypatch.setenv("VLLM_METAX_ENABLE_MRV2_HWQ_BALANCING", "1")
    monkeypatch.setenv("VLLM_METAX_ALLOW_PIECEWISE_CUDAGRAPH_WITH_ASYNC", "1")
    monkeypatch.delenv("VLLM_USE_V1", raising=False)
    MacaPlatform.validate_environ(hard_fail=True)


def test_pre_register_preserves_async_scheduling_auto_default():
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser()
    parser.add_argument(
        "--async-scheduling",
        action="store_true",
        default=None,
    )
    parser.add_argument(
        "--no-async-scheduling",
        action="store_false",
        dest="async_scheduling",
    )

    MacaPlatform.pre_register_and_update(parser)

    assert parser.parse_args([]).async_scheduling is None
    assert parser.parse_args(["--async-scheduling"]).async_scheduling is True
    assert parser.parse_args(["--no-async-scheduling"]).async_scheduling is False


@pytest.mark.parametrize(
    (
        "initial_mode_name",
        "async_scheduling",
        "allow_override",
        "expected_mode_name",
        "expected_sizes",
        "expected_max_size",
    ),
    [
        ("FULL_AND_PIECEWISE", True, None, "FULL_DECODE_ONLY", [1, 2, 4], 4),
        ("PIECEWISE", True, None, "NONE", [], 0),
        ("FULL_DECODE_ONLY", True, None, "FULL_DECODE_ONLY", [1, 2, 4], 4),
        ("FULL", True, None, "FULL", [1, 2, 4], 4),
        ("NONE", True, None, "NONE", [], 0),
        ("FULL_AND_PIECEWISE", False, None, "FULL_AND_PIECEWISE", [1, 2, 4], 4),
        ("PIECEWISE", False, None, "PIECEWISE", [1, 2, 4], 4),
        ("FULL_AND_PIECEWISE", True, "1", "FULL_AND_PIECEWISE", [1, 2, 4], 4),
        ("PIECEWISE", True, "1", "PIECEWISE", [1, 2, 4], 4),
    ],
)
def test_check_and_update_config_disables_piecewise_cudagraph_under_async(
    monkeypatch,
    initial_mode_name,
    async_scheduling,
    allow_override,
    expected_mode_name,
    expected_sizes,
    expected_max_size,
):
    from types import SimpleNamespace

    from vllm.config.compilation import CUDAGraphMode

    if allow_override is None:
        monkeypatch.delenv(
            "VLLM_METAX_ALLOW_PIECEWISE_CUDAGRAPH_WITH_ASYNC", raising=False
        )
    else:
        monkeypatch.setenv(
            "VLLM_METAX_ALLOW_PIECEWISE_CUDAGRAPH_WITH_ASYNC", allow_override
        )

    initial_mode = CUDAGraphMode[initial_mode_name]
    expected_mode = CUDAGraphMode[expected_mode_name]
    initial_sizes = [] if initial_mode == CUDAGraphMode.NONE else [1, 2, 4]
    initial_max_size = 0 if initial_mode == CUDAGraphMode.NONE else 4

    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            data_parallel_size=1,
            worker_cls="vllm.v1.worker.gpu_worker.Worker",
        ),
        compilation_config=SimpleNamespace(
            _attention_ops=[],
            cudagraph_mode=initial_mode,
            cudagraph_capture_sizes=list(initial_sizes),
            max_cudagraph_capture_size=initial_max_size,
        ),
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        model_config=None,
        attention_config=None,
        kernel_config=None,
        additional_config={},
    )

    MacaPlatform.check_and_update_config(vllm_config)

    assert vllm_config.compilation_config.cudagraph_mode == expected_mode
    assert vllm_config.compilation_config.cudagraph_capture_sizes == expected_sizes
    assert (
        vllm_config.compilation_config.max_cudagraph_capture_size == expected_max_size
    )


def test_flash_attn_mm_prefix_staging_buffer_disables_pin_memory_for_mrv2():
    from pathlib import Path

    flash_attn_src = (
        Path(__file__).resolve().parents[1]
        / "vllm_metax"
        / "v1"
        / "attention"
        / "backends"
        / "flash_attn.py"
    ).read_text(encoding="utf-8")
    assert (
        "mm_prefix_pin_memory = not vllm_config.use_v2_model_runner and PIN_MEMORY"
        in flash_attn_src
    )
    assert "pin_memory=mm_prefix_pin_memory" in flash_attn_src
