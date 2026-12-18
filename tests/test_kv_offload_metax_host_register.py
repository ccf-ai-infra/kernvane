# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for MetaX MACA host_register fallback and SharedOffloadRegion shm cleanup."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
HOST_REG_PATH = (
    REPO_ROOT / "engine" / "vllm" / "v1" / "kv_offload" / "cpu" / "host_register.py"
)


def _load_host_register_module():
    """Load host_register.py directly without requiring full vLLM/CUDA import."""
    fake_vllm = types.ModuleType("vllm")
    fake_dist = types.ModuleType("vllm.distributed")
    fake_dc = types.ModuleType("vllm.distributed.device_communicators")
    fake_cw = types.ModuleType("vllm.distributed.device_communicators.cuda_wrapper")
    fake_logger_mod = types.ModuleType("vllm.logger")
    fake_platforms = types.ModuleType("vllm.platforms")
    fake_torch = types.ModuleType("torch")

    class _DummyCudaRT:
        def __init__(self):
            raise AssertionError("libcudart is not loaded")

    class _DummyPlatform:
        device_name = "MetaX"

        @staticmethod
        def is_cuda_alike() -> bool:
            return True

        @staticmethod
        def is_xpu() -> bool:
            return False

    fake_cw.CudaRTLibrary = _DummyCudaRT
    fake_logger_mod.init_logger = lambda _name: MagicMock()
    fake_platforms.current_platform = _DummyPlatform()

    stubs = {
        "torch": fake_torch,
        "vllm": fake_vllm,
        "vllm.distributed": fake_dist,
        "vllm.distributed.device_communicators": fake_dc,
        "vllm.distributed.device_communicators.cuda_wrapper": fake_cw,
        "vllm.logger": fake_logger_mod,
        "vllm.platforms": fake_platforms,
    }
    spec = importlib.util.spec_from_file_location(
        "_test_host_register_mod", HOST_REG_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(mod)
    return mod


def test_host_register_falls_back_to_mcruntime():
    mod = _load_host_register_module()
    fake_mcrt = MagicMock()
    fake_mcrt.mcHostRegister.return_value = 0
    fake_mcrt.mcHostUnregister.return_value = 0

    with (
        patch.object(mod, "_load_cudart", return_value=None),
        patch.object(mod, "_load_mcruntime", return_value=fake_mcrt),
    ):
        assert mod.host_register(0x1000, 4096) is True
        assert fake_mcrt.mcHostRegister.call_count == 1
        mod.host_unregister(0x1000)
        assert fake_mcrt.mcHostUnregister.call_count == 1


def test_host_register_mcruntime_nonzero_returns_false():
    mod = _load_host_register_module()
    fake_mcrt = MagicMock()
    fake_mcrt.mcHostRegister.return_value = 11

    with (
        patch.object(mod, "_load_cudart", return_value=None),
        patch.object(mod, "_load_mcruntime", return_value=fake_mcrt),
    ):
        assert mod.host_register(0x2000, 8192) is False
        assert mod.logger.warning.called


def test_host_register_no_runtime_warns_and_returns_false():
    mod = _load_host_register_module()
    with (
        patch.object(mod, "_load_cudart", return_value=None),
        patch.object(mod, "_load_mcruntime", return_value=None),
    ):
        assert mod.host_register(0x3000, 4096) is False
        assert mod.logger.warning.called
