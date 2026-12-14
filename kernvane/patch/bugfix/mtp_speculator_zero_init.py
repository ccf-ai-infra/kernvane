# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Zero-initialize ModelRunner V2 TargetDependentARSpeculator's
#     ``hidden_states`` and ``draft_tokens`` buffers before and after CUDA graph
#     capture (and after dummy runs). On MetaX C550, uninitialized or stale
#     capture-time garbage in these buffers can poison the MTP draft head and
#     cause 0% speculative acceptance rate from startup.
#
# Affected versions: vLLM 0.33.0 (ModelRunner V2 target_dependent_ar).
#
# Remove at: Upstream vLLM zeroes speculator buffers around capture/dummy_run.
# -----------------------------------------------------------------------------

from __future__ import annotations

import functools
import importlib
from typing import Any


def _zero_speculator_buffers(speculator: Any) -> None:
    hs = getattr(speculator, "hidden_states", None)
    if hs is not None and hasattr(hs, "zero_"):
        hs.zero_()
    dt = getattr(speculator, "draft_tokens", None)
    if dt is not None and hasattr(dt, "zero_"):
        dt.zero_()


def apply_mtp_speculator_zero_init_patch() -> bool:
    """Wrap TargetDependentARSpeculator.capture/dummy_run to zero buffers."""
    try:
        mod = importlib.import_module(
            "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator"
        )
    except ImportError:
        return False

    cls = getattr(mod, "TargetDependentARSpeculator", None)
    if cls is None:
        return False

    orig_capture = getattr(cls, "capture", None)
    if orig_capture is not None and not getattr(
        orig_capture, "_kernvane_zero_init_patched", False
    ):

        @functools.wraps(orig_capture)
        def _wrapped_capture(self: Any, *args: Any, **kwargs: Any) -> Any:
            _zero_speculator_buffers(self)
            try:
                return orig_capture(self, *args, **kwargs)
            finally:
                _zero_speculator_buffers(self)

        _wrapped_capture._kernvane_zero_init_patched = True  # type: ignore[attr-defined]
        cls.capture = _wrapped_capture

    orig_dummy = getattr(cls, "dummy_run", None)
    if orig_dummy is not None and not getattr(
        orig_dummy, "_kernvane_zero_init_patched", False
    ):

        @functools.wraps(orig_dummy)
        def _wrapped_dummy_run(self: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                return orig_dummy(self, *args, **kwargs)
            finally:
                _zero_speculator_buffers(self)

        _wrapped_dummy_run._kernvane_zero_init_patched = True  # type: ignore[attr-defined]
        cls.dummy_run = _wrapped_dummy_run

    return True


apply_mtp_speculator_zero_init_patch()
