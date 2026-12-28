# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Compatibility shim aliasing ``kernvane_kernels.ops.c550_int8_paged_mqa``."""

from __future__ import annotations

import sys
from typing import Any

from vllm_metax.ops._kernvane_kernels import load_kernvane_submodule

_TARGET = load_kernvane_submodule("kernvane_kernels.ops.c550_int8_paged_mqa")


def __getattr__(name: str) -> Any:
    return getattr(_TARGET, name)


sys.modules[__name__] = _TARGET
