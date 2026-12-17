# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Expose the shared patch decorator for remaining legacy MetaX runtime
#     compatibility modules.
#
# POLICY (enforced by tools/pre_commit/check_no_new_monkey_patches.py and
# tests/test_no_new_monkey_patches.py):
#     Do NOT add new monkey patches under ``vllm_metax/patch/`` targeting
#     ``engine/vllm/``. Since ``engine/vllm/`` is maintained in-tree, edit
#     ``engine/vllm/`` directly and place native kernels in ``vllm_metax/ops/``
#     with explicit call sites. Legacy entries here are being migrated out
#     incrementally (ratchet-only).
# -----------------------------------------------------------------------------

from .utils import patch

__all__ = [
    "patch",
]
