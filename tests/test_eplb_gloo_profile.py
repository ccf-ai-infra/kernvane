# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.distributed.eplb import rebalance_execute
from vllm.distributed.eplb.eplb_communicator import (
    TorchDistGlooStagedEplbCommunicator,
    TorchDistNcclEplbCommunicator,
)


@pytest.mark.parametrize(
    ("backend", "expected_calls"),
    [(TorchDistGlooStagedEplbCommunicator, 0), (TorchDistNcclEplbCommunicator, 1)],
)
def test_eplb_profile_device_collective(backend, expected_calls):
    group = MagicMock()
    group.size.return_value = 2
    group.rank.return_value = 0
    placement = torch.arange(4).view(1, 4)
    weight = torch.ones(2, 4, dtype=torch.int8)
    with (
        patch.object(backend, "_log_initialized"),
        patch.object(torch.distributed, "barrier") as barrier,
        patch.object(rebalance_execute, "all_gather") as gather,
    ):
        rebalance_execute.rearrange_expert_weights_inplace(
            placement, placement, [[weight]], [], group, backend(group), is_profile=True
        )
    assert gather.call_count == barrier.call_count == expected_calls
