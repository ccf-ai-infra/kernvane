# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_convert_req_index_to_global_index,
)
from kernvane.models.glm5next.metax.ops.kpool_compress import (
    expand_pools_and_append_tail,
)
from kernvane.models.glm5next.metax.ops.kpool_paged_decode import (
    expand_kpool4_to_paged_decode,
)
from kernvane.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseImpl

pytestmark = pytest.mark.skipif(
    not current_platform.is_maca() or not torch.cuda.is_available(),
    reason="requires the MetaX Triton GPU target",
)


@pytest.mark.parametrize("block_size", [256, 1280])
@pytest.mark.parametrize("rows", [1, 3, 8])
def test_paged_decode_graph(block_size: int, rows: int) -> None:
    num_pools, out_cols, num_pages = 512, 2176, 271
    width = 64
    storage = torch.full((rows, width + 5), -99, device="cuda", dtype=torch.int32)
    table = storage[:, :width]
    ids = torch.arange(rows, dtype=torch.int32, device="cuda")
    ends = torch.arange(rows + 1, dtype=torch.int32, device="cuda")
    pools = torch.empty((rows, num_pools), dtype=torch.int32, device="cuda")
    positions = torch.empty(rows, dtype=torch.int64, device="cuda")
    logical = torch.empty((rows, out_cols), dtype=torch.int32, device="cuda")
    paged = torch.empty_like(logical)

    def change(version: int) -> None:
        i = torch.arange(num_pools, device="cuda", dtype=torch.int32)
        positions.copy_(block_size * (3 + ids) + (ids + version) % 4 - 1)
        arange = torch.arange(width, device="cuda") + ids[:, None] * 37
        table.copy_((arange * (17 + version) + 7 - version) % num_pages)
        row_pools = (i * 5 + ids[:, None] * 83 + 13 * version) % (
            (positions.to(torch.int32) + 1)[:, None] // 4
        )
        pools.copy_(torch.where(i % 11 == 7, -1, row_pools))
        # Interior holes, page boundaries, an out-of-table selection and a
        # changing graph padding boundary. Padded rows retain stale positions.
        pools[:, :3] = torch.tensor(
            [block_size // 4 - 1, block_size // 4, width * block_size // 4],
            dtype=torch.int32,
            device="cuda",
        )
        if version == 2:
            table[:, 0] = num_pages
        ids.copy_(
            torch.arange(rows, device="cuda", dtype=torch.int32).roll(version % rows)
        )
        ends[-1] = rows - (version % 2)

    def fused() -> None:
        expand_kpool4_to_paged_decode(
            pools,
            positions,
            ids,
            ends,
            table,
            logical,
            paged,
            block_size=block_size,
            num_cache_blocks=num_pages,
        )

    def check_results() -> None:
        raw = expand_pools_and_append_tail(pools, (positions + 1).to(torch.int32), 4)
        expected = torch.full_like(logical, -1)
        expected[:, : raw.shape[1]] = raw
        expected_slots = triton_convert_req_index_to_global_index(
            ids, table, expected, BLOCK_SIZE=block_size, NUM_TOPK_TOKENS=out_cols
        )
        pad = torch.arange(rows, device="cuda") >= ends[-1]
        expected_slots.masked_fill_(
            pad[:, None] | (expected_slots >= num_pages * block_size), -1
        )
        torch.testing.assert_close(logical, expected, rtol=0, atol=0)
        torch.testing.assert_close(paged, expected_slots, rtol=0, atol=0)
        assert (storage[:, width:] == -99).all()

    change(0)
    fused()
    check_results()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused()
    for version in (0, 1, 2, 3):
        change(version)
        graph.replay()
        check_results()


@pytest.mark.parametrize("rows", [0, 2, 3, 8])
def test_paged_decode_rejects_other_batch_sizes(rows: int) -> None:
    # The common gate must reject without touching the cache or index group.
    impl = object.__new__(FlashMLASparseImpl)
    impl.enable_kpool_paged_decode = True
    assert impl.kpool_paged_decode_output(None, None, rows, torch.empty(0)) is None
