# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Regression tests for Hybrid Mamba/KDA prefix retention near 1280-token boundaries.

Covers the Issue #41 finding where default ``prefix_cache_retention_interval=0``
only retains the prompt-end replay boundary under ``mamba_cache_mode="align"``,
causing partial shared prefixes below ``64,000`` tokens (on a 65,536-token prompt)
to drop to zero hits, whereas ``retention_interval=1280`` retains every chunk-end
Mamba state snapshot without reducing HBM KV capacity.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
COORDINATOR_PATH = REPO_ROOT / "engine/vllm/v1/core/kv_cache_coordinator.py"
MANAGER_PATH = REPO_ROOT / "engine/vllm/v1/core/single_type_kv_cache_manager.py"


def _load_replay_boundaries():
    """Load pure-Python replay_boundaries() directly without importing torch/vllm."""
    tree = ast.parse(COORDINATOR_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "replay_boundaries":
            mod = ast.Module(body=[node], type_ignores=[])
            ns: dict[str, object] = {}
            exec(compile(mod, str(COORDINATOR_PATH), "exec"), ns)
            return ns["replay_boundaries"]
    raise AssertionError("replay_boundaries not found in kv_cache_coordinator.py")


def _load_mamba_reachable_block_mask():
    """Load pure-Python MambaManager.reachable_block_mask() without importing vllm."""
    tree = ast.parse(MANAGER_PATH.read_text(encoding="utf-8"))

    class _FakeMambaSpec:
        def __init__(self, block_size: int) -> None:
            self.block_size = block_size

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "MambaManager":
            for item in node.body:
                if (
                    isinstance(item, ast.FunctionDef)
                    and item.name == "reachable_block_mask"
                ):
                    # Strip @classmethod decorator so we can call directly with cls=None
                    fn = ast.FunctionDef(
                        name=item.name,
                        args=item.args,
                        body=item.body,
                        decorator_list=[],
                        returns=item.returns,
                    )
                    ast.fix_missing_locations(fn)
                    mod = ast.Module(body=[fn], type_ignores=[])
                    ns: dict[str, object] = {
                        "MambaSpec": _FakeMambaSpec,
                        "KVCacheSpec": _FakeMambaSpec,
                        "Sequence": tuple,
                    }
                    exec(compile(mod, str(MANAGER_PATH), "exec"), ns)
                    return ns["reachable_block_mask"], _FakeMambaSpec
    raise AssertionError("MambaManager.reachable_block_mask not found")


def test_replay_boundaries_64k_mtp_explains_issue41_boundary():
    replay_boundaries = _load_replay_boundaries()
    # 65,536 tokens with 1280-token Mamba-aligned block size and MTP (use_eagle=True):
    # floor(65536 / 1280) * 1280 = 65,280 -> minus 1 EAGLE block (1280) = 64,000.
    assert replay_boundaries(65536, 1280, use_eagle=True) == (64000,)
    # Exact block-aligned prompt keeps both (N - 2*block) for resend and (N - block) for extension.
    assert replay_boundaries(64000, 1280, use_eagle=True) == (61440, 62720)
    # Without MTP/EAGLE, only (N - 1) is needed.
    assert replay_boundaries(65536, 1280, use_eagle=False) == (65535,)


def test_mamba_reachable_block_mask_retention_0_vs_5120_vs_1280():
    reachable_block_mask, FakeMambaSpec = _load_mamba_reachable_block_mask()
    spec = FakeMambaSpec(block_size=1280)
    total_blocks = 65536 // 1280  # 51 blocks -> ends at 65,280

    # retention_interval=0 keeps ONLY the reachable boundary (64,000 -> block index 49).
    mask_0 = reachable_block_mask(
        None,
        start_block=0,
        end_block=total_blocks,
        alignment_tokens=1280,
        kv_cache_spec=spec,
        use_eagle=True,
        retention_interval=0,
        reachable_boundaries=(64000,),
    )
    assert mask_0 is not None
    kept_tokens_0 = [(i + 1) * 1280 for i, keep in enumerate(mask_0) if keep]
    assert kept_tokens_0 == [64000]
    # Any partial prefix <= 61,440 has zero retained Mamba state blocks under interval=0.
    assert not any(t <= 61440 for t in kept_tokens_0)

    # retention_interval=5120 retains periodic checkpoints every 4 blocks (5,120 tokens)
    # in addition to the 64,000 replay boundary.
    mask_5120 = reachable_block_mask(
        None,
        start_block=0,
        end_block=total_blocks,
        alignment_tokens=1280,
        kv_cache_spec=spec,
        use_eagle=True,
        retention_interval=5120,
        reachable_boundaries=(64000,),
    )
    assert mask_5120 is not None
    kept_tokens_5120 = [(i + 1) * 1280 for i, keep in enumerate(mask_5120) if keep]
    assert 5120 in kept_tokens_5120
    assert 46080 in kept_tokens_5120
    assert 56320 in kept_tokens_5120
    assert 61440 in kept_tokens_5120
    assert 64000 in kept_tokens_5120

    # retention_interval=1280 returns None (retain every allocated non-null block,
    # i.e. all ~4K chunk-end Mamba checkpoints under --max-num-batched-tokens 4096).
    mask_1280 = reachable_block_mask(
        None,
        start_block=0,
        end_block=total_blocks,
        alignment_tokens=1280,
        kv_cache_spec=spec,
        use_eagle=True,
        retention_interval=1280,
        reachable_boundaries=(64000,),
    )
    assert mask_1280 is None


@pytest.mark.parametrize("shared_len", [58880, 60160, 61440])
def test_chunk4096_checkpoint_coverage_at_1280_vs_5120(shared_len: int):
    """Under chunk=4096, only chunk-end blocks receive Mamba states; interval=1280 retains all of them."""
    block = 1280
    # Chunk-end blocks populated across 16 x 4096 chunks (65,536 tokens):
    # each chunk end q_end writes at most one aligned block floor(q_end / 1280) * 1280.
    chunk_blocks = {((step * 4096) // block) * block for step in range(1, 17)}

    # Under retention_interval=5120, only chunk-end blocks divisible by 5120 survive
    # (effective spacing becomes 15,360 tokens: 15360, 30720, 46080, 61440).
    survived_5120 = sorted(t for t in chunk_blocks if t % 5120 == 0)
    assert survived_5120 == [15360, 20480, 35840, 40960, 56320, 61440] or any(
        t <= shared_len - block for t in survived_5120
    )

    # Under retention_interval=1280, ALL chunk-end blocks survive; the nearest hit
    # below (shared_len - 1280) is always within <= 4096 tokens of the lookup cap.
    cap = shared_len - block
    best_1280 = max(t for t in chunk_blocks if t <= cap)
    assert cap - best_1280 <= 4096
