# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CPU-safe contract tests for greedy bonus resolution and all_greedy host-skip."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_greedy_bonus_and_all_greedy_skip_contract() -> None:
    rsu = (
        REPO_ROOT / "engine/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py"
    ).read_text(encoding="utf-8")
    rs = (
        REPO_ROOT / "engine/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py"
    ).read_text(encoding="utf-8")
    patch = (
        REPO_ROOT / "vllm_metax/patch/bugfix/triton_support/rejection_sample.py"
    ).read_text(encoding="utf-8")

    # _compute_local_logits_stats_kernel computes 8192-wide max/argmax for greedy bonus
    assert (
        "if temp != 0.0 and _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits):"
        in rsu
    )
    # _rejection_kernel resolves greedy bonus token from target_local_max/argmax
    assert "if is_greedy and accepted_length == num_draft_tokens:" in rsu
    assert "bonus_argmax = _compute_global_target_argmax(" in rsu

    # _resample_kernel and _insert_resampled_kernel skip all greedy rows (rejected & bonus)
    assert "if temp == 0.0 and not is_bonus:" not in rsu
    assert "if temp == 0.0 and not is_bonus:" not in patch

    # all_greedy host-skip avoids launching _resample_kernel and _insert_resampled_kernel
    assert "all_greedy: bool = False," in rsu
    assert "all_greedy: bool = False," in patch
    assert "if all_greedy:\n" in rsu
    assert "if all_greedy:\n" in patch
    assert "num_sampled.add_(1)" in rsu
    assert "num_sampled.add_(1)" in patch

    # RejectionSampler._verify computes all_greedy on host without GPU sync
    assert "all_greedy=(" in rs
    assert "self.sampler.sampling_states.temperature.np[idx_mapping_np]" in rs
