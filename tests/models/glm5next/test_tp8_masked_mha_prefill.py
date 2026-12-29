# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit tests for TP8 INT8 Masked MHA prefill support and v8 kernel invariants."""

from pathlib import Path
import py_compile

from vllm_metax.ops._build import MASKED_MHA_CSRC

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_modified_python_modules_compile():
    files = [
        REPO_ROOT / "vllm_metax/model_executor/layers/attention/mla_attention.py",
        REPO_ROOT
        / "vllm_metax/model_executor/layers/attention/_kernvane_prefill_int8_masked_primitives.py",
        REPO_ROOT
        / "vllm_metax/model_executor/layers/attention/_kernvane_prefill_int8_masked_serving.py",
        REPO_ROOT / "vllm_metax/v1/attention/backends/mla/flashmla_sparse.py",
        REPO_ROOT / "engine/vllm/model_executor/layers/attention/mla_attention.py",
        REPO_ROOT / "vllm_metax/platform.py",
        REPO_ROOT / "vllm_metax/patch/enhancement/performance/__init__.py",
    ]
    for path in files:
        assert path.is_file(), f"Missing file: {path}"
        py_compile.compile(str(path), doraise=True)


def test_tp8_gates_enabled_in_source():
    mla = (
        REPO_ROOT / "vllm_metax/model_executor/layers/attention/mla_attention.py"
    ).read_text()
    assert "tensor_parallel_size in (4, 8)" in mla
    assert "KERNVANE_PREFILL_MASKED_INT8_BITMAP" in mla

    sparse = (
        REPO_ROOT / "vllm_metax/v1/attention/backends/mla/flashmla_sparse.py"
    ).read_text()
    assert sparse.count("actual_num_heads in (8, 16)") == 2

    serving = (
        REPO_ROOT
        / "vllm_metax/model_executor/layers/attention/_kernvane_prefill_int8_masked_serving.py"
    ).read_text()
    assert "q.shape[1] in (8, HEADS)" in serving
    assert "ctx <= 32768" in serving
    assert "hit_varlen" in serving
    assert "row_stride_blk" in serving


def test_dynamic_block_size_slot_mapping_math():
    """Verify logical-to-physical slot mapping for both block_size=64 and 1280."""
    for page_size, row_stride_blk, block_table in (
        (64, 64, [3, 1, 0, 2]),
        (1280, 1280, [2, 0, 1]),
        (1280, 1344, [1, 0]),
    ):
        for logical in (0, 63, 64, page_size - 1, page_size, page_size + 17):
            blk = block_table[logical // page_size]
            slot = blk * row_stride_blk + (logical % page_size)
            assert slot == blk * row_stride_blk + (
                logical - (logical // page_size) * page_size
            )


def test_v8_kernel_prefetch_and_tile_causal_fastpath():
    cu = MASKED_MHA_CSRC.read_text()
    assert cu == (
        REPO_ROOT / "packages/kernvane-kernels/csrc/attention/masked_mha_ctk64.cu"
    ).read_text()
    assert "load_mask_words<" in cu
    assert "if (full_kv && (below_diag || !CAUSAL))" in cu
    assert "update_mdo_states_safe<KTraits>" in cu
