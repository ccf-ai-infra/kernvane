# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""CPU-safe unit tests for C550 native decode fusion ops and autotune config."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CSRC_DIR = REPO_ROOT / "vllm_metax/models/glm5next/metax/csrc"
_MOD_PATH = REPO_ROOT / "vllm_metax/ops/c550_decode_ops.py"
_SPEC = importlib.util.spec_from_file_location("c550_decode_ops", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
dop = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dop)

_DCP_PATH = REPO_ROOT / "vllm_metax/models/glm5next/metax/ops/kpool_dcp.py"
_DCP_SPEC = importlib.util.spec_from_file_location("kpool_dcp", _DCP_PATH)
assert _DCP_SPEC is not None and _DCP_SPEC.loader is not None
kpool_dcp = importlib.util.module_from_spec(_DCP_SPEC)
_DCP_SPEC.loader.exec_module(kpool_dcp)

_INT8_KV_PATH = REPO_ROOT / "vllm_metax/v1/attention/ops/mla_kv_int8_656.py"


def test_default_enabled_and_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KERNVANE_C550_FAST_DECODE_OPS", raising=False)
    assert dop.is_c550_fast_decode_ops_enabled() is True

    monkeypatch.setenv("KERNVANE_C550_FAST_DECODE_OPS", "0")
    assert dop.is_c550_fast_decode_ops_enabled() is False

    monkeypatch.setenv("KERNVANE_C550_FAST_DECODE_OPS", "1")
    assert dop.is_c550_fast_decode_ops_enabled() is True


def test_autotune_config_lookup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = {
        "gate_linear:M=3,N=288,K=4096": 256,
        "silu_int8": 128,
    }
    cfg_file = tmp_path / "c550_tuned.json"
    cfg_file.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("KERNVANE_C550_AUTOTUNE_CONFIG", str(cfg_file))
    monkeypatch.setattr(dop, "_TUNED_CFG", None)

    assert dop.select_block_threads("gate_linear", "M=3,N=288,K=4096") == 256
    assert dop.select_block_threads("silu_int8", "M=12,D=512") == 128
    assert dop.select_block_threads("rmsnorm_int8", "M=3,H=4096", default=512) == 512


def test_csrc_primitives_and_kernels_present() -> None:
    prim = (CSRC_DIR / "c550_primitives.cuh").read_text(encoding="utf-8")
    cu = (CSRC_DIR / "sage21_decode_ops.cu").read_text(encoding="utf-8")

    assert "constexpr int WARP_SIZE = 64;" in prim
    assert "small_m_bf16_gemv_fp32_kernel" in prim
    assert "warp_reduce_sum" in prim
    assert "warp_reduce_max" in prim

    assert '#include "c550_primitives.cuh"' in cu
    assert "fused_gate_linear_fp32" in cu
    assert "fused_silu_mul_clamp_int8_quant" in cu
    assert "fused_rmsnorm_int8_quant" in cu
    assert "rmsnorm_bf16" in cu
    assert "fused_add_rmsnorm_bf16" in cu
    assert "silu_and_mul_bf16" in cu
    assert "store_bf16x8" in prim

    ln_src = (
        REPO_ROOT / "vllm_metax/registry/custom_ops/layernorm.py"
    ).read_text(encoding="utf-8")
    act_src = (
        REPO_ROOT / "vllm_metax/registry/custom_ops/activation.py"
    ).read_text(encoding="utf-8")
    assert "try_rmsnorm_bf16" in ln_src
    assert "try_silu_and_mul_bf16" in act_src


def test_mtp_zero_init_bugfix_persisted() -> None:
    mtp_src = (
        REPO_ROOT / "vllm_metax/models/glm5next/common/mtp.py"
    ).read_text(encoding="utf-8")
    assert "topk_indices_buffer = torch.zeros(" in mtp_src

    patch_init = (
        REPO_ROOT / "vllm_metax/patch/bugfix/__init__.py"
    ).read_text(encoding="utf-8")
    assert "from . import mtp_speculator_zero_init" in patch_init

    import torch

    patch_path = REPO_ROOT / "vllm_metax/patch/bugfix/mtp_speculator_zero_init.py"
    spec = importlib.util.spec_from_file_location("mtp_spec_patch", patch_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _DummySpec:
        def __init__(self) -> None:
            self.hidden_states = torch.ones(4, 8)
            self.draft_tokens = torch.ones(4, 2, dtype=torch.int32)

    s = _DummySpec()
    mod._zero_speculator_buffers(s)
    assert s.hidden_states.abs().sum().item() == 0.0
    assert s.draft_tokens.abs().sum().item() == 0


def test_kpool_dcp_default_disabled_and_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KERNVANE_SAGE21_KPOOL_DCP", raising=False)
    assert kpool_dcp.is_kpool_dcp_enabled() is False

    monkeypatch.setenv("KERNVANE_SAGE21_KPOOL_DCP", "1")
    assert kpool_dcp.is_kpool_dcp_enabled() is True


def test_merge_dcp_topk_global_pytorch_exact_parity() -> None:
    import torch

    torch.manual_seed(42)
    dcp_world_size = 4
    cp_interleave = 16
    rows = 3
    global_len = 256
    topk = 12

    global_logits = torch.randn(rows, global_len, dtype=torch.float32)
    # Row 2 has only 7 valid global pools (< topk) to test -1 padding.
    global_logits[2, 7:] = float("-inf")

    expected_sets = []
    for r in range(rows):
        vals, idx = torch.topk(global_logits[r], topk, largest=True)
        valid_ids = [int(i) for v, i in zip(vals, idx) if torch.isfinite(v)]
        expected_sets.append(set(valid_ids))

    # Shard global_logits across 4 DCP ranks with cp_interleave=16.
    local_logits_per_rank = []
    local_topk_per_rank = []
    for rank in range(dcp_world_size):
        cols = [
            g
            for g in range(global_len)
            if ((g // cp_interleave) % dcp_world_size) == rank
        ]
        loc = global_logits[:, cols].contiguous()
        local_logits_per_rank.append(loc)
        vals, idx = torch.topk(loc, topk, dim=-1, largest=True)
        loc_idx = torch.where(
            torch.isfinite(vals), idx.to(torch.int32), torch.full_like(idx, -1, dtype=torch.int32)
        )
        local_topk_per_rank.append(loc_idx)

    # First pass collects packed candidates from all ranks to simulate all_gather.
    packed_all = []
    for rank in range(dcp_world_size):
        holder = []

        def _capture(tensor: torch.Tensor, dim: int = 1) -> torch.Tensor:
            holder.append(tensor.clone())
            return tensor.repeat(1, dcp_world_size, 1)

        kpool_dcp.merge_dcp_topk_global_pytorch(
            local_logits_per_rank[rank],
            local_topk_per_rank[rank].clone(),
            topk,
            rank,
            dcp_world_size,
            cp_interleave,
            all_gather_fn=_capture,
        )
        packed_all.append(holder[0])

    gathered_ref = torch.cat(packed_all, dim=1)

    for rank in range(dcp_world_size):
        out = local_topk_per_rank[rank].clone()
        kpool_dcp.merge_dcp_topk_global_pytorch(
            local_logits_per_rank[rank],
            out,
            topk,
            rank,
            dcp_world_size,
            cp_interleave,
            all_gather_fn=lambda _t, dim=1: gathered_ref,
        )
        for r in range(rows):
            got = [int(x) for x in out[r].tolist() if x >= 0]
            assert len(got) == len(expected_sets[r])
            assert set(got) == expected_sets[r]
            if r == 2:
                assert (out[r] == -1).sum().item() == topk - 7


def test_int8_kv_656_source_and_opt_in_contract() -> None:
    src = _INT8_KV_PATH.read_text(encoding="utf-8")
    assert '_INT8_KV_656_ENV = "KERNVANE_SAGE21_INT8_KV_656"' in src
    assert "def is_int8_kv_656_enabled()" in src
    assert "def concat_and_cache_mla_int8_656(" in src
    assert "def cp_gather_and_upconvert_int8_656_kv_cache(" in src
    assert "HAS_ROPE: tl.constexpr" in src

    sparse = (
        REPO_ROOT / "vllm_metax/v1/attention/backends/mla/flashmla_sparse.py"
    ).read_text(encoding="utf-8")
    assert "is_int8_kv_656_enabled" in sparse
    assert "concat_and_cache_mla_int8_656" in sparse
    assert "cp_gather_and_upconvert_int8_656_kv_cache" in sparse
    assert "floor_rows = (num_rows // 64) * 64" in sparse


def test_general_gate_linear_mma_contract() -> None:
    assert dop.MAX_GATE_LINEAR_M == 64

    cu = (CSRC_DIR / "sage21_decode_ops.cu").read_text(encoding="utf-8")
    assert "fused_gate_linear_fp32_mma_v3_kernel" in cu
    assert "fused_gate_reduce_sk_kernel" in cu
    assert "if (M >= 8 && (K % 256 == 0) && (K >= 2048))" in cu

    patch_mod = (
        REPO_ROOT / "vllm_metax/patch/enhancement/performance/gate_linear_mma.py"
    ).read_text(encoding="utf-8")
    assert "try_gate_linear_fp32" in patch_mod
    assert "GateLinear.forward = _kernvane_gate_linear_forward" in patch_mod

    perf_init = (
        REPO_ROOT / "vllm_metax/patch/enhancement/performance/__init__.py"
    ).read_text(encoding="utf-8")
    assert "from . import gate_linear_mma" in perf_init


def test_universal_fused_ops_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    cu = (CSRC_DIR / "sage21_decode_ops.cu").read_text(encoding="utf-8")
    for sym in (
        "silu_mul_int8_quant_d256_kernel",
        "silu_mul_int8_quant_w64_vec8_kernel",
        "silu_mul_int8_quant_general_vec8_kernel",
        "wave64_rmsnorm_int8_mega_kernel",
        "fused_add_rmsnorm_int8_quant",
        "skinny_bf16_gemv_w64_kernel",
        "skinny_w8a8_gemv_w64_kernel",
        "skinny_bf16_gemm",
        "skinny_w8a8_gemm",
    ):
        assert sym in cu, f"missing kernel/binding {sym}"

    # triton_moe should dispatch unclamped SwiGLU+INT8 as well (limit=0.0)
    moe_src = (
        REPO_ROOT
        / "vllm_metax/model_executor/layers/fused_moe/experts/triton_moe.py"
    ).read_text(encoding="utf-8")
    assert "float(clamp_lim) if clamp_lim is not None else 0.0" in moe_src

    # Opt-in gate for skinny GEMM defaults to disabled
    monkeypatch.delenv("KERNVANE_C550_SKINNY_GEMM", raising=False)
    monkeypatch.delenv("KERNVANE_C550_FAST_DECODE_OPS", raising=False)
    assert dop.is_c550_skinny_gemm_enabled() is False

    monkeypatch.setenv("KERNVANE_C550_SKINNY_GEMM", "1")
    assert dop.is_c550_skinny_gemm_enabled() is True

    monkeypatch.setenv("KERNVANE_C550_FAST_DECODE_OPS", "0")
    assert dop.is_c550_skinny_gemm_enabled() is False

    # CPU tensors must cleanly return False on CUDA guards
    import torch

    x = torch.zeros(4, 4096, dtype=torch.bfloat16)
    res = torch.zeros(4, 4096, dtype=torch.bfloat16)
    w = torch.ones(4096, dtype=torch.bfloat16)
    assert dop.can_use_fused_add_rmsnorm_int8_quant(x, res, w) is False
    assert dop.can_use_skinny_bf16_gemm(x, torch.zeros(512, 4096, dtype=torch.bfloat16)) is False
    assert (
        dop.can_use_skinny_w8a8_gemm(
            torch.zeros(4, 4096, dtype=torch.int8),
            torch.zeros(512, 4096, dtype=torch.int8),
            torch.ones(4, dtype=torch.float32),
            torch.ones(512, dtype=torch.float32),
        )
        is False
    )

