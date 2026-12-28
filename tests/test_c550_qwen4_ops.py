# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Safety audit, guard matrix, and GPU parity tests for vllm_metax.ops.c550_qwen4_ops."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from vllm_metax.ops import c550_qwen4_ops

_CSRC_DIR = (
    Path(__file__).resolve().parents[1]
    / "packages"
    / "kernvane-kernels"
    / "csrc"
    / "c550"
)
_QWEN4_CU_FILES = (
    "c550_qwen4_ops.cu",
    "c550_qsa_prefill_ops.cu",
    "c550_qsa_decode_ops.cu",
    "c550_gdn_prefill_ops.cu",
)
_REMOVED_DEAD_EXPORTS = (
    "fast_moe_align",
    "hc_down_silu_inject",
    "qsa_apply_sigmoid_gate_fp16_4096",
    "merged_gate_reduce_topk8_softmax",
    "gdn_fused_post_conv_16x32x128",
    "qsa_select_expand_fused_1launch",
    "qsa_select_expand_2launch",
    "qsa_hist_topk_2048_exact",
)


def test_csrc_layout_dead_code_pruned_and_no_private_paths() -> None:
    """Verify native .cu modules live under kernvane-kernels/csrc/, contain no dead
    exports, no private paths, no unbounded GPU spin-waits, and enforce TORCH_CHECK."""
    wrapper_src = Path(c550_qwen4_ops.__file__).read_text(encoding="utf-8")
    assert "/data/" not in wrapper_src

    for fname in _QWEN4_CU_FILES:
        path = _CSRC_DIR / fname
        assert path.is_file(), f"Missing unified csrc file: {path}"
        src = path.read_text(encoding="utf-8")
        assert "/data/" not in src
        for dead in _REMOVED_DEAD_EXPORTS:
            assert f'm.def("{dead}"' not in src, f"Dead export {dead} still in {fname}"
        # Metax C550 safety rule: zero unbounded GPU spin-waits (only do { ... } while (0) allowed)
        for cond in re.findall(r"\bwhile\s*\(([^)]*)\)", src):
            assert cond.strip() == "0", f"Unexpected while({cond}) loop in {fname}"
        checks = re.findall(r"C550_CHECK_(?:OPT_)?CUDA|TORCH_CHECK", src)
        assert len(checks) >= 10, (
            f"Insufficient C++ tensor checks in {fname}: {len(checks)}"
        )


@pytest.mark.parametrize(
    ("m", "n", "k", "full_decode", "expected_key"),
    [
        (40, 12288, 2048, True, "KERNELKEY_GEMM_I8_TN_64X128X256_32X64X256"),
        (56, 2048, 4096, True, "KERNELKEY_GEMM_I8_TN_16X32X256"),
        (57, 2048, 4096, True, None),
        (48, 12288, 2048, False, None),
        (48, 2048, 4096, False, None),
    ],
)
def test_scaled_gemm_uses_unified_decode_guard(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    n: int,
    k: int,
    full_decode: bool,
    expected_key: str | None,
) -> None:
    from vllm_metax.model_executor.layers.quantization import _python_api_ops as api

    keys = []
    monkeypatch.setenv("VLLM_METAX_SCALED_GEMM_KEY_OPT", "1")
    monkeypatch.setattr(c550_qwen4_ops, "is_w9_full_decode_ctx", lambda: full_decode)
    monkeypatch.setattr(
        api,
        "mctlass_scaled_gemm",
        lambda *args, **kwargs: keys.append(kwargs.get("kernel_key")),
    )
    api.mctlassEx_w8a8_scaled_mm_azp(
        torch.bfloat16,
        torch.empty((m, k), dtype=torch.int8, device="meta"),
        torch.empty((k, n), dtype=torch.int8, device="meta"),
        torch.empty((m, 1), device="meta"),
        torch.empty((n, 1), device="meta"),
    )
    assert keys == [expected_key]


def test_env_kill_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KERNVANE_C550_FAST_DECODE_OPS", "0")
    assert c550_qwen4_ops.is_c550_qwen4_ops_enabled() is False
    assert c550_qwen4_ops.is_c550_qsa_decode_mma_enabled() is False

    monkeypatch.setenv("KERNVANE_C550_FAST_DECODE_OPS", "1")
    monkeypatch.setenv("KERNVANE_C550_QWEN4_OPS", "0")
    assert c550_qwen4_ops.is_c550_qwen4_ops_enabled() is False
    monkeypatch.delenv("KERNVANE_C550_QWEN4_OPS", raising=False)
    assert c550_qwen4_ops.is_c550_qwen4_ops_enabled() is True

    monkeypatch.setenv("KERNVANE_C550_FAST_PREFILL_OPS", "0")
    assert c550_qwen4_ops.is_c550_qsa_prefill_ops_enabled() is False
    assert c550_qwen4_ops.is_c550_gdn_prefill_ops_enabled() is False
    assert c550_qwen4_ops.is_c550_hc_combine_norm_exact_enabled() is False
    assert c550_qwen4_ops.is_c550_qsa_topk_large_enabled() is False
    assert c550_qwen4_ops.is_c550_qsa_indexer_contig_fp16_enabled() is False
    assert c550_qwen4_ops.is_c550_qsa_indexer_mctlass_enabled() is False

    monkeypatch.setenv("KERNVANE_C550_FAST_PREFILL_OPS", "1")
    monkeypatch.setenv("KERNVANE_C550_QSA_TOPK_LARGE", "0")
    assert c550_qwen4_ops.is_c550_qsa_topk_large_enabled() is False
    monkeypatch.delenv("KERNVANE_C550_QSA_TOPK_LARGE", raising=False)
    monkeypatch.setenv("KERNVANE_C550_QSA_INDEXER_CONTIG_FP16", "0")
    assert c550_qwen4_ops.is_c550_qsa_indexer_contig_fp16_enabled() is False
    monkeypatch.delenv("KERNVANE_C550_QSA_INDEXER_CONTIG_FP16", raising=False)
    monkeypatch.setenv("KERNVANE_C550_QSA_INDEXER_MCTLASS", "0")
    assert c550_qwen4_ops.is_c550_qsa_indexer_mctlass_enabled() is False


def test_guard_matrix_rejects_cpu_and_bad_shapes() -> None:
    x_cpu = torch.randn((4, 2048), dtype=torch.bfloat16)
    w_cpu = torch.randn((2048,), dtype=torch.bfloat16)
    assert c550_qwen4_ops.can_use_gemma_rmsnorm_c550(x_cpu, w_cpu) is False

    res_cpu = torch.randn((4, 8192), dtype=torch.bfloat16)
    blk_cpu = torch.randn((4, 2048), dtype=torch.bfloat16)
    nw_cpu = torch.randn((2048,), dtype=torch.bfloat16)
    assert (
        c550_qwen4_ops.can_use_hc_combine_norm_c550(
            res_cpu, blk_cpu, nw_cpu, None, 4, 2048
        )
        is False
    )

    logits_cpu = torch.randn((4, 4096), dtype=torch.float32)
    vis_cpu = torch.full((4,), 4096, dtype=torch.int32)
    out_cpu = torch.empty((4, 512), dtype=torch.int32)
    assert (
        c550_qwen4_ops.can_use_qsa_topk_large_c550(logits_cpu, vis_cpu, out_cpu, 512)
        is False
    )
    q_cpu = torch.randn((64, 4, 128), dtype=torch.bfloat16)
    kc_cpu = torch.randint(0, 127, (16, 280, 1, 128), dtype=torch.uint8)
    pt_cpu = torch.zeros((1, 16), dtype=torch.int32)
    assert (
        c550_qwen4_ops.can_use_qsa_indexer_contig_fp16_c550(
            q_cpu, kc_cpu, pt_cpu, 64, 4096, 128 * 1024 * 1024
        )
        is False
    )


def test_hybrid_plan_grouping_and_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _build_hybrid_plan rejects malformed spans and handles >8 groups safely."""
    from types import SimpleNamespace

    from vllm_metax.models.qwen4_exp.metax.ops import qsa_hybrid_prefill as qhp

    # Malformed q_starts[0] != 0
    md_bad0 = SimpleNamespace(
        query_start_loc=torch.tensor([1, 257], dtype=torch.int32),
        seq_lens=torch.tensor([256], dtype=torch.int32),
    )
    assert qhp._build_hybrid_plan(md_bad0, 256, 2048, torch.device("cpu")) is None

    # Malformed s_len < q_len
    md_bad_sl = SimpleNamespace(
        query_start_loc=torch.tensor([0, 256], dtype=torch.int32),
        seq_lens=torch.tensor([128], dtype=torch.int32),
    )
    assert qhp._build_hybrid_plan(md_bad_sl, 256, 2048, torch.device("cpu")) is None

    # 12 requests x 16384 KV with group_max_kv=16384 -> 12 groups (> 8 pinned ring slots!)
    monkeypatch.setenv("VLLM_METAX_QSA_HYBRID_GROUP_KV", "16384")
    n_reqs = 12
    q_per = 128
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for dev in devices:
        md_multi = SimpleNamespace(
            query_start_loc=torch.arange(
                0, (n_reqs + 1) * q_per, q_per, dtype=torch.int32
            ),
            seq_lens=torch.full((n_reqs,), 16384, dtype=torch.int32),
        )
        plan = qhp._build_hybrid_plan(md_multi, n_reqs * q_per, 2048, dev)
        assert plan is not None
        assert len(plan["groups"]) == n_reqs
        assert plan["max_group_kv"] == 16384
        if dev.type == "cuda":
            torch.cuda.synchronize()
        for idx, grp in enumerate(plan["groups"]):
            assert grp["total_kv"] == 16384
            assert int(grp["kv_req_ids"][0].item()) == idx
            assert int(grp["kv_req_ids"][-1].item()) == idx


def test_gdn_f2_pinned_ring_event_sync_and_wraparound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify build_gdn_f2_plan synchronizes active pinned slots before reuse
    and stays isolated across >8 wrap-around calls on CPU (and CUDA if present)."""
    from vllm_metax.models.qwen4_exp.metax.ops import gdn_prefill_fused as gpf

    # 1. Event-sync contract: an active slot must synchronize before reuse/resize.
    sync_calls: list[int] = []

    class _PendingEvent:
        def __init__(self, slot_id: int) -> None:
            self.slot_id = slot_id
            self.done = False

        def query(self) -> bool:
            return self.done

        def synchronize(self) -> None:
            sync_calls.append(self.slot_id)
            self.done = True

    monkeypatch.setattr(gpf, "_F2_PINNED_IDX", 0)
    monkeypatch.setattr(
        gpf,
        "_F2_PINNED_EVENTS",
        [_PendingEvent(i) for i in range(gpf._F2_PINNED_SLOTS)],
    )
    monkeypatch.setattr(gpf, "_F2_PINNED_RING", [None] * gpf._F2_PINNED_SLOTS)

    plans = []
    for step in range(gpf._F2_PINNED_SLOTS + 4):
        q_lens = [16 * (step + 1), 32]
        plan = gpf.build_gdn_f2_plan(q_lens, torch.device("cpu"))
        assert plan is not None
        plans.append((step, plan))

    # Every ring slot was synchronized before its first overwrite.
    assert sync_calls == list(range(gpf._F2_PINNED_SLOTS))
    # Earlier CPU plans must not be mutated after ring wrap-around.
    for step, (n_chunks, block_m, batch_ptr, chunk_off) in plans:
        assert block_m == 16
        expected_r0 = step + 1
        assert n_chunks == expected_r0 + 2
        assert batch_ptr.tolist() == [0] * expected_r0 + [1, 1]
        assert chunk_off.tolist() == list(range(expected_r0)) + [0, 1]

    # 2. Real CUDA wrap-around parity & pinned-event population when GPU is available.
    if torch.cuda.is_available():
        monkeypatch.setattr(gpf, "_F2_PINNED_IDX", 0)
        monkeypatch.setattr(gpf, "_F2_PINNED_EVENTS", [None] * gpf._F2_PINNED_SLOTS)
        monkeypatch.setattr(gpf, "_F2_PINNED_RING", [None] * gpf._F2_PINNED_SLOTS)
        cuda_plans = []
        for step in range(gpf._F2_PINNED_SLOTS + 4):
            plan = gpf.build_gdn_f2_plan([16 * (step + 1), 32], torch.device("cuda"))
            assert plan is not None
            cuda_plans.append((step, plan))
        torch.cuda.synchronize()
        assert all(ev is not None for ev in gpf._F2_PINNED_EVENTS)
        assert all(buf is not None and buf.is_pinned() for buf in gpf._F2_PINNED_RING)
        for step, (n_chunks, block_m, batch_ptr, chunk_off) in cuda_plans:
            expected_r0 = step + 1
            assert block_m == 16 and n_chunks == expected_r0 + 2
            assert batch_ptr.cpu().tolist() == [0] * expected_r0 + [1, 1]
            assert chunk_off.cpu().tolist() == list(range(expected_r0)) + [0, 1]

    # 3. Recording contract: records on non-capturing CUDA stream, skips during capture.
    recorded: list[object] = []

    class _FakeEvent:
        def record(self, stream: object) -> None:
            recorded.append(stream)

    monkeypatch.setattr(gpf, "_F2_PINNED_EVENTS", [None] * gpf._F2_PINNED_SLOTS)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: ("stream", dev))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    cuda_dev = torch.device("cuda", 0)
    gpf._record_f2_pinned_slot_event(2, cuda_dev)
    assert recorded == [("stream", cuda_dev)]
    assert isinstance(gpf._F2_PINNED_EVENTS[2], _FakeEvent)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    gpf._record_f2_pinned_slot_event(2, cuda_dev)
    assert len(recorded) == 1

    # 4. Capture contract: _get_pinned_i32 bypasses ring reuse & event sync during capture.
    cap_sync_calls: list[int] = []

    class _NoSyncEvent:
        def query(self) -> bool:
            cap_sync_calls.append(1)
            return False

        def synchronize(self) -> None:
            cap_sync_calls.append(2)

    monkeypatch.setattr(gpf, "_F2_PINNED_IDX", 0)
    monkeypatch.setattr(
        gpf,
        "_F2_PINNED_EVENTS",
        [_NoSyncEvent() for _ in range(gpf._F2_PINNED_SLOTS)],
    )
    cap_buf, cap_slot = gpf._get_pinned_i32(16, cuda_dev)
    assert cap_slot == -1
    assert cap_buf.numel() == 16
    assert cap_sync_calls == []
    assert gpf._F2_PINNED_IDX == 0
    gpf._record_f2_pinned_slot_event(cap_slot, cuda_dev)
    assert len(recorded) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_c550_qwen4_core_kernels_parity_and_bounds() -> None:
    ext = c550_qwen4_ops.get_qwen4_c550_ops()
    p_ext = c550_qwen4_ops.get_qsa_prefill_c550_ops()
    d_ext = c550_qwen4_ops.get_qsa_decode_mma_c550_ops()
    g_ext = c550_qwen4_ops.get_gdn_prefill_c550_ops()
    if ext is None or p_ext is None or d_ext is None or g_ext is None:
        pytest.skip("Native C550 extension build unavailable in this environment")

    device = torch.device("cuda")
    torch.manual_seed(0)

    # 1. C++ TORCH_CHECK rejects CPU tensor instead of segfaulting
    with pytest.raises(RuntimeError, match="CUDA/MACA tensor"):
        ext.gemma_rmsnorm_bf16_c550(
            torch.randn((2, 2048), dtype=torch.bfloat16),
            torch.randn((2048,), dtype=torch.bfloat16),
            torch.empty((2, 2048), dtype=torch.bfloat16),
            1e-6,
        )

    # 2. GemmaRMSNorm BF16 parity (H=2048)
    x = torch.randn((7, 2048), dtype=torch.bfloat16, device=device)
    w = torch.randn((2048,), dtype=torch.bfloat16, device=device) * 0.1
    y = torch.empty_like(x)
    ext.gemma_rmsnorm_bf16_c550(x, w, y, 1e-6)
    xf = x.float()
    ref = (
        xf
        * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        * (1.0 + w.float())
    ).to(torch.bfloat16)
    assert torch.allclose(y.float(), ref.float(), atol=2e-2, rtol=2e-2)

    # 3. MoE sum + sigmoid(gate)*shared parity (top-8, H=2048)
    exp_out = torch.randn((5, 8, 2048), dtype=torch.bfloat16, device=device) * 0.1
    gate = torch.randn((5, 1), dtype=torch.bfloat16, device=device)
    sh = torch.randn((5, 2048), dtype=torch.bfloat16, device=device) * 0.1
    out = torch.empty((5, 2048), dtype=torch.bfloat16, device=device)
    ext.moe_sum_sigmoid_mul_add_2048(exp_out, gate, sh, out)
    ref_moe = (
        exp_out.float().sum(dim=1) + torch.sigmoid(gate.float()) * sh.float()
    ).to(torch.bfloat16)
    assert torch.allclose(out.float(), ref_moe.float(), atol=2e-2, rtol=2e-2)

    # 4. Exact prefill hist topk (columns <= 2048) with all-equal & -inf edge cases
    logits = torch.randn((4, 1024), dtype=torch.float32, device=device)
    logits[2].fill_(1.25)
    logits[3, 512:] = -float("inf")
    vis = torch.tensor([1024, 600, 1024, 512], dtype=torch.int32, device=device)
    idx_out = torch.full((4, 128), -99, dtype=torch.int32, device=device)
    p_ext.qsa_hist_topk_1024_exact(logits, vis, idx_out, 128, 0)
    for r in range(4):
        vals = idx_out[r].tolist()
        assert all(0 <= v < int(vis[r].item()) for v in vals)
        assert len(set(vals)) == 128


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_c550_long_indexer_safety_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bounds checks and exact parity for qsa_hist_topk_large_exact & FP8 contig MQA."""
    from vllm_metax.models.qwen4_exp.metax.ops import qsa_indexer as qi

    p_ext = c550_qwen4_ops.get_qsa_topk_large_c550_ops()
    if p_ext is None:
        pytest.skip("Native C550 prefill extension unavailable")

    device = torch.device("cuda")
    torch.manual_seed(7)

    # 1. C++ safety checks reject CPU tensors, out-of-range selected, page_size=0, bad head_dim
    with pytest.raises(RuntimeError, match="CUDA/MACA tensor"):
        p_ext.qsa_hist_topk_large_exact(
            torch.randn((2, 4096), dtype=torch.float32),
            torch.full((2,), 4096, dtype=torch.int32),
            torch.empty((2, 512), dtype=torch.int32),
            512,
            0,
            None,
        )
    lg = torch.randn((2, 4096), dtype=torch.float32, device=device)
    vs = torch.full((2,), 4096, dtype=torch.int32, device=device)
    oo = torch.empty((2, 512), dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="selected"):
        p_ext.qsa_hist_topk_large_exact(lg, vs, oo, 513, 0, None)
    with pytest.raises(RuntimeError, match="selected"):
        p_ext.qsa_hist_topk_large_exact(lg, vs, oo, -1, 0, None)
    with pytest.raises(RuntimeError, match="dims out of bounds"):
        p_ext.qsa_indexer_dequant_fp8_paged_to_fp16(
            torch.empty((2, 0, 1, 128), dtype=torch.uint8, device=device),
            torch.zeros((1, 2), dtype=torch.int32, device=device),
            torch.empty((1, 64, 128), dtype=torch.float16, device=device),
            torch.empty((1, 64), dtype=torch.uint8, device=device),
        )
    with pytest.raises(RuntimeError, match="multiple of 8"):
        p_ext.qsa_indexer_dequant_fp8_paged_to_fp16(
            torch.empty((2, 16, 1, 12), dtype=torch.uint8, device=device),
            torch.zeros((1, 2), dtype=torch.int32, device=device),
            torch.empty((1, 32, 12), dtype=torch.float16, device=device),
            torch.empty((1, 32), dtype=torch.uint8, device=device),
        )

    # 2. Exact parity for qsa_hist_topk_large_exact (pruned tile_max vs full vs stable sort)
    cols = 32768
    x = (
        torch.relu(torch.randn(10, cols, device=device, dtype=torch.float32) - 0.5)
        * 15.0
    )
    x[0] = 0.0
    x[1] = -0.0
    x[2] = float("-inf")
    x[2, 50:150] = torch.randn(100, device=device)
    x[2, 300:400] = float("nan")
    x[3, ::400] = float("inf")
    x[4] = torch.rand(cols, device=device) * 2.0
    x[4, 100:300] = 5.0
    x[4, 1000:1600] = 3.14159  # exact ties inside Case B
    x[5] = 1.2345  # adversarial Case C all-equal
    x[6] = 1.0 + torch.rand(cols, device=device) * 5e-4  # Case C narrow cluster
    vis_c = torch.full((10,), cols, dtype=torch.int32, device=device)
    vis_c[7] = cols - 5  # partial last tile
    x[7, cols - 12 : cols - 5] = 999.0
    vis_c[8] = 512  # skip_le_topk boundary
    vis_c[9] = 0

    tm = torch.full(
        (10, (cols + 15) // 16), float("-inf"), dtype=torch.float32, device=device
    )
    for r in range(10):
        v = int(vis_c[r].item())
        if v > 0:
            row = x[r, :v].clone()
            row[torch.isnan(row)] = float("-inf")
            pad = (16 - (v % 16)) % 16
            if pad:
                row = torch.cat([row, torch.full((pad,), float("-inf"), device=device)])
            tm[r, : row.numel() // 16] = row.view(-1, 16).max(dim=1).values

    out_full = torch.full((10, 512), -99, dtype=torch.int32, device=device)
    out_pruned = torch.full((10, 512), -99, dtype=torch.int32, device=device)
    p_ext.qsa_hist_topk_large_exact(x, vis_c, out_full, 512, 512, None)
    p_ext.qsa_hist_topk_large_exact(x, vis_c, out_pruned, 512, 512, tm)
    torch.cuda.synchronize()
    for r in range(10):
        v = int(vis_c[r].item())
        sf = torch.sort(out_full[r].cpu())[0]
        sp = torch.sort(out_pruned[r].cpu())[0]
        assert torch.equal(sf, sp), f"pruned vs full mismatch row={r}"
        if v <= 512:
            exp = torch.tensor(list(range(v)) + [-1] * (512 - v), dtype=torch.int32)
            assert torch.equal(sf, torch.sort(exp)[0])
        else:
            row_cpu = x[r, :v].cpu().clone()
            row_cpu[torch.isnan(row_cpu)] = float("-inf")
            row_cpu[row_cpu == 0.0] = 0.0
            vals, idxs = torch.sort(row_cpu, descending=True, stable=True)
            ref = torch.where(
                vals[:512] > float("-inf"),
                idxs[:512].to(torch.int32),
                torch.full((512,), -1, dtype=torch.int32),
            )
            assert torch.equal(sf, torch.sort(ref)[0]), f"exact ref mismatch row={r}"

    # 3. End-to-end qsa_select_paged_prefill parity (invalid page -1 + bad BLOCK_N env fallback)
    seq_len = 131072
    page_size, compress_ratio, token_topk, h, d = 280, 4, 2048, 4, 128
    lw = ((seq_len + compress_ratio - 1) // compress_ratio + 63) // 64 * 64
    pages = (lw + page_size - 1) // page_size
    k_cache = torch.randint(
        0, 120, (pages + 2, page_size, 1, d), dtype=torch.uint8, device=device
    )
    k_cache |= torch.randint(0, 2, k_cache.shape, dtype=torch.uint8, device=device) << 7
    pt = torch.arange(pages, dtype=torch.int32, device=device).view(1, pages)
    pt[0, 3] = -1  # invalid page -> -inf
    q = torch.randn(64, h, d, dtype=torch.bfloat16, device=device) * 0.5
    qsl = torch.tensor([0, 64], dtype=torch.int32, device=device)
    vis64 = torch.arange(lw - 64, lw, dtype=torch.int32, device=device)

    out_ref = torch.empty((64, 512), dtype=torch.int32, device=device)
    out_new = torch.empty((64, 512), dtype=torch.int32, device=device)
    monkeypatch.setenv("KERNVANE_C550_QSA_TOPK_LARGE", "0")
    monkeypatch.setenv("KERNVANE_C550_QSA_INDEXER_CONTIG_FP16", "0")
    qi.qsa_select_paged_prefill(
        q, k_cache, pt, qsl, vis64, token_topk, compress_ratio, 64, out_ref, seq_len
    )

    monkeypatch.setenv("KERNVANE_C550_QSA_TOPK_LARGE", "1")
    monkeypatch.setenv("KERNVANE_C550_QSA_INDEXER_CONTIG_FP16", "1")
    # Also test invalid BLOCK_N env var safely coerces to valid config (never uninitialized tile_max!)
    monkeypatch.setenv("VLLM_METAX_QSA_INDEXER_CONTIG_BLOCK_N", "8")
    qi.qsa_select_paged_prefill(
        q, k_cache, pt, qsl, vis64, token_topk, compress_ratio, 64, out_new, seq_len
    )
    torch.cuda.synchronize()
    for r in range(64):
        assert torch.equal(
            torch.sort(out_ref[r].cpu())[0], torch.sort(out_new[r].cpu())[0]
        ), f"End-to-end qsa_select_paged_prefill mismatch row={r}"


@pytest.mark.parametrize("value", [None, "0", "false", "1"])
def test_gdn_packing_requires_its_own_opt_in(monkeypatch, value):
    from vllm_metax.patch.enhancement.performance import gdn_fp16_sr_patch as gdn

    name = "VLLM_METAX_GDN_FUSE_QKVZ_BA"
    monkeypatch.setenv("VLLM_METAX_QSA_FUSE_QKV_INDEX", "1")
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)

    # An enabled pack must defer during graph capture, not cache a rejection.
    # A disabled pack must never even query the stream or touch the weights.
    def capturing():
        assert value == "1"
        return True

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", capturing)
    layer = torch.nn.Module()
    assert not gdn._ensure_fused_gdn_qkvz_ba(layer)
    assert getattr(layer, "_w9_qkvz_ba_state", 0) == (0 if value == "1" else -1)


@pytest.mark.parametrize(
    ("name", "expected_default"),
    [
        ("VLLM_METAX_GDN_CHUNK_H_C550", True),
        ("VLLM_METAX_GDN_CHUNK_O_C550", True),
        ("VLLM_METAX_GDN_F2_C550_V3", True),
        ("VLLM_METAX_GDN_F2_C550_V4", True),
        ("VLLM_METAX_QSA_INDEXER_MCTLASS_C550", True),
        ("VLLM_METAX_QSA_INDEXER_BM64_U16_C550", True),
        ("VLLM_METAX_QSA_PREFILL_BLOCK_SHARE", False),
        ("VLLM_METAX_QSA_SPARSE_2ROW_C550", True),
        ("VLLM_METAX_QSA_SPARSE_HM_NVFP4_C550", True),
        ("VLLM_METAX_QSA_SPARSE_HM_BLK4_C550", True),
        ("VLLM_METAX_QSA_SPARSE_HM_NVFP4_MIN_KV", 65536),
    ],
)
def test_prefill_c550_env_vars_registered(
    monkeypatch: pytest.MonkeyPatch, name: str, expected_default: object
) -> None:
    from vllm_metax import envs as metax_envs

    monkeypatch.delenv(name, raising=False)
    assert name in metax_envs.environment_variables
    assert getattr(metax_envs, name) == expected_default


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_chunk_fwd_o_c550_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parity test for native C550 chunk_fwd_o_c550 vs Triton chunk_fwd_o."""
    from vllm.third_party.flash_linear_attention.ops.chunk_o import chunk_fwd_o
    from vllm.third_party.flash_linear_attention.ops.index import (
        prepare_chunk_indices,
    )

    ext = c550_qwen4_ops.get_gdn_prefill_c550_ops()
    if ext is None or not hasattr(ext, "chunk_fwd_o_c550"):
        pytest.skip("chunk_fwd_o_c550 extension unavailable")

    torch.manual_seed(42)
    device = torch.device("cuda")
    H, Hg, K, V, BT = 32, 16, 128, 128, 64
    cu = torch.tensor([0, 128, 320], dtype=torch.int32, device=device)
    chunk_indices = prepare_chunk_indices(cu, BT)
    T = int(cu[-1].item())
    NT = len(chunk_indices)

    q = torch.randn((1, T, Hg, K), dtype=torch.bfloat16, device=device) * 0.25
    k = torch.randn((1, T, Hg, K), dtype=torch.bfloat16, device=device) * 0.25
    v = torch.randn((1, T, H, V), dtype=torch.bfloat16, device=device) * 0.25
    h = torch.randn((1, NT, H, V, K), dtype=torch.bfloat16, device=device) * 0.1
    g = -torch.rand((1, T, H), dtype=torch.float32, device=device) * 0.5
    scale = K**-0.5

    monkeypatch.setenv("VLLM_METAX_GDN_CHUNK_O_C550", "0")
    o_ref = chunk_fwd_o(
        q, k, v, h, g=g, scale=scale, cu_seqlens=cu, chunk_indices=chunk_indices
    )
    monkeypatch.setenv("VLLM_METAX_GDN_CHUNK_O_C550", "1")
    o_c550 = chunk_fwd_o(
        q, k, v, h, g=g, scale=scale, cu_seqlens=cu, chunk_indices=chunk_indices
    )
    torch.cuda.synchronize()
    max_diff = float((o_ref.float() - o_c550.float()).abs().max().item())
    assert max_diff <= 2e-2, f"chunk_fwd_o_c550 max_diff={max_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_chunk_delta_h_v2_c550_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parity and slot-bounds canary test for chunk_delta_h_v2_c550 vs Triton."""
    from vllm.third_party.flash_linear_attention.ops.index import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
    )
    from vllm_metax.patch.bugfix.triton_support import chunk_delta_h as cdh

    ext = c550_qwen4_ops.get_gdn_prefill_c550_ops()
    if ext is None or not hasattr(ext, "chunk_delta_h_v2_c550"):
        pytest.skip("chunk_delta_h_v2_c550 extension unavailable")

    torch.manual_seed(7)
    device = torch.device("cuda")
    H, Hg, K, V, BT = 32, 16, 128, 128, 64
    cu = torch.tensor([0, 128, 256, 320], dtype=torch.int32, device=device)
    ci = prepare_chunk_indices(cu, BT)
    co = prepare_chunk_offsets(cu, BT)
    T = int(cu[-1].item())

    k = torch.randn((1, T, Hg, K), dtype=torch.bfloat16, device=device) * 0.2
    w = torch.randn((1, T, H, K), dtype=torch.bfloat16, device=device) * 0.2
    u = torch.randn((1, T, H, V), dtype=torch.bfloat16, device=device) * 0.2
    g = -torch.rand((1, T, H), dtype=torch.float32, device=device) * 0.5

    # Direct-state with valid slots 1, 2 and out-of-bounds slot 99 (canary must stay untouched)
    num_slots = 4
    canary = -3.25
    ssm_ref = torch.full(
        (num_slots, H, V, K), canary, dtype=torch.float16, device=device
    )
    ssm_ref[1].normal_(0, 0.05)
    ssm_c550 = ssm_ref.clone()

    state_idx = torch.tensor([1, 2, 99], dtype=torch.int32, device=device)
    has_init = torch.tensor([True, False, True], dtype=torch.bool, device=device)
    seq_lens = torch.tensor([128, 128, 64], dtype=torch.int32, device=device)

    monkeypatch.setenv("VLLM_METAX_GDN_FP16_SR", "0")

    monkeypatch.setenv("VLLM_METAX_GDN_CHUNK_H_C550", "0")
    cdh.set_prefill_direct_state_ctx(ssm_ref, state_idx, has_init, seq_lens, 0)
    h_ref, vn_ref, _ = cdh.chunk_gated_delta_rule_fwd_h(
        k,
        w,
        u,
        g=g,
        output_final_state=True,
        cu_seqlens=cu,
        chunk_indices=ci,
        chunk_offsets=co,
    )

    monkeypatch.setenv("VLLM_METAX_GDN_CHUNK_H_C550", "1")
    cdh.set_prefill_direct_state_ctx(ssm_c550, state_idx, has_init, seq_lens, 0)
    h_c550, vn_c550, _ = cdh.chunk_gated_delta_rule_fwd_h(
        k,
        w,
        u,
        g=g,
        output_final_state=True,
        cu_seqlens=cu,
        chunk_indices=ci,
        chunk_offsets=co,
    )
    torch.cuda.synchronize()

    assert float((h_ref.float() - h_c550.float()).abs().max().item()) <= 2e-2
    assert vn_ref is not None and vn_c550 is not None
    assert float((vn_ref.float() - vn_c550.float()).abs().max().item()) <= 2e-2
    assert (
        float((ssm_ref[1:3].float() - ssm_c550[1:3].float()).abs().max().item()) <= 2e-2
    )
    # Slot 0 and untouched slot 3 must preserve exact canary value
    assert torch.equal(ssm_c550[0], torch.full_like(ssm_c550[0], canary))
    assert torch.equal(ssm_c550[3], torch.full_like(ssm_c550[3], canary))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_qsa_mctlass_and_u16_topk_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parity test for qsa_mqa_contig_fp16_mctlass_c550 & qsa_hist_topk_u16_from_tmax_exact_c550."""
    from vllm_metax.models.qwen4_exp.metax.ops import qsa_indexer as qi

    m_ext = c550_qwen4_ops.get_qsa_indexer_mctlass_c550_ops()
    if m_ext is None or not hasattr(m_ext, "qsa_mqa_contig_fp16_mctlass_c550"):
        pytest.skip("qsa_mqa_contig_fp16_mctlass_c550 extension unavailable")

    torch.manual_seed(11)
    device = torch.device("cuda")
    seq_len = 32768
    page_size, compress_ratio, token_topk, h, d = 280, 4, 2048, 4, 128
    lw = ((seq_len + compress_ratio - 1) // compress_ratio + 63) // 64 * 64
    pages = (lw + page_size - 1) // page_size
    k_cache = torch.randint(
        0, 120, (pages + 1, page_size, 1, d), dtype=torch.uint8, device=device
    )
    k_cache |= torch.randint(0, 2, k_cache.shape, dtype=torch.uint8, device=device) << 7
    pt = torch.arange(pages, dtype=torch.int32, device=device).view(1, pages)
    q = torch.randn(32, h, d, dtype=torch.bfloat16, device=device) * 0.5
    qsl = torch.tensor([0, 32], dtype=torch.int32, device=device)
    vis = torch.arange(lw - 32, lw, dtype=torch.int32, device=device)

    out_ref = torch.empty((32, 512), dtype=torch.int32, device=device)
    out_mctlass = torch.empty((32, 512), dtype=torch.int32, device=device)

    monkeypatch.setenv("KERNVANE_C550_QSA_INDEXER_MCTLASS", "0")
    monkeypatch.setenv("KERNVANE_C550_QSA_INDEXER_CONTIG_FP16", "0")
    monkeypatch.setenv("KERNVANE_C550_QSA_TOPK_LARGE", "0")
    qi.qsa_select_paged_prefill(
        q, k_cache, pt, qsl, vis, token_topk, compress_ratio, 32, out_ref, seq_len
    )

    monkeypatch.setenv("KERNVANE_C550_QSA_INDEXER_MCTLASS", "1")
    monkeypatch.setenv("KERNVANE_C550_QSA_INDEXER_CONTIG_FP16", "1")
    monkeypatch.setenv("KERNVANE_C550_QSA_TOPK_LARGE", "1")
    monkeypatch.setenv("VLLM_METAX_QSA_INDEXER_BM64_U16_C550", "1")
    qi.qsa_select_paged_prefill(
        q, k_cache, pt, qsl, vis, token_topk, compress_ratio, 32, out_mctlass, seq_len
    )
    torch.cuda.synchronize()
    for r in range(32):
        assert torch.equal(
            torch.sort(out_ref[r].cpu())[0], torch.sort(out_mctlass[r].cpu())[0]
        ), f"mctlass/u16 topk mismatch row={r}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_qsa_sparse_hm_nvfp4_mma_2row_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parity test for qsa_sparse_hm_nvfp4_mma_2row and blk4 variant vs FP16 2row."""
    from types import SimpleNamespace

    from vllm_metax.models.qwen4_exp.metax.ops import qsa_hybrid_prefill as qhp

    ext = c550_qwen4_ops.get_qsa_prefill_c550_ops()
    if ext is None or not hasattr(ext, "qsa_sparse_hm_nvfp4_mma_2row_blk4"):
        pytest.skip("qsa_sparse_hm_nvfp4_mma_2row* extension unavailable")

    torch.manual_seed(23)
    device = torch.device("cuda")
    page_size = 1120
    seq_len = 4480  # 4 pages, all queries past dense_budget=2048
    q_len = 256
    num_pages = seq_len // page_size
    selection_width = 2048

    q = torch.randn((q_len, 16, 256), dtype=torch.bfloat16, device=device) * 0.25
    gate = torch.randn((q_len, 16, 256), dtype=torch.bfloat16, device=device) * 0.5
    # NVFP4 paged cache: [num_pages, page_size, 2, 144] uint8 (128 packed fp4 + 16 e4m3 scales)
    k_cache = torch.randint(
        0, 255, (num_pages, page_size, 2, 144), dtype=torch.uint8, device=device
    )
    v_cache = torch.randint(
        0, 255, (num_pages, page_size, 2, 144), dtype=torch.uint8, device=device
    )
    # Keep E4M3 scale bytes finite (avoid 0x7F/0xFF NaN)
    k_cache[..., 128:] &= 0x7E
    v_cache[..., 128:] &= 0x7E

    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).view(
        1, num_pages
    )
    # Every query is at position [seq_len - q_len, seq_len), selecting 2048 valid positions
    # logical_indices has width selection_width + 1 (trailing -1 sentinel)
    base_idx = torch.cat(
        [
            torch.arange(0, selection_width, dtype=torch.int32, device=device),
            torch.tensor([-1], dtype=torch.int32, device=device),
        ]
    )
    logical_indices = (
        base_idx.unsqueeze(0).expand(q_len, selection_width + 1).contiguous()
    )
    token_to_req = torch.zeros((q_len,), dtype=torch.int32, device=device)
    attn_md = SimpleNamespace(
        query_start_loc=torch.tensor([0, q_len], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
        block_table=block_table,
    )

    out_fp16 = torch.empty_like(q)
    out_hm = torch.empty_like(q)
    out_blk4 = torch.empty_like(q)

    monkeypatch.setenv("VLLM_METAX_QSA_SPARSE_HM_NVFP4_MIN_KV", "4096")
    monkeypatch.setenv("VLLM_METAX_QSA_SPARSE_2ROW_C550", "1")

    monkeypatch.setenv("VLLM_METAX_QSA_SPARSE_HM_NVFP4_C550", "0")
    ok_fp16 = qhp.try_qsa_hybrid_nvfp4_prefill(
        q,
        k_cache,
        v_cache,
        logical_indices,
        attn_md,
        token_to_req,
        out_fp16,
        1.0,
        1.0,
        256**-0.5,
        gate.reshape(q_len, -1),
    )
    assert ok_fp16 is True

    monkeypatch.setenv("VLLM_METAX_QSA_SPARSE_HM_NVFP4_C550", "1")
    monkeypatch.setenv("VLLM_METAX_QSA_SPARSE_HM_BLK4_C550", "0")
    ok_hm = qhp.try_qsa_hybrid_nvfp4_prefill(
        q,
        k_cache,
        v_cache,
        logical_indices,
        attn_md,
        token_to_req,
        out_hm,
        1.0,
        1.0,
        256**-0.5,
        gate.reshape(q_len, -1),
    )
    assert ok_hm is True

    monkeypatch.setenv("VLLM_METAX_QSA_SPARSE_HM_NVFP4_C550", "1")
    monkeypatch.setenv("VLLM_METAX_QSA_SPARSE_HM_BLK4_C550", "1")
    ok_blk4 = qhp.try_qsa_hybrid_nvfp4_prefill(
        q,
        k_cache,
        v_cache,
        logical_indices,
        attn_md,
        token_to_req,
        out_blk4,
        1.0,
        1.0,
        256**-0.5,
        gate.reshape(q_len, -1),
    )
    assert ok_blk4 is True
    torch.cuda.synchronize()

    assert torch.equal(out_fp16, out_hm), (
        f"HM-NVFP4 2row max_diff={(out_fp16.float() - out_hm.float()).abs().max().item()}"
    )
    assert torch.equal(out_fp16, out_blk4), (
        f"HM-NVFP4 blk4 max_diff={(out_fp16.float() - out_blk4.float()).abs().max().item()}"
    )


def test_engine_gemma_bindings_keep_meta_dispatch() -> None:
    """Exercise registered fake kernels without a native extension or a GPU."""
    x = torch.empty((4, 2048), dtype=torch.bfloat16, device="meta")
    weight = torch.empty((2048,), dtype=x.dtype, device=x.device)
    out = c550_qwen4_ops.gemma_rmsnorm_bf16_c550(x, weight, 1e-6)
    quant, scale = c550_qwen4_ops.gemma_rmsnorm_int8_quant_c550(x, weight, 1e-6)
    assert out.shape == x.shape and out.dtype == x.dtype
    assert quant.shape == x.shape and quant.dtype == torch.int8
    assert scale.shape == (4, 1) and scale.dtype == torch.float32
    assert out.device == quant.device == scale.device == x.device
