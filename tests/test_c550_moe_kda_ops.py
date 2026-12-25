# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Unit and MetaX C550 GPU regression tests for native C550 MoE/KDA ops:
- Zero-padding active-block sdot4 W8A8 MoE w2 (K=256) & w13 (K%2048==0)
- HalfWave32 BF16 D=128 FusedRMSNormGated
- Wave64 KDA Recurrent Decode v3 (K=128, V=128)
- KDA f_b_proj + g_b_proj batched torch.bmm fusion
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
CSRC_PATH = REPO_ROOT / "packages/kernvane-kernels/csrc/c550/c550_moe_kda_ops.cu"

_SPEC = importlib.util.spec_from_file_location(
    "c550_moe_kda_ops_test",
    REPO_ROOT / "packages/kernvane-kernels/kernvane_kernels/ops/c550_moe_kda_ops.py",
)
assert _SPEC is not None and _SPEC.loader is not None
ops_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ops_mod)


class _FakeCudaTensor:
    """Lightweight tensor stub for testing CUDA shape/dtype/stride guards on CPU."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        is_cuda: bool = True,
        contiguous: bool = True,
        strides: tuple[int, ...] | None = None,
    ) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        if strides is not None:
            self._strides = strides
        else:
            s: list[int] = [1] * len(shape)
            for i in range(len(shape) - 2, -1, -1):
                s[i] = s[i + 1] * shape[i + 1]
            self._strides = tuple(s)

    def size(self, dim: int) -> int:
        return self.shape[dim]

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def is_contiguous(self) -> bool:
        return self._contiguous

    def stride(self, dim: int | None = None):
        if dim is None:
            return self._strides
        return self._strides[dim]


def test_csrc_exports_and_wiring_present() -> None:
    cu = CSRC_PATH.read_text(encoding="utf-8")
    for sym in (
        "launch_fast_rmsnorm_gated_d128_bf16",
        "launch_fast_kda_recurrent_k128_v3",
        "launch_fast_w8a8_moe_w2_v3",
        "launch_fast_w8a8_moe_w13_v2",
        "MC_KERN_FUNC(sdot4)",
    ):
        assert sym in cu

    api_ops = (
        REPO_ROOT / "vllm_metax/model_executor/layers/quantization/_python_api_ops.py"
    ).read_text(encoding="utf-8")
    assert "try_fast_w8a8_moe_gemm" in api_ops

    ln_src = (REPO_ROOT / "vllm_metax/registry/custom_ops/layernorm.py").read_text(
        encoding="utf-8"
    )
    assert "class MacaFusedRMSNormGated" in ln_src
    assert "try_fast_rmsnorm_gated_d128_bf16" in ln_src

    kda_kern = (
        REPO_ROOT / "vllm_metax/models/glm5next/metax/ops/third_party/kda/kernels.py"
    ).read_text(encoding="utf-8")
    assert "try_fast_kda_recurrent_k128" in kda_kern

    kda_mod = (REPO_ROOT / "vllm_metax/models/glm5next/common/kda.py").read_text(
        encoding="utf-8"
    )
    assert "_merged_fg_b_weight" in kda_mod
    assert "torch.bmm(" in kda_mod


def test_rmsnorm_gated_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    x = _FakeCudaTensor((1, 16, 4, 128), torch.bfloat16)
    g = _FakeCudaTensor((16, 4, 128), torch.bfloat16)
    w = _FakeCudaTensor((128,), torch.bfloat16)

    assert ops_mod.can_use_fast_rmsnorm_gated_d128_bf16(x, g, w, "sigmoid")
    assert ops_mod.can_use_fast_rmsnorm_gated_d128_bf16(x, g, None, "silu")
    assert not ops_mod.can_use_fast_rmsnorm_gated_d128_bf16(
        x, g, w, "sigmoid", prenorm=True
    )
    assert not ops_mod.can_use_fast_rmsnorm_gated_d128_bf16(
        _FakeCudaTensor((1, 600, 4, 128), torch.bfloat16),
        _FakeCudaTensor((600, 4, 128), torch.bfloat16),
        w,
        "sigmoid",
    )
    assert not ops_mod.can_use_fast_rmsnorm_gated_d128_bf16(
        _FakeCudaTensor((1, 4, 4, 64), torch.bfloat16),
        _FakeCudaTensor((4, 4, 64), torch.bfloat16),
        _FakeCudaTensor((64,), torch.bfloat16),
        "sigmoid",
    )

    monkeypatch.setenv("KERNVANE_C550_FAST_RMSNORM_GATED", "0")
    assert not ops_mod.can_use_fast_rmsnorm_gated_d128_bf16(x, g, w, "sigmoid")
    monkeypatch.delenv("KERNVANE_C550_FAST_RMSNORM_GATED")

    monkeypatch.setenv("KERNVANE_SAGE21_FAST_RMSNORM_GATED", "0")
    assert not ops_mod.can_use_fast_rmsnorm_gated_d128_bf16(x, g, w, "sigmoid")


def test_w8a8_moe_w2_and_w13_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    E = 288
    # w2 valid case: M_valid=32 (M=4, topk_prev=8), K=256, N=4096, topk=1
    a_w2 = _FakeCudaTensor((32, 256), torch.int8)
    b_w2 = _FakeCudaTensor((E, 4096, 256), torch.int8)
    c_w2 = _FakeCudaTensor((32, 4096), torch.bfloat16)
    as_w2 = _FakeCudaTensor((32, 1), torch.float32)
    bs_w2 = _FakeCudaTensor((E, 4096, 1), torch.float32)
    tw_w2 = _FakeCudaTensor((32,), torch.float32)
    tok_ids = _FakeCudaTensor((64 * 16,), torch.int32)
    exp_ids = _FakeCudaTensor((64,), torch.int32)
    ntp = _FakeCudaTensor((1,), torch.int32)

    assert ops_mod.can_use_fast_w8a8_moe_w2(
        a_w2, b_w2, c_w2, as_w2, bs_w2, None, tw_w2, tok_ids, exp_ids, ntp, 1, True
    )
    assert ops_mod.can_use_fast_w8a8_moe_w2(
        a_w2, b_w2, c_w2, as_w2, bs_w2, None, None, tok_ids, exp_ids, ntp, 1, False
    )
    # Boundary: num_valid=64 hits fast path; num_valid=65 (and 128) fall back to mctlass
    assert ops_mod.can_use_fast_w8a8_moe_w2(
        _FakeCudaTensor((64, 256), torch.int8),
        b_w2,
        _FakeCudaTensor((64, 4096), torch.bfloat16),
        _FakeCudaTensor((64, 1), torch.float32),
        bs_w2,
        None,
        _FakeCudaTensor((64,), torch.float32),
        tok_ids,
        exp_ids,
        ntp,
        1,
        True,
    )
    for over_valid in (65, 128):
        assert not ops_mod.can_use_fast_w8a8_moe_w2(
            _FakeCudaTensor((over_valid, 256), torch.int8),
            b_w2,
            _FakeCudaTensor((over_valid, 4096), torch.bfloat16),
            _FakeCudaTensor((over_valid, 1), torch.float32),
            bs_w2,
            None,
            _FakeCudaTensor((over_valid,), torch.float32),
            tok_ids,
            exp_ids,
            ntp,
            1,
            True,
        )
    # Non-null bias must fall back
    assert not ops_mod.can_use_fast_w8a8_moe_w2(
        a_w2, b_w2, c_w2, as_w2, bs_w2, bs_w2, tw_w2, tok_ids, exp_ids, ntp, 1, True
    )

    # w13 valid case: M=4, topk=8, K=4096, N=512, mul_routed_weight=False
    a_w13 = _FakeCudaTensor((4, 4096), torch.int8)
    b_w13 = _FakeCudaTensor((E, 512, 4096), torch.int8)
    c_w13 = _FakeCudaTensor((32, 512), torch.bfloat16)
    as_w13 = _FakeCudaTensor((4, 1), torch.float32)
    bs_w13 = _FakeCudaTensor((E, 512, 1), torch.float32)
    assert ops_mod.can_use_fast_w8a8_moe_w13(
        a_w13, b_w13, c_w13, as_w13, bs_w13, None, tok_ids, exp_ids, ntp, 8, False
    )
    # Boundary: M=5 should fall back to mctlass
    assert not ops_mod.can_use_fast_w8a8_moe_w13(
        _FakeCudaTensor((5, 4096), torch.int8),
        b_w13,
        _FakeCudaTensor((40, 512), torch.bfloat16),
        _FakeCudaTensor((5, 1), torch.float32),
        bs_w13,
        None,
        tok_ids,
        exp_ids,
        ntp,
        8,
        False,
    )
    # Global disable
    monkeypatch.setenv("KERNVANE_C550_FAST_DECODE_OPS", "0")
    assert not ops_mod.can_use_fast_w8a8_moe_w2(
        a_w2, b_w2, c_w2, as_w2, bs_w2, None, tw_w2, tok_ids, exp_ids, ntp, 1, True
    )
    assert not ops_mod.can_use_fast_w8a8_moe_w13(
        a_w13, b_w13, c_w13, as_w13, bs_w13, None, tok_ids, exp_ids, ntp, 8, False
    )


@pytest.mark.parametrize(
    "k,n,m,expected",
    [
        (2048, 1024, 1, True),
        (2048, 1024, 2, False),
        (2048, 1024, 3, False),
        (2048, 1024, 4, False),
        # Neither dimension alone should narrow the existing fast path.
        (2048, 512, 4, True),
        (4096, 1024, 4, True),
        (4096, 512, 4, True),
        (4096, 512, 5, False),
    ],
)
def test_w13_shape_dispatch(
    monkeypatch: pytest.MonkeyPatch, k: int, n: int, m: int, expected: bool
) -> None:
    monkeypatch.setenv("KERNVANE_C550_FAST_DECODE_OPS", "1")
    monkeypatch.setenv("KERNVANE_C550_FAST_MOE_W8A8_W13", "1")
    experts, topk, bm = 256, 8, 16
    routed = m * topk
    args = (
        _FakeCudaTensor((m, k), torch.int8),
        _FakeCudaTensor((experts, n, k), torch.int8),
        _FakeCudaTensor((routed, n), torch.bfloat16),
        _FakeCudaTensor((m, 1), torch.float32),
        _FakeCudaTensor((experts, n, 1), torch.float32),
        None,
        _FakeCudaTensor((routed * bm,), torch.int32),
        _FakeCudaTensor((routed,), torch.int32),
        _FakeCudaTensor((1,), torch.int32),
        topk,
        False,
    )
    assert ops_mod.can_use_fast_w8a8_moe_w13(*args) is expected
    monkeypatch.setenv("KERNVANE_C550_FAST_MOE_W8A8_W13", "0")
    assert not ops_mod.can_use_fast_w8a8_moe_w13(*args)


def test_kda_recurrent_guards() -> None:
    def _check_n(n_seqs: int) -> bool:
        t = n_seqs * 4
        q = _FakeCudaTensor((1, t, 4, 128), torch.bfloat16)
        k = _FakeCudaTensor((1, t, 4, 128), torch.bfloat16)
        v = _FakeCudaTensor((1, t, 4, 128), torch.bfloat16)
        g = _FakeCudaTensor((1, t, 4, 128), torch.bfloat16)
        beta = _FakeCudaTensor((1, t, 4), torch.bfloat16)
        h0 = _FakeCudaTensor((64, 4, 128, 128), torch.float32)
        cu = torch.arange(0, t + 1, 4, dtype=torch.int32)
        a_log = _FakeCudaTensor((4,), torch.float32)
        g_bias = _FakeCudaTensor((4, 128), torch.bfloat16)
        return ops_mod.can_use_fast_kda_recurrent(
            q, k, v, g, beta, h0, cu, True, True, a_log, g_bias, True, -5.0
        )

    assert _check_n(1)
    assert _check_n(4)
    assert not _check_n(5)
    assert not _check_n(8)
    assert not _check_n(11)
    assert _check_n(12)
    assert _check_n(16)


def test_kda_bmm_math_equivalence_cpu() -> None:
    torch.manual_seed(0)
    num_tokens, head_dim, local_heads = 16, 128, 4
    proj = local_heads * head_dim
    fg_a = torch.randn(num_tokens, 2 * head_dim, dtype=torch.bfloat16)
    f_a, g_a = fg_a.split([head_dim, head_dim], dim=-1)
    w_f = torch.randn(proj, head_dim, dtype=torch.bfloat16) * 0.05
    w_g = torch.randn(proj, head_dim, dtype=torch.bfloat16) * 0.05

    ref_g1 = F.linear(f_a, w_f).reshape(1, num_tokens, local_heads, head_dim)
    ref_g2 = F.linear(g_a, w_g).reshape(num_tokens, local_heads, head_dim)

    merged_w = torch.stack([w_f.t().contiguous(), w_g.t().contiguous()], dim=0)
    fg_out = torch.bmm(fg_a.view(num_tokens, 2, head_dim).transpose(0, 1), merged_w)
    got_g1 = fg_out[0].reshape(1, num_tokens, local_heads, head_dim)
    got_g2 = fg_out[1].reshape(num_tokens, local_heads, head_dim)

    assert torch.allclose(got_g1.float(), ref_g1.float(), atol=2e-2, rtol=1e-2)
    assert torch.allclose(got_g2.float(), ref_g2.float(), atol=2e-2, rtol=1e-2)


def _require_metax_c550():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/MACA GPU required")
    lib = ops_mod.get_moe_kda_lib()
    if lib is None:
        pytest.skip("c550_moe_kda_ops native library unavailable (mxcc missing)")
    return lib


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_rmsnorm_gated_parity() -> None:
    _require_metax_c550()
    torch.manual_seed(1)
    for num_toks in (4, 16, 64, 512):
        for act in ("sigmoid", "silu"):
            for has_w in (True, False):
                x = torch.randn(
                    1, num_toks, 4, 128, device="cuda", dtype=torch.bfloat16
                )
                g = torch.randn(num_toks, 4, 128, device="cuda", dtype=torch.bfloat16)
                w = (
                    torch.randn(128, device="cuda", dtype=torch.bfloat16)
                    if has_w
                    else None
                )
                got = ops_mod.try_fast_rmsnorm_gated_d128_bf16(x, g, w, 1e-5, act)
                assert got is not None
                xf = x.float()
                xn = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                if w is not None:
                    xn = xn * w.float()
                gf = g.reshape_as(x).float()
                ref = (
                    xn
                    * (gf * torch.sigmoid(gf) if act == "silu" else torch.sigmoid(gf))
                ).to(torch.bfloat16)
                max_diff = (got.float() - ref.float()).abs().max().item()
                assert max_diff <= 2e-2, f"act={act} has_w={has_w} diff={max_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_w8a8_moe_w2_and_w13_parity() -> None:
    _require_metax_c550()
    torch.manual_seed(2)
    E, topk, BM = 32, 4, 16
    for M in (1, 4):
        # Build aligned expert blocks for M tokens x topk experts, including a -1 sentinel block
        num_valid = M * topk
        # Group tokens across 3 active experts + 1 filtered (-1) block
        sorted_tok = torch.full((4 * BM,), num_valid, device="cuda", dtype=torch.int32)
        exp_ids = torch.tensor([3, 7, 15, -1], device="cuda", dtype=torch.int32)
        for idx in range(num_valid):
            blk = idx % 3
            slot = idx // 3
            sorted_tok[blk * BM + slot] = idx
        ntp = torch.tensor([4 * BM], device="cuda", dtype=torch.int32)

        # Test w13: [M, K=2048] x [E, N=512, K=2048]
        K13, N13 = 2048, 512
        a13 = torch.randint(-64, 64, (M, K13), device="cuda", dtype=torch.int8)
        b13 = torch.randint(-64, 64, (E, N13, K13), device="cuda", dtype=torch.int8)
        as13 = torch.rand((M, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.005
        bs13 = (
            torch.rand((E, N13, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.005
        )
        c13 = torch.zeros((num_valid, N13), device="cuda", dtype=torch.bfloat16)

        hit = ops_mod.try_fast_w8a8_moe_gemm(
            a13, b13, c13, as13, bs13, None, None, sorted_tok, exp_ids, ntp, topk, False
        )
        assert hit
        ref13 = torch.zeros_like(c13)
        for blk in range(3):
            e = int(exp_ids[blk].item())
            for s in range(BM):
                t = int(sorted_tok[blk * BM + s].item())
                if t < num_valid:
                    orig_tok = t // topk
                    dot = torch.matmul(a13[orig_tok].float(), b13[e].float().t())
                    ref13[t] = (dot * as13[orig_tok, 0] * bs13[e, :, 0]).to(
                        torch.bfloat16
                    )
        assert (c13.float() - ref13.float()).abs().max().item() <= 5e-2

        # Test w2: [num_valid, K=256] x [E, N=512, K=256] with mul_routed_weight=True/False
        K2, N2 = 256, 512
        a2 = torch.randint(-64, 64, (num_valid, K2), device="cuda", dtype=torch.int8)
        b2 = torch.randint(-64, 64, (E, N2, K2), device="cuda", dtype=torch.int8)
        as2 = (
            torch.rand((num_valid, 1), device="cuda", dtype=torch.float32) * 0.02
            + 0.005
        )
        bs2 = torch.rand((E, N2, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.005
        tw2 = torch.rand((num_valid,), device="cuda", dtype=torch.float32)
        for mul_w in (False, True):
            c2 = torch.zeros((num_valid, N2), device="cuda", dtype=torch.bfloat16)
            hit = ops_mod.try_fast_w8a8_moe_gemm(
                a2,
                b2,
                c2,
                as2,
                bs2,
                None,
                tw2 if mul_w else None,
                sorted_tok,
                exp_ids,
                ntp,
                1,
                mul_w,
            )
            assert hit
            ref2 = torch.zeros_like(c2)
            for blk in range(3):
                e = int(exp_ids[blk].item())
                for s in range(BM):
                    t = int(sorted_tok[blk * BM + s].item())
                    if t < num_valid:
                        dot = torch.matmul(a2[t].float(), b2[e].float().t())
                        sc = as2[t, 0] * (tw2[t] if mul_w else 1.0)
                        ref2[t] = (dot * sc * bs2[e, :, 0]).to(torch.bfloat16)
            assert (c2.float() - ref2.float()).abs().max().item() <= 5e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_gpu_kda_recurrent_parity() -> None:
    _require_metax_c550()
    torch.manual_seed(3)
    H, HV, K, V = 4, 4, 128, 128
    # Test both plain decode (T_seq=1, 1D ssm_state_indices) and spec decode (T_seq=4, 2D ssm_state_indices)
    for N, T_seq in ((1, 1), (4, 1), (1, 4), (4, 4), (12, 4)):
        T_tot = N * T_seq
        q = torch.randn(1, T_tot, H, K, device="cuda", dtype=torch.bfloat16) * 0.3
        k = torch.randn(1, T_tot, H, K, device="cuda", dtype=torch.bfloat16) * 0.3
        v = torch.randn(1, T_tot, HV, V, device="cuda", dtype=torch.bfloat16) * 0.3
        g = torch.randn(1, T_tot, HV, K, device="cuda", dtype=torch.bfloat16) * 0.5
        beta = torch.randn(1, T_tot, HV, device="cuda", dtype=torch.bfloat16)
        a_log = torch.randn(H, device="cuda", dtype=torch.float32) * 0.2
        g_bias = torch.randn(H, K, device="cuda", dtype=torch.bfloat16) * 0.1
        cu = torch.arange(0, T_tot + 1, T_seq, device="cuda", dtype=torch.int32)
        num_slots = N * T_seq + 2
        h_init = (
            torch.randn(num_slots, HV, V, K, device="cuda", dtype=torch.float32) * 0.1
        )
        if T_seq == 1:
            ssm_idx = torch.arange(1, N + 1, device="cuda", dtype=torch.int32)
            num_acc = None
        else:
            ssm_idx = torch.arange(
                1, N * T_seq + 1, device="cuda", dtype=torch.int32
            ).view(N, T_seq)
            num_acc = torch.ones((N,), device="cuda", dtype=torch.int32)

        h_got = h_init.clone()
        res = ops_mod.try_fast_kda_recurrent_k128(
            q,
            k,
            v,
            g,
            beta,
            scale=K**-0.5,
            initial_state=h_got,
            inplace_final_state=True,
            cu_seqlens=cu,
            ssm_state_indices=ssm_idx,
            num_accepted_tokens=num_acc,
            use_qk_l2norm_in_kernel=True,
            sigmoid_beta=True,
            a_log=a_log,
            g_bias=g_bias,
            compute_gate=True,
            lower_bound=-5.0,
        )
        assert res is not None
        o_got, _ = res

        # FP32 reference recurrence
        h_ref = h_init.clone()
        o_ref = torch.empty_like(o_got)
        for n in range(N):
            init_slot = int(ssm_idx[n].item() if T_seq == 1 else ssm_idx[n, 0].item())
            state = h_ref[init_slot].clone()  # [HV, V, K]
            for dt in range(T_seq):
                t = n * T_seq + dt
                qf = q[0, t].float()
                kf = k[0, t].float()
                qf = (
                    qf
                    * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                    * (K**-0.5)
                )
                kf = kf * torch.rsqrt(kf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                gf = g[0, t].float()
                gate = -5.0 * torch.sigmoid(
                    torch.exp(a_log)[:, None] * (gf + g_bias.float())
                )
                dg = torch.exp(gate)
                bf = torch.sigmoid(beta[0, t].float())[:, None]
                vf = v[0, t].float()
                state = state * dg[:, None, :]
                hk = (state * kf[:, None, :]).sum(dim=-1)
                dv = (vf - hk) * bf
                state = state + dv[:, :, None] * kf[:, None, :]
                o_ref[0, t] = (state * qf[:, None, :]).sum(dim=-1).to(torch.bfloat16)
                out_slot = int(
                    ssm_idx[n].item() if T_seq == 1 else ssm_idx[n, dt].item()
                )
                h_ref[out_slot] = state

        assert (o_got.float() - o_ref.float()).abs().max().item() <= 2e-2
        assert (h_got - h_ref).abs().max().item() <= 2e-3
